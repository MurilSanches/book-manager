"""
indexer.py — Indexação única do CSV de livros com SentenceBERT + FAISS.

Execute uma vez:
    python indexer.py

Gera dois arquivos em ./index/:
    books.faiss    — índice vetorial FAISS (IndexFlatIP, cosine similarity)
    metadata.pkl   — lista de dicts com os metadados de cada livro

Para 271k livros no CPU espere ~5–15 min dependendo da máquina.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from utils import build_document, load_csv

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH   = Path(__file__).parent / "Books.csv"
INDEX_DIR  = Path(__file__).parent / "index"
_FINETUNED  = Path(__file__).parent / "model" / "books-sbert"
MODEL_NAME  = str(_FINETUNED) if _FINETUNED.exists() else "all-MiniLM-L6-v2"
BATCH_SIZE = 512                                           # ajuste conforme RAM/VRAM

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    INDEX_DIR.mkdir(exist_ok=True)

    # 1. Carregar CSV
    df = load_csv(CSV_PATH, label="indexer")

    # 2. Construir textos para embedding
    print("[indexer] Construindo documentos …")
    docs = df.apply(build_document, axis=1).tolist()

    # 3. Carregar modelo
    print(f"[indexer] Carregando modelo '{MODEL_NAME}' …")
    model = SentenceTransformer(MODEL_NAME)
    dim   = model.get_sentence_embedding_dimension()
    print(f"[indexer] Dimensão dos embeddings: {dim}")

    # 4. Gerar embeddings em lotes + barra de progresso
    print(f"[indexer] Gerando embeddings para {len(docs):,} livros (batch={BATCH_SIZE}) …")
    embeddings = model.encode(
        docs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # normalização L2 embutida (cosine similarity)
    ).astype(np.float32)

    # 5. Criar e popular índice FAISS
    print("[indexer] Construindo índice FAISS …")
    index = faiss.IndexFlatIP(dim)            # produto interno → cosine após normalização
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_DIR / "books.faiss"))
    print(f"[indexer] Índice salvo ({index.ntotal:,} vetores)")

    # 6. Salvar metadados
    metadata = (
        df[["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]]
        .rename(columns={
            "ISBN":                "isbn",
            "Book-Title":          "title",
            "Book-Author":         "author",
            "Year-Of-Publication": "year",
            "Publisher":           "publisher",
        })
        .to_dict("records")
    )
    with open(INDEX_DIR / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)
    print(f"[indexer] Metadados salvos ({len(metadata):,} registros)")
    print("[indexer] Concluído! Execute 'python app.py' para iniciar o chatbot.")


if __name__ == "__main__":
    main()
