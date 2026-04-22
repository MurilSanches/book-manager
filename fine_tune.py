"""
fine_tune.py — Fine-tune do SentenceBERT com pares de livros do mesmo autor.

Estratégia:
    Livros do mesmo autor são tratados como positivos.
    MultipleNegativesRankingLoss usa os outros exemplos do batch como
    negativos implícitos — sem precisar de ratings ou anotações manuais.

Fluxo:
    1. Lê Books.csv
    2. Gera pares (livro_A, livro_B) do mesmo autor
    3. Fine-tune do all-MiniLM-L6-v2 por 1 época
    4. Salva o modelo em ./model/books-sbert/

Depois rode:
    python indexer.py   ← reindexará com o novo modelo

Tempo estimado: ~10–30 min no CPU dependendo do hardware.
"""

from __future__ import annotations

import random
from itertools import combinations
from pathlib import Path

import pandas as pd
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH             = Path(__file__).parent / "Books.csv"
BASE_MODEL           = "all-MiniLM-L6-v2"
OUTPUT_DIR           = Path(__file__).parent / "model" / "books-sbert"
MAX_PAIRS_PER_AUTHOR = 20      # menos pares por autor → menos contaminação no batch
BATCH_SIZE           = 32      # batch menor → menos chance de mesmo autor cair como negativo
EPOCHS               = 1
WARMUP_RATIO         = 0.2    # warmup maior → atualização mais suave no início
LEARNING_RATE        = 2e-6   # LR baixo → evita catastrophic forgetting do pré-treino
SEED                 = 42

# ── Helpers ───────────────────────────────────────────────────────────────────

def build_document(row: pd.Series) -> str:
    parts = [
        str(row.get("Book-Title", "")).strip(),
        f"by {row.get('Book-Author', '').strip()}",
    ]
    year = str(row.get("Year-Of-Publication", "")).strip()
    if year and year != "0" and year.isdigit():
        parts.append(f"({year})")
    publisher = str(row.get("Publisher", "")).strip()
    if publisher:
        parts.append(f"— {publisher}")
    return " ".join(parts)


def load_csv(path: Path) -> pd.DataFrame:
    print(f"[fine_tune] Lendo {path} …")
    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", dtype=str)
    df.fillna("", inplace=True)
    df = df[df["Book-Title"].str.strip() != ""].reset_index(drop=True)
    print(f"[fine_tune] {len(df):,} livros carregados")
    return df


def build_pairs(df: pd.DataFrame) -> list[InputExample]:
    """Gera pares positivos (mesmo autor) para o MultipleNegativesRankingLoss."""
    random.seed(SEED)
    df = df.copy()
    df["_doc"] = df.apply(build_document, axis=1)

    examples: list[InputExample] = []
    groups = df.groupby("Book-Author")["_doc"].apply(list)

    for author, docs in groups.items():
        if not str(author).strip() or len(docs) < 2:
            continue
        pairs = list(combinations(docs, 2))
        if len(pairs) > MAX_PAIRS_PER_AUTHOR:
            pairs = random.sample(pairs, MAX_PAIRS_PER_AUTHOR)
        for a, b in pairs:
            examples.append(InputExample(texts=[a, b]))

    random.shuffle(examples)
    return examples


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df       = load_csv(CSV_PATH)

    print("[fine_tune] Gerando pares de treinamento (mesmo autor = positivo) …")
    examples = build_pairs(df)
    print(f"[fine_tune] {len(examples):,} pares gerados")

    print(f"[fine_tune] Carregando modelo base '{BASE_MODEL}' …")
    model = SentenceTransformer(BASE_MODEL)

    loader       = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE, pin_memory=False)
    loss         = losses.MultipleNegativesRankingLoss(model)
    warmup_steps = int(len(loader) * EPOCHS * WARMUP_RATIO)

    print(
        f"[fine_tune] Treinando: {EPOCHS} época(s) | "
        f"{len(loader)} steps/época | warmup={warmup_steps} …"
    )
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": LEARNING_RATE},
        show_progress_bar=True,
        output_path=str(OUTPUT_DIR),
    )

    print(f"\n[fine_tune] Modelo salvo em {OUTPUT_DIR}")
    print("[fine_tune] Próximo passo: python indexer.py")


if __name__ == "__main__":
    main()
