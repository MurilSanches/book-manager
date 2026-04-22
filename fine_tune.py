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
from datasets import Dataset
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments

from utils import build_document, load_csv

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH             = Path(__file__).parent / "Books.csv"
BASE_MODEL           = "all-MiniLM-L6-v2"
OUTPUT_DIR           = Path(__file__).parent / "model" / "books-sbert"
MAX_PAIRS_PER_AUTHOR = 20      # limita pares por autor → menos contaminação no batch
BATCH_SIZE           = 32      # batch menor → menos chance de mesmo autor virar negativo
EPOCHS               = 1
WARMUP_RATIO         = 0.2     # atualização mais suave no início
LEARNING_RATE        = 2e-6    # LR baixo → evita catastrophic forgetting
SEED                 = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_pairs(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Gera pares positivos (mesmo autor) para o MultipleNegativesRankingLoss."""
    random.seed(SEED)
    df = df.copy()
    df["_doc"] = df.apply(build_document, axis=1)

    pairs: list[tuple[str, str]] = []
    groups = df.groupby("Book-Author")["_doc"].apply(list)

    for author, docs in groups.items():
        if not str(author).strip() or len(docs) < 2:
            continue

        n           = len(docs)
        total_pairs = n * (n - 1) // 2

        if total_pairs > MAX_PAIRS_PER_AUTHOR:
            # Amostra diretamente por índice — evita gerar O(n²) pares em memória
            seen: set[tuple[int, int]] = set()
            author_pairs: list[tuple[str, str]] = []
            while len(author_pairs) < MAX_PAIRS_PER_AUTHOR:
                i, j = sorted(random.sample(range(n), 2))
                if (i, j) not in seen:
                    seen.add((i, j))
                    author_pairs.append((docs[i], docs[j]))
        else:
            author_pairs = list(combinations(docs, 2))

        pairs.extend(author_pairs)

    random.shuffle(pairs)
    return pairs


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_csv(CSV_PATH, label="fine_tune")

    print("[fine_tune] Gerando pares de treinamento (mesmo autor = positivo) …")
    pairs = build_pairs(df)
    print(f"[fine_tune] {len(pairs):,} pares gerados")

    anchors, positives = zip(*pairs)
    dataset = Dataset.from_dict({"anchor": list(anchors), "positive": list(positives)})

    print(f"[fine_tune] Carregando modelo base '{BASE_MODEL}' …")
    model = SentenceTransformer(BASE_MODEL)
    loss  = losses.MultipleNegativesRankingLoss(model)

    args = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        warmup_ratio=WARMUP_RATIO,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )

    steps_per_epoch = len(dataset) // BATCH_SIZE
    print(
        f"[fine_tune] Treinando: {EPOCHS} época(s) | "
        f"~{steps_per_epoch} steps/época | warmup={WARMUP_RATIO:.0%} …"
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=loss,
    )
    trainer.train()
    model.save_pretrained(str(OUTPUT_DIR))

    print(f"\n[fine_tune] Modelo salvo em {OUTPUT_DIR}")
    print("[fine_tune] Próximo passo: python indexer.py")


if __name__ == "__main__":
    main()
