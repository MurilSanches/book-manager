"""
evaluate.py — Avaliação comparativa do modelo de busca de livros.

Métricas calculadas:
  • Hit@1 / Hit@5 / Hit@10   — % de queries onde o livro correto aparece em top-k
  • MRR@10                    — Mean Reciprocal Rank (qualidade do ranking)
  • Latência média de busca   — ms por query

Modelos comparados:
  1. SBERT base (all-MiniLM-L6-v2)
  2. SBERT fine-tunado (./model/books-sbert) — somente se existir
  3. TF-IDF baseline

Estratégias de query testadas:
  1. Título exato             — espera rank 1
  2. Título parcial (3 palavras) — espera top-5
  3. Nome do autor            — espera livros do mesmo autor no top-10

Nota: a avaliação usa um corpus fechado de EVAL_CORPUS_SIZE livros (sem o índice
pré-construído) para garantir comparação justa entre modelos com espaços vetoriais
distintos.

Saída:
  • Tabela rica no terminal
  • evaluate_results.png  — gráfico de barras comparativo
"""

from __future__ import annotations

import time
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH         = Path(__file__).parent / "Books.csv"
FINETUNED_DIR    = Path(__file__).parent / "model" / "books-sbert"
BASE_MODEL       = "all-MiniLM-L6-v2"
EVAL_CORPUS_SIZE = 5_000   # corpus fechado para avaliação justa entre modelos
N_SAMPLES        = 500     # queries avaliadas (subconjunto do corpus)
K_VALUES         = [1, 5, 10]
RANDOM_SEED      = 42
BATCH_SIZE       = 256

console = Console()

# ── Helpers ───────────────────────────────────────────────────────────────────

def build_doc(row: pd.Series) -> str:
    parts = [row.get("Book-Title", "").strip(), f"by {row.get('Book-Author', '').strip()}"]
    year = str(row.get("Year-Of-Publication", "")).strip()
    if year and year != "0" and year.isdigit():
        parts.append(f"({year})")
    pub = row.get("Publisher", "").strip()
    if pub:
        parts.append(f"— {pub}")
    return " ".join(parts)


def load_csv() -> pd.DataFrame:
    console.print("[cyan]Carregando CSV …[/cyan]")
    df = pd.read_csv(CSV_PATH, encoding="latin-1", on_bad_lines="skip", dtype=str)
    df.fillna("", inplace=True)
    df = df[df["Book-Title"].str.strip() != ""].reset_index(drop=True)
    console.print(f"[cyan]{len(df):,} livros carregados[/cyan]")
    return df


def reciprocal_rank(ranked_isbns: list[str], target_isbn: str, k: int = 10) -> float:
    for i, isbn in enumerate(ranked_isbns[:k]):
        if isbn == target_isbn:
            return 1.0 / (i + 1)
    return 0.0


def hit_at_k(ranked_isbns: list[str], target_isbn: str, k: int) -> int:
    return int(target_isbn in ranked_isbns[:k])


# ── SentenceBERT evaluation ───────────────────────────────────────────────────

def evaluate_sbert(
    model: SentenceTransformer,
    corpus_df: pd.DataFrame,
    samples: pd.DataFrame,
    query_fn,
    strategy_name: str,
    label: str,
) -> dict:
    corpus_docs  = corpus_df.apply(build_doc, axis=1).tolist()
    corpus_isbns = corpus_df["ISBN"].tolist()

    # Indexa o corpus com este modelo (espaço vetorial próprio)
    vecs = model.encode(
        corpus_docs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    hits      = {k: [] for k in K_VALUES}
    rrs       = []
    latencies = []

    isbn_set = set(corpus_isbns)

    for _, row in tqdm(samples.iterrows(), total=len(samples), desc=f"{label} [{strategy_name}]"):
        query  = query_fn(row)
        target = str(row.get("ISBN", "")).strip()
        if not query or not target or target not in isbn_set:
            continue

        t0  = time.perf_counter()
        vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        _, indices = index.search(vec.reshape(1, -1), max(K_VALUES))
        latencies.append((time.perf_counter() - t0) * 1000)

        ranked = [corpus_isbns[i] for i in indices[0] if i != -1]
        for k in K_VALUES:
            hits[k].append(hit_at_k(ranked, target, k))
        rrs.append(reciprocal_rank(ranked, target))

    return {
        **{f"Hit@{k}": np.mean(hits[k]) * 100 for k in K_VALUES},
        "MRR@10":      np.mean(rrs) * 100,
        "Latência ms": np.mean(latencies),
    }


# ── TF-IDF baseline ───────────────────────────────────────────────────────────

def evaluate_tfidf(
    corpus_df: pd.DataFrame,
    samples: pd.DataFrame,
    query_fn,
    strategy_name: str,
) -> dict:
    corpus_docs  = corpus_df.apply(build_doc, axis=1).tolist()
    corpus_isbns = corpus_df["ISBN"].tolist()
    isbn_set     = set(corpus_isbns)

    tfidf  = TfidfVectorizer(max_features=50_000)
    matrix = tfidf.fit_transform(corpus_docs)

    hits      = {k: [] for k in K_VALUES}
    rrs       = []
    latencies = []

    for _, row in tqdm(samples.iterrows(), total=len(samples), desc=f"TF-IDF [{strategy_name}]"):
        query  = query_fn(row)
        target = str(row.get("ISBN", "")).strip()
        if not query or not target or target not in isbn_set:
            continue

        t0     = time.perf_counter()
        q_vec  = tfidf.transform([query])
        scores = cosine_similarity(q_vec, matrix).flatten()
        latencies.append((time.perf_counter() - t0) * 1000)

        top_indices = scores.argsort()[::-1][:max(K_VALUES)]
        ranked = [corpus_isbns[i] for i in top_indices]
        for k in K_VALUES:
            hits[k].append(hit_at_k(ranked, target, k))
        rrs.append(reciprocal_rank(ranked, target))

    return {
        **{f"Hit@{k}": np.mean(hits[k]) * 100 for k in K_VALUES},
        "MRR@10":      np.mean(rrs) * 100,
        "Latência ms": np.mean(latencies),
    }


# ── Report ────────────────────────────────────────────────────────────────────

def print_table(results: dict[str, dict]) -> None:
    table = Table(title="📊 Resultados da Avaliação", show_lines=True)
    table.add_column("Experimento",  style="bold cyan", min_width=35)
    table.add_column("Hit@1 %",      justify="right", style="green")
    table.add_column("Hit@5 %",      justify="right", style="green")
    table.add_column("Hit@10 %",     justify="right", style="green")
    table.add_column("MRR@10 %",     justify="right", style="yellow")
    table.add_column("Latência ms",  justify="right", style="magenta")

    for name, m in results.items():
        table.add_row(
            name,
            f"{m['Hit@1']:.1f}",
            f"{m['Hit@5']:.1f}",
            f"{m['Hit@10']:.1f}",
            f"{m['MRR@10']:.1f}",
            f"{m['Latência ms']:.1f}",
        )
    console.print(table)


def save_charts(results: dict[str, dict]) -> None:
    """Salva um gráfico por métrica (4 imagens) — mais fácil de analisar."""
    metrics = [
        ("Hit@1",  "Hit@1 %",  "evaluate_hit1.png"),
        ("Hit@5",  "Hit@5 %",  "evaluate_hit5.png"),
        ("Hit@10", "Hit@10 %", "evaluate_hit10.png"),
        ("MRR@10", "MRR@10 %", "evaluate_mrr10.png"),
    ]
    colors = ["#7c3aed", "#059669", "#2563eb", "#d97706", "#dc2626"]
    names  = list(results.keys())
    x      = np.arange(len(names))
    width  = 0.6

    for metric_key, metric_label, filename in metrics:
        vals = [results[name][metric_key] for name in names]

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(x, vals, width, color=[colors[i % len(colors)] for i in range(len(names))], alpha=0.85)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        ax.set_title(f"{metric_label} — SBERT base vs fine-tunado vs TF-IDF", fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        console.print(f"[green]Gráfico salvo em {filename}[/green]")
        plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    df = load_csv()

    # Corpus fechado de avaliação (garante comparação justa entre modelos)
    corpus_size = min(EVAL_CORPUS_SIZE, len(df))
    corpus_df   = df.sample(n=corpus_size, random_state=RANDOM_SEED).reset_index(drop=True)
    samples     = corpus_df.sample(n=min(N_SAMPLES, corpus_size), random_state=RANDOM_SEED + 1)
    console.print(
        f"[bold]Corpus: {corpus_size:,} livros | Queries: {len(samples)} amostras[/bold]\n"
    )

    # Modelos a comparar
    models: dict[str, SentenceTransformer] = {}

    console.print(f"[cyan]Carregando SBERT base ({BASE_MODEL}) …[/cyan]")
    models["SBERT base"] = SentenceTransformer(BASE_MODEL)

    if FINETUNED_DIR.exists():
        console.print(f"[cyan]Carregando SBERT fine-tunado ({FINETUNED_DIR}) …[/cyan]")
        models["SBERT fine-tunado"] = SentenceTransformer(str(FINETUNED_DIR))
    else:
        console.print("[yellow]Modelo fine-tunado não encontrado — rode fine_tune.py para incluí-lo.[/yellow]")

    # Estratégias de query
    strategies = {
        "Título exato":         lambda r: r.get("Book-Title", "").strip(),
        "3 primeiras palavras": lambda r: " ".join(r.get("Book-Title", "").split()[:3]),
        "Autor":                lambda r: r.get("Book-Author", "").strip(),
    }

    results: dict[str, dict] = {}

    for strategy_name, query_fn in strategies.items():
        # SBERT (base e fine-tunado)
        for label, model in models.items():
            key = f"{label} — {strategy_name}"
            results[key] = evaluate_sbert(model, corpus_df, samples, query_fn, strategy_name, label)

        # TF-IDF baseline
        key_tfidf = f"TF-IDF — {strategy_name}"
        results[key_tfidf] = evaluate_tfidf(corpus_df, samples, query_fn, strategy_name)

    # Relatório
    console.print()
    print_table(results)
    console.print(
        f"\n[dim]Corpus: {corpus_size:,} livros | Queries: {len(samples)} | "
        f"Base: {BASE_MODEL}"
        + (f" | Fine-tuned: {FINETUNED_DIR.name}" if FINETUNED_DIR.exists() else "")
        + "[/dim]"
    )

    save_charts(results)


if __name__ == "__main__":
    main()
