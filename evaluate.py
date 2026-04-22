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
  • evaluates/results.csv  — métricas numéricas de todos os experimentos
  • evaluates/hit1.png, hit5.png, hit10.png, mrr10.png — gráficos comparativos
  • evaluates/cache_*.npz  — embeddings em cache para reruns mais rápidos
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
from tqdm import tqdm

from utils import build_document, load_csv

# ── Config ────────────────────────────────────────────────────────────────────

CSV_PATH         = Path(__file__).parent / "Books.csv"
FINETUNED_DIR    = Path(__file__).parent / "model" / "books-sbert"
EVAL_DIR         = Path(__file__).parent / "evaluates"
BASE_MODEL       = "all-MiniLM-L6-v2"
EVAL_CORPUS_SIZE = 5_000   # corpus fechado para avaliação justa entre modelos
N_SAMPLES        = 500     # queries avaliadas (subconjunto do corpus)
K_VALUES         = [1, 5, 10]
RANDOM_SEED      = 42
BATCH_SIZE       = 256
CACHE_EMBEDDINGS = True    # False força re-encoding mesmo com cache existente

console = Console()

# ── Helpers ───────────────────────────────────────────────────────────────────

def reciprocal_rank(ranked_isbns: list[str], target_isbn: str, k: int = 10) -> float:
    for i, isbn in enumerate(ranked_isbns[:k]):
        if isbn == target_isbn:
            return 1.0 / (i + 1)
    return 0.0


def hit_at_k(ranked_isbns: list[str], target_isbn: str, k: int) -> int:
    return int(target_isbn in ranked_isbns[:k])


# ── SentenceBERT evaluation ───────────────────────────────────────────────────

def build_sbert_index(
    model: SentenceTransformer,
    corpus_df: pd.DataFrame,
    label: str = "",
) -> tuple[faiss.Index, list[str]]:
    """Encoda o corpus (com cache em disco) e retorna o índice FAISS e ISBNs."""
    EVAL_DIR.mkdir(exist_ok=True)

    corpus_docs  = corpus_df.apply(build_document, axis=1).tolist()
    corpus_isbns = corpus_df["ISBN"].tolist()

    cache_path = EVAL_DIR / f"cache_{label.replace(' ', '_').lower()}.npz"
    vecs       = None

    if CACHE_EMBEDDINGS and cache_path.exists():
        cached = np.load(cache_path)
        if int(cached["size"]) == len(corpus_df) and int(cached["seed"]) == RANDOM_SEED:
            console.print(f"[dim]Cache encontrado para {label} — pulando encoding.[/dim]")
            vecs = cached["embeddings"].astype(np.float32)

    if vecs is None:
        vecs = model.encode(
            corpus_docs,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        if CACHE_EMBEDDINGS:
            np.savez(cache_path, embeddings=vecs, size=len(corpus_df), seed=RANDOM_SEED)
            console.print(f"[dim]Cache salvo em {cache_path}[/dim]")

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, corpus_isbns


def evaluate_sbert(
    model: SentenceTransformer,
    index: faiss.Index,
    corpus_isbns: list[str],
    samples: pd.DataFrame,
    query_fn,
    strategy_name: str,
    label: str,
) -> dict:
    isbn_set  = set(corpus_isbns)
    hits      = {k: [] for k in K_VALUES}
    rrs       = []
    latencies = []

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

def build_tfidf_index(
    corpus_df: pd.DataFrame,
) -> tuple[TfidfVectorizer, any, list[str]]:
    """Constrói a matriz TF-IDF L2-normalizada do corpus uma vez."""
    corpus_docs  = corpus_df.apply(build_document, axis=1).tolist()
    corpus_isbns = corpus_df["ISBN"].tolist()
    tfidf  = TfidfVectorizer(max_features=50_000, norm="l2")
    matrix = tfidf.fit_transform(corpus_docs)
    return tfidf, matrix, corpus_isbns


def evaluate_tfidf(
    tfidf: TfidfVectorizer,
    matrix,
    corpus_isbns: list[str],
    samples: pd.DataFrame,
    query_fn,
    strategy_name: str,
) -> dict:
    isbn_set  = set(corpus_isbns)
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
        # Produto interno em matrizes esparsas (equivale a cosine com norm=l2)
        scores = (matrix @ q_vec.T).toarray().flatten()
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


def save_results_csv(results: dict[str, dict]) -> None:
    EVAL_DIR.mkdir(exist_ok=True)
    rows    = [{"Experimento": name, **metrics} for name, metrics in results.items()]
    outpath = EVAL_DIR / "results.csv"
    pd.DataFrame(rows).to_csv(outpath, index=False, float_format="%.2f")
    console.print(f"[green]Resultados salvos em {outpath}[/green]")


def save_charts(results: dict[str, dict]) -> None:
    """Salva um gráfico por métrica em evaluates/."""
    EVAL_DIR.mkdir(exist_ok=True)

    metrics = [
        ("Hit@1",  "Hit@1 %",  "hit1.png"),
        ("Hit@5",  "Hit@5 %",  "hit5.png"),
        ("Hit@10", "Hit@10 %", "hit10.png"),
        ("MRR@10", "MRR@10 %", "mrr10.png"),
    ]
    colors = ["#7c3aed", "#059669", "#2563eb", "#d97706", "#dc2626"]
    names  = list(results.keys())
    x      = np.arange(len(names))
    width  = 0.6

    for metric_key, metric_label, filename in metrics:
        vals    = [results[name][metric_key] for name in names]
        outpath = EVAL_DIR / filename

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
        plt.savefig(outpath, dpi=150, bbox_inches="tight")
        console.print(f"[green]Gráfico salvo em {outpath}[/green]")
        plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    df = load_csv(CSV_PATH)

    # Corpus fechado de avaliação (garante comparação justa entre modelos)
    corpus_size = min(EVAL_CORPUS_SIZE, len(df))
    corpus_df   = df.sample(n=corpus_size, random_state=RANDOM_SEED).reset_index(drop=True)
    samples     = corpus_df.sample(n=min(N_SAMPLES, corpus_size), random_state=RANDOM_SEED + 1)
    console.print(
        f"[bold]Corpus: {corpus_size:,} livros | Queries: {len(samples)} amostras[/bold]\n"
    )

    # Modelos a comparar
    sbert_models: dict[str, SentenceTransformer] = {}

    console.print(f"[cyan]Carregando SBERT base ({BASE_MODEL}) …[/cyan]")
    sbert_models["SBERT base"] = SentenceTransformer(BASE_MODEL)

    if FINETUNED_DIR.exists():
        console.print(f"[cyan]Carregando SBERT fine-tunado ({FINETUNED_DIR}) …[/cyan]")
        sbert_models["SBERT fine-tunado"] = SentenceTransformer(str(FINETUNED_DIR))
    else:
        console.print("[yellow]Modelo fine-tunado não encontrado — rode fine_tune.py para incluí-lo.[/yellow]")

    # Estratégias de query
    strategies = {
        "Título exato":         lambda r: r.get("Book-Title", "").strip(),
        "3 primeiras palavras": lambda r: " ".join(r.get("Book-Title", "").split()[:3]),
        "Autor":                lambda r: r.get("Book-Author", "").strip(),
    }

    results: dict[str, dict] = {}

    # SBERT: indexa o corpus uma vez por modelo (com cache), reutiliza nas 3 estratégias
    for label, model in sbert_models.items():
        console.print(f"[cyan]Indexando corpus para {label} …[/cyan]")
        index, corpus_isbns = build_sbert_index(model, corpus_df, label=label)
        for strategy_name, query_fn in strategies.items():
            key = f"{label} — {strategy_name}"
            results[key] = evaluate_sbert(model, index, corpus_isbns, samples, query_fn, strategy_name, label)

    # TF-IDF: constrói a matriz uma vez, reutiliza nas 3 estratégias
    console.print("[cyan]Indexando corpus para TF-IDF …[/cyan]")
    tfidf, matrix, corpus_isbns_tfidf = build_tfidf_index(corpus_df)
    for strategy_name, query_fn in strategies.items():
        key = f"TF-IDF — {strategy_name}"
        results[key] = evaluate_tfidf(tfidf, matrix, corpus_isbns_tfidf, samples, query_fn, strategy_name)

    # Relatório
    console.print()
    print_table(results)
    console.print(
        f"\n[dim]Corpus: {corpus_size:,} livros | Queries: {len(samples)} | "
        f"Base: {BASE_MODEL}"
        + (f" | Fine-tuned: {FINETUNED_DIR.name}" if FINETUNED_DIR.exists() else "")
        + "[/dim]"
    )

    save_results_csv(results)
    save_charts(results)


if __name__ == "__main__":
    main()
