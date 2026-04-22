"""
utils.py — Funções compartilhadas entre indexer, fine_tune e evaluate.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_document(row: pd.Series) -> str:
    """Monta o texto de embedding de um livro a partir dos metadados."""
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


def load_csv(path: Path, label: str = "") -> pd.DataFrame:
    """Lê o CSV do Book-Crossing, remove linhas sem título e retorna o DataFrame."""
    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Lendo {path} …")
    df = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip", dtype=str)
    df.fillna("", inplace=True)
    df = df[df["Book-Title"].str.strip() != ""].reset_index(drop=True)
    print(f"{prefix}{len(df):,} livros carregados")
    return df
