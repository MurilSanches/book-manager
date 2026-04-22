"""
search.py — Motor de busca vetorial para livros.

Carrega o índice FAISS e os metadados do disco e expõe
o método `search(query_vec, k)` para ser usado pelo app.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

INDEX_DIR = Path(__file__).parent / "index"
INDEX_PATH = INDEX_DIR / "books.faiss"
META_PATH  = INDEX_DIR / "metadata.pkl"


class BookSearch:
    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.metadata: list[dict] = []

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def is_ready(self) -> bool:
        return INDEX_PATH.exists() and META_PATH.exists()

    def load(self) -> None:
        if not self.is_ready():
            raise FileNotFoundError(
                "Índice não encontrado. Execute 'python indexer.py' primeiro."
            )
        self.index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[search] Índice carregado: {self.index.ntotal} livros")

    # ── Search ─────────────────────────────────────────────────────────────────

    def search(self, query_vec: np.ndarray, k: int = 5) -> list[dict]:
        """
        Recebe um embedding normalizado (shape [1, dim]) e retorna os k livros
        mais similares com seus metadados e score de similaridade.
        """
        if self.index is None:
            raise RuntimeError("Índice não carregado. Chame load() antes.")

        vec = query_vec.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(vec)                          # garante cosine similarity
        scores, indices = self.index.search(vec, k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            book = self.metadata[idx].copy()
            book["similarity"] = round(float(score), 4)
            results.append(book)

        return results
