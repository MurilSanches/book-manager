"""
app.py — Chatbot de busca de livros com SentenceBERT + FAISS + Gradio.

Pré-requisito: rodar 'python indexer.py' ao menos uma vez.

Uso:
    python app.py
    → abre em http://localhost:7860
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import gradio as gr
import numpy as np
from sentence_transformers import SentenceTransformer

from search import BookSearch
from generator import generate_response

# ── Config ────────────────────────────────────────────────────────────────────

_FINETUNED   = Path(__file__).parent / "model" / "books-sbert"
MODEL_NAME   = str(_FINETUNED) if _FINETUNED.exists() else "all-MiniLM-L6-v2"
MAX_RESULTS  = 5
PORT         = 7860

# ── Carregamento (singleton, feito uma vez na inicialização) ──────────────────

print("[app] Carregando modelo SentenceBERT …")
model  = SentenceTransformer(MODEL_NAME)

print("[app] Carregando índice FAISS …")
engine = BookSearch()

if not engine.is_ready():
    print("[app] ERRO: índice não encontrado. Execute 'python indexer.py' primeiro.")
    raise SystemExit(1)

engine.load()
print("[app] Pronto!\n")

# ── Lógica do chatbot ─────────────────────────────────────────────────────────

def extract_k(message: str) -> int:
    """Extrai número de resultados pedido pelo usuário ('top 3', '5 livros', etc.)."""
    m = re.search(r"\b(\d+)\b", message)
    if m:
        k = int(m.group(1))
        return max(1, min(k, 20))    # entre 1 e 20
    return MAX_RESULTS


def format_book(book: dict, rank: int) -> str:
    title     = book.get("title",     "Sem título")
    author    = book.get("author",    "Autor desconhecido")
    year      = book.get("year",      "")
    publisher = book.get("publisher", "")
    score     = book.get("similarity", 0)
    isbn      = book.get("isbn",      "")

    year_str = f" ({year})" if year and year != "0" else ""
    pub_str  = f"  📦 {publisher}\n" if publisher else ""
    isbn_str = f"  🔖 ISBN: {isbn}\n" if isbn else ""
    score_pct = f"{score * 100:.1f}%"

    return (
        f"**{rank}. {title}**{year_str}\n"
        f"  ✍️ {author}\n"
        f"{pub_str}"
        f"{isbn_str}"
        f"  📊 Similaridade: {score_pct}\n"
    )


def chat(message: str, history: list[list[str]]) -> str:
    message = message.strip()
    if not message:
        return "Digite algo para eu buscar! Ex: *livros de ficção científica*"

    # Detecta intenção de ajuda
    if re.search(r"\b(ajuda|help|como|o que)\b", message, re.I):
        return textwrap.dedent("""
            Sou um chatbot de busca de livros. 📚

            **Como usar:**
            - Digite o título, autor ou tema que procura
            - Posso buscar em **271.000+ livros**
            - Peça quantos resultados quiser: *"me dá 10 livros de fantasia"*

            **Exemplos:**
            - `Harry Potter`
            - `livros de Stephen King`
            - `top 3 livros sobre filosofia`
            - `ficção científica anos 80`
        """).strip()

    # Embed a query
    k   = extract_k(message)
    vec = model.encode([message], convert_to_numpy=True).astype(np.float32)

    # Busca
    results = engine.search(vec, k=k)

    if not results:
        return "Não encontrei livros para essa busca. Tente outros termos."

    # AG layer: tenta resposta gerada pelo LLM (com histórico da conversa)
    llm_response = generate_response(message, results, history)
    if llm_response:
        return llm_response

    # Fallback: formatação markdown original (quando LLM indisponível)
    header = f"Encontrei **{len(results)}** livro(s) para: *\"{message}\"*\n\n"
    body   = "\n---\n".join(format_book(b, i + 1) for i, b in enumerate(results))
    footer = (
        f"\n---\n💡 *Busca semântica com SentenceBERT — "
        f"base com {engine.index.ntotal:,} livros*"
    )
    return header + body + footer


# ── Interface Gradio ──────────────────────────────────────────────────────────

theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="slate",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)

with gr.Blocks(title="Book Finder 📚") as demo:
    gr.Markdown(
        """
        # 📚 Book Finder
        **Busca semântica em 271.000+ livros com SentenceBERT**

        Digite o título, autor, gênero ou tema — o modelo encontra os livros mais próximos semanticamente.
        """
    )

    gr.ChatInterface(
        fn=chat,
        examples=[
            "livros de ficção científica",
            "top 5 livros de Stephen King",
            "romance histórico ambientado na Segunda Guerra",
            "filosofia estoica",
            "aventura para jovens adultos",
        ],
    )

    gr.Markdown("_Projeto acadêmico — Modelo: all-MiniLM-L6-v2 | Índice: FAISS IndexFlatIP_")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        share=False,
        theme=theme,
    )
