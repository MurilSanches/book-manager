"""
generator.py — Camada AG do RAG: recebe os livros recuperados pelo FAISS e
gera uma resposta em linguagem natural usando a API do Claude.
"""

from __future__ import annotations

import os

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL             = "claude-haiku-4-5"
MAX_TOKENS        = 512
MAX_HISTORY_TURNS = 5  # últimas N trocas passadas ao LLM

_client: anthropic.Anthropic | None = None

SYSTEM_PROMPT = """Você é um assistente especialista em livros para um chatbot em português.

Você receberá uma pergunta do usuário e uma lista de livros recuperados por busca semântica.
Sua tarefa é escrever uma resposta amigável e natural em português que:
1. Reconheça brevemente o que o usuário está procurando.
2. Apresente os livros recuperados de forma legível e conversacional.
3. Destaque por que cada livro é relevante quando isso for evidente pelos metadados.
4. NÃO invente livros, autores ou fatos que não estejam na lista fornecida.
5. Se a lista estiver vazia, informe que nenhum livro foi encontrado e sugira reformular a busca.

Mantenha o tom conversacional e responda inteiramente em português."""


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


def _build_context(query: str, books: list[dict]) -> str:
    lines = [f'Pergunta: "{query}"', "", "Livros encontrados:"]
    for i, b in enumerate(books, 1):
        title     = b.get("title",     "Desconhecido")
        author    = b.get("author",    "Autor desconhecido")
        year      = b.get("year",      "")
        publisher = b.get("publisher", "")
        score     = b.get("similarity", 0)

        year_str = f" ({year})" if year and year != "0" else ""
        pub_str  = f" | Editora: {publisher}" if publisher else ""
        lines.append(
            f"{i}. {title}{year_str} — {author}{pub_str} | Similaridade: {score * 100:.1f}%"
        )
    return "\n".join(lines)


def _build_messages(query: str, books: list[dict], history: list[list[str]]) -> list[dict]:
    messages = []

    # Inclui as últimas N trocas do histórico
    for user_msg, assistant_msg in history[-MAX_HISTORY_TURNS:]:
        if user_msg:
            messages.append({"role": "user",      "content": str(user_msg)})
        if assistant_msg:
            messages.append({"role": "assistant", "content": str(assistant_msg)})

    messages.append({"role": "user", "content": _build_context(query, books)})
    return messages


def generate_response(query: str, books: list[dict], history: list[list[str]] | None = None) -> str | None:
    """
    Retorna uma resposta gerada pelo LLM, ou None se a API estiver indisponível.
    O chamador deve usar o formatter de markdown como fallback quando None.
    """
    try:
        client   = _get_client()
        messages = _build_messages(query, books, history or [])
        message  = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return message.content[0].text or None
    except anthropic.AuthenticationError:
        print("[generator] ANTHROPIC_API_KEY inválida ou ausente — usando fallback.")
    except anthropic.APIConnectionError:
        print("[generator] Sem conexão com a API Anthropic — usando fallback.")
    except Exception as e:
        print(f"[generator] Erro inesperado: {e} — usando fallback.")
    return None
