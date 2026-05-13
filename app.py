"""
app.py - Chatbot de busca de livros com SentenceBERT + FAISS + Gradio.

Pré-requisito: rodar `python indexer.py` ao menos uma vez.

Uso:
    python app.py
    abre em http://localhost:7860
"""

from __future__ import annotations

import html
import os
import re
import textwrap

import gradio as gr
import numpy as np
from sentence_transformers import SentenceTransformer

from generator import generate_response
from search import BookSearch

# Config
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_RESULTS = 5
PORT = 7860
USE_LLM = os.getenv("BOOK_CHATBOT_USE_LLM", "false").lower() in {"1", "true", "yes", "sim"}
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
BROKEN_DOUBLE_MOJIBAKE_RE = re.compile(r"\u00c3[\ufffd?]\u00c2(?=[\u00a0-\u00ff])")
MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ðŸ", "�")
EXAMPLES = [
    "livros de ficção científica",
    "top 5 livros de Stephen King",
    "romance histórico ambientado na Segunda Guerra",
    "filosofia estoica",
    "aventura para jovens adultos",
]


print("[app] Carregando modelo SentenceBERT...")
model = SentenceTransformer(MODEL_NAME)

print("[app] Carregando índice FAISS...")
engine = BookSearch()

if not engine.is_ready():
    print("[app] ERRO: índice não encontrado. Execute 'python indexer.py' primeiro.")
    raise SystemExit(1)

engine.load()
print("[app] Pronto!\n")


def extract_k(message: str) -> int:
    """Extrai o número de resultados pedido pelo usuário."""
    match = re.search(r"\b(\d+)\b", message)
    if match:
        return max(1, min(int(match.group(1)), 20))
    return MAX_RESULTS


def repair_mojibake(text: str) -> str:
    text = html.unescape(text)
    text = BROKEN_DOUBLE_MOJIBAKE_RE.sub("\u00c3\u0192\u00c2", text)
    if not any(marker in text for marker in MOJIBAKE_MARKERS):
        return text

    for _ in range(2):
        if not any(marker in text for marker in MOJIBAKE_MARKERS):
            break

        for encoding in ("cp1252", "latin-1"):
            try:
                repaired = text.encode(encoding).decode("utf-8")
            except UnicodeError:
                continue

            if repaired != text:
                text = html.unescape(repaired)
                break
        else:
            break

    return text


def clean_text(value: object, fallback: str = "") -> str:
    text = str(value or "").strip()
    text = repair_mojibake(text)
    text = CONTROL_CHARS_RE.sub("", text)
    return text or fallback


def clean_book(book: dict) -> dict:
    cleaned = book.copy()
    for field in ("title", "author", "year", "publisher", "isbn"):
        if field in cleaned:
            cleaned[field] = clean_text(cleaned.get(field))
    return cleaned


def format_book(book: dict, rank: int) -> str:
    title = clean_text(book.get("title"), "Sem título")
    author = clean_text(book.get("author"), "Autor desconhecido")
    year = clean_text(book.get("year"))
    publisher = clean_text(book.get("publisher"))

    year_str = f" ({year})" if year and year != "0" else ""
    publisher_str = f"\nEditora: {publisher}" if publisher else ""

    return (
        f"**{rank}. {title}{year_str}**\n\n"
        f"**Autor:** {author}"
        f"{publisher_str}"
    )


def format_results(message: str, results: list[dict]) -> str:
    body = "\n\n---\n\n".join(format_book(book, i + 1) for i, book in enumerate(results))
    return (
        f'Encontrei **{len(results)}** resultado(s) para **"{message}"**.\n\n'
        f"{body}"
    )


def help_message() -> str:
    return textwrap.dedent(
        """
        Sou um chatbot de busca de livros.

        **Como usar**
        - Digite um título, autor, gênero ou tema.
        - Peça quantos resultados quiser, como `top 10 livros de fantasia`.
        - Use termos simples quando quiser recomendações mais amplas.

        **Exemplos**
        - `Harry Potter`
        - `livros de Stephen King`
        - `top 3 livros sobre filosofia`
        - `ficção científica anos 80`
        """
    ).strip()


def chat(message: str, history: list[list[str]]) -> str:
    message = message.strip()
    if not message:
        return "Digite algo para eu buscar. Exemplo: *livros de ficção científica*"

    if re.search(r"\b(ajuda|help|como|o que)\b", message, re.I):
        return help_message()

    k = extract_k(message)
    vec = model.encode(
        [message],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)

    results = [clean_book(book) for book in engine.search(vec, k=k)]
    if not results:
        return "Não encontrei livros para essa busca. Tente usar outro título, autor ou tema."

    if USE_LLM:
        llm_response = generate_response(message, results, history)
        if llm_response:
            return llm_response

    return format_results(message, results)


def history_to_pairs(history: list[dict] | None) -> list[list[str]]:
    pairs: list[list[str]] = []
    current_user = ""

    for item in history or []:
        role = item.get("role")
        content = str(item.get("content") or "")
        if role == "user":
            current_user = content
        elif role == "assistant":
            pairs.append([current_user, content])
            current_user = ""

    return pairs


def respond(message: str, history: list[dict] | None) -> tuple[str, list[dict]]:
    history = history or []
    response = chat(message, history_to_pairs(history))
    history = [
        *history,
        {"role": "user", "content": message},
        {"role": "assistant", "content": response},
    ]
    return "", history


theme = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="amber",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
)

APP_CSS = """
:root {
    color-scheme: light;
    --book-bg: #fbfaf7;
    --book-panel: #ffffff;
    --book-ink: #172026;
    --book-muted: #586674;
    --book-line: rgba(23, 32, 38, 0.13);
    --body-background-fill: #fbfaf7;
    --body-text-color: #172026;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f5f2eb;
    --block-background-fill: #ffffff;
    --block-border-color: rgba(23, 32, 38, 0.13);
    --block-label-text-color: #172026;
    --input-background-fill: #ffffff;
    --input-border-color: rgba(23, 32, 38, 0.18);
    --body-text-color-subdued: #586674;
    --button-primary-background-fill: #0f2f4a;
    --button-primary-text-color: #ffffff;
    --button-primary-border-color: #0f2f4a;
    --button-secondary-background-fill: #ffffff;
    --button-secondary-text-color: #10283d;
    --button-secondary-border-color: #516675;
    --chatbot-text-size: 0.95rem;
}

html,
body,
gradio-app,
.gradio-container,
.dark,
.dark .gradio-container {
    min-height: 100vh;
    background: var(--book-bg) !important;
    color: var(--book-ink) !important;
    color-scheme: light !important;
}

body.dark,
html.dark,
.dark {
    --body-background-fill: #fbfaf7 !important;
    --body-text-color: #172026 !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f5f2eb !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: rgba(23, 32, 38, 0.13) !important;
    --block-label-text-color: #172026 !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: rgba(23, 32, 38, 0.18) !important;
    --body-text-color-subdued: #586674 !important;
    --button-primary-background-fill: #0f2f4a !important;
    --button-primary-text-color: #ffffff !important;
    --button-primary-border-color: #0f2f4a !important;
    --button-secondary-background-fill: #ffffff !important;
    --button-secondary-text-color: #10283d !important;
    --button-secondary-border-color: #516675 !important;
}

footer,
.footer,
.built-with,
.show-api,
a[href*="gradio.app"],
a[href*="/?view=api"],
button[aria-label="Settings"],
button[title="Settings"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

#app-shell {
    max-width: 1040px;
    margin: 0 auto;
    padding: 24px 18px 18px;
}

#app-header {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 18px;
    padding: 4px 2px 18px;
    border-bottom: 1px solid var(--book-line);
}

#app-header h1 {
    margin: 0;
    color: var(--book-ink);
    font-size: 2rem;
    line-height: 1.1;
    letter-spacing: 0;
}

#app-header p {
    max-width: 700px;
    margin: 6px 0 0;
    color: var(--book-muted);
    font-size: 0.98rem;
    line-height: 1.55;
}

#app-header .meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: flex-end;
    min-width: 260px;
}

#app-header .meta span {
    border: 1px solid var(--book-line);
    border-radius: 8px;
    background: var(--book-panel);
    color: #334155;
    padding: 8px 10px;
    font-size: 0.86rem;
    font-weight: 650;
}

#book-chat {
    margin-top: 18px;
    border: 1px solid var(--book-line) !important;
    border-radius: 8px !important;
    background: var(--book-panel) !important;
    box-shadow: 0 16px 38px rgba(23, 32, 38, 0.08);
}

#book-chat .wrap,
#book-chat .contain,
#book-chat .chatbot,
#book-chat .messages,
#book-chat .bubble-wrap .message,
#book-input textarea,
#app-shell button {
    border-radius: 8px !important;
}

#book-chat .wrap,
#book-chat .contain,
#book-chat .chatbot,
#book-chat .chatbot-wrap,
#book-chat .messages {
    background: #ffffff !important;
    color: var(--book-ink) !important;
}

#book-chat .bubble-wrap,
#book-chat .message-wrap {
    background: transparent !important;
}

#book-chat .message,
#book-chat .message.bot,
#book-chat .bot-message,
#book-chat .bot,
#book-chat .message-row.bot .message,
#book-chat .message-row .bot,
#book-chat .message-wrap .bot,
#book-chat [data-testid="bot"] .message {
    background: #ffffff !important;
    color: var(--book-ink) !important;
    border: 1px solid rgba(5, 122, 85, 0.18) !important;
    box-shadow: none !important;
}

#book-chat .message.user,
#book-chat .user-message,
#book-chat .user,
#book-chat .message-row.user .message,
#book-chat .message-row .user,
#book-chat .message-wrap .user,
#book-chat [data-testid="user"] .message,
#book-chat .bubble-wrap.user .message,
#book-chat .message-wrap.user .message {
    background: #0f2f4a !important;
    color: #ffffff !important;
    border: 1px solid #0f2f4a !important;
    box-shadow: 0 2px 8px rgba(23, 32, 38, 0.14) !important;
}

#book-chat .message.user *,
#book-chat .user-message *,
#book-chat .user *,
#book-chat .message-row.user .message *,
#book-chat .message-row .user *,
#book-chat .message-wrap .user *,
#book-chat [data-testid="user"] .message *,
#book-chat .bubble-wrap.user .message *,
#book-chat .message-wrap.user .message * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

#book-chat .user .message,
#book-chat .user .message-content,
#book-chat .user .md,
#book-chat .user .prose,
#book-chat .user p,
#book-chat .user span,
#book-chat .message-row.user .message,
#book-chat .message-row.user .message-content,
#book-chat .message-row.user .md,
#book-chat .message-row.user .prose,
#book-chat .message-row.user p,
#book-chat .message-row.user span {
    background: transparent !important;
    border-color: transparent !important;
    box-shadow: none !important;
}

#book-chat .message.user::selection,
#book-chat .message.user *::selection,
#book-chat .user-message::selection,
#book-chat .user-message *::selection,
#book-chat [data-testid="user"] .message::selection,
#book-chat [data-testid="user"] .message *::selection {
    background: #e7f0ff !important;
    color: #10283d !important;
}

#book-chat .message.user a,
#book-chat .message.user p,
#book-chat .message.user span,
#book-chat .message.user strong,
#book-chat .message.user em,
#book-chat .message.user code,
#book-chat .user code,
#book-chat .message-row.user code,
#book-chat .user-message a,
#book-chat .user-message p,
#book-chat .user-message span,
#book-chat .user-message strong,
#book-chat .user-message em,
#book-chat .user-message code {
    color: #ffffff !important;
}

#book-chat .message.bot *,
#book-chat .bot-message *,
#book-chat .bot *,
#book-chat .message-row.bot .message *,
#book-chat .message-row .bot *,
#book-chat .message-wrap .bot *,
#book-chat [data-testid="bot"] .message * {
    color: var(--book-ink) !important;
    -webkit-text-fill-color: var(--book-ink) !important;
}

#book-chat h3 {
    margin-top: 0.35rem;
    margin-bottom: 0.35rem;
    font-size: 1rem;
    color: #182631 !important;
}

#book-chat p {
    line-height: 1.55;
}

#book-chat strong {
    color: #26333f !important;
}

#book-chat code {
    background: #e7edf2 !important;
    color: #10283d !important;
    border: 1px solid #cbd7e1 !important;
    border-radius: 6px !important;
    padding: 1px 5px !important;
}

#book-chat button,
#book-chat label,
#book-chat input[type="checkbox"] {
    background: #ffffff !important;
    color: #172026 !important;
    border-color: #c8d2dc !important;
    accent-color: #057a55 !important;
}

#book-chat input[type="checkbox"] {
    width: 18px !important;
    height: 18px !important;
}

#book-input textarea {
    border: 1px solid var(--book-line) !important;
    background: #ffffff !important;
    color: var(--book-ink) !important;
    min-height: 52px !important;
}

#book-input textarea::placeholder {
    color: #586674 !important;
}

#app-shell button {
    font-weight: 700;
}

#send-button {
    background: #0f2f4a !important;
    border: 1px solid #0f2f4a !important;
    color: #ffffff !important;
}

#send-button *,
#send-button span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

#send-button:hover,
#send-button:focus,
#send-button:focus-visible {
    background: #183f61 !important;
    border-color: #183f61 !important;
    box-shadow: 0 0 0 2px rgba(191, 107, 0, 0.24) !important;
}

#examples-label {
    margin: 10px 0 0;
    color: #172026 !important;
    font-size: 0.86rem;
    font-weight: 750;
    line-height: 1.3;
}

#examples-row {
    gap: 8px !important;
    align-items: flex-start !important;
    flex-wrap: wrap !important;
    margin-top: 6px !important;
}

#examples-row .example-button,
#examples-row button {
    flex: 0 1 auto !important;
    width: auto !important;
    max-width: 100% !important;
    min-height: 34px !important;
    border: 1px solid #516675 !important;
    border-radius: 8px !important;
    background: #ffffff !important;
    color: #0f2536 !important;
    box-shadow: none !important;
    font-size: 0.86rem !important;
    line-height: 1.25 !important;
    padding: 7px 10px !important;
    white-space: normal !important;
    overflow-wrap: anywhere !important;
    text-align: center !important;
}

#examples-row .example-button *,
#examples-row button *,
#examples-row .example-button span,
#examples-row button span {
    color: #0f2536 !important;
    -webkit-text-fill-color: #0f2536 !important;
}

#examples-row .example-button:hover,
#examples-row .example-button:focus,
#examples-row .example-button:focus-visible,
#examples-row .example-button:active,
#examples-row button:hover,
#examples-row button:focus,
#examples-row button:focus-visible,
#examples-row button:active {
    background: #0f2f4a !important;
    border-color: #0f2f4a !important;
    color: #ffffff !important;
    box-shadow: 0 0 0 2px rgba(191, 107, 0, 0.24) !important;
}

#examples-row .example-button:hover *,
#examples-row .example-button:focus *,
#examples-row .example-button:focus-visible *,
#examples-row .example-button:active *,
#examples-row button:hover *,
#examples-row button:focus *,
#examples-row button:focus-visible *,
#examples-row button:active * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

#app-footer {
    margin-top: 10px;
    color: var(--book-muted);
    font-size: 0.86rem;
    text-align: center;
}

@media (max-width: 720px) {
    #app-shell {
        padding: 18px 10px 12px;
    }

    #app-header {
        display: grid;
        align-items: start;
    }

    #app-header .meta {
        justify-content: flex-start;
        min-width: 0;
    }

    #app-header h1 {
        font-size: 1.75rem;
    }
}
"""

with gr.Blocks(title="Book Finder", fill_height=True) as demo:
    with gr.Column(elem_id="app-shell"):
        gr.HTML(
            """
            <header id="app-header">
                <div>
                    <h1>Book Finder</h1>
                    <p>Busque por título, autor, gênero ou tema. O sistema compara sua consulta com milhares de livros e mostra os resultados mais próximos.</p>
                </div>
                <div class="meta">
                    <span>271k+ livros</span>
                </div>
            </header>
            """
        )

        book_chat = gr.Chatbot(
            elem_id="book-chat",
            show_label=False,
            height=520,
            buttons=[],
            feedback_options=None,
            layout="bubble",
            placeholder="<strong>Comece com uma busca.</strong><br>Exemplos: livros de ficção científica, top 5 livros de Stephen King, filosofia estoica.",
            avatar_images=(None, None),
        )

        with gr.Row():
            book_input = gr.Textbox(
                elem_id="book-input",
                placeholder="Digite uma busca. Ex: top 5 livros de Stephen King",
                container=False,
                scale=7,
            )
            send_button = gr.Button("Enviar", variant="primary", elem_id="send-button", scale=1)

        gr.HTML('<div id="examples-label">Exemplos</div>')
        with gr.Row(elem_id="examples-row"):
            for example in EXAMPLES:
                example_button = gr.Button(
                    example,
                    variant="secondary",
                    elem_classes=["example-button"],
                    min_width=0,
                )
                example_button.click(
                    fn=lambda value=example: value,
                    outputs=book_input,
                    show_progress="hidden",
                )

        book_input.submit(respond, [book_input, book_chat], [book_input, book_chat])
        send_button.click(respond, [book_input, book_chat], [book_input, book_chat])


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=PORT,
        share=False,
        theme=theme,
        css=APP_CSS,
        footer_links=[],
    )
