# Book Finder — Chatbot de Busca Semântica com RAG

Chatbot de busca semântica em 271.000+ livros usando SentenceBERT + FAISS + Claude (RAG).

## Stack

| Componente | Tecnologia |
|---|---|
| Embeddings | SentenceBERT `all-MiniLM-L6-v2` |
| Busca vetorial | FAISS `IndexFlatIP` (cosine similarity) |
| Geração de resposta | Claude API (`claude-haiku-4-5`) |
| Interface | Gradio 5 |
| Dados | Book-Crossing Dataset (~271k livros) |

## Arquitetura: RAG (Retrieval-Augmented Generation)

O projeto implementa um pipeline RAG completo com três etapas:

```
query do usuário
      │
      ▼
[1. EMBEDDING]
SentenceBERT encode()
converte o texto em vetor de 384 dimensões
      │
      ▼ vetor 384-dim (normalizado L2)
[2. RETRIEVAL]
FAISS IndexFlatIP.search()
busca cosine similarity nos 271k embeddings
retorna os k livros mais próximos semanticamente
      │
      ▼ lista de livros (título, autor, ano, editora, ISBN, similaridade)
[3. AUGMENTED GENERATION]
system prompt (instruções) + contexto (livros do FAISS) + query
enviados ao Claude API
      │
      ▼
resposta em linguagem natural, em português
```

### Por que RAG?

Sem RAG, um LLM responderia apenas com seu conhecimento de treinamento e poderia **alucinar** livros inexistentes. Com RAG:

- O FAISS **recupera** livros reais da base de dados
- O Claude **gera** uma resposta natural usando *apenas* esses livros como contexto
- O system prompt instrui o modelo a **não inventar** informações fora da lista

### Fallback

Se a API do Claude estiver indisponível (chave ausente, sem conexão), o chatbot responde automaticamente com a formatação markdown original — sem interromper o funcionamento.

---

## Setup

### 1. Ambiente virtual e dependências

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

### 2. Configurar a chave da API do Claude

Crie um arquivo `.env` na raiz do projeto (use `.env.example` como base):

```
ANTHROPIC_API_KEY=sk-ant-SUA_CHAVE_AQUI
```

> A chave está no [console da Anthropic](https://console.anthropic.com/). O `.env` já está no `.gitignore` — nunca commite a chave.

### 3. Indexar o dataset (roda uma vez)

Baixe o **Book-Crossing Dataset** do Kaggle e coloque o arquivo `Books.csv` na raiz do projeto:

> [https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset)

Escolha uma das duas opções abaixo:

**Opção A — Modelo base** (mais rápido, sem treinamento)
```bash
python indexer.py
# usa all-MiniLM-L6-v2 direto, leva ~5–15 min
```

**Opção B — Modelo fine-tunado** (experimento opcional)

O fine-tuning especializa o SentenceBERT no domínio de livros: treina o modelo para aproximar livros do mesmo autor no espaço vetorial, sem precisar de anotações manuais.

```bash
python fine_tune.py   # treina o modelo (~10–30 min), salva em model/books-sbert/
python indexer.py     # continua indexando com all-MiniLM-L6-v2
```

O `app.py` e o `indexer.py` usam sempre `all-MiniLM-L6-v2`, mesmo que `model/books-sbert/` exista.

### 4. Iniciar o chatbot

```bash
python app.py
# → http://localhost:7860
```

---

## Arquivos gerados

```
index/
├── books.faiss    (~400 MB) — índice vetorial FAISS
└── metadata.pkl   (~50 MB)  — metadados dos livros (título, autor, etc.)
```

## Avaliação (opcional)

Compara três estratégias: SentenceBERT base, SentenceBERT fine-tunado e TF-IDF baseline.

```bash
python evaluate.py
# métricas: Hit@1/5/10, MRR@10, latência
# gera gráficos PNG na raiz do projeto
```

---

## Exemplos de busca

- `livros de ficção científica anos 80`
- `top 5 livros de Stephen King`
- `romance histórico Segunda Guerra Mundial`
- `filosofia estoica Marco Aurélio`
- `Harry Potter`
