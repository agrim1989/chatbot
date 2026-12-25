# Document Chatbot

[![CI](https://github.com/agrim1989/chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/agrim1989/chatbot/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Ask questions about your own PDF and text files. A small retrieval-augmented generation (RAG) app built with Streamlit, LangChain, FAISS, and Google Gemini.

## How it works

```mermaid
flowchart LR
    D[PDF / TXT] --> C[Split into chunks] --> E[Gemini embeddings] --> F[(FAISS index)]
    Q[Your question] --> F -->|matching chunks| G[Gemini] --> A[Answer]
```

Each document gets its own index, saved in `faiss_index/`. It is rebuilt only when the document changes.

## Quick start

Requires Python 3.12 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/agrim1989/chatbot.git
cd chatbot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your GOOGLE_API_KEY
```

Put your files in the `doc` folder, then start the app:

```bash
streamlit run main.py
```

Documents are indexed the first time you ask about them. To index them all in advance, run `python indexer.py`.

Your document text and questions are sent to the Gemini API, so don't use confidential files unless that is acceptable.

## Configuration

| Variable | Default |
| :--- | :--- |
| `GOOGLE_API_KEY` | Required |
| `GEMINI_CHAT_MODEL` | `gemini-3.8-flash` |
| `GEMINI_EMBEDDING_MODEL` | `models/gemini-embedding-001` |

If you change the embedding model, delete `faiss_index/` so the documents are indexed again.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake embeddings and need no API key.

## License

[MIT](LICENSE)
