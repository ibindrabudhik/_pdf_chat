# Local RAG PDF Chat (Streamlit)

This repository contains a small on-premise RAG (retrieval-augmented generation) application built with Streamlit.

Highlights

- Upload PDF(s) and build a FAISS vector index persisted to disk.
- Default embedding: local SentenceTransformers (SBERT). Optional: HuggingFace or OpenAI embeddings.
- LLM response backends: OpenAI (GPT-4o) or a local Ollama server (recommended if you want fully on-prem). The app includes an Ollama client configured for models such as `gemma3:1b`.
- UI: an Upload page for building indexes, and up to 5 Chat pages that keep a continuous conversation per page.

What the UI does

- Upload page
	- Upload a PDF, choose an embedding backend for that index (local-sbert, huggingface, or openai), and build an index.
	- After building, you can attach the index to one of the Chat pages.

- Chat pages (Page 1..5)
	- Each page maintains an independent chat history (user + assistant) in Streamlit session state.
	- Per-page LLM backend selection: `None` (no LLM), `OpenAI`, or `Local Ollama`.
	- Uses `st.chat_input` and `st.chat_message` for a natural chat UI.

Where indexes are saved

- Index folders are created under `./indexes/` and named like `<original_filename>_<timestamp>/`.
- Each index folder contains:
	- `index.faiss` — FAISS index file
	- `metadatas.json` — list of metadata objects (the app stores the chunk text under `metadata['text']`)

Quick start

1) Create and activate a virtual environment (macOS / zsh):

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install -r requirements.txt
```

Notes: installing `faiss-cpu`, `torch`, and `transformers` on macOS can be platform-specific — consult each project's install docs if pip install fails.

3) Run the Streamlit app:

```bash
streamlit run app.py
```

Using Ollama (local LLM)

If you already have Ollama installed and you've pulled `gemma3:1b` (or another model), configure the chat page to use `Local Ollama` and set:

- Ollama URL: `http://localhost:11434` (change if your server uses a different host/port)
- Ollama Model: `gemma3:1b` (or whatever model you pulled into Ollama)

Quick curl sanity check (adjust host/model if needed):

```bash
curl -sS -X POST "http://localhost:11434/api/generate" \
	-H "Content-Type: application/json" \
	-d '{"model":"gemma3:1b","prompt":"Say hello","max_tokens":50}' | jq .
```

If you get a JSON/text response, the app should be able to stream/parse it. The app posts to `{OLLAMA_URL}/api/generate` and expects `text` or streaming JSON chunks that include a `response` or similar field; if your Ollama server uses a different response shape, adjust `rag_chat.py->_call_ollama` or the streaming parsing in `rag_chat.py`.

Embedding backends

- `local-sbert`: uses `sentence-transformers` (SBERT) installed via `sentence-transformers`.
- `huggingface`: uses `transformers` + `torch` and performs mean pooling over last hidden states.
- `openai`: uses OpenAI embeddings (requires typing your OpenAI API key when building an index if you select that backend).

Important note about query-time embedder

Currently, when you ask a question from a Chat page the UI instantiates `LocalEmbedder()` before calling `rag.query(...)`. That works if the index was built with the same / compatible embedder. If you built an index with OpenAI or a different HF embedder, either:

- build and query with the same embedder implementation (modify `app.py` to persist/embedder metadata per index folder), or
- use OpenAI (both embeddings + LLM) end-to-end by selecting OpenAI in the Chat page LLM option and providing your key.

Persistence and re-use

- Index folders are reusable — you can attach an index to any chat page and continue the conversation later.
- Chat history is kept in Streamlit session state and will reset when the session ends; if you want long-term persistence, extend the app to save page histories to disk.

Files in this repository

- `app.py` — Streamlit UI (Upload page + 5 Chat pages, per-page chat history, Ollama/OpenAI options)
- `pdf_processor.py` — PDF loader and chunking logic
- `embedder.py` — `LocalEmbedder`, `HuggingFaceEmbedder`, `OpenAIEmbedder`
- `vector_store.py` — FAISS-backed `FaissVectorStore` (save/load/query)
- `rag_chat.py` — RAG orchestration; supports OpenAI and local Ollama LLMs
- `requirements.txt` — dependency pins for easy install
