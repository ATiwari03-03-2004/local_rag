# Local Air-Gapped RAG Pipeline (vLLM + Qdrant + Python 3.12)

A modular, 100% offline Retrieval-Augmented Generation (RAG) pipeline built for **Python 3.12**, **local vLLM services** (OpenAI-compatible APIs), and **local Qdrant** persistent disk storage.

Designed for multi-GPU Ubuntu servers running:
- **Primary LLM:** `gpt-oss-120b` (18k context window)
- **Secondary LLM:** `gemma-4-31b`
- **Image Generation (Delegated):** `FLUX.2-dev` (8B — excluded from RAG selection)
- **Local Embedder:** `nvidia/llama-nemotron-embed-1b-v2` (US/NVIDIA, open-weight, non-Chinese, served via vLLM pooling runner)

---

## 1. Project Folder Structure

All `.py` and `.txt` files sit directly inside the root `local_rag/` directory alongside three subfolders (`data/`, `models/`, and `qdrant_storage/`):

```text
local_rag/
├── README.md              # Complete architecture
├── requirements.txt       # Python 3.12 dependencies
├── download_models.py     # One-time script to cache embedding model weights offline
├── config.py              # Centralized settings (ports, model names, 18k token limits)
├── loaders.py             # Universal parsers for JSON, JSONL, SQL, HTML, CSV, TXT, MD
├── ingest.py              # Reads data -> chunks -> embeds via vLLM -> upserts to Qdrant
├── retrieve.py            # Semantic search -> 18k-safe context packing -> queries LLM
├── data/                  # Folder: place raw .json, .csv, .html, .md, .db files here
├── models/                # Folder (auto-created): downloaded embedding model weights
└── qdrant_storage/        # Folder (auto-created): local vector database files on disk