# How to Run the Local RAG Pipeline on Ubuntu & Open WebUI

Complete operational guide tailored to your Ubuntu workstation (`2x NVIDIA RTX PRO 6000`, `gpt-oss-120b` on port `8003`, `FLUX.2-dev` on port `8002`, and Open WebUI on port `8000`).

---

## 1. Port & Service Architecture Map

| Service | Model / Purpose | Port | Endpoint URL |
| :--- | :--- | :--- | :--- |
| **Primary LLM (`vllm-gptoss`)** | `gpt-oss-120b` (18k context) | `8003` | `http://127.0.0.1:8003/v1` |
| **Image Gen (`vllm-omni`)** | `FLUX.2-dev` (`Flux-Image`) | `8002` | `http://127.0.0.1:8002/v1` |
| **Local Embedder (New)** | `nvidia/llama-nemotron-embed-1b-v2` | `8004` | `http://127.0.0.1:8004/v1` |
| **RAG API Bridge (`api_server.py`)** | FastAPI wrapper around `retrieve.py` | `8005` | `http://127.0.0.1:8005/v1` |
| **Frontend UI** | Open WebUI | `8000` | `http://localhost:8000` |

---

## 2. Step 1: Free 4% VRAM for the Embedding Model

Currently, `Flux-Image` (`vllm-omni`) lacks a `--gpu-memory-utilization` cap and claims all remaining memory (~58 GB per GPU), leaving `<1 GB` free. Cap `Flux-Image` at `0.40` (or reduce `vllm-gptoss` from `0.40` to `0.35`) so the embedder has ~4–5 GB of headroom.

1. **Check the exact systemd service names:**
   ```bash
   systemctl list-units --type=service | grep -iE 'vllm|flux|omni'
   ```
2. **Edit the `Flux-Image` systemd unit** (replace `<flux-service-name>` with the unit name from above, e.g., `vllm-omni`):
   ```bash
   sudo systemctl edit --full <flux-service-name>
   ```
3. **Add `--gpu-memory-utilization 0.40` to its `ExecStart` command:**
   ```text
   --served-model-name Flux-Image --host 127.0.0.1 --port 8002 --tensor-parallel-size 2 --gpu-memory-utilization 0.40 --vae-use-slicing --vae-use-tiling
   ```
   Save and exit (`Ctrl+O`, `Enter`, `Ctrl+X`).
4. **Reload systemd and restart the service:**
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl restart <flux-service-name>
   ```
5. **Confirm free VRAM (~19 GB free per GPU):**
   ```bash
   nvidia-smi
   ```

---

## 3. Step 2: Verify `config.py` Ports

Ensure `~/local_rag/config.py` matches your actual Ubuntu ports (`8003` for `gpt-oss-120b` and `8004` for the embedder):

```python
@dataclass(frozen=True)
class RAGConfig:
    llm_base_url: str = "http://127.0.0.1:8003/v1"
    llm_model: str = "gpt-oss-120b"
    embed_base_url: str = "http://127.0.0.1:8004/v1"
    embed_model: str = "local-embedder"
    api_key: str = "EMPTY"

    qdrant_path: Path = Path("/home/adarsh/local_rag/qdrant_storage")
    collection_name: str = "enterprise_knowledge"

    chunk_size_chars: int = 1800
    chunk_overlap_chars: int = 250
    max_retrieval_tokens: int = 10000
    top_k: int = 8
    embed_batch_size: int = 64
```

---

## 4. Step 3: Download & Start the Offline Embedding Service (Port `8004`)

### A. Download Weights Locally (Only Needed Once While Online)
```bash
cd ~/local_rag
source .venv/bin/activate
python download_models.py
```
Verify files exist at `~/local_rag/models/llama-nemotron-embed-1b-v2/`.

### B. Launch vLLM Embedding Service (Offline)
Run in a dedicated terminal (or `tmux` session) using your existing vLLM environment (`/root/ai/.venv-gptoss/bin/vllm`):

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /root/ai/.venv-gptoss/bin/vllm serve /home/adarsh/local_rag/models/llama-nemotron-embed-1b-v2 \
  --served-model-name local-embedder \
  --runner pooling \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port 8004 \
  --gpu-memory-utilization 0.04 \
  --max-model-len 8192
```
*(Note: If your vLLM version predates `--runner pooling`, use `--task embed` instead.)*

### C. Health Check
```bash
curl http://127.0.0.1:8004/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "local-embedder", "input": ["health check"]}'
```

### D. Optional: Run Embedder Permanently via `systemd`
Create `/etc/systemd/system/vllm-embed.service`:
```ini
[Unit]
Description=vLLM Local Embedding Service (Port 8004)
After=network.target

[Service]
Type=simple
User=root
WorkingDirectory=/home/adarsh/local_rag
Environment="CUDA_VISIBLE_DEVICES=0"
Environment="HF_HUB_OFFLINE=1"
ExecStart=/root/ai/.venv-gptoss/bin/vllm serve /home/adarsh/local_rag/models/llama-nemotron-embed-1b-v2 \
  --served-model-name local-embedder \
  --runner pooling \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port 8004 \
  --gpu-memory-utilization 0.04 \
  --max-model-len 8192
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```
Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now vllm-embed.service
sudo systemctl status vllm-embed.service
```

---

## 5. Step 4: Ingest Your Dataset into Local Qdrant

1. Place your `.json`, `.jsonl`, `.csv`, `.html`, `.md`, or `.txt` files inside `~/local_rag/data/`.
2. Run ingestion (make sure `api_server.py` is **stopped** first so `./qdrant_storage` is unlocked):
   ```bash
   cd ~/local_rag
   source .venv/bin/activate
   python ingest.py
   ```
3. *(Optional)* Test retrieval via CLI before starting the web bridge:
   ```bash
   python retrieve.py
   ```

---

## 6. Step 5: Start the FastAPI RAG Bridge (`port 8005`)

1. Install `fastapi` and `uvicorn` in your `.venv`:
   ```bash
   cd ~/local_rag
   source .venv/bin/activate
   pip install fastapi "uvicorn[standard]"
   ```
2. Launch `api_server.py`:
   ```bash
   uvicorn api_server:app --host 0.0.0.0 --port 8005
   ```
3. Verify the endpoints:
   ```bash
   curl http://127.0.0.1:8005/v1/models
   ```

#### Optional: Run `api_server.py` Permanently via `systemd`
Create `/etc/systemd/system/local-rag-api.service`:
```ini
[Unit]
Description=Local RAG FastAPI OpenAI-Compatible Bridge (Port 8005)
After=network.target vllm-embed.service vllm-gptoss.service

[Service]
Type=simple
User=adarsh
WorkingDirectory=/home/adarsh/local_rag
ExecStart=/home/adarsh/local_rag/.venv/bin/uvicorn api_server:app --host 0.0.0.0 --port 8005
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```
Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable --now local-rag-api.service
```

---

## 7. Step 6: Open WebUI Configuration (Connections, Embeddings & Models)

Open your browser to `http://localhost:8000` and log in as Admin.

### A. Connect Custom RAG Pipeline (`port 8005`)
1. Go to **Admin Panel → Settings → Connections**.
2. Under **Manage OpenAI API Connections**, click **Add Connection** (`+`).
3. Fill in:
   - **URL:** `http://127.0.0.1:8005/v1` *(if Open WebUI runs inside Docker, use `http://host.docker.internal:8005/v1`)*.
   - **API Key:** `EMPTY`
4. Click **Verify Connection** and **Save**.
5. **`gpt-oss-120b-rag`** and **`gemma-4-31b-rag`** now appear in the top chat model selector. Selecting either routes user questions automatically through your Qdrant vector database.

### B. Wire Built-In Document Uploads to Your Local Embedder (`port 8004`)
*(Allows users who manually upload PDFs/Docs in Open WebUI to share the same local embedder.)*
1. Go to **Admin Panel → Settings → Documents**.
2. Set **Embedding Model Engine** to `OpenAI`.
3. Set **OpenAI API Base URL** to `http://127.0.0.1:8004/v1` *(or `http://host.docker.internal:8004/v1` if Dockerized)*.
4. Set **API Key** to `EMPTY`.
5. Set **Embedding Model** to `local-embedder` and click **Save**.

### C. Keep Image Generation Isolated (`FLUX.2-dev` on `port 8002`)
1. Go to **Admin Panel → Settings → Models**, find **`Flux-Image`**, and set **Visibility** to **Hidden** so users cannot accidentally select it as a chat LLM.
2. Go to **Admin Panel → Settings → Images**, configure your image generation endpoint (`http://127.0.0.1:8002/v1`) and model (`Flux-Image`) there so image tasks delegate automatically.

---

## 8. Routine Maintenance: Adding New Data Later

Because local Qdrant (`QdrantClient(path=...)`) uses an exclusive disk lock on `./qdrant_storage`:

```bash
# 1. Stop the RAG API bridge so Qdrant unlocks
sudo systemctl stop local-rag-api.service   # (or Ctrl+C if running in terminal)

# 2. Drop new/updated JSON, CSV, HTML, or MD files into ./data/ and re-index
cd ~/local_rag
source .venv/bin/activate
python ingest.py

# 3. Restart the RAG API bridge
sudo systemctl start local-rag-api.service
```