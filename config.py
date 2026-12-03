from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RAGConfig:
    # Local vLLM OpenAI-compatible endpoints
    llm_base_url: str = "http://localhost:8001/v1"
    llm_model: str = "gpt-oss-120b"
    embed_base_url: str = "http://localhost:8003/v1"
    embed_model: str = "local-embedder"
    api_key: str = "EMPTY"  # vLLM requires a non-empty placeholder string

    # Local persistent Qdrant vector store
    qdrant_path: Path = Path("./qdrant_storage")
    collection_name: str = "enterprise_knowledge"

    # Chunking & Context Window Management (18k max context on GPT-OSS 120B)
    chunk_size_chars: int = 1800       # ~450 tokens per chunk
    chunk_overlap_chars: int = 250     # Preserves context across boundaries
    max_retrieval_tokens: int = 10000  # Leaves ~8k tokens for system prompt + reasoning + output
    top_k: int = 8
    embed_batch_size: int = 64