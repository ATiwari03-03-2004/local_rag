import time
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import RAGConfig
from retrieve import RetrievalPipeline

app = FastAPI(
    title="Local Air-Gapped RAG API",
    description="OpenAI-compatible bridge routing Open WebUI queries through local Qdrant + vLLM.",
    version="1.0.0",
)

# Initialize the retrieval pipeline once at startup.
# NOTE: Because Qdrant local mode locks ./qdrant_storage, stop this service
# before running `python ingest.py` to index new datasets.
rag = RetrievalPipeline(RAGConfig())


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float | None = Field(default=0.1)
    stream: bool = Field(default=False)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple liveness endpoint."""
    return {"status": "ok"}


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    """
    Exposes virtual RAG-enabled models to Open WebUI's model selector dropdown.
    Selecting these routes prompts through Qdrant retrieval before calling vLLM.
    """
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": "gpt-oss-120b-rag",
                "object": "model",
                "created": now,
                "owned_by": "local-rag",
            },
            {
                "id": "gemma-4-31b-rag",
                "object": "model",
                "created": now,
                "owned_by": "local-rag",
            },
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest) -> dict[str, Any]:
    """
    Extracts the latest user prompt, runs semantic search against local Qdrant,
    packs retrieved context under the 18k token budget, and queries vLLM.
    """
    user_query = next(
        (m.content.strip() for m in reversed(req.messages) if m.role == "user" and m.content.strip()),
        "",
    )
    if not user_query:
        raise HTTPException(status_code=400, detail="No non-empty user message found.")

    # Route to secondary Gemma 4 model if requested; otherwise defaults to gpt-oss-120b
    model_override = "gemma-4-31b" if "gemma" in req.model.lower() else None

    result = rag.ask(user_query, model_override=model_override)
    now = int(time.time())

    return {
        "id": f"chatcmpl-{now}",
        "object": "chat.completion",
        "created": now,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result["answer"],
                },
                "finish_reason": "stop",
            }
        ],
    }