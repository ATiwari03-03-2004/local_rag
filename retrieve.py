from openai import OpenAI
from qdrant_client import QdrantClient
import tiktoken

from config import RAGConfig


class RetrievalPipeline:
    def __init__(self, cfg: RAGConfig) -> None:
        self.cfg = cfg
        self.embed_client = OpenAI(base_url=cfg.embed_base_url, api_key=cfg.api_key)
        self.llm_client = OpenAI(base_url=cfg.llm_base_url, api_key=cfg.api_key)
        self.qdrant = QdrantClient(path=str(cfg.qdrant_path))
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """Embeds the user query and retrieves top-k matching chunks from Qdrant."""
        query_vec = self.embed_client.embeddings.create(
            model=self.cfg.embed_model,
            input=[query],
        ).data[0].embedding

        hits = self.qdrant.query_points(
            collection_name=self.cfg.collection_name,
            query=query_vec,
            limit=top_k or self.cfg.top_k,
        ).points

        return [
            {
                "score": hit.score,
                "text": hit.payload.get("text", ""),
                "source": hit.payload.get("source", "unknown"),
                "metadata": hit.payload,
            }
            for hit in hits
        ]

    def _build_budgeted_context(self, chunks: list[dict]) -> str:
        """Packs retrieved chunks without exceeding max_retrieval_tokens (protects 18k window)."""
        context_blocks: list[str] = []
        used_tokens = 0

        for idx, chunk in enumerate(chunks, start=1):
            block = f"[Source {idx}: {chunk['source']} | Score: {chunk['score']:.3f}]\n{chunk['text']}"
            block_tokens = len(self.tokenizer.encode(block))

            if used_tokens + block_tokens > self.cfg.max_retrieval_tokens:
                break

            context_blocks.append(block)
            used_tokens += block_tokens

        return "\n\n---\n\n".join(context_blocks)

    def ask(self, question: str, model_override: str | None = None) -> dict:
        """Executes end-to-end RAG: Retrieve -> Context Pack -> Generate via vLLM."""
        retrieved = self.search(question)
        context_str = self._build_budgeted_context(retrieved)

        system_prompt = (
            "You are a precise technical assistant. Answer the user's question strictly using "
            "the provided context. Cite sources as [Source N]. If the answer is not present in "
            "the context, state that clearly without fabricating information."
        )
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {question}"

        completion = self.llm_client.chat.completions.create(
            model=model_override or self.cfg.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        return {
            "answer": completion.choices[0].message.content,
            "sources": retrieved,
        }


if __name__ == "__main__":
    rag = RetrievalPipeline(RAGConfig())
    result = rag.ask("Summarize the key entries in the dataset.")
    print(result["answer"])