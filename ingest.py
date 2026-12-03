import hashlib
from pathlib import Path
from typing import Iterable
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

from config import RAGConfig
from loaders import DocumentRecord, load_directory, load_sql_database


class IngestionPipeline:
    def __init__(self, cfg: RAGConfig) -> None:
        self.cfg = cfg
        self.embed_client = OpenAI(base_url=cfg.embed_base_url, api_key=cfg.api_key)
        self.qdrant = QdrantClient(path=str(cfg.qdrant_path))
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=cfg.chunk_size_chars,
            chunk_overlap=cfg.chunk_overlap_chars,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Calls local vLLM /v1/embeddings endpoint."""
        response = self.embed_client.embeddings.create(
            model=self.cfg.embed_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def _ensure_collection(self, vector_dim: int) -> None:
        """Creates the Qdrant collection if it does not already exist."""
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if self.cfg.collection_name not in existing:
            self.qdrant.create_collection(
                collection_name=self.cfg.collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

    @staticmethod
    def _deterministic_id(text: str, metadata: dict) -> str:
        """Generates a deterministic UUIDv5 so re-running ingestion updates rather than duplicates."""
        fingerprint = f"{metadata.get('source')}:{metadata.get('record_index', '')}:{text}"
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, hashlib.sha256(fingerprint.encode()).hexdigest()))

    def ingest_records(self, records: Iterable[DocumentRecord]) -> None:
        """Chunks, embeds, and upserts records in batches."""
        chunk_buffer: list[tuple[str, dict]] = []

        for doc in records:
            for chunk_idx, chunk_text in enumerate(self.splitter.split_text(doc.content)):
                meta = {**doc.metadata, "chunk_index": chunk_idx}
                chunk_buffer.append((chunk_text, meta))

        if not chunk_buffer:
            print("No valid text chunks extracted.")
            return

        print(f"Total chunks prepared: {len(chunk_buffer)}")
        collection_initialized = False

        for start in tqdm(range(0, len(chunk_buffer), self.cfg.embed_batch_size), desc="Indexing"):
            batch = chunk_buffer[start : start + self.cfg.embed_batch_size]
            texts = [item[0] for item in batch]
            vectors = self._get_embeddings(texts)

            if not collection_initialized:
                self._ensure_collection(len(vectors[0]))
                collection_initialized = True

            points = [
                PointStruct(
                    id=self._deterministic_id(text, meta),
                    vector=vec,
                    payload={"text": text, **meta},
                )
                for (text, meta), vec in zip(batch, vectors)
            ]
            self.qdrant.upsert(collection_name=self.cfg.collection_name, points=points)

        print(f"Successfully indexed {len(chunk_buffer)} chunks into '{self.cfg.collection_name}'.")


if __name__ == "__main__":
    config = RAGConfig()
    pipeline = IngestionPipeline(config)

    # 1. Ingest all JSON, HTML, CSV, TXT/MD files in ./data
    data_folder = Path("./data")
    if data_folder.exists():
        pipeline.ingest_records(load_directory(data_folder))

    # 2. Optional: Ingest from a local SQL database
    # pipeline.ingest_records(load_sql_database("sqlite:///./records.db"))