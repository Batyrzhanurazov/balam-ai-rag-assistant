import logging
import uuid
from typing import Any
from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "qdrant_db"
DEFAULT_COLLECTION = "balam_ai_docs"


class VectorStore:
    """Local persistent Qdrant vector store for Balam-ai RAG documents."""

    def __init__(
        self,
        path: str = DEFAULT_DB_PATH,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.path = path
        self.collection_name = collection_name
        self.client = QdrantClient(path=self.path)
        logger.info(
            "Initialized local QdrantClient at '%s' (collection='%s')",
            self.path,
            self.collection_name,
        )

    def ensure_collection(
        self, vector_size: int, recreate: bool = False
    ) -> None:
        """Create the Qdrant collection if missing, or recreate it if requested."""
        exists = self.client.collection_exists(self.collection_name)

        if exists and recreate:
            logger.info(
                "Deleting existing collection '%s' (recreate=True)...",
                self.collection_name,
            )
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "Created collection '%s' (vector_size=%d, metric=COSINE)",
                self.collection_name,
                vector_size,
            )
        else:
            logger.info(
                "Collection '%s' already exists (reusing).",
                self.collection_name,
            )

    @staticmethod
    def make_point_id(doc_id: str, chunk_index: int) -> str:
        """Deterministic UUIDv5 from (doc_id, chunk_index) to prevent duplicates."""
        key = f"{doc_id}::{chunk_index}"
        return str(uuid.uuid5(uuid.NAMESPACE_URL, key))

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> int:
        """Upsert document chunks and their embedding vectors into Qdrant."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Mismatch between chunks ({len(chunks)}) and vectors ({len(vectors)})."
            )
        if not chunks:
            return 0

        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            doc_id = str(chunk["doc_id"])
            chunk_index = int(chunk["chunk_index"])
            point_id = self.make_point_id(doc_id, chunk_index)

            payload = {
                "text": chunk["text"],
                "doc_id": doc_id,
                "title": chunk.get("title", ""),
                "category": chunk.get("category", "other"),
                "source": chunk.get("source", ""),
                "chunk_index": chunk_index,
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )
        logger.info(
            "Upserted %d points into collection '%s'.",
            len(points),
            self.collection_name,
        )
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Search the top_k closest chunks using Qdrant query_points."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                {
                    "score": float(point.score),
                    "text": payload.get("text", ""),
                    "doc_id": payload.get("doc_id", ""),
                    "title": payload.get("title", ""),
                    "category": payload.get("category", ""),
                    "source": payload.get("source", ""),
                    "chunk_index": payload.get("chunk_index", 0),
                }
            )
        return results

    def count(self) -> int:
        """Return exact number of points stored in the collection."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(
            self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
        )

    def close(self) -> None:
        """Close underlying local Qdrant storage cleanly."""
        self.client.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
