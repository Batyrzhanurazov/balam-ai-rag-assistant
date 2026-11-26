import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()


class EmbeddingsClient:
    """Wrapper around Google Gemini Embeddings API using google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        batch_size: int = 20,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key or self.api_key == "your_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or not configured in .env."
            )

        self.model = model or os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.client = genai.Client(api_key=self.api_key)

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text string."""
        if not text or not text.strip():
            raise ValueError("Input text for embedding must not be empty.")
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for a list of texts in batches of ~20."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batch_vectors = self._embed_chunk_with_retry(batch)
            all_embeddings.extend(batch_vectors)

        return all_embeddings

    def _embed_chunk_with_retry(self, batch: list[str]) -> list[list[float]]:
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                )
                if not response.embeddings:
                    raise RuntimeError("Gemini API returned empty embeddings.")
                return [list(item.values or []) for item in response.embeddings]
            except errors.APIError as exc:
                last_error = exc
                # Do not retry permanent client configuration errors (e.g. 400/401/403/404)
                if exc.code in (400, 401, 403, 404):
                    break
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt - 1))
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(2 ** (attempt - 1))

        raise RuntimeError(
            f"Failed to generate embeddings with model '{self.model}' "
            f"after {self.max_retries} attempt(s): {last_error}"
        ) from last_error


if __name__ == "__main__":
    sample_phrase = "Реабилитация детей в фонде Балам-ай"
    client = EmbeddingsClient()
    vector = client.embed_text(sample_phrase)
    print(f"Model: {client.model}")
    print(f"Phrase: {sample_phrase}")
    print(f"Vector length: {len(vector)}")
    print(f"First 5 values: {vector[:5]}")
