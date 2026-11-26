from typing import Any

from src.embeddings_client import EmbeddingsClient
from src.llm_client import LLMClient
from src.vector_store import VectorStore

DEFAULT_MIN_SCORE = 0.58

SYSTEM_PROMPT = """Ты — официальный информационный ИИ-ассистент Общественного фонда «Балам-ай» (г. Астана, https://balam-ai.kz/).

Строго соблюдай следующие правила:
1. Отвечай ТОЛЬКО на основе переданного контекста в блоках <chunk>. Ничего не выдумывай и не используй внешние знания.
2. Если в переданном контексте нет информации для ответа на вопрос пользователя, вежливо сообщи, что в базе знаний фонда «Балам-ай» нет таких сведений, и предложи обратиться в Call-центр фонда: +7 (708) 917-75-13, WhatsApp +7 (707) 915-73-63, email: of.balamay2021@gmail.com.
3. Отвечай вежливо, кратко, структурированно и понятно на русском языке.
4. Обязательно указывай ссылки на использованные фрагменты контекста в квадратных скобках, например [1], [2]. Ссылайся только на те фрагменты, которые действительно использовал для ответа.
5. Не ставь диагнозы, не назначай лечение или медикаменты и не давай индивидуальных медицинских либо юридических заключений. При подобных вопросах вежливо объясни ограничение и направь пользователя к профильным врачам/юристам или оператору Call-центра фонда «Балам-ай» (+7 (708) 917-75-13, WhatsApp +7 (707) 915-73-63)."""

FALLBACK_ANSWER = (
    "К сожалению, в базе знаний Общественного фонда «Балам-ай» нет информации по вашему вопросу. "
    "Пожалуйста, обратитесь напрямую в Call-центр фонда — специалисты с радостью вам помогут:\n\n"
    "- **Телефон Call-центра:** +7 (708) 917-75-13\n"
    "- **WhatsApp / телефон:** +7 (707) 915-73-63\n"
    "- **Email:** of.balamay2021@gmail.com\n"
    "- **График работы:** Пн — Пт, с 08:00 до 18:00"
)


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline for Balam-ai Help Center."""

    def __init__(
        self,
        embedder: EmbeddingsClient | None = None,
        store: VectorStore | None = None,
        llm: LLMClient | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingsClient()
        self.store = store or VectorStore(allow_snapshot_if_locked=True)
        self.llm = llm or LLMClient()

    @staticmethod
    def _format_context(chunks: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            title = chunk.get("title", "")
            source = chunk.get("source", "")
            text = chunk.get("text", "").strip()
            blocks.append(
                f'<chunk id="{idx}" title="{title}" source="{source}">\n'
                f"{text}\n"
                f"</chunk>"
            )
        return "\n\n".join(blocks)

    @staticmethod
    def _format_history(
        chat_history: list[dict[str, Any]] | None,
        max_messages: int = 4,
    ) -> str:
        if not chat_history:
            return ""
        recent = chat_history[-max_messages:]
        lines: list[str] = []
        for msg in recent:
            role_label = "Пользователь" if msg.get("role") == "user" else "Ассистент"
            content = str(msg.get("content", "")).strip()
            if content:
                lines.append(f"{role_label}: {content}")
        return "\n".join(lines)

    def answer(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks from Qdrant and generate a grounded Russian answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        query_vector = self.embedder.embed_text(cleaned_question)
        hits = self.store.search(query_vector, top_k=top_k, category=category)

        if not hits or hits[0]["score"] < min_score:
            return {
                "answer": FALLBACK_ANSWER,
                "sources": hits,
                "used_fallback": True,
            }

        relevant_chunks = [hit for hit in hits if hit["score"] >= min_score]
        context_xml = self._format_context(relevant_chunks)
        history_block = self._format_history(chat_history)

        prompt_parts = [
            f"Контекст из базы знаний фонда «Балам-ай»:\n\n{context_xml}"
        ]
        if history_block:
            prompt_parts.append(
                f"Краткая история текущего диалога (для учёта контекста беседы):\n{history_block}"
            )
        prompt_parts.append(
            f"Текущий вопрос пользователя: {cleaned_question}\n\n"
            f"Сформируй точный и вежливый ответ строго по контексту <chunk> со ссылками [1], [2] и т.д."
        )
        user_prompt = "\n\n".join(prompt_parts)

        generated_answer = self.llm.generate(
            prompt=user_prompt,
            system_instruction=SYSTEM_PROMPT,
        )

        return {
            "answer": generated_answer,
            "sources": relevant_chunks,
            "used_fallback": False,
        }

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "RAGPipeline":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


if __name__ == "__main__":
    test_questions = [
        "Какие услуги предоставляет фонд Балам-ай?",
        "Какая погода сегодня на Марсе?",
    ]

    with RAGPipeline() as rag:
        for i, q in enumerate(test_questions, start=1):
            print("=" * 70)
            print(f"Test #{i} | Question: {q}")
            result = rag.answer(q)
            print(f"Used fallback: {result['used_fallback']}")
            print(f"\nAnswer:\n{result['answer']}\n")
            print("Sources:")
            if not result["sources"]:
                print("  (none)")
            for idx, src in enumerate(result["sources"], start=1):
                print(
                    f"  [{idx}] score={src['score']:.4f} | {src['title']} | {src['source']}"
                )
            print()
