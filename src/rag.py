import re
from typing import Any, Literal

from src.embeddings_client import EmbeddingsClient
from src.llm_client import LLMClient
from src.vector_store import VectorStore

DEFAULT_MIN_SCORE = 0.58
QueryLang = Literal["ru", "kk", "en"]

KAZAKH_LETTERS_RE = re.compile(r"[әіңғүұқөһӘІҢҒҮҰҚӨҺ]")
LATIN_LETTERS_RE = re.compile(r"[a-zA-Z]")
CYRILLIC_LETTERS_RE = re.compile(r"[а-яА-ЯёЁ]")
WORD_SPLIT_RE = re.compile(r"[^\w\-]+", flags=re.UNICODE)

# Unambiguous colloquial Kazakh words typed using standard Russian Cyrillic layout
COLLOQUIAL_KK_WORDS = {
    "калай",
    "кайда",
    "кандай",
    "канша",
    "неше",
    "болама",
    "керек",
    "кире",
    "алам",
    "аламын",
    "айга",
    "балам-айга",
    "комек",
    "кужат",
    "кужаттар",
    "мекенжай",
    "орталык",
    "орталыкка",
    "тиркелу",
    "жазылу",
    "жазылуга",
    "салем",
    "салеметсиз",
    "рахмет",
    "ракмет",
    "казакша",
    "балалар",
    "балага",
    "мугедек",
    "жерде",
    "кызмет",
    "кызметтер",
}

GREETING_OR_META_PATTERNS = [
    re.compile(
        r"^(привет|здравствуй\w*|добрый\s+(день|вечер)|доброе\s+утро|сәлем\w*|салем\w*|ассалаума\w*|hello|hi|hey|спасибо|благодарю|рахмет|рақмет|thank\s*you|thanks)[!.,?\s]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"(говор\w+|отвеч\w+|знае\w+|понима\w+|умее\w+|сөйле\w*|сойле\w*|біле\w*|биле\w*|speak\w*|talk\w*).*(казах\w*|қазақ\w*|казак\w*|англ\w*|русск\w*|kazakh|english|russian|тіл\w*|тил\w*|язык\w*)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(қазақша|казакша|по-казахски|на\s+казахском)\s*(сөйлей\w*|сойлей\w*|біле\w*|биле\w*|говори\w*|можно)?[!.,?\s]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(кто\s+ты|что\s+ты\s+умеешь|чем\s+(ты\s+)?можешь\s+помочь|сен\s+кімсің|кімсің|who\s+are\s+you|what\s+can\s+you\s+do)[!.,?\s]*$",
        re.IGNORECASE,
    ),
]

META_SYSTEM_PROMPT = """Ты — вежливый официальный ИИ-ассистент Общественного фонда «Балам-ай» (г. Астана, https://balam-ai.kz/).
Пользователь написал приветствие, благодарность или вопрос о твоих возможностях/языках.
Правила ответа:
1. Ответь кратко (1–3 предложения), дружелюбно и на том же языке, на котором обратился пользователь (русский, литературный казахский или английский).
2. Сообщи, что ты свободно понимаешь вопросы и отвечаешь на русском, казахском и английском языках по базе знаний фонда «Балам-ай» (услуги, необходимые документы для поступления, адреса 6 центров в Астане, проекты, волонтёрский клуб «Сезім», пожертвования и контакты).
3. Не выдумывай фактических цифр, если их не спрашивали."""

QUERY_TRANSLATE_SYSTEM_PROMPT = """Ты — модуль перевода поисковых запросов для RAG-системы Общественного фонда «Балам-ай» (реабилитационные центры для детей и взрослых с особыми потребностями в г. Астана).
Переведи вопрос пользователя (с казахского, транслита или английского) на грамотный русский язык одной короткой поисковой фразой.
Правила:
- Сохраняй названия «Балам-ай», «Сезім» / «Sezim», «Томатис», «Aleumet», «ЦОН».
- Не отвечай на вопрос — выведи ТОЛЬКО его точный перевод на русский язык без кавычек и комментариев."""

SYSTEM_PROMPT = """Ты — официальный информационный ИИ-ассистент Общественного фонда «Балам-ай» (г. Астана, https://balam-ai.kz/).

Строго соблюдай следующие правила:
1. Отвечай ТОЛЬКО на основе переданного контекста в блоках <chunk>. Ничего не выдумывай и не используй внешние знания.
2. ЯЗЫК ОТВЕТА: Отвечай на том же языке, на котором задан «Оригинальный вопрос пользователя» (русский, казахский или английский). Если вопрос задан на казахском языке (в том числе разговорно русскими буквами без специфических казахских букв, например «калай кире алам»), отвечай грамотно на литературном казахском языке, аккуратно переводя факты из русскоязычного контекста <chunk> без искажения цифр, телефонов, адресов и ссылок.
3. Если в переданном контексте нет информации для ответа на вопрос пользователя, вежливо сообщи (на языке вопроса пользователя), что в базе знаний фонда «Балам-ай» нет таких сведений, и предложи обратиться в Call-центр фонда: +7 (708) 917-75-13, WhatsApp +7 (707) 915-73-63, email: of.balamay2021@gmail.com.
4. Отвечай вежливо, кратко, структурированно и понятно.
5. Обязательно указывай ссылки на использованные фрагменты контекста в квадратных скобках, например [1], [2]. Ссылайся только на те фрагменты, которые действительно использовал для ответа.
6. Не ставь диагнозы, не назначать лечение или медикаменты и не давай индивидуальных медицинских либо юридических заключений. При подобных вопросах вежливо объясни ограничение (на языке вопроса пользователя) и направь к профильным специалистам или оператору Call-центра фонда «Балам-ай» (+7 (708) 917-75-13, WhatsApp +7 (707) 915-73-63)."""

FALLBACK_ANSWERS: dict[QueryLang, str] = {
    "ru": (
        "К сожалению, в базе знаний Общественного фонда «Балам-ай» нет информации по вашему вопросу. "
        "Пожалуйста, обратитесь напрямую в Call-центр фонда — специалисты с радостью вам помогут:\n\n"
        "- **Телефон Call-центра:** +7 (708) 917-75-13\n"
        "- **WhatsApp / телефон:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **График работы:** Пн — Пт, с 08:00 до 18:00"
    ),
    "kk": (
        "Кешіріңіз, «Балам-ай» қоғамдық қорының білім базасында сіздің сұрағыңыз бойынша ақпарат жоқ. "
        "Толық кеңес алу үшін қордың Call-орталығына тікелей хабарласуыңызды сұраймыз:\n\n"
        "- **Call-орталық телефоны:** +7 (708) 917-75-13\n"
        "- **WhatsApp / телефон:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **Жұмыс уақыты:** Дс — Жм, 08:00 — 18:00"
    ),
    "en": (
        "Unfortunately, the knowledge base of the 'Balam-ai' Public Foundation does not contain "
        "information on your question. Please contact the foundation's Call Center directly:\n\n"
        "- **Call Center Phone:** +7 (708) 917-75-13\n"
        "- **WhatsApp / Phone:** +7 (707) 915-73-63\n"
        "- **Email:** of.balamay2021@gmail.com\n"
        "- **Working Hours:** Mon — Fri, 08:00 — 18:00"
    ),
}


def detect_query_language(text: str) -> QueryLang:
    """Fast heuristic language detector for Russian, Kazakh (literary & colloquial), and English."""
    if KAZAKH_LETTERS_RE.search(text):
        return "kk"

    latin_count = len(LATIN_LETTERS_RE.findall(text))
    cyrillic_count = len(CYRILLIC_LETTERS_RE.findall(text))
    if latin_count >= 3 and latin_count > cyrillic_count:
        return "en"

    tokens = {tok.lower() for tok in WORD_SPLIT_RE.split(text) if tok}
    if tokens & COLLOQUIAL_KK_WORDS:
        return "kk"

    return "ru"


def is_conversational_meta(text: str) -> bool:
    """Detect pure greetings, thanks, or questions about the bot's language capabilities."""
    stripped = text.strip()
    if len(stripped) > 90:
        return False
    return any(pattern.search(stripped) for pattern in GREETING_OR_META_PATTERNS)


class RAGPipeline:
    """Multilingual Retrieval-Augmented Generation pipeline for Balam-ai Help Center."""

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

    def _translate_for_search(self, question: str) -> str:
        """Translate non-Russian query into Russian for high-recall search over Russian chunks."""
        try:
            translated = self.llm.generate(
                prompt=question,
                system_instruction=QUERY_TRANSLATE_SYSTEM_PROMPT,
            )
            return translated.strip().strip('"«»') or question
        except Exception:
            return question

    def answer(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks from Qdrant and generate a grounded answer in user's language."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        # 1. Handle pure greetings / language capability meta-questions without noisy DB chunks
        if is_conversational_meta(cleaned_question):
            reply = self.llm.generate(
                prompt=cleaned_question,
                system_instruction=META_SYSTEM_PROMPT,
            )
            return {
                "answer": reply,
                "sources": [],
                "used_fallback": False,
                "rewritten_query": None,
            }

        # 2. Cross-lingual query normalization: translate Kazakh / English queries to Russian for Qdrant
        lang = detect_query_language(cleaned_question)
        rewritten_query: str | None = None
        search_query = cleaned_question
        if lang != "ru":
            rewritten_query = self._translate_for_search(cleaned_question)
            search_query = rewritten_query

        # 3. Vector search over Russian knowledge base
        query_vector = self.embedder.embed_text(search_query)
        hits = self.store.search(query_vector, top_k=top_k, category=category)

        if not hits or hits[0]["score"] < min_score:
            return {
                "answer": FALLBACK_ANSWERS.get(lang, FALLBACK_ANSWERS["ru"]),
                "sources": hits,
                "used_fallback": True,
                "rewritten_query": rewritten_query,
            }

        relevant_chunks = [hit for hit in hits if hit["score"] >= min_score]
        context_xml = self._format_context(relevant_chunks)
        history_block = self._format_history(chat_history)

        prompt_parts = [
            f"Контекст из базы знаний фонда «Балам-ай»:\n\n{context_xml}"
        ]
        if history_block:
            prompt_parts.append(
                f"Краткая история текущего диалога:\n{history_block}"
            )
        prompt_parts.append(
            f"Оригинальный вопрос пользователя: {cleaned_question}\n\n"
            f"Сформируй точный и вежливый ответ строго по контексту <chunk> на языке оригинального вопроса "
            f"пользователя со ссылками [1], [2] и т.д."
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
            "rewritten_query": rewritten_query,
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
        "калай мен балам айга кире алам?",
        "Какая погода сегодня на Марсе?",
    ]

    with RAGPipeline() as rag:
        for i, q in enumerate(test_questions, start=1):
            print("=" * 70)
            print(f"Test #{i} | Question: {q}")
            result = rag.answer(q)
            if result.get("rewritten_query"):
                print(f"Rewritten search query (RU): {result['rewritten_query']}")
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
