import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()


class LLMClient:
    """Wrapper around Google Gemini Chat/Generation API using google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key or self.api_key == "your_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or not configured in .env."
            )

        self.model = model or os.getenv(
            "GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"
        )
        self.client = genai.Client(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        """Generate a text response for a given prompt and optional system instruction."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        config = (
            types.GenerateContentConfig(system_instruction=system_instruction)
            if system_instruction
            else None
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            raise RuntimeError(
                f"Gemini API error (model='{self.model}', code={exc.code}): {exc.message}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                f"Unexpected error calling Gemini model '{self.model}': {exc}"
            ) from exc

        if not response.text:
            raise RuntimeError(
                f"Gemini model '{self.model}' returned an empty text response."
            )

        return response.text.strip()


if __name__ == "__main__":
    test_prompt = "Привет! Ответь одной короткой фразой, что ты работаешь."
    llm = LLMClient()
    reply = llm.generate(test_prompt)
    print(f"Model: {llm.model}")
    print(f"Prompt: {test_prompt}")
    print(f"Response: {reply}")
