"""Groq Cloud backend (Llama 3 / Mixtral via Groq API)."""

import os
from .base import LLMBackend, LLMResponse


class GroqBackend(LLMBackend):
    def __init__(self, model: str | None = None):
        self._model = model or os.environ.get(
            "CARTIKG_GROQ_MODEL", "llama-3.3-70b-versatile"
        )
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        try:
            from groq import Groq
            self._client = Groq()
            return True
        except Exception:
            return False

    def _get_client(self):
        if self._client is None:
            from groq import Groq
            self._client = Groq()
        return self._client

    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        client = self._get_client()
        resp = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=kwargs.get("temperature", 0.0),
            max_tokens=kwargs.get("max_tokens", 4096),
        )
        text = resp.choices[0].message.content or ""
        tokens = (resp.usage.prompt_tokens + resp.usage.completion_tokens) if resp.usage else 0
        return LLMResponse(
            text=text,
            model=self._model,
            tokens_used=tokens,
            cost_usd=self._estimate_cost(
                resp.usage.prompt_tokens if resp.usage else 0,
                resp.usage.completion_tokens if resp.usage else 0,
            ),
        )

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = {
            "llama-3.3-70b-versatile": (0.59, 0.79),
            "mixtral-8x7b-32768": (0.24, 0.24),
        }
        inp_rate, out_rate = pricing.get(self._model, (0.59, 0.79))
        return (input_tokens * inp_rate + output_tokens * out_rate) / 1_000_000
