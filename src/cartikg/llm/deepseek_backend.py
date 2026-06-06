"""DeepSeek backend via the OpenAI-compatible chat completions API.

Defaults to the official DeepSeek API model ID ``deepseek-v4-pro``.
"""

import os

from .base import LLMBackend, LLMResponse


class DeepSeekBackend(LLMBackend):
    def __init__(self, model: str | None = None):
        self._model = model or os.environ.get("CARTIKG_DEEPSEEK_MODEL", "deepseek-v4-pro")
        self._base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        try:
            from openai import OpenAI

            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                return False
            self._client = OpenAI(api_key=api_key, base_url=self._base_url)
            return True
        except Exception:
            return False

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set")
            self._client = OpenAI(api_key=api_key, base_url=self._base_url)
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
        prompt_tokens = resp.usage.prompt_tokens if resp.usage else 0
        completion_tokens = resp.usage.completion_tokens if resp.usage else 0
        return LLMResponse(
            text=text,
            model=self._model,
            tokens_used=prompt_tokens + completion_tokens,
            cost_usd=self._estimate_cost(prompt_tokens, completion_tokens),
        )

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        inp_rate = float(os.environ.get("CARTIKG_DEEPSEEK_INPUT_USD_PER_M", "0"))
        out_rate = float(os.environ.get("CARTIKG_DEEPSEEK_OUTPUT_USD_PER_M", "0"))
        return (input_tokens * inp_rate + output_tokens * out_rate) / 1_000_000
