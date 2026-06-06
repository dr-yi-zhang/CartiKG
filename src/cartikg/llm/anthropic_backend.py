"""Anthropic Claude backend."""

import os
from .base import LLMBackend, LLMResponse


class AnthropicBackend(LLMBackend):
    def __init__(self, model: str | None = None):
        self._model = model or os.environ.get("CARTIKG_LLM_MODEL", "claude-sonnet-4-6")
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        try:
            from anthropic import Anthropic
            self._client = Anthropic()
            return True
        except Exception:
            return False

    def _get_client(self):
        if self._client is None:
            from anthropic import Anthropic
            self._client = Anthropic()
        return self._client

    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        client = self._get_client()

        # Disable extended thinking for extraction tasks (we want JSON, not reasoning)
        extra_params = {}
        if kwargs.pop("disable_thinking", True):
            extra_params["thinking"] = {"type": "disabled"}

        msg = client.messages.create(
            model=self._model,
            max_tokens=kwargs.get("max_tokens", 4096),
            temperature=kwargs.get("temperature", 0.0),
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            **extra_params,
        )

        # Filter TextBlock from content (skip ThinkingBlock)
        text_blocks = [
            block.text for block in msg.content
            if hasattr(block, "text")
        ]
        text = "\n".join(text_blocks) if text_blocks else ""

        return LLMResponse(
            text=text,
            model=self._model,
            tokens_used=msg.usage.input_tokens + msg.usage.output_tokens,
            cost_usd=self._estimate_cost(msg.usage.input_tokens, msg.usage.output_tokens),
        )

    def count_tokens(self, text: str) -> int:
        try:
            from anthropic import Anthropic
            c = Anthropic()
            return c.messages.count_tokens(
                model=self._model,
                messages=[{"role": "user", "content": text}],
            ).input_tokens
        except Exception:
            return len(text) // 4

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = {
            "claude-sonnet-4-6": (3.0, 15.0),       # per 1M tokens
            "claude-opus-4-7": (15.0, 75.0),
            "claude-haiku-4-5-20251001": (0.8, 4.0),
        }
        inp_rate, out_rate = pricing.get(self._model, (3.0, 15.0))
        return (input_tokens * inp_rate + output_tokens * out_rate) / 1_000_000
