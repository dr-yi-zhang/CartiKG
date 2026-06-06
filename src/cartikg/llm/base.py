"""LLM backend abstraction layer."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    tokens_used: int
    cost_usd: float


class LLMBackend(ABC):
    """Abstract interface for LLM backends."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        """Generate a response from the LLM."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this backend is configured and reachable."""
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier."""
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Estimate token count for a text string."""
        ...


class MockBackend(LLMBackend):
    """No-op backend when no LLM is configured. Returns structured empty responses."""

    def generate(self, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
        return LLMResponse(text="{}", model="mock", tokens_used=0, cost_usd=0.0)

    def is_available(self) -> bool:
        return False

    @property
    def model_name(self) -> str:
        return "mock"

    def count_tokens(self, text: str) -> int:
        return 0
