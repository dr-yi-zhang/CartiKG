"""LLM abstraction layer for CartiKG."""

from .base import LLMBackend, MockBackend, LLMResponse
from .deepseek_backend import DeepSeekBackend
from .prompts import (
    RELATION_EXTRACTION_SYSTEM,
    QUERY_PARSING_SYSTEM,
    ANSWER_SYNTHESIS_SYSTEM,
    HYPOTHESIS_GENERATION_SYSTEM,
)

__all__ = [
    "LLMBackend",
    "MockBackend",
    "LLMResponse",
    "DeepSeekBackend",
    "RELATION_EXTRACTION_SYSTEM",
    "QUERY_PARSING_SYSTEM",
    "ANSWER_SYNTHESIS_SYSTEM",
    "HYPOTHESIS_GENERATION_SYSTEM",
]
