"""Text embedding for semantic search over literature chunks."""

from pathlib import Path
from typing import Optional

import numpy as np


class Embedder:
    """Generates embeddings for biomedical text using SentenceTransformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Generate embeddings for a list of texts."""
        return self.model.encode(texts, show_progress_bar=show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a single query string."""
        return self.model.encode([query])[0]

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()
