"""Streamlit session state management for CartiKG."""

import os
import sys
import streamlit as st

from ..data.paths import kuzu_path, lancedb_path
from ..graph import KuzuStore
from ..llm import MockBackend
from ..reasoning import GraphRAG


@st.cache_resource
def get_kuzu_store():
    """Get or initialize the Kuzu graph store."""
    path = kuzu_path()
    store = KuzuStore(path, read_only=True)
    if not store.exists():
        st.error(
            "Knowledge graph not found. Please run `cartikg build --demo` or "
            "`cartikg download` first, then refresh this page."
        )
        st.stop()
    return store


@st.cache_resource
def get_graphrag(use_llm: bool = False):
    """Get or initialize the GraphRAG engine."""
    store = get_kuzu_store()

    llm = MockBackend()
    if use_llm:
        for backend_factory in [
            lambda: __import__("cartikg.llm.deepseek_backend", fromlist=["DeepSeekBackend"]).DeepSeekBackend(),
            lambda: __import__("cartikg.llm.anthropic_backend", fromlist=["AnthropicBackend"]).AnthropicBackend(),
            lambda: __import__("cartikg.llm.groq_backend", fromlist=["GroqBackend"]).GroqBackend(),
        ]:
            try:
                backend = backend_factory()
                if backend.is_available():
                    llm = backend
                    break
            except Exception:
                continue

    vector_store = None
    embedder = None
    try:
        from ..embeddings import VectorStore, Embedder
        vector_store = VectorStore(lancedb_path())
        embedder = Embedder()
    except Exception:
        pass

    return GraphRAG(store=store, vector_store=vector_store, embedder=embedder, llm=llm,
                    include_target_evidence=True)
