"""LanceDB vector store wrapper for literature chunk embeddings."""

import json
import logging
from pathlib import Path

import lancedb
import numpy as np
import pyarrow as pa

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages the LanceDB vector store for literature chunks."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self._db = None
        self._table = None

    @property
    def db(self):
        if self._db is None:
            self._db = lancedb.connect(str(self.db_path))
        return self._db

    def create_table(self, dim: int = 384):
        """Initialize the chunks table with schema."""
        if "chunks" in self.db.table_names():
            self._table = self.db.open_table("chunks")
            return

        schema = pa.schema([
            pa.field("chunk_id", pa.string()),
            pa.field("pmid", pa.string()),
            pa.field("chunk_text", pa.string()),
            pa.field("sentence_offset", pa.int32()),
            pa.field("entity_ids", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
        ])
        self.db.create_table("chunks", schema=schema)
        self._table = self.db.open_table("chunks")

    @property
    def table(self):
        if self._table is None:
            if "chunks" in self.db.table_names():
                self._table = self.db.open_table("chunks")
            else:
                self.create_table()
        return self._table

    def insert_chunks(self, chunks: list[dict], vectors: np.ndarray):
        """Insert chunks with their embeddings."""
        rows = []
        for i, chunk in enumerate(chunks):
            rows.append({
                "chunk_id": chunk.get("chunk_id", f"{chunk['pmid']}_{chunk.get('sentence_offset', i)}"),
                "pmid": chunk["pmid"],
                "chunk_text": chunk["chunk_text"],
                "sentence_offset": chunk.get("sentence_offset", 0),
                "entity_ids": json.dumps(chunk.get("entity_ids", [])),
                "vector": vectors[i].tolist(),
            })
        self.table.add(rows)
        logger.info(f"Inserted {len(chunks)} chunks into vector store")

    def search(self, query_vector: np.ndarray, top_k: int = 20,
               filter_pmids: list[str] = None) -> list[dict]:
        """Search for chunks most similar to query vector."""
        try:
            result = self.table.search(query_vector.tolist()).limit(top_k).to_list()
            return result
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []

    def search_with_filter(self, query_vector: np.ndarray, entity_ids: list[str],
                           top_k: int = 20) -> list[dict]:
        """Search for chunks that mention specific entities."""
        results = self.search(query_vector, top_k=top_k * 2)
        filtered = []
        for r in results:
            chunk_entities = set(json.loads(r.get("entity_ids", "[]")))
            if chunk_entities & set(entity_ids):
                filtered.append(r)
            if len(filtered) >= top_k:
                break
        return filtered

    @property
    def count(self) -> int:
        try:
            return self.table.count_rows()
        except Exception:
            return 0
