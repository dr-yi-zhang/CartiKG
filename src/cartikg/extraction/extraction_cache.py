"""Disk cache for LLM extraction results, keyed by PMID + abstract hash.

Ensures deterministic, reproducible builds: same abstract always produces
the same cached triplets without re-calling the LLM.
"""

import hashlib
import json
import logging
import sqlite3
import time
from pathlib import Path

from ..data.paths import data_dir

logger = logging.getLogger(__name__)

_CACHE_DB_NAME = "extraction_cache.sqlite"


def _abstract_hash(abstract: str) -> str:
    return hashlib.sha256(abstract.encode()).hexdigest()[:16]


class ExtractionCache:
    """SQLite-backed cache for LLM extraction results."""

    def __init__(self, db_path: Path | None = None):
        if db_path is None:
            db_path = data_dir() / _CACHE_DB_NAME
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
            self._init_schema()
        return self._conn

    def _init_schema(self):
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS extraction_cache (
                pmid TEXT NOT NULL,
                abstract_hash TEXT NOT NULL,
                triplets_json TEXT NOT NULL,
                tokens_used INTEGER DEFAULT 0,
                cost_usd REAL DEFAULT 0.0,
                created_at REAL NOT NULL,
                PRIMARY KEY (pmid, abstract_hash)
            )
        """)
        self.conn.commit()

    def get(self, pmid: str, abstract: str) -> list[dict] | None:
        """Return cached triplets for this PMID+abstract, or None."""
        ah = _abstract_hash(abstract)
        row = self.conn.execute(
            "SELECT triplets_json FROM extraction_cache WHERE pmid = ? AND abstract_hash = ?",
            (pmid, ah),
        ).fetchone()
        if row:
            try:
                return json.loads(row[0])
            except json.JSONDecodeError:
                logger.warning(f"Corrupt cache entry for PMID {pmid}, removing.")
                self.conn.execute(
                    "DELETE FROM extraction_cache WHERE pmid = ? AND abstract_hash = ?",
                    (pmid, ah),
                )
                self.conn.commit()
        return None

    def put(self, pmid: str, abstract: str, triplets: list[dict],
            tokens_used: int = 0, cost_usd: float = 0.0):
        """Save extraction results to cache."""
        ah = _abstract_hash(abstract)
        self.conn.execute(
            """INSERT OR REPLACE INTO extraction_cache
               (pmid, abstract_hash, triplets_json, tokens_used, cost_usd, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (pmid, ah, json.dumps(triplets, ensure_ascii=False),
             tokens_used, cost_usd, time.time()),
        )
        self.conn.commit()

    def stats(self) -> dict:
        """Return cache statistics."""
        total = self.conn.execute(
            "SELECT count(*), sum(tokens_used), sum(cost_usd) FROM extraction_cache"
        ).fetchone()
        return {
            "cached_articles": total[0] or 0,
            "cached_tokens": total[1] or 0,
            "cached_cost": total[2] or 0.0,
        }

    def close(self):
        if self._conn:
            self._conn.close()
            self._conn = None
