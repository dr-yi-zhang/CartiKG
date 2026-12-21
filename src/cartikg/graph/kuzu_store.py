"""Kuzu database connection manager for CartiKG."""

from pathlib import Path
from typing import Optional

import kuzu


class KuzuStore:
    """Manages connection to the embedded Kuzu graph database."""

    def __init__(self, db_path: Path, *, read_only: bool = False):
        self.read_only = read_only
        self.db_path = Path(db_path)
        self._db: Optional[kuzu.Database] = None
        self._conn: Optional[kuzu.Connection] = None

    @property
    def db(self) -> kuzu.Database:
        if self._db is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = kuzu.Database(str(self.db_path), read_only=self.read_only)
        return self._db

    @property
    def conn(self) -> kuzu.Connection:
        if self._conn is None:
            self._conn = kuzu.Connection(self.db)
        return self._conn

    def exists(self) -> bool:
        """Check if the database exists and is initialized."""
        if not self.db_path.exists():
            return False
        if self.db_path.is_dir():
            return any(self.db_path.iterdir())
        return self.db_path.is_file() and self.db_path.stat().st_size > 0

    def close(self):
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._db is not None:
            self._db.close()
            self._db = None

    def execute(self, query: str) -> kuzu.QueryResult:
        """Execute a Cypher-like query against Kuzu."""
        return self.conn.execute(query)

    def get_node_count(self, node_type: str) -> int:
        """Count nodes of a given type."""
        try:
            result = self.conn.execute(
                f"MATCH (n:{node_type}) RETURN count(n) AS cnt"
            )
            if result.has_next():
                return result.get_next()[0]
        except Exception as e:
            if _is_missing_schema_error(e):
                return 0
            raise
        return 0

    def get_edge_count(self, edge_type: str) -> int:
        """Count edges of a given type."""
        try:
            result = self.conn.execute(
                f"MATCH ()-[e:{edge_type}]->() RETURN count(e) AS cnt"
            )
            if result.has_next():
                return result.get_next()[0]
        except Exception as e:
            if _is_missing_schema_error(e):
                return 0
            raise
        return 0

    def stats(self) -> dict:
        """Return basic statistics about the database."""
        from ..graph.schema import ENTITY_TYPES, EDGE_TYPES

        stats = {}
        for etype in ENTITY_TYPES:
            stats[f"node_{etype}"] = self.get_node_count(etype)
        for etype in EDGE_TYPES:
            stats[f"edge_{etype}"] = self.get_edge_count(etype)
        return stats

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _is_missing_schema_error(exc: Exception) -> bool:
    """Return True only for empty/uninitialized Kuzu schemas.

    Permission, I/O, and database corruption errors must be visible to callers;
    otherwise `cartikg stats` can misleadingly report a real KG as empty.
    """
    msg = str(exc).lower()
    return (
        "does not exist" in msg
        or "not found" in msg
        or "cannot find" in msg
        or "table" in msg and "missing" in msg
    )
