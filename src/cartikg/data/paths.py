"""XDG-compliant data directory resolution."""

import os
from pathlib import Path


def data_dir() -> Path:
    """Return the cartikg data directory (~/.cache/cartikg)."""
    xdg = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    p = Path(xdg) / "cartikg"
    p.mkdir(parents=True, exist_ok=True)
    return p


def kuzu_path() -> Path:
    """Path to the Kuzu database.

    Respects CARTIKG_KG_PATH environment variable for custom locations.
    Default: ~/.cache/cartikg/cartikg.kuzu
    """
    env_path = os.environ.get("CARTIKG_KG_PATH", "")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return data_dir() / "cartikg.kuzu"


def lancedb_path() -> Path:
    """Path to the LanceDB vector store directory."""
    return data_dir() / "cartikg.lancedb"


def config_dir() -> Path:
    """Return the cartikg config directory."""
    xdg = os.environ.get("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    p = Path(xdg) / "cartikg"
    p.mkdir(parents=True, exist_ok=True)
    return p
