"""CartiKG Streamlit web interface.

Launch with: cartikg serve
"""

import importlib
import sys
from pathlib import Path

# When launched via `streamlit run app.py`, this file runs as __main__
# outside the package, so relative imports fail. Fix by ensuring the
# package root is on sys.path and rebinding this module's package.
_pkg_root = str(Path(__file__).resolve().parent.parent.parent)
if _pkg_root not in sys.path:
    sys.path.insert(0, _pkg_root)
__package__ = "cartikg.ui"
importlib.import_module("cartikg.ui")

import streamlit as st

from .. import __version__

_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets"
_ICON_PATH = _ASSET_DIR / "cartikg_icon_256.png"
_LOGO_PATH = _ASSET_DIR / "cartikg_logo.png"


def _image_asset(path: Path) -> str | None:
    return str(path) if path.exists() else None


st.set_page_config(
    page_title="CartiKG: Cartilage Knowledge Graph",
    page_icon=_image_asset(_ICON_PATH) or "🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _query_chat():
    from .pages.query_chat import render_query_chat
    render_query_chat()


def _drug_repurposing():
    from .pages.drug_repurposing import render_drug_repurposing
    render_drug_repurposing()


def _graph_explorer():
    from .pages.graph_explorer import render_graph_explorer
    render_graph_explorer()


def _kg_stats():
    from .pages.kg_stats import render_kg_stats
    render_kg_stats()


def main():
    # Build sidebar branding (above navigation)
    logo_path = _image_asset(_LOGO_PATH)
    if logo_path:
        st.sidebar.image(logo_path, use_container_width=True)
    else:
        st.sidebar.title("CartiKG")
    st.sidebar.markdown("**Cartilage Knowledge Graph + AI Reasoning Engine**")

    # Official Streamlit navigation — renders its own nav widgets
    pg = st.navigation({
        "🧬 Query": [
            st.Page(_query_chat, title="Query Chat", icon="💬"),
        ],
        "💊 Analysis": [
            st.Page(_drug_repurposing, title="Drug Repurposing", icon="🔬"),
            st.Page(_graph_explorer, title="Graph Explorer", icon="🗺️"),
        ],
        "📊 Meta": [
            st.Page(_kg_stats, title="KG Statistics", icon="📈"),
        ],
    })

    # Sidebar footer (below navigation)
    st.sidebar.markdown("---")
    st.sidebar.markdown("*Target discovery & drug repurposing for osteoarthritis*")
    st.sidebar.markdown(f"v{__version__} | [GitHub](https://github.com/dr-yi-zhang/CartiKG)")

    pg.run()


if __name__ == "__main__":
    main()
