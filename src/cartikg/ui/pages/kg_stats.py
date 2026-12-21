"""Knowledge graph statistics page."""

import streamlit as st
import pandas as pd

from ..state import get_kuzu_store
from ..target_sources import render_index_downloads


def render_kg_stats():
    st.title("📊 Knowledge Graph Statistics")
    st.markdown("Overview of the CartiKG knowledge graph structure and content.")

    store = get_kuzu_store()

    try:
        stats = store.stats()
    except Exception as e:
        st.error(f"Failed to load statistics: {e}")
        return

    # Summary metrics at top
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    node_data = {k.replace("node_", ""): v for k, v in stats.items() if k.startswith("node_")}
    edge_data = {k.replace("edge_", ""): v for k, v in stats.items() if k.startswith("edge_")}

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Entities", f"{total_nodes:,}")
    with col2:
        st.metric("Total Relationships", f"{total_edges:,}")
    with col3:
        st.metric("Entity Types", len(node_data))

    # Node counts
    st.subheader("🔵 Entity (Node) Counts")
    if node_data:
        node_df = pd.DataFrame(
            list(node_data.items()), columns=["Entity Type", "Count"]
        ).sort_values("Count", ascending=False)
        st.bar_chart(node_df.set_index("Entity Type"))
        st.dataframe(node_df, use_container_width=True, hide_index=True)

    # Edge counts
    st.subheader("🔗 Relationship (Edge) Counts")
    if edge_data:
        edge_df = pd.DataFrame(
            list(edge_data.items()), columns=["Relationship Type", "Count"]
        ).sort_values("Count", ascending=False)
        st.bar_chart(edge_df.set_index("Relationship Type"))
        st.dataframe(edge_df, use_container_width=True, hide_index=True)

    if edge_data.get("DRUG_TARGETS_GENE"):
        render_index_downloads(store)

    # Top genes by degree
    st.subheader("🔝 Top Connected Genes")
    try:
        result = store.conn.execute("""
            MATCH (g:Gene)-[e]-()
            RETURN g.symbol, g.name, count(e) AS degree
            ORDER BY degree DESC
            LIMIT 20
        """)
        top_genes = []
        while result.has_next():
            r = result.get_next()
            top_genes.append({"Gene": r[0], "Name": r[1] or "", "Total Connections": r[2]})
        if top_genes:
            st.dataframe(pd.DataFrame(top_genes), use_container_width=True, hide_index=True)
    except Exception:
        st.info("Add gene data to see top gene rankings.")
