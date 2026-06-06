"""Drug repurposing dashboard."""

import streamlit as st
import pandas as pd

from ..state import get_kuzu_store, get_graphrag


@st.cache_data(show_spinner=False)
def _load_disease_list() -> list[str]:
    """Load all disease names from the knowledge graph."""
    store = get_kuzu_store()
    result = store.conn.execute("MATCH (d:Disease) RETURN d.name ORDER BY d.name")
    diseases = []
    while result.has_next():
        diseases.append(result.get_next()[0])
    return diseases


def render_drug_repurposing():
    st.title("💊 Drug Repurposing Dashboard")
    st.markdown("Identify FDA-approved drugs that could be repositioned for osteoarthritis treatment.")

    diseases = _load_disease_list()
    # Default to "osteoarthritis" if present, otherwise first item
    default_idx = diseases.index("osteoarthritis") if "osteoarthritis" in diseases else 0

    col1, col2, col3 = st.columns(3)
    with col1:
        disease = st.selectbox(
            "Disease",
            options=diseases,
            index=default_idx,
            help="Type to search and filter the disease list. Data availability depends on KG coverage.",
        )
    with col2:
        fda_filter = st.checkbox("FDA-approved only", value=True)
    with col3:
        min_score = st.slider("Min confidence", 0.0, 1.0, 0.3, 0.05)

    search_btn = st.button("🔍 Find Drug Candidates", type="primary")

    if search_btn:
        with st.spinner("Running multi-hop graph analysis..."):
            try:
                graphrag = get_graphrag(use_llm=False)
                answer = graphrag.answer(
                    f"Find all known drugs that could be repurposed for {disease}"
                    + (" (FDA-approved only)" if fda_filter else "")
                )

                if answer.paths:
                    rows = []
                    for path in answer.paths:
                        drug_name = ""
                        gene = ""
                        for step in path.path:
                            if step.get("type") == "Drug":
                                drug_name = step["node"]
                            if step.get("type") == "Gene":
                                gene = step["node"]
                        if path.score >= min_score:
                            rows.append({
                                "Drug": drug_name,
                                "Target Gene": gene,
                                "Evidence Score": f"{path.score:.3f}",
                                "Evidence": path.evidence_sentences[0][:100] + "..." if path.evidence_sentences else "",
                                "PMID": ", ".join(path.pmids[:2]) if path.pmids else "",
                            })

                    if rows:
                        df = pd.DataFrame(rows)
                        st.dataframe(df, use_container_width=True, hide_index=True)

                        st.markdown("---")
                        st.subheader("📊 Summary Statistics")
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Total Candidates", len(rows))
                        with c2:
                            unique_drugs = len(set(r["Drug"] for r in rows))
                            st.metric("Unique Drugs", unique_drugs)
                        with c3:
                            unique_genes = len(set(r["Target Gene"] for r in rows))
                            st.metric("Unique Targets", unique_genes)
                    else:
                        st.warning("No candidates found above the confidence threshold. Try lowering the minimum score.")
                else:
                    st.warning("No results found. Ensure the KG is built: `cartikg build --demo`")
            except Exception as e:
                st.error(f"Analysis failed: {e}")

    # Druggable gaps section
    st.markdown("---")
    st.subheader("🎯 Druggable Gaps")
    st.markdown(f"Genes associated with **{disease}** that currently have no known drugs targeting them.")

    gap_limit = st.slider("Gap candidates", 10, 50, 50, 5)

    gaps_btn = st.button("Find Druggable Gaps")
    if gaps_btn:
        with st.spinner("Identifying druggable gaps..."):
            try:
                graphrag = get_graphrag(use_llm=False)
                hypotheses = graphrag.generate_hypotheses(disease, limit=gap_limit)
                st.session_state["drug_gap_hypotheses"] = {
                    "disease": disease,
                    "limit": gap_limit,
                    "rows": hypotheses,
                }
            except Exception as e:
                st.error(f"Druggable gap analysis failed: {e}")

    stored_gaps = st.session_state.get("drug_gap_hypotheses")
    if (
        stored_gaps
        and stored_gaps.get("disease") == disease
        and stored_gaps.get("limit") == gap_limit
    ):
        hypotheses = stored_gaps.get("rows", [])
        if hypotheses:
            gap_rows = []
            for h in hypotheses:
                gap_rows.append({
                    "Rank": h["rank"],
                    "Gene": h["gene_symbol"],
                    "Category": h["category"],
                    "Gene Name": h["gene_name"],
                    "Disease Evidence Edges": h["disease_edge_count"],
                    "PPI Degree": h["ppi_degree"],
                    "Proposed Strategy": h["strategy"],
                    "Evidence PMID": h.get("evidence_pmid", ""),
                    "Rationale": h.get("evidence", ""),
                })
            gap_df = pd.DataFrame(gap_rows)
            categories = ["All"] + sorted(gap_df["Category"].dropna().unique().tolist())
            category_filter = st.selectbox("Category", categories)
            display_df = gap_df if category_filter == "All" else gap_df[gap_df["Category"] == category_filter]

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Shown", len(display_df))
            with m2:
                st.metric("Categories", gap_df["Category"].nunique())
            with m3:
                st.metric("Max Evidence Edges", int(gap_df["Disease Evidence Edges"].max()))
            with m4:
                st.metric("Max PPI Degree", int(gap_df["PPI Degree"].max()))

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn(width="small"),
                    "Gene": st.column_config.TextColumn(width="small"),
                    "Category": st.column_config.TextColumn(width="medium"),
                    "Gene Name": st.column_config.TextColumn(width="medium"),
                    "Disease Evidence Edges": st.column_config.NumberColumn(width="small"),
                    "PPI Degree": st.column_config.NumberColumn(width="small"),
                    "Proposed Strategy": st.column_config.TextColumn(width="large"),
                    "Evidence PMID": st.column_config.TextColumn(width="small"),
                    "Rationale": st.column_config.TextColumn(width="large"),
                },
            )
            st.download_button(
                "Download CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"cartikg_druggable_gaps_{disease.replace(' ', '_')}.csv",
                mime="text/csv",
            )
            st.caption(
                f"Showing the top {len(gap_df)} prioritized druggable gap candidates "
                "returned by graph traversal. LLM confidence is not shown because it is poorly "
                "calibrated for ranking; disease evidence edges and PPI degree provide the displayed "
                "KG support metrics."
            )
        else:
            st.info("No druggable gaps found for this disease. The KG may not have disease association data.")
