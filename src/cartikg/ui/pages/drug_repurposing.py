"""Drug repurposing dashboard."""

import streamlit as st
import pandas as pd

from ..state import get_kuzu_store, get_graphrag
from ..target_sources import render_target_sources
from ...graph.traversal import GAP_COVERAGE_STATUS, ranking_export_rows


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

    diseases = _load_disease_list()
    if not diseases:
        st.info("No disease nodes recorded in the current graph.")
        return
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
        min_score = st.slider("Minimum descriptive path score", 0.0, 1.0, 0.3, 0.05)

    search_btn = st.button("🔍 Find Drug Candidates", type="primary")

    legacy_ranking = st.checkbox("Legacy named-compound prior", value=False)
    if search_btn:
        with st.spinner("Running multi-hop graph analysis..."):
            try:
                traversal = get_graphrag(use_llm=False).traversal
                st.session_state["drug_rankings"] = {
                    "disease": disease, "fda_only": fda_filter, "legacy": legacy_ranking,
                    "primary": traversal.multi_hop_drug_to_disease(
                        disease, fda_only=fda_filter, legacy_ranking=legacy_ranking,
                    ),
                    "secondary": traversal.multi_hop_pathway_path(disease, fda_only=fda_filter),
                }
            except Exception as e:
                st.session_state.pop("drug_rankings", None)
                st.error(f"Analysis failed: {e}")

    stored = st.session_state.get("drug_rankings")
    if stored and (stored["disease"], stored["fda_only"], stored["legacy"]) == (
        disease, fda_filter, legacy_ranking,
    ):
        primary_tab, secondary_tab = st.tabs(["Primary 2-hop", "Secondary pathway"])
        for tab, family, suffix in (
            (primary_tab, "primary", "2hop"), (secondary_tab, "secondary", "3hop"),
        ):
            with tab:
                rows = [
                    row for row in stored[family]
                    if row["target_confidence"] >= min_score
                ]
                if not rows:
                    st.info("No candidates meet the current graph filters.")
                    continue
                df = pd.DataFrame(ranking_export_rows(rows))
                df["target_sources"] = [
                    sum(bool(t["target_pmid"]) for t in row.get("target_evidence", [])) for row in rows
                ]
                columns = [
                    "rank", "drug_name", "target_sources", "target_confidence", "path_count", "score_version",
                ]
                if family == "primary":
                    columns[3:3] = ["rank_score", "unique_gene_breadth", "backing", "path_weight", "gene_symbols"]
                else:
                    columns[3:3] = ["unique_pathway_breadth", "drug_targets", "pathways"]
                st.dataframe(
                    df, use_container_width=True, hide_index=True,
                    column_order=[column for column in columns if column in df],
                    column_config={
                        "rank": st.column_config.NumberColumn("Within-family Rank"),
                        "target_sources": st.column_config.NumberColumn("Linked target rows"),
                        "drug_name": st.column_config.TextColumn("Drug"),
                        "rank_score": st.column_config.NumberColumn("Composite Rank Score", format="%.4f"),
                        "target_confidence": st.column_config.NumberColumn("Descriptive Path Score", format="%.4f"),
                        "score_version": st.column_config.TextColumn("Score Version"),
                    },
                )
                st.download_button(
                    "Download ranking CSV", data=df.to_csv(index=False).encode("utf-8"),
                    file_name=f"cartikg_drug_ranking_{suffix}_{disease.replace(' ', '_')}.csv",
                    mime="text/csv", key=f"download_{suffix}",
                )
                if rows[0].get("target_evidence"):
                    choices = {f"#{row['rank']}  {row['drug_name']}": row for row in rows}
                    selector = f"source_candidate_{suffix}"
                    if st.session_state.get(selector) not in choices:
                        st.session_state.pop(selector, None)
                    chosen = choices[st.selectbox("Candidate sources", list(choices), key=selector)]
                    render_target_sources(
                        chosen["target_evidence"], key=f"target_source_{suffix}", ranked=True,
                    )
                    pmids = [p for p in chosen.get("evidence_pmids", []) if p.isdigit()]
                    if pmids:
                        st.markdown("**Gene-to-disease sources**")
                        st.markdown(" · ".join(f"[{p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)" for p in pmids))
                    st.download_button(
                        "Download target source index",
                        data=pd.DataFrame(chosen["target_evidence"]).drop(
                            columns=["target_excerpt"]
                        ).to_csv(index=False).encode("utf-8"),
                        file_name=f"cartikg_target_sources_{suffix}_rank{chosen['rank']}.csv",
                        mime="text/csv", key=f"sources_download_{suffix}",
                    )
        st.caption(
            "Primary rank: unique gene breadth × backing × sqrt(min(path count, 50)). "
            "Secondary order: pathway breadth, then best path score; no combined rank. "
            "The historical 3-hop pathway route contains four graph edges. "
            "Path scores are descriptive edge-score products, not calibrated probabilities or efficacy."
        )

    # Graph coverage gaps; retain existing query and session keys.
    st.markdown("---")
    st.subheader("Graph Coverage Gaps")
    st.markdown(f"Genes associated with **{disease}** with **{GAP_COVERAGE_STATUS}**.")

    gap_limit = st.slider("Gap candidates", 10, 50, 50, 5)

    gaps_btn = st.button("Find Graph Coverage Gaps")
    if gaps_btn:
        with st.spinner("Identifying graph coverage gaps..."):
            try:
                graphrag = get_graphrag(use_llm=False)
                hypotheses = graphrag.generate_hypotheses(disease, limit=gap_limit)
                st.session_state["drug_gap_hypotheses"] = {
                    "disease": disease,
                    "limit": gap_limit,
                    "rows": hypotheses,
                }
            except Exception as e:
                st.error(f"Graph coverage-gap analysis failed: {e}")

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
                    "Coverage Status": h["coverage_status"],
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
                f"Top {len(gap_df)} graph coverage gaps: {GAP_COVERAGE_STATUS}. "
                "This does not establish that drugs do not exist or that the genes are druggable. "
                "Disease evidence edges and PPI degree are graph support metrics."
            )
        else:
            st.info("No graph coverage gaps retrieved for this disease. Disease-association data may be absent.")
