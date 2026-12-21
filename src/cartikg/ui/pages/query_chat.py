"""Natural language query chat interface."""

import streamlit as st

from ..state import get_graphrag
from ..target_sources import render_target_sources


def render_query_chat():
    st.title("🧬 Query Chat")
    st.markdown(
        "Ask questions about osteoarthritis, cartilage biology, MSC, or drug repurposing. "
        "CartiKG searches its knowledge graph first; LLM summarization is optional and evidence-bounded."
    )

    with st.expander("Example questions", expanded=False):
        st.markdown("""
        - What FDA-approved drugs could be repurposed to target MMP13 in osteoarthritis?
        - Which OA-associated genes have no recorded targeting edge in current graph?
        - Find drugs that modulate the TGF-β pathway for cartilage repair
        - What are the graph coverage gaps in OA?
        - Show me drugs targeting SOX9 or its upstream regulators
        """)

    query = st.text_area(
        "Your question",
        placeholder="e.g., What drugs could reverse cartilage degradation by targeting MMP13?",
        height=80,
        key="query_input",
    )

    with st.expander("Structured controls", expanded=False):
        query_type_label = st.selectbox(
            "Query type",
            options=[
                "Auto-detect",
                "Drug repurposing",
                "Target discovery",
                "Mechanism explanation",
                "Pathway analysis",
                "Graph coverage gap",
            ],
            index=0,
        )
        seed_gene = st.text_input(
            "Seed gene",
            placeholder="e.g., MMP13, SOX9, ADAMTS5",
        )
        fda_only = st.checkbox("FDA-approved only", value=False)

    col1, col2 = st.columns([1, 5])
    with col1:
        search_btn = st.button("🔍 Search", type="primary", use_container_width=True)
    with col2:
        use_llm = st.checkbox("Summarize evidence with LLM (requires API key)", value=False)

    request = (query, query_type_label, seed_gene, fda_only, use_llm)
    if search_btn and query.strip():
        st.session_state.pop("query_result", None)
        with st.spinner("Searching knowledge graph..."):
            try:
                graphrag = get_graphrag(use_llm=use_llm)

                query_type_map = {
                    "Drug repurposing": "drug_repurposing",
                    "Target discovery": "target_discovery",
                    "Mechanism explanation": "mechanism_explanation",
                    "Pathway analysis": "pathway_analysis",
                    "Graph coverage gap": "druggable_gap",
                }
                overrides = {}
                if query_type_label != "Auto-detect":
                    overrides["query_type"] = query_type_map[query_type_label]
                if seed_gene.strip():
                    overrides["seed_entities"] = [{
                        "name": seed_gene.strip().upper(),
                        "type": "Gene",
                        "id": "GENE:placeholder",
                    }]
                if fda_only:
                    overrides["filters"] = {"fda_approved_only": True}

                if use_llm and not graphrag.llm.is_available():
                    st.warning("LLM backend not available (no API key found). Using graph-only mode.")

                answer = graphrag.answer(query, intent_overrides=overrides)
                st.session_state["query_result"] = (request, answer)
            except Exception as e:
                st.error(f"Query failed: {e}")
                st.info(
                    "Make sure the knowledge graph is built. Run: `cartikg build --demo` "
                    "to build a demo KG with curated data."
                )

    # Switching the displayed citation must not resubmit a question or call an LLM.
    saved = st.session_state.get("query_result")
    if not saved or saved[0] != request:
        return
    answer = saved[1]
    st.markdown("---")
    if answer.intent:
        with st.expander("Parsed query", expanded=True):
            entities = answer.intent.get("seed_entities", [])
            entity_text = ", ".join(
                f"{e.get('name')} ({e.get('type')})" for e in entities
            ) or "None"
            st.markdown(f"**Type:** `{answer.intent.get('query_type', 'unknown')}`")
            st.markdown(f"**Entities:** {entity_text}")
            filters = answer.intent.get("filters", {})
            st.markdown(f"**FDA-approved only:** `{filters.get('fda_approved_only', False)}`")

    st.markdown(answer.summary)

    if answer.paths:
        with st.expander(f"Evidence Paths ({len(answer.paths)})", expanded=False):
            for i, path in enumerate(answer.paths[:10]):
                st.markdown(
                    f"**Path {i+1}** | {path.ranking_family} | "
                    f"Descriptive score: {path.score:.3f}"
                )
                if path.rank is not None:
                    st.caption(
                        f"Within-family rank: {path.rank}; rank score: {path.rank_score}; "
                        f"score version: {path.score_version}"
                    )
                path_str = " → ".join(
                    f"`{step.get('node', step.get('edge', ''))}`"
                    for step in path.path
                )
                st.markdown(path_str)
                for ev in path.evidence_sentences[:2]:
                    st.caption(f"> {ev}")
                if path.pmids:
                    if path.ranking_family == "2hop_primary":
                        st.caption("Gene-to-disease sources")
                    st.markdown(" · ".join(
                        f"[PMID:{p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)"
                        for p in path.pmids[:3] if p.isdigit()
                    ))
                render_target_sources(
                    path.target_evidence, key=f"query_source_{i}",
                    ranked=path.ranking_family in {"2hop_primary", "3hop_secondary"},
                )
                st.markdown("---")

    if answer.has_llm:
        st.info(f"LLM: {answer.tokens_used} tokens | Cost: ${answer.cost_usd:.4f}")
    elif use_llm and not answer.paths:
        st.info("No KG evidence paths were found, so LLM summarization was skipped.")
    elif not answer.paths:
        st.info("No results found. Try a more specific query or check that the KG is built.")
