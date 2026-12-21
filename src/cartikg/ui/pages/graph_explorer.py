"""Interactive graph visualization explorer."""

import streamlit as st
import pandas as pd

from ..state import get_kuzu_store
from ..target_sources import render_target_sources
from ...graph import GraphTraversal


def _pick(rows, field, kind, id_field="ID"):
    if len(rows) == 1:
        return rows[0]
    options = {f"{row[field] or kind} [{row[id_field]}]": row for row in rows}
    label = st.selectbox(f"Select {kind} to explore", list(options))
    return options[label]


def render_graph_explorer():
    st.title("🗺️ Graph Explorer")
    st.markdown("Explore the cartilage knowledge graph interactively.")

    store = get_kuzu_store()

    # Entity type selector
    col1, col2 = st.columns(2)
    with col1:
        entity_type = st.selectbox(
            "Entity type",
            ["Gene", "Drug", "Disease", "Pathway", "CellType", "GO_Term", "Publication"],
        )
    with col2:
        search_term = st.text_input("Search by name, symbol or ID", placeholder="e.g., SOX9").strip()

    search_btn = st.button("🔍 Search", type="primary")

    if search_btn and search_term:
        st.session_state["explorer_search"] = (entity_type, search_term)
    if search_term and st.session_state.get("explorer_search") == (entity_type, search_term):
        try:
            with st.spinner("Searching..."):
                if entity_type == "Gene":
                    result = store.conn.execute("""
                        MATCH (g:Gene)
                        WHERE lower(g.symbol) CONTAINS lower($q)
                           OR lower(g.name) CONTAINS lower($q)
                           OR lower(g.id) = lower($q)
                        RETURN g.id, g.symbol, g.name, g.chromosome, g.source
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Symbol": r[1], "Name": r[2],
                                     "Chromosome": r[3], "Source": r[4]})

                elif entity_type == "Drug":
                    result = store.conn.execute("""
                        MATCH (d:Drug)
                        WHERE lower(d.name) CONTAINS lower($q)
                           OR lower(d.generic_name) CONTAINS lower($q)
                           OR lower(d.id) = lower($q)
                        RETURN d.id, d.name, d.generic_name, d.fda_approved, d.mechanism
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Name": r[1], "Generic": r[2],
                                     "FDA Approved": "✓" if r[3] else "✗", "Mechanism": r[4]})

                elif entity_type == "Disease":
                    result = store.conn.execute("""
                        MATCH (d:Disease)
                        WHERE lower(d.name) CONTAINS lower($q)
                        RETURN d.id, d.name, d.category, d.source
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Name": r[1], "Category": r[2], "Source": r[3]})

                elif entity_type == "Pathway":
                    result = store.conn.execute("""
                        MATCH (p:Pathway)
                        WHERE lower(p.name) CONTAINS lower($q)
                        RETURN p.id, p.name, p.species, p.source
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Name": r[1], "Species": r[2], "Source": r[3]})

                elif entity_type == "CellType":
                    result = store.conn.execute("""
                        MATCH (c:CellType)
                        WHERE lower(c.name) CONTAINS lower($q)
                        RETURN c.id, c.name, c.source
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Name": r[1], "Source": r[2]})

                elif entity_type == "GO_Term":
                    result = store.conn.execute("""
                        MATCH (g:GO_Term)
                        WHERE lower(g.name) CONTAINS lower($q)
                        RETURN g.id, g.name, g.namespace, g.source
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"ID": r[0], "Name": r[1], "Namespace": r[2], "Source": r[3]})

                elif entity_type == "Publication":
                    result = store.conn.execute("""
                        MATCH (p:Publication)
                        WHERE lower(p.title) CONTAINS lower($q)
                           OR p.pmid CONTAINS $q
                        RETURN p.pmid, p.title, p.year, p.journal
                        LIMIT 50
                    """, {"q": search_term})
                    rows = []
                    while result.has_next():
                        r = result.get_next()
                        rows.append({"PMID": r[0], "Title": r[1], "Year": r[2], "Journal": r[3]})

                else:
                    rows = []

                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    if entity_type == "Drug":
                        drug = _pick(rows, "Name", "drug")
                        selected_id = drug["ID"]
                        st.markdown("---")
                        st.subheader(f"Connections for {drug['Name']} ({selected_id})")
                        names = store.conn.execute("""
                            MATCH (d:Drug {id: $id})-[e:DRUG_TARGETS_GENE]->(g:Gene)
                            RETURN offset(id(e)), g.name
                        """, {"id": selected_id})
                        render_target_sources(
                            GraphTraversal(store).target_evidence(drug_id=selected_id),
                            key="drug_target_source", context_column=("Gene name", dict(names.get_all())),
                        )

                        result_diseases = store.conn.execute("""
                            MATCH (d:Drug)-[e:DRUG_TREATS_DISEASE]->(dis:Disease)
                            WHERE d.id = $id
                            RETURN dis.name, e.indication, e.confidence
                            ORDER BY e.confidence DESC
                        """, {"id": selected_id})
                        disease_rows = []
                        while result_diseases.has_next():
                            r = result_diseases.get_next()
                            disease_rows.append({
                                "Disease": r[0], "Indication": r[1],
                                "Confidence": f"{r[2]:.2f}" if r[2] else "",
                            })
                        if disease_rows:
                            st.markdown("**Treats Diseases:**")
                            st.dataframe(pd.DataFrame(disease_rows), use_container_width=True, hide_index=True)

                    elif entity_type == "Gene":
                        gene = _pick(rows, "Symbol", "gene")
                        st.markdown("---")
                        st.subheader(f"Connections for {gene['Symbol']} ({gene['ID']})")
                        approvals = store.conn.execute("""
                            MATCH (d:Drug)-[e:DRUG_TARGETS_GENE]->(g:Gene {id: $id})
                            RETURN offset(id(e)), d.fda_approved
                        """, {"id": gene["ID"]})
                        render_target_sources(
                            GraphTraversal(store).target_evidence(gene_id=gene["ID"]),
                            key="gene_target_source", context_column=("FDA approved", dict(approvals.get_all())),
                        )
                        result3 = store.conn.execute("""
                            MATCH (g:Gene {id: $id})-[e:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
                            RETURN d.name, e.confidence, e.evidence_pmid
                        """, {"id": gene["ID"]})
                        dis_rows = []
                        while result3.has_next():
                            r = result3.get_next()
                            dis_rows.append({
                                "Disease": r[0], "Confidence": f"{r[1]:.2f}" if r[1] else "",
                                "PMID": r[2],
                            })
                        if dis_rows:
                            st.markdown("**Associated Diseases:**")
                            st.dataframe(pd.DataFrame(dis_rows), use_container_width=True, hide_index=True)

                    elif entity_type == "Disease" and len(rows) > 0:
                        disease_names = [r["Name"] for r in rows if r.get("Name")]
                        if not disease_names:
                            disease_names = [rows[0].get("ID", "unknown")]
                        selected_disease = st.selectbox("Select disease to explore", disease_names, key="disease_select") if len(disease_names) > 1 else disease_names[0]
                        st.markdown("---")
                        st.subheader(f"🔗 Connections for **{selected_disease}**")

                        result_genes = store.conn.execute("""
                            MATCH (g:Gene)-[e:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
                            WHERE d.name = $name
                            RETURN g.symbol, g.name, e.confidence, e.evidence_pmid
                            ORDER BY e.confidence DESC
                        """, {"name": selected_disease})
                        assoc_rows = []
                        while result_genes.has_next():
                            r = result_genes.get_next()
                            assoc_rows.append({
                                "Gene": r[0], "Name": r[1],
                                "Confidence": f"{r[2]:.2f}" if r[2] else "",
                                "PMID": r[3],
                            })
                        if assoc_rows:
                            st.markdown("**Associated Genes:**")
                            st.dataframe(pd.DataFrame(assoc_rows), use_container_width=True, hide_index=True)

                        result_drugs = store.conn.execute("""
                            MATCH (dr:Drug)-[e:DRUG_TREATS_DISEASE]->(d:Disease)
                            WHERE d.name = $name
                            RETURN dr.name, e.indication, e.phase, e.confidence
                            ORDER BY e.confidence DESC
                        """, {"name": selected_disease})
                        treat_rows = []
                        while result_drugs.has_next():
                            r = result_drugs.get_next()
                            treat_rows.append({
                                "Drug": r[0], "Indication": r[1],
                                "Phase": r[2] or "",
                                "Confidence": f"{r[3]:.2f}" if r[3] else "",
                            })
                        if treat_rows:
                            st.markdown("**Treating Drugs:**")
                            st.dataframe(pd.DataFrame(treat_rows), use_container_width=True, hide_index=True)

                    elif entity_type == "Pathway" and len(rows) > 0:
                        pathway_names = [r["Name"] for r in rows if r.get("Name")]
                        if not pathway_names:
                            pathway_names = [rows[0].get("ID", "unknown")]
                        selected_pathway = st.selectbox("Select pathway to explore", pathway_names, key="pathway_select") if len(pathway_names) > 1 else pathway_names[0]
                        st.markdown("---")
                        st.subheader(f"🔗 Connections for **{selected_pathway}**")

                        result_pgenes = store.conn.execute("""
                            MATCH (g:Gene)-[e:GENE_PARTICIPATES_IN_PATHWAY]->(p:Pathway)
                            WHERE p.name = $name
                            RETURN g.symbol, g.name, e.role, e.confidence
                            ORDER BY e.confidence DESC
                        """, {"name": selected_pathway})
                        pgene_rows = []
                        while result_pgenes.has_next():
                            r = result_pgenes.get_next()
                            pgene_rows.append({
                                "Gene": r[0], "Name": r[1],
                                "Role": r[2] or "",
                                "Confidence": f"{r[3]:.2f}" if r[3] else "",
                            })
                        if pgene_rows:
                            st.markdown("**Participating Genes:**")
                            st.dataframe(pd.DataFrame(pgene_rows), use_container_width=True, hide_index=True)
                        else:
                            st.info("No gene associations found for this pathway.")

                    elif entity_type == "CellType" and len(rows) > 0:
                        ct_names = [r["Name"] for r in rows if r.get("Name")]
                        if not ct_names:
                            ct_names = [rows[0].get("ID", "unknown")]
                        selected_ct = st.selectbox("Select cell type to explore", ct_names, key="ct_select") if len(ct_names) > 1 else ct_names[0]
                        st.markdown("---")
                        st.subheader(f"🔗 Connections for **{selected_ct}**")

                        result_ctgenes = store.conn.execute("""
                            MATCH (c:CellType)-[e:CELLTYPE_EXPRESSES_GENE]->(g:Gene)
                            WHERE c.name = $name
                            RETURN g.symbol, g.name, e.expression_level, e.tissue, e.confidence
                            ORDER BY e.confidence DESC
                        """, {"name": selected_ct})
                        ct_rows = []
                        while result_ctgenes.has_next():
                            r = result_ctgenes.get_next()
                            ct_rows.append({
                                "Gene": r[0], "Name": r[1],
                                "Expression": r[2] or "",
                                "Tissue": r[3] or "",
                                "Confidence": f"{r[4]:.2f}" if r[4] else "",
                            })
                        if ct_rows:
                            st.markdown("**Expressed Genes:**")
                            st.dataframe(pd.DataFrame(ct_rows), use_container_width=True, hide_index=True)
                        else:
                            st.info("No gene expression data found for this cell type.")

                    elif entity_type == "GO_Term" and len(rows) > 0:
                        go_names = [r["Name"] for r in rows if r.get("Name")]
                        if not go_names:
                            go_names = [rows[0].get("ID", "unknown")]
                        selected_go = st.selectbox("Select GO term to explore", go_names, key="go_select") if len(go_names) > 1 else go_names[0]
                        st.markdown("---")
                        st.subheader(f"🔗 Connections for **{selected_go}**")

                        result_gogenes = store.conn.execute("""
                            MATCH (g:Gene)-[e:GENE_HAS_GO_ANNOTATION]->(t:GO_Term)
                            WHERE t.name = $name
                            RETURN g.symbol, g.name, e.evidence_code, e.confidence
                            ORDER BY e.confidence DESC
                        """, {"name": selected_go})
                        go_rows = []
                        while result_gogenes.has_next():
                            r = result_gogenes.get_next()
                            go_rows.append({
                                "Gene": r[0], "Name": r[1] or "",
                                "Evidence Code": r[2] or "",
                                "Confidence": f"{r[3]:.2f}" if r[3] else "",
                            })
                        if go_rows:
                            st.markdown("**Annotated Genes:**")
                            st.dataframe(pd.DataFrame(go_rows), use_container_width=True, hide_index=True)
                        else:
                            st.info("No gene annotations found for this GO term.")

                    elif entity_type == "Publication":
                        selected_pmid = _pick(rows, "Title", "publication", "PMID")["PMID"]
                        st.markdown("---")
                        st.subheader(f"Connections for PMID {selected_pmid}")
                        linked = GraphTraversal(store).target_evidence(pmid=selected_pmid)
                        render_target_sources(linked, key="publication_target_source")
                        pub_rows = []
                        for edge_type in [
                            "GENE_ASSOCIATED_WITH_DISEASE",
                            "GENE_REGULATES_GENE",
                            "GENE_PARTICIPATES_IN_PATHWAY",
                            "CELLTYPE_EXPRESSES_GENE",
                        ]:
                            try:
                                result_pubgenes = store.conn.execute(f"""
                                    MATCH (g:Gene)-[e:{edge_type}]-()
                                    WHERE e.evidence_pmid = $pmid
                                    RETURN DISTINCT g.symbol, g.name
                                """, {"pmid": selected_pmid})
                                while result_pubgenes.has_next():
                                    r = result_pubgenes.get_next()
                                    pub_rows.append({"Gene": r[0], "Name": r[1] or ""})
                            except Exception:
                                continue
                        try:
                            result_drug = store.conn.execute("""
                                MATCH (d:Drug)-[e:DRUG_TREATS_DISEASE]-()
                                WHERE e.evidence_pmid = $pmid
                                RETURN DISTINCT d.name AS drug_name
                            """, {"pmid": selected_pmid})
                            while result_drug.has_next():
                                r = result_drug.get_next()
                                pub_rows.append({"Gene": f"[Drug] {r[0]}", "Name": ""})
                        except Exception:
                            pass
                        seen = set()
                        unique_rows = []
                        for row in pub_rows:
                            key = row["Gene"]
                            if key not in seen:
                                seen.add(key)
                                unique_rows.append(row)
                        if unique_rows:
                            st.markdown("**Referenced Entities:**")
                            st.dataframe(pd.DataFrame(unique_rows), use_container_width=True, hide_index=True)
                        elif not linked:
                            st.info("No entity references found for this publication.")

                elif entity_type == "Publication" and search_term.isdigit():
                    linked = GraphTraversal(store).target_evidence(pmid=search_term)
                    if linked:
                        render_target_sources(linked, key="publication_target_source")
                    else:
                        st.info("No publication or linked targeting row found for this PMID.")
                else:
                    st.info(f"No {entity_type} entities found matching '{search_term}'.")
        except Exception as e:
            st.error(f"Query failed: {e}. Please check that the knowledge graph is loaded correctly.")

    st.markdown("---")
    st.caption(
        "Tip: Search for any entity type — genes (SOX9, MMP13), drugs (Kartogenin), diseases (osteoarthritis), "
        "pathways (collagen), cell types (chondrocyte), GO terms (cartilage), or publications (MMP13) "
        "— and select a result to explore its connections."
    )
