"""Display the post hoc targeting step separately from disease associations."""
from importlib.resources import files

import pandas as pd
import streamlit as st

from ..graph import GraphTraversal
from ..graph.target_evidence import INDEX_NAME, MANIFEST_NAME

LABELS = {
    "local_excerpt": "Local excerpt",
    "pmid_only": "PMID only",
    "not_recovered": "Not recovered",
    "other_source": "Other source",
    "incompatible_graph": "Different target table",
    "index_unavailable": "Index unavailable",
}


def render_index_downloads(store):
    st.subheader("Drug-to-gene source index")
    rows = GraphTraversal(store).target_evidence()
    linked = [r for r in rows if r["target_pmid"]]
    if not linked:
        st.info("No compatible target source index for this graph.")
        return
    n = sum(r["source"] == "literature_extraction" for r in rows)
    local = sum(r["status"] == "local_excerpt" for r in linked)
    papers = len({r["target_pmid"] for r in linked})
    st.markdown(f"**{len(linked):,} of {n:,}** literature-labelled targeting rows linked "
                f"to **{papers:,}** publications.")
    st.caption(f"{local:,} local excerpts · {len(linked) - local:,} PMID only · "
               f"{n - len(linked):,} not recovered · {len(rows) - n:,} other sources. "
               "Post hoc linkage is not a measure of relation accuracy.")
    data = files("cartikg.data")
    left, right = st.columns(2)
    left.download_button("Download index CSV", data.joinpath(INDEX_NAME).read_bytes(),
                         file_name=INDEX_NAME, mime="text/csv")
    right.download_button("Download manifest", data.joinpath(MANIFEST_NAME).read_bytes(),
                          file_name=MANIFEST_NAME, mime="application/json")


def render_target_sources(rows, *, key, context_column=None, ranked=False):
    if not rows:
        return
    ordered = sorted(rows, key=lambda r: (not r["target_pmid"], r["drug_name"] or "",
                                          r["gene_symbol"] or "", r["target_offset"]))
    linked = [r for r in ordered if r["target_pmid"]]
    n = sum(r["source"] == "literature_extraction" for r in ordered)
    title = "Drug-to-gene sources for this ranking" if ranked else "Drug-to-gene sources"
    st.markdown(f"**{title}**")
    if any(r["status"] in ("incompatible_graph", "index_unavailable") for r in ordered):
        st.warning("The source index is unavailable or does not match this graph. No citations attached.")
    elif n:
        st.caption(f"{len(linked)} of {n} literature-labelled targeting rows linked retrospectively. "
                   "A source link does not establish binding or efficacy.")
    frame = pd.DataFrame([{
        "Drug": r["drug_name"], "Gene": r["gene_symbol"], "Action": r["action"],
        "PubMed": r["target_url"] or None, "Evidence": LABELS[r["status"]],
        "Confidence": r["confidence"], "Source": r["source"], "Edge": r["target_offset"],
    } for r in ordered])
    if context_column is not None:
        name, values = context_column
        frame.insert(5, name, frame["Edge"].map(values))
    st.dataframe(frame, hide_index=True, use_container_width=True, column_config={
        "PubMed": st.column_config.LinkColumn("PMID", display_text=r"https://pubmed.ncbi.nlm.nih.gov/(\d+)/"),
    })
    if not linked:
        return
    choices = {
        f"{r['drug_name']} / {r['gene_symbol']} / {r['action']} / PMID {r['target_pmid']} / "
        f"#{r['target_offset']}": r for r in linked
    }
    if st.session_state.get(key) not in choices:
        st.session_state.pop(key, None)
    chosen = st.selectbox("Target source", list(choices), key=key)
    r = choices[chosen]
    st.markdown(f"[PubMed {r['target_pmid']}]({r['target_url']})")
    if r["target_excerpt"]:
        st.text(r["target_excerpt"])
    else:
        st.caption("PMID only. No matching local abstract passage.")
