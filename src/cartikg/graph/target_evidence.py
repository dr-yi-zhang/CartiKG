"""Read-only, retrospective source links for the released drug-to-gene step."""
import csv
import hashlib
from importlib.resources import files
import io
import json
import logging

logger = logging.getLogger(__name__)
TABLE_QUERY = """
    MATCH (d:Drug)-[t:DRUG_TARGETS_GENE]->(g:Gene)
    RETURN offset(id(t)), d.id, g.id, t.action, t.confidence, t.source, d.name, g.symbol
    ORDER BY offset(id(t))
"""
COLUMNS = ("target_offset", "pmid", "start", "end", "abstract_sha256", "excerpt_sha256")
INDEX_NAME = "target_sources_v1.csv"
MANIFEST_NAME = "target_sources_v1.json"
RELEASE = "5f0057ab6a0a1a62149926b91d0577258d29da0a3429048924f6bad48018b373"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def table_hash(targets: list) -> str:
    return text_hash(json.dumps(targets, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def _load_links(targets):
    root = files("cartikg.data")
    meta = json.loads(root.joinpath(MANIFEST_NAME).read_text(encoding="utf-8"))
    if meta["format"] != 1 or meta["release_sha256"] != RELEASE:
        raise ValueError("unsupported target evidence release")
    if table_hash(targets) != meta["target_table_sha256"]:
        return None
    raw = root.joinpath(INDEX_NAME).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["index_sha256"]:
        raise ValueError("target evidence checksum mismatch")
    reader = csv.DictReader(io.StringIO(raw.decode("ascii")))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError("unexpected target evidence columns")
    links = {}
    for row in reader:
        offset = int(row["target_offset"])
        if offset in links or not row["pmid"].isdigit() or not 0 <= int(row["start"]) < int(row["end"]):
            raise ValueError("invalid source coordinates")
        links[offset] = row
    if len(links) != meta["links"] or not links.keys() <= {
        t[0] for t in targets if t[5] == "literature_extraction"
    }:
        raise ValueError("invalid target evidence inventory")
    return links


def _excerpt(link, abstract):
    if not abstract or text_hash(abstract) != link["abstract_sha256"]:
        return ""
    start, end = int(link["start"]), int(link["end"])
    excerpt = abstract[start:end]
    if end > len(abstract) or text_hash(excerpt) != link["excerpt_sha256"]:
        return ""
    return excerpt


def target_evidence(conn, *, drug_id=None, gene_id=None, pmid=None, offsets=None):
    """Return one row per targeting edge, including explicit non-link statuses.

    IDs are exact graph IDs. A PMID is a cache link, not proof of binding.
    The public coordinates are valid only on the complete matching target table.
    """
    targets = conn.execute(TABLE_QUERY).get_all()
    try:
        links = _load_links(targets)
        unavailable = "incompatible_graph" if links is None else "not_recovered"
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
        logger.warning("Target source index unavailable: %s", exc)
        links, unavailable = None, "index_unavailable"
    links = links or {}
    selected = None if offsets is None else set(offsets)
    results = []
    for offset, did, gid, action, confidence, source, name, symbol in targets:
        if ((selected is not None and offset not in selected)
                or (drug_id is not None and did != drug_id)
                or (gene_id is not None and gid != gene_id)):
            continue
        link = links.get(offset)
        publication = link["pmid"] if link else ""
        if pmid is not None and str(pmid) != publication:
            continue
        status = "pmid_only" if link else unavailable
        if source != "literature_extraction":
            status = "other_source"
        results.append({
            "target_offset": offset, "drug_id": did, "drug_name": name,
            "gene_id": gid, "gene_symbol": symbol, "action": action, "confidence": confidence,
            "source": source, "status": status, "target_pmid": publication,
            "target_url": f"https://pubmed.ncbi.nlm.nih.gov/{publication}/" if publication else "",
            "target_excerpt": "",
        })
    ids = sorted({r["target_pmid"] for r in results if r["target_pmid"]})
    if ids:
        from .kuzu_store import _is_missing_schema_error

        try:
            articles = dict(conn.execute(
                "MATCH (p:Publication) WHERE p.pmid IN $ids RETURN p.pmid, p.abstract", {"ids": ids}
            ).get_all())
        except RuntimeError as exc:
            if not _is_missing_schema_error(exc):
                raise
            logger.warning("Publication abstracts unavailable: %s", exc)
            return results
        for row in results:
            p = row["target_pmid"]
            if p:
                text = _excerpt(links[row["target_offset"]], articles.get(p))
                if text:
                    row.update(status="local_excerpt", target_excerpt=text)
    return results
