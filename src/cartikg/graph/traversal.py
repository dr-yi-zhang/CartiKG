"""Multi-hop graph traversal and path finding for CartiKG."""

import json
from typing import Optional

from .kuzu_store import KuzuStore

# Map KG drug names to canonical display names for well-known drugs
# where the LLM extraction produced non-standard nomenclature.
CANONICAL_DRUG_NAMES: dict[str, str] = {
    "curcuminoids": "Curcumin",
    "dha": "DHA (docosahexaenoic acid)",
    "ketorolac tromethamine": "Ketorolac",
}

# Map variant drug keys to a canonical grouping key (beyond case folding).
# This merges entries that refer to the same drug under different nomenclatures.
DRUG_KEY_SYNONYMS: dict[str, str] = {
    "curcuminoids": "curcumin",
}

# Historical named-compound prior, consulted ONLY by opt-in legacy ranking.
CHONDROGENIC_COMPOUNDS: set[str] = {
    "kartogenin", "kgn",
    "curcumin",
    "resveratrol",
    "melatonin",
    "rapamycin",
    "isoginkgetin",
    "polydatin",
    "doxycycline",
}

RANK_SCORE_VERSION = "2hop_composite_v2"
LEGACY_RANK_SCORE_VERSION = "2hop_composite_legacy_v1"
PATHWAY_SCORE_VERSION = "3hop_pathway_lexicographic_v1"
GAP_COVERAGE_STATUS = "no recorded targeting edge in current graph"
PATH_SCORE_DESCRIPTION = (
    "Maximum target-edge score * disease-association-edge score; "
    "descriptive path score, not calibrated probability or efficacy."
)
RANKING_EXPORT_COLUMNS = (
    "rank", "ranking_family", "drug_name", "canonical_drug", "drug_id", "generic_name",
    "rank_score", "target_confidence", "unique_gene_breadth", "backing", "backing_source",
    "drugbank_backed", "fda_approved", "legacy_named_prior_applied", "path_count",
    "capped_path_count", "path_weight", "unique_pathway_breadth", "best_path_score",
    "gene_symbols", "gene_names", "target_actions", "drug_targets", "disease_genes",
    "pathways", "evidence_pmids", "evidence_sentences", "ranking_components",
    "score_version", "ranking_rule", "path_score_description",
)


def ranking_export_rows(rows: list[dict]) -> list[dict]:
    """Flatten production ranking records for consistent UI/script CSV exports.

    The secondary pathway ranking is lexicographic, so its scalar rank_score
    is empty. Its components and within-family rank fully describe the order.
    """
    exports = []
    for row in rows:
        exported = dict(row)
        exported.update(row.get("ranking_components", {}))
        exported = {key: exported.get(key) for key in RANKING_EXPORT_COLUMNS}
        for key, value in exported.items():
            if isinstance(value, (list, dict)):
                exported[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
        exports.append(exported)
    return exports

# Entities that the LLM misclassified as "Drug" but are actually endogenous
# metabolites, physical interventions, toxins, or overly generic descriptions.
# These are excluded from drug repurposing results because they are not
# pharmacologically actionable.
NON_DRUG_BLOCKLIST: set[str] = {
    # Endogenous metabolites / physiological substances
    "urate", "uric acid", "glucose", "high glucose",
    "collagen", "proteoglycan", "proteoglycans",
    # Physical / mechanical interventions
    "mechanical loading", "electroacupuncture", "exercise",
    # Toxins and contaminants
    "t-2 toxin", "lipopolysaccharide", "lps",
    # Overly generic / uninformative
    "matrix-degrading enzymes", "matrix metalloproteinases",
}


def _is_pharmacologically_relevant(drug_name: str) -> bool:
    """Check whether a drug entity is a real pharmacological agent."""
    key = drug_name.lower().strip()
    if key in NON_DRUG_BLOCKLIST:
        return False
    # Filter out overly long names (likely article titles or descriptions)
    if len(key) > 80:
        return False
    return True


def _drug_group_key(raw_name: str) -> str:
    """Return a canonical grouping key for a drug name.

    Applies case folding and synonym mapping so that drug nodes that refer
    to the same entity (e.g. 'curcuminoids' and 'Curcumin') are merged.
    """
    key = raw_name.lower().strip()
    return DRUG_KEY_SYNONYMS.get(key, key)


import re

_SNP_RE = re.compile(r"^[Rr][Ss]\d{3,}$")
_MIRNA_RE = re.compile(r"^(hsa-)?[Mm][Ii][Rr]-?\d+", re.IGNORECASE)
_VALID_GENE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_/-]{0,20}$")

_NON_GENE_SYMBOLS: set[str] = {
    s.lower() for s in {
        "familial clustering", "susceptibility genes", "LDL", "HDL",
        "Polygenic risk score (PRS)", "PRS", "BMI", "microRNAs", "miRNAs",
        "MICRORNAS", "MIRNAS",
    }
}


def _is_valid_gene_symbol(symbol: str) -> bool:
    """Filter out LLM-misclassified non-gene entities (SNP IDs, miRNAs, generic terms)."""
    if not symbol or len(symbol) > 25:
        return False
    if _SNP_RE.match(symbol):
        return False
    if _MIRNA_RE.match(symbol):
        return False
    if symbol.lower() in _NON_GENE_SYMBOLS:
        return False
    if not _VALID_GENE_RE.match(symbol):
        return False
    return True


class GraphTraversal:
    """Executes multi-hop path queries on the CartiKG knowledge graph."""

    def __init__(self, store: KuzuStore, *, include_target_evidence: bool = False):
        self.include_target_evidence = include_target_evidence
        self.store = store

    def target_evidence(self, *, drug_id=None, gene_id=None, pmid=None, offsets=None):
        """Inspect retrospective sources, independently of ranking and disease citations."""
        from .target_evidence import target_evidence

        return target_evidence(self.store.conn, drug_id=drug_id, gene_id=gene_id,
                               pmid=pmid, offsets=offsets)

    def _attach_targets(self, rows):
        if not self.include_target_evidence or not rows:
            return
        offsets = {i for row in rows for i in row["_target_offsets"]}
        links = {r["target_offset"]: r for r in self.target_evidence(offsets=offsets)}
        for row in rows:
            row["target_evidence"] = [links[i] for i in sorted(row.pop("_target_offsets"))]

    def find_drugs_targeting_gene(self, gene_symbol: str, fda_only: bool = True) -> list[dict]:
        """Find all drugs that target a given gene."""
        fda_filter = "WHERE d.fda_approved = true" if fda_only else ""
        result = self.store.conn.execute(f"""
            MATCH (d:Drug)-[e:DRUG_TARGETS_GENE]->(g:Gene {{symbol: $symbol}})
            {fda_filter}
            RETURN d.id, d.name, d.generic_name, d.fda_approved, e.action, e.confidence
                   {", offset(id(e))" if self.include_target_evidence else ""}
            ORDER BY e.confidence DESC
        """, {"symbol": gene_symbol})
        rows = []
        while result.has_next():
            row = result.get_next()
            rows.append({
                "drug_id": row[0], "drug_name": row[1], "generic_name": row[2],
                "fda_approved": row[3], "action": row[4], "confidence": row[5],
            })
            if self.include_target_evidence:
                rows[-1]["_target_offsets"] = [row[6]]
        self._attach_targets(rows)
        return rows

    def find_genes_associated_with_disease(self, disease_name: str) -> list[dict]:
        """Find genes associated with a disease."""
        result = self.store.conn.execute("""
            MATCH (g:Gene)-[e:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
            WHERE lower(d.name) CONTAINS lower($name)
            RETURN g.id, g.symbol, g.name, e.confidence, e.evidence_pmid, e.evidence_sentence
            ORDER BY e.confidence DESC
            LIMIT 50
        """, {"name": disease_name})
        rows = []
        while result.has_next():
            row = result.get_next()
            rows.append({
                "gene_id": row[0], "symbol": row[1], "gene_name": row[2],
                "confidence": row[3], "pmid": row[4], "evidence": row[5],
            })
        return rows

    def multi_hop_drug_to_disease(
        self,
        disease_name: str,
        max_hops: int = 3,
        fda_only: bool = False,
        *,
        legacy_ranking: bool = False,
    ) -> list[dict]:
        """Rank drugs connected to a disease by two-edge graph paths.

        Path: Drug -> Gene (target) -> Disease (associated)

        Uses symbol-based gene matching to handle gene node duplicates:
        a drug targeting GENE:7315 (MMP13) can traverse through GENE:3 (MMP13)
        if both share the same gene symbol, resolving the deduplication issue.

        Rank = unique gene breadth * backing * sqrt(min(path_count, 50)).
        Backing priority: DrugBank+FDA 2, DrugBank 1.5, FDA 1.3, else 1.
        Opt-in legacy_ranking uses the historical named-compound factor 1.4
        only when none of the preceding backing conditions applies.
        Equal scores sort by canonical drug key. target_confidence remains
        the descriptive best edge-score product, not a calibrated probability.

        max_hops is retained for call compatibility; this method always uses
        the two-edge route. The separate pathway method supplies the secondary
        route, historically called "3-hop" (four graph edges).
        """
        fda_filter = "AND d.fda_approved = true" if fda_only else ""
        result = self.store.conn.execute(f"""
            MATCH (d:Drug)-[t:DRUG_TARGETS_GENE]->(g:Gene)
            MATCH (g2:Gene)-[a:GENE_ASSOCIATED_WITH_DISEASE]->(dis:Disease)
            WHERE g.symbol = g2.symbol
              AND g.symbol <> ''
              AND lower(dis.name) CONTAINS lower($disease_name)
              {fda_filter}
            RETURN d.id, d.name, d.generic_name, d.fda_approved,
                   g.symbol, g.name,
                   t.action, t.confidence AS target_conf,
                   a.confidence AS assoc_conf, a.evidence_pmid, a.evidence_sentence
                   {", offset(id(t))" if self.include_target_evidence else ""}
            ORDER BY t.confidence * a.confidence DESC,
                     lower(d.name), d.name, d.id, g.symbol, g.id, g2.id,
                     dis.id, a.evidence_pmid, a.evidence_sentence, t.action
            LIMIT 15000
        """, {"disease_name": disease_name})

        # Group paths by drug (case-insensitive), collecting unique gene targets.
        # Drug names in the KG vary in capitalization (e.g. "resveratrol" vs
        # "Resveratrol"); we merge them and pick the best display name.
        from collections import defaultdict
        drug_data = defaultdict(lambda: {
            "genes": set(), "gene_names": set(), "actions": set(),
            "pmids": set(), "evidences": [], "path_count": 0,
            "best_score": 0, "fda_approved": False,
            "display_names": {},  # name -> count
        })

        while result.has_next():
            row = result.get_next()
            raw_name = row[1] or ""
            drug_key = _drug_group_key(raw_name)

            # Exclude non-pharmacological entities (metabolites, toxins, etc.)
            if not _is_pharmacologically_relevant(raw_name):
                continue

            gene_symbol = row[4] or ""
            gene_name = row[5] or ""
            target_conf = row[7] or 0
            assoc_conf = row[8] or 0
            score = target_conf * assoc_conf

            dd = drug_data[drug_key]
            dd["drug_id"] = min(dd.get("drug_id", row[0]), row[0])
            dd["generic_name"] = min(filter(None, (dd.get("generic_name"), row[2])), default="")
            dd["fda_approved"] = dd.get("fda_approved") or row[3]
            dd["display_names"][raw_name] = dd["display_names"].get(raw_name, 0) + 1
            if gene_symbol:
                dd["genes"].add(gene_symbol)
            if gene_name:
                dd["gene_names"].add(gene_name)
            if row[6]:
                dd["actions"].add(row[6])
            if row[9]:
                dd["pmids"].add(str(row[9]))
            if row[10]:
                dd["evidences"].append(row[10])
            dd["path_count"] += 1
            if self.include_target_evidence:
                dd.setdefault("_target_offsets", set()).add(row[11])
            dd["best_score"] = max(dd["best_score"], score)

        # Query DrugBank-backed drugs for quality scoring (single query, all drugs)
        db_result = self.store.conn.execute("""
            MATCH (d:Drug)-[t:DRUG_TARGETS_GENE]->(:Gene)
            WHERE t.source = 'drugbank'
            RETURN DISTINCT lower(d.name)
        """)
        drugbank_drugs: set[str] = set()
        while db_result.has_next():
            drugbank_drugs.add(_drug_group_key(db_result.get_next()[0] or ""))

        def _ranking_components(drug_key: str, dd: dict) -> dict:
            """Expose the inputs to the composite, not a probability estimate."""
            n_genes = len(dd["genes"])
            n_paths = dd["path_count"]
            has_db = drug_key in drugbank_drugs
            has_fda = bool(dd.get("fda_approved", False))
            if has_db and has_fda:
                backing, backing_source = 2.0, "drugbank+fda"
            elif has_db:
                backing, backing_source = 1.5, "drugbank"
            elif has_fda:
                backing, backing_source = 1.3, "fda"
            elif legacy_ranking and drug_key in CHONDROGENIC_COMPOUNDS:
                backing, backing_source = 1.4, "legacy_named_prior"
            else:
                backing, backing_source = 1.0, "none"
            return {
                "unique_gene_breadth": n_genes,
                "backing": backing,
                "backing_source": backing_source,
                "drugbank_backed": has_db,
                "fda_approved": has_fda,
                "legacy_named_prior_applied": backing_source == "legacy_named_prior",
                "path_count": n_paths,
                "capped_path_count": min(n_paths, 50),
                "path_weight": min(n_paths, 50) ** 0.5,
            }

        rows = []
        for drug_key, dd in drug_data.items():
            components = _ranking_components(drug_key, dd)
            # Pick best display name
            display_names = dd.pop("display_names")
            best_name = _pick_display_name(display_names)
            canonical = CANONICAL_DRUG_NAMES.get(best_name.lower(), best_name)
            rows.append({
                "drug_id": dd.pop("drug_id"),
                "drug_name": canonical,
                "canonical_drug": drug_key,
                "ranking_family": "2hop_primary",
                **({"_target_offsets": dd["_target_offsets"]} if self.include_target_evidence else {}),
                "rank_score": components["unique_gene_breadth"] * components["backing"] * components["path_weight"],
                "ranking_components": components,
                "score_version": LEGACY_RANK_SCORE_VERSION if legacy_ranking else RANK_SCORE_VERSION,
                "ranking_rule": "rank_score DESC, canonical_drug ASC",
                "path_score_description": PATH_SCORE_DESCRIPTION,
                "generic_name": dd.pop("generic_name"),
                "fda_approved": dd.pop("fda_approved"),
                "gene_symbols": sorted(dd.pop("genes")),
                "gene_names": sorted(dd.pop("gene_names")),
                "target_actions": sorted(dd.pop("actions")),
                "target_confidence": dd.pop("best_score"),
                "path_count": dd.pop("path_count"),
                "evidence_pmids": sorted(dd.pop("pmids")),
                "evidence_sentences": dd.pop("evidences")[:5],
            })
        rows.sort(key=lambda row: (-row["rank_score"], row["canonical_drug"]))
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        self._attach_targets(rows)
        return rows

    def multi_hop_pathway_path(self, disease_name: str, fda_only: bool = False) -> list[dict]:
        """Secondary route: Drug -> Gene -> Pathway <- Gene -> Disease.

        This identifies drugs whose targets share pathways with disease-associated genes.
        Historically called "3-hop", this pattern contains four graph edges.
        Preserve the original lexicographic order: unique pathway breadth DESC,
        best target/association score product DESC, then canonical drug ASC.
        rank_score is None: no scalar composite or combined two/three-hop rank
        is defined. target_confidence is descriptive, not calibrated probability.
        """
        fda_filter = "AND d.fda_approved = true" if fda_only else ""
        result = self.store.conn.execute(f"""
            MATCH (d:Drug)-[t:DRUG_TARGETS_GENE]->(g1:Gene)
                  -[p1:GENE_PARTICIPATES_IN_PATHWAY]->(pw:Pathway)
                  <-[p2:GENE_PARTICIPATES_IN_PATHWAY]-(g2:Gene)
                  -[a:GENE_ASSOCIATED_WITH_DISEASE]->(dis:Disease)
            WHERE lower(dis.name) CONTAINS lower($disease_name)
              AND g1.id <> g2.id
              {fda_filter}
            RETURN d.id, d.name, d.generic_name, d.fda_approved,
                   g1.symbol AS drug_target, g2.symbol AS disease_gene,
                   pw.name AS pathway_name,
                   t.confidence, a.confidence
                   {", offset(id(t))" if self.include_target_evidence else ""}
            ORDER BY t.confidence * a.confidence DESC,
                     lower(d.name), d.name, d.id, g1.id, g2.id, pw.id, dis.id
            LIMIT 50000
        """, {"disease_name": disease_name})

        try:
            from collections import defaultdict
            drug_data = defaultdict(lambda: {
                "drug_targets": set(), "disease_genes": set(),
                "pathways": set(), "path_count": 0,
                "best_score": 0, "fda_approved": False,
                "display_names": {},
            })

            while result.has_next():
                row = result.get_next()
                raw_name = row[1] or ""
                drug_key = _drug_group_key(raw_name)
                drug_target = row[4] or ""
                disease_gene = row[5] or ""
                pathway = row[6] or ""
                target_conf = row[7] or 0
                assoc_conf = row[8] or 0
                score = target_conf * assoc_conf

                dd = drug_data[drug_key]
                dd["drug_id"] = min(dd.get("drug_id", row[0]), row[0])
                dd["generic_name"] = min(filter(None, (dd.get("generic_name"), row[2])), default="")
                dd["fda_approved"] = dd.get("fda_approved") or row[3]
                dd["display_names"][raw_name] = dd["display_names"].get(raw_name, 0) + 1
                if drug_target:
                    dd["drug_targets"].add(drug_target)
                if disease_gene:
                    dd["disease_genes"].add(disease_gene)
                if pathway:
                    dd["pathways"].add(pathway)
                dd["path_count"] += 1
                if self.include_target_evidence:
                    dd.setdefault("_target_offsets", set()).add(row[9])
                dd["best_score"] = max(dd["best_score"], score)

            rows = []
            for drug_key, dd in sorted(drug_data.items(),
                                         key=lambda x: (-len(x[1]["pathways"]), -x[1]["best_score"], x[0])):
                best_name = _pick_display_name(dd.pop("display_names"))
                canonical = CANONICAL_DRUG_NAMES.get(best_name.lower(), best_name)
                rows.append({
                    "drug_id": dd.pop("drug_id"),
                    "drug_name": canonical,
                    "canonical_drug": drug_key,
                    "ranking_family": "3hop_secondary",
                    **({"_target_offsets": dd["_target_offsets"]} if self.include_target_evidence else {}),
                    "rank": len(rows) + 1,
                    "rank_score": None,
                    "ranking_components": {
                        "unique_pathway_breadth": len(dd["pathways"]),
                        "best_path_score": dd["best_score"],
                    },
                    "score_version": PATHWAY_SCORE_VERSION,
                    "ranking_rule": "unique_pathway_breadth DESC, best_path_score DESC, canonical_drug ASC",
                    "path_score_description": PATH_SCORE_DESCRIPTION,
                    "generic_name": dd.pop("generic_name"),
                    "fda_approved": dd.pop("fda_approved"),
                    "drug_targets": sorted(dd.pop("drug_targets")),
                    "disease_genes": sorted(dd.pop("disease_genes")),
                    "pathways": sorted(dd.pop("pathways")),
                    "target_confidence": dd.pop("best_score"),
                    "path_count": dd.pop("path_count"),
                })
            self._attach_targets(rows)
            return rows
        except Exception:
            return []

    def find_druggable_gaps(self, disease_name: str, limit: int = 50) -> list[dict]:
        """Find genes with no recorded targeting edge in current graph.

        The legacy method name is retained. This is a graph-coverage query,
        not evidence of absence of drugs or of therapeutic tractability.
        Returns unique genes prioritized by disease evidence breadth and PPI degree.
        Filters out LLM-misclassified non-gene entities (SNP IDs, miRNAs, generic terms).
        Normalizes gene symbols to HGNC-approved names.
        """
        from .gene_normalize import normalize_gene_symbol

        def _count_ppi_partners_many(gene_ids: list[str]) -> dict[str, int]:
            if not gene_ids:
                return {}
            try:
                count_result = self.store.conn.execute("""
                    MATCH (g:Gene)-[:GENE_INTERACTS_WITH_GENE]-(partner:Gene)
                    WHERE g.id IN $gene_ids
                    RETURN g.id, COUNT(DISTINCT partner)
                """, {"gene_ids": gene_ids})
                counts = {}
                while count_result.has_next():
                    row = count_result.get_next()
                    counts[row[0]] = row[1]
                return counts
            except Exception:
                return {}

        result = self.store.conn.execute("""
            MATCH (g:Gene)-[a:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
            WHERE lower(d.name) CONTAINS lower($disease_name)
              AND NOT EXISTS { MATCH (:Drug)-[:DRUG_TARGETS_GENE]->(g) }
            RETURN g.id, g.symbol, g.name, a.confidence, a.evidence_pmid, a.evidence_sentence
            ORDER BY a.confidence DESC
            LIMIT 5000
        """, {"disease_name": disease_name})
        if limit <= 0:
            return []

        disease_edge_counts: dict[str, int] = {}
        candidates: dict[str, dict] = {}
        while result.has_next():
            row = result.get_next()
            raw_symbol = row[1] or ""
            symbol = normalize_gene_symbol(raw_symbol)
            if not _is_valid_gene_symbol(symbol):
                continue
            sym_key = symbol.upper()
            disease_edge_counts[row[0]] = disease_edge_counts.get(row[0], 0) + 1

            candidate = {
                "gene_id": row[0], "symbol": symbol, "gene_name": row[2],
                "confidence": row[3], "pmid": row[4], "evidence": row[5],
                "coverage_status": GAP_COVERAGE_STATUS,
            }
            current = candidates.get(sym_key)
            candidate_conf = float(candidate.get("confidence", 0) or 0)
            current_conf = float(current.get("confidence", 0) or 0) if current else -1.0
            if (
                current is None
                or candidate_conf > current_conf
                or (candidate_conf == current_conf and not current.get("pmid") and candidate.get("pmid"))
            ):
                candidates[sym_key] = candidate

        rows = list(candidates.values())
        ppi_counts = _count_ppi_partners_many([r["gene_id"] for r in rows])
        for row in rows:
            row["disease_edge_count"] = disease_edge_counts.get(row["gene_id"], 0)
            row["ppi_degree"] = ppi_counts.get(row["gene_id"], 0)
        rows.sort(
            key=lambda r: (
                -int(r.get("disease_edge_count", 0) or 0),
                -int(r.get("ppi_degree", 0) or 0),
                -float(r.get("confidence", 0) or 0),
                str(r.get("symbol", "")),
            )
        )
        return rows[:limit]

    def find_celltype_specific_genes(self, celltype_name: str,
                                     disease_name: str = "") -> list[dict]:
        """Find genes expressed in a specific cell type, optionally filtered by disease association."""
        query = """
            MATCH (c:CellType)-[e:CELLTYPE_EXPRESSES_GENE]->(g:Gene)
            WHERE lower(c.name) CONTAINS lower($celltype)
        """
        params = {"celltype": celltype_name}
        if disease_name:
            query += """
                AND EXISTS {
                    MATCH (g)-[:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
                    WHERE lower(d.name) CONTAINS lower($disease)
                }
            """
            params["disease"] = disease_name
        query += """
            RETURN g.id, g.symbol, g.name, c.name AS celltype, e.expression_level
            ORDER BY g.symbol
            LIMIT 100
        """
        result = self.store.conn.execute(query, params)
        rows = []
        while result.has_next():
            row = result.get_next()
            rows.append({
                "gene_id": row[0], "symbol": row[1], "gene_name": row[2],
                "celltype": row[3], "expression_level": row[4],
            })
        return rows

    def search_entity(self, query_str: str, entity_type: str = "") -> list[dict]:
        """Fuzzy search for entities by name or symbol."""
        rows = []

        if entity_type == "Gene" or not entity_type:
            result = self.store.conn.execute("""
                MATCH (g:Gene)
                WHERE lower(g.symbol) CONTAINS lower($q)
                   OR lower(g.name) CONTAINS lower($q)
                RETURN g.id, g.symbol, g.name, 'Gene' AS type
                LIMIT 20
            """, {"q": query_str})
            rows += _result_to_list(result, ["id", "name", "description", "type"])

        if entity_type == "Drug" or not entity_type:
            result = self.store.conn.execute("""
                MATCH (d:Drug)
                WHERE lower(d.name) CONTAINS lower($q)
                   OR lower(d.generic_name) CONTAINS lower($q)
                RETURN d.id, d.name, d.generic_name, 'Drug' AS type
                LIMIT 20
            """, {"q": query_str})
            rows += _result_to_list(result, ["id", "name", "description", "type"])

        if entity_type == "Disease" or not entity_type:
            result = self.store.conn.execute("""
                MATCH (d:Disease)
                WHERE lower(d.name) CONTAINS lower($q)
                RETURN d.id, d.name, d.category, 'Disease' AS type
                LIMIT 20
            """, {"q": query_str})
            rows += _result_to_list(result, ["id", "name", "description", "type"])

        return rows

    def find_ppi_partners(self, gene_symbol: str, disease_filter: str = "") -> list[dict]:
        """Find PPI partners of a gene, optionally filtered to those associated with a disease.

        Uses undirected matching because PPI edges are stored in one direction
        only (A→B), but protein interactions are symmetric.
        """
        if disease_filter:
            result = self.store.conn.execute("""
                MATCH (g1:Gene {symbol: $sym})-[ppi:GENE_INTERACTS_WITH_GENE]-(g2:Gene)
                WHERE g1.id <> g2.id
                WITH DISTINCT g2, ppi
                MATCH (g2)-[assoc:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
                WHERE lower(d.name) CONTAINS lower($disease)
                RETURN DISTINCT g2.symbol, g2.name, ppi.interaction_type,
                       ppi.confidence AS ppi_conf,
                       assoc.confidence AS assoc_conf, assoc.evidence_pmid,
                       assoc.evidence_sentence
                ORDER BY ppi_conf DESC
                LIMIT 50
            """, {"sym": gene_symbol, "disease": disease_filter})
        else:
            result = self.store.conn.execute("""
                MATCH (g1:Gene {symbol: $sym})-[ppi:GENE_INTERACTS_WITH_GENE]-(g2:Gene)
                WHERE g1.id <> g2.id
                RETURN DISTINCT g2.symbol, g2.name, ppi.interaction_type,
                       ppi.confidence AS ppi_conf
                ORDER BY ppi_conf DESC
                LIMIT 50
            """, {"sym": gene_symbol})

        seen = set()
        rows = []
        while result.has_next():
            row = result.get_next()
            sym = row[0]
            if sym in seen:
                continue
            seen.add(sym)
            entry = {"partner_symbol": sym, "partner_name": row[1],
                     "interaction_type": row[2], "ppi_confidence": row[3]}
            if disease_filter and len(row) >= 7:
                entry.update({"assoc_confidence": row[4], "pmid": row[5], "evidence": row[6]})
            rows.append(entry)
        return rows

    def find_gene_pathways(self, gene_symbol: str) -> list[dict]:
        """Find pathways that a gene participates in."""
        result = self.store.conn.execute("""
            MATCH (g:Gene {symbol: $sym})-[p:GENE_PARTICIPATES_IN_PATHWAY]->(pw:Pathway)
            RETURN pw.name, pw.species, p.role, p.confidence
            ORDER BY p.confidence DESC
        """, {"sym": gene_symbol})
        rows = []
        while result.has_next():
            row = result.get_next()
            rows.append({"pathway": row[0], "species": row[1], "role": row[2], "confidence": row[3]})
        return rows

    def find_gene_disease_direct(self, gene_symbol: str, disease_name: str) -> list[dict]:
        """Check if a specific gene has a direct disease-association edge."""
        result = self.store.conn.execute("""
            MATCH (g:Gene {symbol: $sym})-[a:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
            WHERE lower(d.name) CONTAINS lower($disease)
            RETURN g.symbol, d.name, a.confidence, a.evidence_pmid, a.evidence_sentence
            LIMIT 1
        """, {"sym": gene_symbol, "disease": disease_name})
        rows = []
        while result.has_next():
            row = result.get_next()
            rows.append({"gene": row[0], "disease": row[1], "confidence": row[2],
                         "pmid": row[3], "evidence": row[4]})
        return rows


def _pick_display_name(display_names: dict[str, int]) -> str:
    """Pick the best display name from case variants.

    Prefers the most frequent properly-capitalized variant. Falls back to
    the most frequent variant regardless of case.
    """
    # Score each name: prefer mixed-case (Title Case or lowerCamelCase),
    # then by frequency
    def _score(name: str) -> tuple[int, int]:
        has_upper = any(c.isupper() for c in name)
        has_lower = any(c.islower() for c in name)
        # Mixed case = best (2), all lower = ok (1), all upper = worst (0)
        case_score = 2 if (has_upper and has_lower) else (1 if has_lower else 0)
        return (case_score, display_names[name])

    return min(display_names, key=lambda name: (-_score(name)[0], -_score(name)[1], name.lower(), name))


def _result_to_list(result, keys: list[str]) -> list[dict]:
    rows = []
    while result.has_next():
        vals = result.get_next()
        rows.append({k: v for k, v in zip(keys, vals)})
    return rows
