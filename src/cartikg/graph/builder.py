"""Incremental knowledge graph construction for CartiKG."""

import logging
from pathlib import Path
from typing import Any

from .kuzu_store import KuzuStore
from .schema import KUZU_SCHEMA_DDL, get_edge_mapping, EDGE_PROPERTIES

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Builds and populates the CartiKG knowledge graph in Kuzu."""

    def __init__(self, store: KuzuStore):
        self.store = store

    def init_schema(self):
        """Initialize the Kuzu database schema (DDL)."""
        raw = KUZU_SCHEMA_DDL
        # Remove comment lines (-- ...) and empty lines
        clean_lines = []
        for line in raw.split("\n"):
            stripped = line.strip()
            if stripped.startswith("--") or stripped.startswith("//"):
                continue
            clean_lines.append(line)
        clean_text = "\n".join(clean_lines)
        statements = [
            s.strip() for s in clean_text.split(";") if s.strip()
        ]
        for stmt in statements:
            try:
                self.store.conn.execute(stmt)
            except Exception as e:
                if "already exists" not in str(e).lower():
                    raise
        logger.info("Schema initialized.")

    def merge_gene(self, gene_id: str, symbol: str, name: str = "",
                   uniprot_id: str = "", chromosome: str = "", source: str = "") -> bool:
        """Insert or merge a Gene node."""
        try:
            self.store.conn.execute(
                """
                MERGE (g:Gene {id: $id})
                ON CREATE SET g.symbol = $symbol, g.name = $name,
                              g.uniprot_id = $uniprot_id, g.chromosome = $chromosome,
                              g.source = $source
                ON MATCH SET g.symbol = $symbol
                """,
                {
                    "id": gene_id, "symbol": symbol, "name": name,
                    "uniprot_id": uniprot_id, "chromosome": chromosome, "source": source,
                },
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge Gene {gene_id}: {e}")
            return False

    def merge_disease(self, disease_id: str, name: str, category: str = "", source: str = "") -> bool:
        """Insert or merge a Disease node."""
        try:
            self.store.conn.execute(
                """
                MERGE (d:Disease {id: $id})
                ON CREATE SET d.name = $name, d.category = $category, d.source = $source
                ON MATCH SET d.name = $name
                """,
                {"id": disease_id, "name": name, "category": category, "source": source},
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge Disease {disease_id}: {e}")
            return False

    def merge_drug(self, drug_id: str, name: str, generic_name: str = "",
                   fda_approved: bool = False, mechanism: str = "", source: str = "") -> bool:
        """Insert or merge a Drug node."""
        try:
            self.store.conn.execute(
                """
                MERGE (d:Drug {id: $id})
                ON CREATE SET d.name = $name, d.generic_name = $generic_name,
                              d.fda_approved = $fda_approved, d.mechanism = $mechanism,
                              d.source = $source
                ON MATCH SET d.name = $name
                """,
                {
                    "id": drug_id, "name": name, "generic_name": generic_name,
                    "fda_approved": fda_approved, "mechanism": mechanism, "source": source,
                },
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge Drug {drug_id}: {e}")
            return False

    def merge_pathway(self, pathway_id: str, name: str, species: str = "Homo sapiens",
                      source: str = "") -> bool:
        """Insert or merge a Pathway node."""
        try:
            self.store.conn.execute(
                """
                MERGE (p:Pathway {id: $id})
                ON CREATE SET p.name = $name, p.species = $species, p.source = $source
                ON MATCH SET p.name = $name
                """,
                {"id": pathway_id, "name": name, "species": species, "source": source},
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge Pathway {pathway_id}: {e}")
            return False

    def merge_celltype(self, celltype_id: str, name: str, source: str = "") -> bool:
        """Insert or merge a CellType node."""
        try:
            self.store.conn.execute(
                """
                MERGE (c:CellType {id: $id})
                ON CREATE SET c.name = $name, c.source = $source
                ON MATCH SET c.name = $name
                """,
                {"id": celltype_id, "name": name, "source": source},
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge CellType {celltype_id}: {e}")
            return False

    def merge_go_term(self, go_id: str, name: str, namespace: str = "",
                      source: str = "") -> bool:
        """Insert or merge a GO_Term node."""
        try:
            self.store.conn.execute(
                """
                MERGE (g:GO_Term {id: $id})
                ON CREATE SET g.name = $name, g.namespace = $namespace, g.source = $source
                ON MATCH SET g.name = $name
                """,
                {"id": go_id, "name": name, "namespace": namespace, "source": source},
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge GO_Term {go_id}: {e}")
            return False

    def merge_publication(self, pmid: str, title: str, year: int = 0,
                          journal: str = "", abstract: str = "", source: str = "") -> bool:
        """Insert or merge a Publication node."""
        try:
            self.store.conn.execute(
                """
                MERGE (p:Publication {pmid: $pmid})
                ON CREATE SET p.title = $title, p.year = $year,
                              p.journal = $journal, p.abstract = $abstract,
                              p.source = $source
                ON MATCH SET p.title = $title
                """,
                {
                    "pmid": pmid, "title": title, "year": year,
                    "journal": journal, "abstract": abstract, "source": source,
                },
            )
            return True
        except Exception as e:
            logger.error(f"Failed to merge Publication {pmid}: {e}")
            return False

    def add_edge(self, edge_type: str, from_id: str, to_id: str,
                 from_type: str = "", to_type: str = "", **props) -> bool:
        """Add a generic edge between two nodes."""
        if not from_type or not to_type:
            return False
        try:
            # Build individual SET clauses for each property
            set_clauses = []
            params = {"from_id": from_id, "to_id": to_id}
            for key, value in props.items():
                param_name = f"prop_{key}"
                set_clauses.append(f"e.{key} = ${param_name}")
                params[param_name] = value

            set_str = ", ".join(set_clauses) if set_clauses else ""

            from_pk = "pmid" if from_type == "Publication" else "id"
            to_pk = "pmid" if to_type == "Publication" else "id"

            query = f"""
                MATCH (a:{from_type} {{{from_pk}: $from_id}})
                MATCH (b:{to_type} {{{to_pk}: $to_id}})
                MERGE (a)-[e:{edge_type}]->(b)"""
            if set_str:
                query += f"\n                SET {set_str}"

            self.store.conn.execute(query, params)
            return True
        except Exception as e:
            logger.error(f"Failed to add edge {edge_type} ({from_id}->{to_id}): {e}")
            return False

    def ingest_extraction(self, triplets: list[dict],
                          min_confidence: float = 0.5) -> dict:
        """Ingest LLM-extracted triplets into the graph.

        Args:
            triplets: LLM-extracted triplets to ingest.
            min_confidence: Minimum confidence threshold; triplets below this
                are silently skipped to reduce false positives.

        Returns stats: {nodes_added: int, edges_added: int, errors: int, skipped: int}
        """
        TYPE_MAP = {
            "Gene": "Gene",
            "Drug": "Drug",
            "Compound": "Drug",
            "Chemical": "Drug",
            "Disease": "Disease",
            "Pathway": "Pathway",
            "GO_Term": "GO_Term",
            "CellType": "CellType",
            "Publication": "Publication",
            "Protein": "Gene",
        }

        stats = {"nodes_added": 0, "edges_added": 0, "errors": 0, "skipped": 0,
                 "by_edge_type": {}}

        for t in triplets:
            try:
                subj = t["subject"]
                obj = t["object"]
                rel = t["relation"]
                evidence = t.get("evidence", "")
                confidence = t.get("confidence", 0.5)
                evidence_pmid = t.get("pmid", "")

                if confidence < min_confidence:
                    stats["skipped"] += 1
                    continue

                # Normalize entity types to Kuzu schema
                subj_type = TYPE_MAP.get(subj["type"], subj["type"])
                obj_type = TYPE_MAP.get(obj["type"], obj["type"])

                subj_id = subj.get("id") or subj["name"]
                obj_id = obj.get("id") or obj["name"]

                if subj_type == "Gene":
                    subj_id, subj["name"] = _normalize_gene_id_dedup(subj["name"])
                if obj_type == "Gene":
                    obj_id, obj["name"] = _normalize_gene_id_dedup(obj["name"])
                if subj_type == "Drug":
                    subj_id, subj["name"] = _normalize_drug_id(subj_id, subj["name"])
                if obj_type == "Drug":
                    obj_id, obj["name"] = _normalize_drug_id(obj_id, obj["name"])

                if not subj_id or not obj_id:
                    stats["errors"] += 1
                    continue

                # Ensure nodes exist
                _ensure_node(self, subj_type, subj_id, subj["name"], stats)
                _ensure_node(self, obj_type, obj_id, obj["name"], stats)

                # Determine correct edge type based on entity types AND relation
                edge_type, kuzu_from, kuzu_to = None, subj_type, obj_type
                from_id, to_id = subj_id, obj_id
                mapping = get_edge_mapping(subj_type, rel, obj_type)
                if mapping:
                    edge_type, kuzu_from, kuzu_to = mapping
                else:
                    # Try reversed direction
                    mapping_rev = get_edge_mapping(obj_type, rel, subj_type)
                    if mapping_rev:
                        edge_type, kuzu_from, kuzu_to = mapping_rev
                        # Swap IDs to match reversed direction
                        from_id, to_id = obj_id, subj_id

                if edge_type:
                    allowed = EDGE_PROPERTIES.get(edge_type, {"confidence", "source"})
                    props = {}
                    dropped = [k for k in ("confidence", "evidence_sentence", "evidence_pmid",
                                           "source", "regulation_type") if k not in allowed and t.get(k)]
                    if dropped:
                        logger.debug("Edge %s: dropped properties %s (not in schema)", edge_type, dropped)
                    if "confidence" in allowed:
                        props["confidence"] = confidence
                    if "evidence_sentence" in allowed and evidence:
                        props["evidence_sentence"] = evidence[:1000]
                    if "evidence_pmid" in allowed and evidence_pmid:
                        props["evidence_pmid"] = str(evidence_pmid)
                    if "source" in allowed:
                        props["source"] = "literature_extraction"
                    if edge_type == "GENE_REGULATES_GENE" and "regulation_type" in allowed:
                        props["regulation_type"] = rel.lower()
                    if edge_type == "DRUG_TARGETS_GENE" and "action" in allowed:
                        props["action"] = rel.lower()

                    if self.add_edge(edge_type, from_id, to_id,
                                     from_type=kuzu_from, to_type=kuzu_to, **props):
                        stats["edges_added"] += 1
                        stats["by_edge_type"][edge_type] = stats["by_edge_type"].get(edge_type, 0) + 1
                    else:
                        stats["errors"] += 1
                else:
                    stats["errors"] += 1

            except Exception as e:
                logger.error(f"Error ingesting triplet: {e}")
                stats["errors"] += 1

        return stats

    def get_stats(self) -> dict:
        """Get overall graph statistics."""
        return self.store.stats()


def _ensure_node(builder, node_type: str, node_id: str, name: str, stats: dict):
    """Ensure a node exists in the graph, creating it if needed.

    Gene names are normalized to canonical HGNC symbols before insertion.
    """
    if node_type == "Gene":
        from .gene_normalize import normalize_gene_symbol
        symbol = normalize_gene_symbol(name)
        if builder.merge_gene(node_id, symbol=symbol, name=symbol, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "Drug":
        norm_id, norm_name = _normalize_drug_id(node_id, name)
        if builder.merge_drug(norm_id, norm_name, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "Disease":
        if builder.merge_disease(node_id, name, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "Pathway":
        if builder.merge_pathway(node_id, name, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "CellType":
        if builder.merge_celltype(node_id, name, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "GO_Term":
        if builder.merge_go_term(node_id, name, source="literature_extraction"):
            stats["nodes_added"] += 1
    elif node_type == "Publication":
        if builder.merge_publication(node_id, name, source="literature_extraction"):
            stats["nodes_added"] += 1


def _normalize_gene_id(raw_name: str) -> tuple[str, str]:
    """Normalize a gene name to (node_id, symbol).

    Prefers Entrez-based IDs (GENE:4322) for consistency with DrugBank/core
    genes. Falls back to symbol-based IDs (GENE:MMP13) for unknown genes.
    """
    from .gene_normalize import normalize_gene_symbol
    from ..integration.harmonizer import IDHarmonizer

    symbol = normalize_gene_symbol(raw_name)
    harmonizer = _get_harmonizer()
    entrez = harmonizer.symbol_to_entrez(symbol)
    if entrez:
        return f"GENE:{entrez}", symbol
    return f"GENE:{symbol}", symbol


_drugbank_name_to_id: dict[str, str] | None = None
_drugbank_id_to_name: dict[str, str] | None = None


def _get_drugbank_lookups() -> tuple[dict[str, str], dict[str, str]]:
    """Build name→ID and ID→name lookups from the curated DrugBank list."""
    global _drugbank_name_to_id, _drugbank_id_to_name
    if _drugbank_name_to_id is None:
        from ..integration.drugbank_api import OA_RELEVANT_DRUGS
        _drugbank_name_to_id = {}
        _drugbank_id_to_name = {}
        for d in OA_RELEVANT_DRUGS:
            db_id = f"DRUGBANK:{d['drugbank_id']}"
            name_lower = d["name"].lower().strip()
            if name_lower not in _drugbank_name_to_id:
                _drugbank_name_to_id[name_lower] = db_id
            _drugbank_id_to_name[db_id] = d["name"]
    return _drugbank_name_to_id, _drugbank_id_to_name


def _normalize_drug_id(raw_id: str, raw_name: str) -> tuple[str, str]:
    """Normalize a drug name/ID for case-insensitive deduplication.

    If the drug name matches a known DrugBank drug, the DrugBank ID is used
    so that literature-extracted edges merge with curated DrugBank nodes.
    LLM-extracted DrugBank IDs are validated against the curated list; if the
    name doesn't match the known drug for that ID, the name-based lookup is
    used instead (prevents ID misassignment from overwriting curated nodes).
    """
    name_lookup, id_lookup = _get_drugbank_lookups()
    canonical = raw_name.strip()

    if raw_id.startswith("DRUGBANK:"):
        known_name = id_lookup.get(raw_id)
        if known_name and known_name.lower() == canonical.lower():
            return raw_id, canonical
        db_id = name_lookup.get(canonical.lower())
        if db_id:
            return db_id, canonical
        return canonical.lower(), canonical

    db_id = name_lookup.get(canonical.lower())
    if db_id:
        return db_id, canonical
    return canonical.lower(), canonical


_harmonizer_instance = None

def _get_harmonizer():
    global _harmonizer_instance
    if _harmonizer_instance is None:
        from ..integration.harmonizer import IDHarmonizer
        _harmonizer_instance = IDHarmonizer()
    return _harmonizer_instance


# Build-time gene symbol → canonical ID registry.
# Ensures the same normalized symbol always resolves to the same node ID,
# preventing duplicate gene nodes from slight naming variations.
_gene_symbol_registry: dict[str, str] = {}


def _normalize_gene_id_dedup(raw_name: str) -> tuple[str, str]:
    """Normalize a gene name to (node_id, symbol) with deduplication.

    Uses a session-wide registry: the first ID assigned to a given
    canonical symbol is reused for all subsequent occurrences.
    """
    from .gene_normalize import normalize_gene_symbol
    symbol = normalize_gene_symbol(raw_name)
    canonical_key = symbol.upper()

    if canonical_key in _gene_symbol_registry:
        return _gene_symbol_registry[canonical_key], symbol

    harmonizer = _get_harmonizer()
    entrez = harmonizer.symbol_to_entrez(symbol)
    if entrez:
        gene_id = f"GENE:{entrez}"
    else:
        gene_id = f"GENE:{symbol}"

    _gene_symbol_registry[canonical_key] = gene_id
    return gene_id, symbol


def reset_gene_registry():
    """Reset the gene dedup registry (call between builds)."""
    global _gene_symbol_registry
    _gene_symbol_registry = {}
