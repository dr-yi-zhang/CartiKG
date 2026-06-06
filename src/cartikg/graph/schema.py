"""Kuzu graph schema definition for CartiKG.

Defines all node (entity) and relationship (edge) types for the cartilage/OA knowledge graph.
"""

KUZU_SCHEMA_DDL = """
CREATE NODE TABLE Gene(
    id STRING PRIMARY KEY,
    symbol STRING,
    name STRING,
    uniprot_id STRING,
    chromosome STRING,
    source STRING
);

CREATE NODE TABLE Disease(
    id STRING PRIMARY KEY,
    name STRING,
    category STRING,
    source STRING
);

CREATE NODE TABLE Drug(
    id STRING PRIMARY KEY,
    name STRING,
    generic_name STRING,
    fda_approved BOOLEAN,
    atc_code STRING,
    mechanism STRING,
    source STRING
);

CREATE NODE TABLE Pathway(
    id STRING PRIMARY KEY,
    name STRING,
    species STRING,
    source STRING
);

CREATE NODE TABLE GO_Term(
    id STRING PRIMARY KEY,
    name STRING,
    namespace STRING,
    source STRING
);

CREATE NODE TABLE CellType(
    id STRING PRIMARY KEY,
    name STRING,
    source STRING
);

CREATE NODE TABLE Publication(
    pmid STRING PRIMARY KEY,
    title STRING,
    year INT64,
    journal STRING,
    abstract STRING,
    source STRING
);

CREATE REL TABLE GENE_ASSOCIATED_WITH_DISEASE(
    FROM Gene TO Disease,
    confidence DOUBLE,
    evidence_pmid STRING,
    evidence_sentence STRING,
    source STRING
);

CREATE REL TABLE GENE_INTERACTS_WITH_GENE(
    FROM Gene TO Gene,
    interaction_type STRING,
    confidence DOUBLE,
    source STRING
);

CREATE REL TABLE DRUG_TARGETS_GENE(
    FROM Drug TO Gene,
    action STRING,
    confidence DOUBLE,
    source STRING
);

CREATE REL TABLE DRUG_TREATS_DISEASE(
    FROM Drug TO Disease,
    indication STRING,
    phase STRING,
    confidence DOUBLE,
    evidence_pmid STRING,
    evidence_sentence STRING,
    source STRING
);

CREATE REL TABLE GENE_PARTICIPATES_IN_PATHWAY(
    FROM Gene TO Pathway,
    role STRING,
    confidence DOUBLE,
    evidence_pmid STRING,
    evidence_sentence STRING,
    source STRING
);

CREATE REL TABLE GENE_HAS_GO_ANNOTATION(
    FROM Gene TO GO_Term,
    evidence_code STRING,
    confidence DOUBLE,
    source STRING
);

CREATE REL TABLE DRUG_METABOLIZED_BY_GENE(
    FROM Drug TO Gene,
    confidence DOUBLE,
    source STRING
);

CREATE REL TABLE DISEASE_SUBCLASS_OF(
    FROM Disease TO Disease,
    confidence DOUBLE,
    source STRING
);

CREATE REL TABLE CELLTYPE_EXPRESSES_GENE(
    FROM CellType TO Gene,
    expression_level STRING,
    tissue STRING,
    confidence DOUBLE,
    evidence_pmid STRING,
    evidence_sentence STRING,
    source STRING
);

CREATE REL TABLE GENE_REGULATES_GENE(
    FROM Gene TO Gene,
    regulation_type STRING,
    mechanism STRING,
    confidence DOUBLE,
    evidence_pmid STRING,
    evidence_sentence STRING,
    source STRING
);

CREATE REL TABLE COMPOUND_PROPOSED_FOR_DISEASE(
    FROM Drug TO Disease,
    reasoning STRING,
    graph_path STRING,
    confidence DOUBLE,
    source STRING
);
"""

# Entity type constants
ENTITY_TYPES = {
    "Gene": "Gene",
    "Disease": "Disease",
    "Drug": "Drug",
    "Pathway": "Pathway",
    "GO_Term": "GO_Term",
    "CellType": "CellType",
    "Publication": "Publication",
}

# Edge type NAME + valid (source_node_type, target_node_type) pairs
EDGE_TYPE_VALID = {
    "GENE_ASSOCIATED_WITH_DISEASE": ("Gene", "Disease"),
    "GENE_INTERACTS_WITH_GENE": ("Gene", "Gene"),
    "DRUG_TARGETS_GENE": ("Drug", "Gene"),
    "DRUG_TREATS_DISEASE": ("Drug", "Disease"),
    "GENE_PARTICIPATES_IN_PATHWAY": ("Gene", "Pathway"),
    "GENE_HAS_GO_ANNOTATION": ("Gene", "GO_Term"),
    "DRUG_METABOLIZED_BY_GENE": ("Drug", "Gene"),
    "DISEASE_SUBCLASS_OF": ("Disease", "Disease"),
    "CELLTYPE_EXPRESSES_GENE": ("CellType", "Gene"),
    "GENE_REGULATES_GENE": ("Gene", "Gene"),
    "COMPOUND_PROPOSED_FOR_DISEASE": ("Drug", "Disease"),
}

EDGE_TYPES = list(EDGE_TYPE_VALID.keys())

# Properties that exist on each edge type (all have 'confidence' and 'source')
EDGE_PROPERTIES = {
    "GENE_ASSOCIATED_WITH_DISEASE": {"confidence", "evidence_pmid", "evidence_sentence", "source"},
    "GENE_INTERACTS_WITH_GENE": {"interaction_type", "confidence", "source"},
    "DRUG_TARGETS_GENE": {"action", "confidence", "source"},
    "DRUG_TREATS_DISEASE": {"indication", "phase", "confidence", "evidence_pmid", "evidence_sentence", "source"},
    "GENE_PARTICIPATES_IN_PATHWAY": {"role", "confidence", "evidence_pmid", "evidence_sentence", "source"},
    "GENE_HAS_GO_ANNOTATION": {"evidence_code", "confidence", "source"},
    "DRUG_METABOLIZED_BY_GENE": {"confidence", "source"},
    "DISEASE_SUBCLASS_OF": {"confidence", "source"},
    "CELLTYPE_EXPRESSES_GENE": {"expression_level", "tissue", "confidence", "evidence_pmid", "evidence_sentence", "source"},
    "GENE_REGULATES_GENE": {"regulation_type", "mechanism", "confidence", "evidence_pmid", "evidence_sentence", "source"},
    "COMPOUND_PROPOSED_FOR_DISEASE": {"reasoning", "graph_path", "confidence", "source"},
}

# LLM extraction relation -> edge type mapping, now context-aware
# (subj_type, rel, obj_type) -> (edge_type, subj_kuzu_type, obj_kuzu_type)
def get_edge_mapping(subj_type: str, rel: str, obj_type: str) -> tuple[str, str, str] | None:
    """Map an LLM-extracted relation to a Kuzu edge type, considering entity types."""
    # Normalize types
    s = _norm(subj_type)
    o = _norm(obj_type)

    # Gene -> Gene relations
    if s == "Gene" and o == "Gene":
        if rel in ("INHIBITS", "ACTIVATES", "UPREGULATES", "DOWNREGULATES"):
            return ("GENE_REGULATES_GENE", "Gene", "Gene")
        if rel in ("INTERACTS_WITH", "BINDS"):
            return ("GENE_INTERACTS_WITH_GENE", "Gene", "Gene")

    # Gene -> Disease relations
    if s == "Gene" and o == "Disease":
        if rel in ("ASSOCIATED_WITH", "CAUSES", "IS_MARKER_OF", "PARTICIPATES_IN"):
            return ("GENE_ASSOCIATED_WITH_DISEASE", "Gene", "Disease")

    # Drug -> Gene relations
    if s == "Drug" and o == "Gene":
        if rel in ("TARGETS", "INHIBITS", "ACTIVATES", "BINDS",
                    "UPREGULATES", "DOWNREGULATES"):
            return ("DRUG_TARGETS_GENE", "Drug", "Gene")
        if rel in ("METABOLIZES",):
            return ("DRUG_METABOLIZED_BY_GENE", "Drug", "Gene")

    # Drug -> Disease relations
    if s == "Drug" and o == "Disease":
        if rel in ("TREATS", "ASSOCIATED_WITH"):
            return ("DRUG_TREATS_DISEASE", "Drug", "Disease")

    # Gene -> Pathway relations
    if s == "Gene" and o == "Pathway":
        if rel in ("PARTICIPATES_IN", "ASSOCIATED_WITH"):
            return ("GENE_PARTICIPATES_IN_PATHWAY", "Gene", "Pathway")

    # CellType -> Gene relations
    if s == "CellType" and o == "Gene":
        if rel in ("EXPRESSED_IN", "EXPRESSES", "ASSOCIATED_WITH"):
            return ("CELLTYPE_EXPRESSES_GENE", "CellType", "Gene")
    # Disease -> Disease
    if s == "Disease" and o == "Disease":
        if rel in ("ASSOCIATED_WITH", "SUBCLASS_OF", "CAUSES"):
            return ("DISEASE_SUBCLASS_OF", "Disease", "Disease")

    return None


def _norm(t: str) -> str:
    """Normalize entity type from LLM output to Kuzu schema type."""
    mapping = {
        "Gene": "Gene", "Protein": "Gene",
        "Drug": "Drug", "Compound": "Drug", "Chemical": "Drug",
        "Disease": "Disease",
        "Pathway": "Pathway",
        "GO_Term": "GO_Term",
        "CellType": "CellType",
        "Publication": "Publication",
    }
    return mapping.get(t, t)


# Keep old mapping for backward compatibility
EXTRACTION_TO_EDGE = {
    "TREATS": "DRUG_TREATS_DISEASE",
    "CAUSES": "GENE_ASSOCIATED_WITH_DISEASE",
    "INHIBITS": "GENE_REGULATES_GENE",
    "ACTIVATES": "GENE_REGULATES_GENE",
    "UPREGULATES": "GENE_REGULATES_GENE",
    "DOWNREGULATES": "GENE_REGULATES_GENE",
    "BINDS": "GENE_INTERACTS_WITH_GENE",
    "ASSOCIATED_WITH": "GENE_ASSOCIATED_WITH_DISEASE",
    "PARTICIPATES_IN": "GENE_PARTICIPATES_IN_PATHWAY",
    "EXPRESSED_IN": "CELLTYPE_EXPRESSES_GENE",
    "IS_MARKER_OF": "GENE_ASSOCIATED_WITH_DISEASE",
    "INTERACTS_WITH": "GENE_INTERACTS_WITH_GENE",
    "METABOLIZES": "DRUG_METABOLIZED_BY_GENE",
}

EXTRACTION_RELATION_TYPES = list(EXTRACTION_TO_EDGE.keys())
