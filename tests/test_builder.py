"""Tests for GraphBuilder and schema modules."""
import pytest
from cartikg.graph.schema import get_edge_mapping, EDGE_PROPERTIES, _norm
from cartikg.graph.gene_normalize import normalize_gene_symbol
from cartikg.graph.traversal import _is_valid_gene_symbol


class TestEdgeMapping:
    """Test context-aware edge type mapping."""

    def test_gene_regulates_gene(self):
        result = get_edge_mapping("Gene", "INHIBITS", "Gene")
        assert result == ("GENE_REGULATES_GENE", "Gene", "Gene")

        result = get_edge_mapping("Gene", "ACTIVATES", "Gene")
        assert result == ("GENE_REGULATES_GENE", "Gene", "Gene")

        result = get_edge_mapping("Gene", "UPREGULATES", "Gene")
        assert result == ("GENE_REGULATES_GENE", "Gene", "Gene")

        result = get_edge_mapping("Gene", "DOWNREGULATES", "Gene")
        assert result == ("GENE_REGULATES_GENE", "Gene", "Gene")

    def test_gene_interacts_with_gene(self):
        result = get_edge_mapping("Gene", "INTERACTS_WITH", "Gene")
        assert result == ("GENE_INTERACTS_WITH_GENE", "Gene", "Gene")

        result = get_edge_mapping("Gene", "BINDS", "Gene")
        assert result == ("GENE_INTERACTS_WITH_GENE", "Gene", "Gene")

    def test_gene_associated_with_disease(self):
        result = get_edge_mapping("Gene", "ASSOCIATED_WITH", "Disease")
        assert result == ("GENE_ASSOCIATED_WITH_DISEASE", "Gene", "Disease")

        result = get_edge_mapping("Gene", "CAUSES", "Disease")
        assert result == ("GENE_ASSOCIATED_WITH_DISEASE", "Gene", "Disease")

    def test_drug_targets_gene(self):
        result = get_edge_mapping("Drug", "TARGETS", "Gene")
        assert result == ("DRUG_TARGETS_GENE", "Drug", "Gene")

        result = get_edge_mapping("Drug", "INHIBITS", "Gene")
        assert result == ("DRUG_TARGETS_GENE", "Drug", "Gene")

    def test_drug_treats_disease(self):
        result = get_edge_mapping("Drug", "TREATS", "Disease")
        assert result == ("DRUG_TREATS_DISEASE", "Drug", "Disease")

    def test_gene_participates_in_pathway(self):
        result = get_edge_mapping("Gene", "PARTICIPATES_IN", "Pathway")
        assert result == ("GENE_PARTICIPATES_IN_PATHWAY", "Gene", "Pathway")

    def test_celltype_expresses_gene(self):
        result = get_edge_mapping("CellType", "EXPRESSED_IN", "Gene")
        assert result == ("CELLTYPE_EXPRESSES_GENE", "CellType", "Gene")

    def test_disease_subclass_of(self):
        result = get_edge_mapping("Disease", "SUBCLASS_OF", "Disease")
        assert result == ("DISEASE_SUBCLASS_OF", "Disease", "Disease")

    def test_unknown_mapping_returns_none(self):
        result = get_edge_mapping("Gene", "UNKNOWN_RELATION", "Disease")
        assert result is None

    def test_reverse_direction_handled_by_caller(self):
        """Gene EXPRESSED_IN CellType: forward returns None, caller tries reverse."""
        assert get_edge_mapping("Gene", "EXPRESSED_IN", "CellType") is None
        result = get_edge_mapping("CellType", "EXPRESSED_IN", "Gene")
        assert result == ("CELLTYPE_EXPRESSES_GENE", "CellType", "Gene")

    def test_drug_upregulates_gene(self):
        """Drug UPREGULATES/DOWNREGULATES Gene should map to DRUG_TARGETS_GENE."""
        assert get_edge_mapping("Drug", "UPREGULATES", "Gene") == ("DRUG_TARGETS_GENE", "Drug", "Gene")
        assert get_edge_mapping("Drug", "DOWNREGULATES", "Gene") == ("DRUG_TARGETS_GENE", "Drug", "Gene")

    def test_gene_participates_in_disease(self):
        """Gene PARTICIPATES_IN Disease should map to GENE_ASSOCIATED_WITH_DISEASE."""
        assert get_edge_mapping("Gene", "PARTICIPATES_IN", "Disease") == ("GENE_ASSOCIATED_WITH_DISEASE", "Gene", "Disease")


class TestNorm:
    """Test entity type normalization."""

    def test_gene_normalization(self):
        assert _norm("Gene") == "Gene"
        assert _norm("Protein") == "Gene"

    def test_drug_normalization(self):
        assert _norm("Drug") == "Drug"
        assert _norm("Compound") == "Drug"
        assert _norm("Chemical") == "Drug"

    def test_disease_normalization(self):
        assert _norm("Disease") == "Disease"

    def test_unknown_type_passthrough(self):
        assert _norm("UnknownType") == "UnknownType"


class TestEdgeProperties:
    """Test edge property validation."""

    def test_all_edge_types_have_properties(self):
        from cartikg.graph.schema import EDGE_TYPES
        for edge_type in EDGE_TYPES:
            assert edge_type in EDGE_PROPERTIES, f"Missing properties for {edge_type}"

    def test_all_edges_have_confidence_and_source(self):
        for edge_type, props in EDGE_PROPERTIES.items():
            assert "confidence" in props, f"{edge_type} missing confidence"
            assert "source" in props, f"{edge_type} missing source"


class TestGeneNormalize:
    """Test gene symbol normalization."""

    def test_exact_dictionary_match(self):
        assert normalize_gene_symbol("NF-kappaB") == "NFKB1"
        assert normalize_gene_symbol("TGF-beta1") == "TGFB1"
        assert normalize_gene_symbol("aggrecan") == "ACAN"
        assert normalize_gene_symbol("COX-2") == "PTGS2"
        assert normalize_gene_symbol("Lubricin") == "PRG4"
        assert normalize_gene_symbol("CD25") == "IL2RA"

    def test_case_insensitive_match(self):
        assert normalize_gene_symbol("nf-kappab") == "NFKB1"
        assert normalize_gene_symbol("AGGRECAN") == "ACAN"
        assert normalize_gene_symbol("tgf-beta1") == "TGFB1"
        assert normalize_gene_symbol("cox-2") == "PTGS2"

    def test_phospho_prefix_stripping(self):
        assert normalize_gene_symbol("p-MMP13") == "MMP13"
        assert normalize_gene_symbol("p-SMAD3") == "SMAD3"
        assert normalize_gene_symbol("P-AKT1") == "AKT1"

    def test_hyphen_removal(self):
        assert normalize_gene_symbol("MMP-13") == "MMP13"
        assert normalize_gene_symbol("ADAMTS-5") == "ADAMTS5"
        assert normalize_gene_symbol("COL-11") == "COL11"
        assert normalize_gene_symbol("IL-22") == "IL22"
        assert normalize_gene_symbol("TLR-7") == "TLR7"

    def test_hgnc_uppercasing(self):
        assert normalize_gene_symbol("Sox9") == "SOX9"
        assert normalize_gene_symbol("Mmp13") == "MMP13"
        assert normalize_gene_symbol("Acan") == "ACAN"

    def test_passthrough_unknown(self):
        assert normalize_gene_symbol("BRCA1") == "BRCA1"
        assert normalize_gene_symbol("TP53") == "TP53"

    def test_passthrough_non_gene(self):
        assert normalize_gene_symbol("some long phrase") == "some long phrase"

    def test_druggable_gap_symbol_filter_rejects_generic_mirna_terms(self):
        assert not _is_valid_gene_symbol(normalize_gene_symbol("microRNAs"))
        assert not _is_valid_gene_symbol(normalize_gene_symbol("miRNAs"))

    def test_empty_string(self):
        assert normalize_gene_symbol("") == ""
