"""Tests for GraphRAG query filters."""

from cartikg.reasoning.graphrag import GraphRAG
from cartikg.llm.base import LLMResponse


class RecordingTraversal:
    def __init__(self):
        self.drug_calls = []
        self.pathway_calls = []
        self.gene_drug_calls = []

    def multi_hop_drug_to_disease(self, disease_name, max_hops=3, fda_only=False):
        self.drug_calls.append((disease_name, max_hops, fda_only))
        return []

    def multi_hop_pathway_path(self, disease_name, fda_only=False):
        self.pathway_calls.append((disease_name, fda_only))
        return []

    def find_druggable_gaps(self, disease_name, limit=50):
        return []

    def find_genes_associated_with_disease(self, disease_name):
        return []

    def find_ppi_partners(self, gene_symbol, disease_filter=""):
        return []

    def find_gene_pathways(self, gene_symbol):
        return []

    def find_gene_disease_direct(self, gene_symbol, disease_name):
        return []

    def find_drugs_targeting_gene(self, gene_symbol, fda_only=True):
        self.gene_drug_calls.append((gene_symbol, fda_only))
        return []


class GapTraversal(RecordingTraversal):
    def __init__(self, n_gaps):
        super().__init__()
        self.n_gaps = n_gaps

    def find_druggable_gaps(self, disease_name, limit=50):
        return [
            {
                "symbol": f"GAP{i}",
                "gene_name": f"Gap gene {i}",
                "confidence": 0.95,
                "pmid": str(10000000 + i),
                "evidence": "",
                "disease_edge_count": i + 1,
                "ppi_degree": i,
            }
            for i in range(self.n_gaps)
        ][:limit]


def _graphrag_with_fake_traversal(fake):
    graphrag = GraphRAG.__new__(GraphRAG)
    graphrag.traversal = fake
    graphrag.vector_store = None
    graphrag.embedder = None
    return graphrag


def _parsed_gene_names(intent):
    return [e["name"] for e in intent.get("seed_entities", []) if e.get("type") == "Gene"]


def test_fda_filter_reaches_drug_repurposing_traversals():
    fake = RecordingTraversal()
    graphrag = _graphrag_with_fake_traversal(fake)

    graphrag._graph_retrieval({
        "query_type": "drug_repurposing",
        "seed_entities": [],
        "filters": {"fda_approved_only": True},
    })

    assert fake.drug_calls == [("osteoarthritis", 3, True)]
    assert fake.pathway_calls == [("osteoarthritis", True)]


def test_fda_filter_reaches_seed_gene_drug_search():
    fake = RecordingTraversal()
    graphrag = _graphrag_with_fake_traversal(fake)

    graphrag._graph_retrieval({
        "query_type": "mechanism_explanation",
        "seed_entities": [{"name": "MMP13", "type": "Gene"}],
        "filters": {"fda_approved_only": True},
    })

    assert ("MMP13", True) in fake.gene_drug_calls


def test_rule_parser_matches_gene_symbols_without_substring_collisions():
    graphrag = GraphRAG.__new__(GraphRAG)

    mmp_intent = graphrag._rule_based_parse("What drugs target MMP13 in osteoarthritis?")
    assert "MMP13" in _parsed_gene_names(mmp_intent)
    assert "MMP1" not in _parsed_gene_names(mmp_intent)

    compound_intent = graphrag._rule_based_parse("Show pathway connections between OA genes and compounds.")
    assert "COMP" not in _parsed_gene_names(compound_intent)


def test_rule_parser_recognizes_natural_druggable_gap_phrasing():
    graphrag = GraphRAG.__new__(GraphRAG)

    intent = graphrag._rule_based_parse("Which OA-associated genes lack known targeting drugs?")

    assert intent["query_type"] == "druggable_gap"


def test_rule_parser_prioritizes_pathway_connection_questions():
    graphrag = GraphRAG.__new__(GraphRAG)

    intent = graphrag._rule_based_parse("Show pathway connections between OA genes and compounds.")

    assert intent["query_type"] == "pathway_analysis"


def test_generate_hypotheses_defaults_to_top_50_gaps():
    graphrag = _graphrag_with_fake_traversal(GapTraversal(60))

    hypotheses = graphrag.generate_hypotheses("osteoarthritis")

    assert len(hypotheses) == 50
    assert hypotheses[0]["gene_symbol"] == "GAP0"
    assert hypotheses[-1]["gene_symbol"] == "GAP49"


def test_generate_hypotheses_respects_limit():
    graphrag = _graphrag_with_fake_traversal(GapTraversal(60))

    hypotheses = graphrag.generate_hypotheses("osteoarthritis", limit=12)

    assert len(hypotheses) == 12
    assert hypotheses[-1]["gene_symbol"] == "GAP11"


def test_generate_hypotheses_adds_gap_annotations_and_metrics():
    class SingleGapTraversal(RecordingTraversal):
        def find_druggable_gaps(self, disease_name, limit=50):
            return [{
                "symbol": "GDF5",
                "gene_name": "growth differentiation factor 5",
                "confidence": 0.95,
                "pmid": "",
                "evidence": "",
                "disease_edge_count": 7,
                "ppi_degree": 18,
            }]

    graphrag = _graphrag_with_fake_traversal(SingleGapTraversal())

    hypothesis = graphrag.generate_hypotheses("osteoarthritis")[0]

    assert hypothesis["rank"] == 1
    assert hypothesis["category"] == "ECM/cartilage structure"
    assert hypothesis["disease_edge_count"] == 7
    assert hypothesis["ppi_degree"] == 18
    assert hypothesis["evidence_pmid"] == "25757091"
    assert "growth-factor" in hypothesis["strategy"]


def test_llm_summary_is_skipped_when_no_evidence_paths():
    class RecordingLLM:
        def __init__(self):
            self.calls = 0

        def is_available(self):
            return True

        @property
        def model_name(self):
            return "recording"

        def count_tokens(self, text):
            return len(text)

        def generate(self, system_prompt, user_prompt, **kwargs):
            self.calls += 1
            return LLMResponse(text="{}", model="recording", tokens_used=1, cost_usd=0.0)

    fake = RecordingTraversal()
    llm = RecordingLLM()
    graphrag = _graphrag_with_fake_traversal(fake)
    graphrag.llm = llm

    answer = graphrag.answer("What drugs target MMP13 in osteoarthritis?")

    assert llm.calls == 1  # query parsing only; no evidence-bounded summary without paths
    assert not answer.has_llm
    assert answer.paths == []
