"""Ranking contracts exercised against small, disposable Kuzu graphs."""

import csv
import importlib.util
import json
from pathlib import Path

import kuzu
import pytest

from cartikg.graph.kuzu_store import KuzuStore
from cartikg.graph.traversal import GraphTraversal
from cartikg.reasoning.graphrag import GraphRAG


@pytest.fixture
def graph(tmp_path):
    store = KuzuStore(tmp_path / "tiny.kuzu")
    store._db = kuzu.Database(str(store.db_path), buffer_pool_size=64 * 1024 * 1024)
    for query in (
        "CREATE NODE TABLE Drug(id STRING, name STRING, generic_name STRING, fda_approved BOOLEAN, PRIMARY KEY(id))",
        "CREATE NODE TABLE Gene(id STRING, symbol STRING, name STRING, PRIMARY KEY(id))",
        "CREATE NODE TABLE Disease(id STRING, name STRING, PRIMARY KEY(id))",
        "CREATE NODE TABLE Pathway(id STRING, name STRING, PRIMARY KEY(id))",
        "CREATE REL TABLE DRUG_TARGETS_GENE(FROM Drug TO Gene, action STRING, confidence DOUBLE, source STRING)",
        "CREATE REL TABLE GENE_ASSOCIATED_WITH_DISEASE(FROM Gene TO Disease, confidence DOUBLE, evidence_pmid STRING, evidence_sentence STRING)",
        "CREATE REL TABLE GENE_PARTICIPATES_IN_PATHWAY(FROM Gene TO Pathway, confidence DOUBLE)",
        "CREATE REL TABLE GENE_INTERACTS_WITH_GENE(FROM Gene TO Gene, confidence DOUBLE)",
        "CREATE (:Disease {id: 'OA', name: 'osteoarthritis'})",
    ):
        store.conn.execute(query)
    for symbol in ("G1", "G2", "GAP1", "BRIDGE"):
        store.conn.execute(
            "CREATE (:Gene {id: $s, symbol: $s, name: $s})", {"s": symbol}
        )
        if symbol != "BRIDGE":
            store.conn.execute(
                "MATCH (g:Gene {id: $s}), (d:Disease) "
                "CREATE (g)-[:GENE_ASSOCIATED_WITH_DISEASE "
                "{confidence: 0.8, evidence_pmid: '123', evidence_sentence: 'Graph evidence.'}]->(d)",
                {"s": symbol},
            )
    yield store
    store.close()


def add_drug(store, name, genes=("G1",), *, fda=False, source="literature", confidence=0.5,
             repeats=1, drug_id=None):
    drug_id = drug_id or name
    store.conn.execute(
        "CREATE (:Drug {id: $id, name: $name, generic_name: '', fda_approved: $fda})",
        {"id": drug_id, "name": name, "fda": fda},
    )
    for gene in genes:
        for _ in range(repeats):
            store.conn.execute(
                "MATCH (d:Drug {id: $id}), (g:Gene {id: $gene}) "
                "CREATE (d)-[:DRUG_TARGETS_GENE "
                "{action: 'targets', confidence: $confidence, source: $source}]->(g)",
                {"id": drug_id, "gene": gene, "confidence": confidence, "source": source},
            )


def add_pathway(store, name, genes=("G1", "BRIDGE")):
    store.conn.execute("CREATE (:Pathway {id: $p, name: $p})", {"p": name})
    for gene in genes:
        store.conn.execute(
            "MATCH (g:Gene {id: $g}), (p:Pathway {id: $p}) "
            "CREATE (g)-[:GENE_PARTICIPATES_IN_PATHWAY {confidence: 0.9}]->(p)",
            {"g": gene, "p": name},
        )


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_does_not_use_named_oa_prior_and_ties_use_canonical_name(graph, monkeypatch):
    add_drug(graph, "Resveratrol", confidence=0.99)
    add_drug(graph, "Zeta", confidence=0.8)
    add_drug(graph, "Alpha", confidence=0.1)
    traversal = GraphTraversal(graph)
    rows = traversal.multi_hop_drug_to_disease("osteoarthritis")
    assert [r["drug_name"] for r in rows] == ["Alpha", "Resveratrol", "Zeta"]
    assert [r["rank_score"] for r in rows] == [1.0, 1.0, 1.0]
    monkeypatch.setattr("cartikg.graph.traversal.CHONDROGENIC_COMPOUNDS", {"zeta"})
    assert traversal.multi_hop_drug_to_disease("osteoarthritis") == rows
    legacy = traversal.multi_hop_drug_to_disease("osteoarthritis", legacy_ranking=True)
    assert legacy[0]["drug_name"] == "Zeta"
    assert legacy[0]["rank_score"] == 1.4
    assert legacy[0]["score_version"] != rows[0]["score_version"]


@pytest.mark.parametrize("legacy", [False, True])
def test_formula_cap_and_backing_priority(graph, legacy):
    add_drug(graph, "Curcumin", fda=True, source="drugbank")
    add_drug(graph, "Melatonin", source="drugbank")
    add_drug(graph, "Rapamycin", fda=True)
    add_drug(graph, "Kartogenin")
    add_drug(graph, "Broad", genes=("G1", "G2"), repeats=30)
    rows = {r["drug_name"]: r for r in GraphTraversal(graph).multi_hop_drug_to_disease(
        "osteoarthritis", legacy_ranking=legacy
    )}
    for name, backing in (("Curcumin", 2.0), ("Melatonin", 1.5), ("Rapamycin", 1.3),
                          ("Kartogenin", 1.4 if legacy else 1.0)):
        assert rows[name]["rank_score"] == backing
        assert rows[name]["ranking_components"]["backing"] == backing
        assert rows[name]["target_confidence"] == pytest.approx(0.4)
    assert rows["Broad"]["path_count"] == 60
    assert rows["Broad"]["rank_score"] == pytest.approx(14.142135623730951)
    assert rows["Broad"]["ranking_components"]["unique_gene_breadth"] == 2
    assert rows["Broad"]["ranking_components"]["capped_path_count"] == 50


def test_synonym_backing_and_display_ties_are_deterministic(graph):
    add_drug(graph, "curcuminoids", source="drugbank")
    add_drug(graph, "Curcumin", confidence=0.9)
    add_drug(graph, "ALpha", drug_id="a2")
    add_drug(graph, "Alpha", drug_id="a1")
    traversal = GraphTraversal(graph)
    rows = traversal.multi_hop_drug_to_disease("osteoarthritis")
    curcumin = next(r for r in rows if r["canonical_drug"] == "curcumin")
    assert curcumin["ranking_components"]["backing"] == 1.5
    assert curcumin["rank_score"] == pytest.approx(2.121320343559643)
    alpha = next(r for r in rows if r["canonical_drug"] == "alpha")
    assert alpha["drug_name"] == "ALpha"
    assert rows == traversal.multi_hop_drug_to_disease("osteoarthritis")


def test_pathway_lexicographic_rank_is_separate_from_primary(graph):
    add_drug(graph, "Zeta", genes=("BRIDGE",), confidence=0.9)
    add_drug(graph, "Alpha", genes=("BRIDGE",), confidence=0.9)
    add_drug(graph, "Gamma", genes=("BRIDGE",), confidence=0.95)
    add_drug(graph, "Broad", genes=("G2",), confidence=0.1)
    add_pathway(graph, "Shared")
    add_pathway(graph, "Broad1", genes=("G2", "GAP1"))
    add_pathway(graph, "Broad2", genes=("G2", "GAP1"))
    rows = GraphTraversal(graph).multi_hop_pathway_path("osteoarthritis")
    assert [r["drug_name"] for r in rows] == ["Broad", "Gamma", "Alpha", "Zeta"]
    assert [r["rank"] for r in rows] == [1, 2, 3, 4]
    assert all(r["rank_score"] is None for r in rows)
    assert rows[0]["ranking_components"] == {
        "unique_pathway_breadth": 2, "best_path_score": pytest.approx(0.08)
    }
    assert all(r["ranking_family"] == "3hop_secondary" for r in rows)


@pytest.mark.parametrize("seed_entities", [[], [{"name": "G1", "type": "Gene"}]])
def test_graphrag_preserves_production_ranks_and_descriptive_path_scores(graph, seed_entities):
    add_drug(graph, "Broad", genes=("G1", "G2"), confidence=0.1)
    add_drug(graph, "Narrow", fda=True, confidence=0.99)
    add_drug(graph, "Secondary", genes=("BRIDGE",), confidence=0.99)
    add_pathway(graph, "Shared")
    rag = GraphRAG(graph)
    answer = rag.answer("Find drugs for osteoarthritis", {"seed_entities": seed_entities})
    primary = [p for p in answer.paths if p.ranking_family == "2hop_primary"]
    assert [p.path[0]["node"] for p in primary] == ["Broad", "Narrow"]
    assert primary[0].score == pytest.approx(0.08)
    assert primary[0].rank_score == pytest.approx(2.8284271247461903)
    assert answer.raw_results[:2] == rag.traversal.multi_hop_drug_to_disease("osteoarthritis")
    assert "not calibrated" in answer.summary.lower()


def test_gap_wording_is_graph_scoped_and_old_query_remains_supported(graph):
    rag = GraphRAG(graph)
    for query in ("Which OA genes have no known targeting drugs?",
                  "Which OA genes have no recorded targeting edge in current graph?"):
        answer = rag.answer(query)
        assert answer.intent["query_type"] == "druggable_gap"
        rendered = json.dumps([p.path for p in answer.paths]) + answer.summary
        assert "no recorded targeting edge in current graph" in rendered.lower()
        assert "Gene (no drug)" not in rendered
    assert rag.generate_hypotheses()[0]["coverage_status"] == (
        "no recorded targeting edge in current graph"
    )


def test_benchmark_uses_primary_production_order_and_union_only_for_recovery(graph, tmp_path):
    benchmark = load_script("drug_benchmark")
    add_drug(graph, "Kartogenin", genes=("G1", "G2"), confidence=0.1)
    add_drug(graph, "Celecoxib", fda=True, confidence=0.99)
    add_drug(graph, "Resveratrol", genes=("BRIDGE",), confidence=0.99)
    add_drug(graph, "AMOXICILLIN", confidence=0.2)
    add_drug(graph, "Unconnected", genes=())
    add_pathway(graph, "Shared")
    traversal = GraphTraversal(graph)
    primary = traversal.multi_hop_drug_to_disease("osteoarthritis")
    secondary = traversal.multi_hop_pathway_path("osteoarthritis")
    db_path = graph.db_path
    graph.close()
    results = benchmark.run_benchmark(kg_path=db_path, output_dir=tmp_path, read_only=True)
    assert results["primary_ranking"] == primary
    assert results["secondary_ranking"] == secondary
    assert results["recovery_2hop"]["recovered_count"] == 2
    assert results["recovery_union"]["recovered_count"] == 3
    assert results["negative_controls_represented"] == 1
    assert results["total_kg_drugs"] == 5
    assert results["retrieved_unique_drug_candidates"] == 4
    assert results["auroc"] is None
    assert "efficacy" in results["comparison_interpretation"]
    recovered = {r["name"]: r for r in results["recovery_union"]["recovered_drugs"]}
    assert recovered["Resveratrol"]["primary_rank"] is None
    assert recovered["Resveratrol"]["secondary_rank"] is not None
    assert "combined_ranking" not in results
    with (tmp_path / "drug_ranking_2hop.csv").open() as handle:
        exported = list(csv.DictReader(handle))
    assert [r["drug_name"] for r in exported] == [r["drug_name"] for r in primary]
    assert float(exported[0]["rank_score"]) == pytest.approx(2.8284271247461903)
    assert exported[0]["score_version"] == primary[0]["score_version"]
    assert json.loads(exported[0]["ranking_components"])["unique_gene_breadth"] == 2
    with (tmp_path / "drug_ranking_3hop.csv").open() as handle:
        assert all(row["rank_score"] == "" for row in csv.DictReader(handle))


def test_ui_shows_production_rank_and_keeps_results_on_filter_rerun(graph, monkeypatch):
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    from cartikg.ui.pages import drug_repurposing

    add_drug(graph, "Broad", genes=("G1", "G2"), confidence=0.1)
    add_drug(graph, "Narrow", fda=True, confidence=0.99)
    monkeypatch.setattr(drug_repurposing, "get_kuzu_store", lambda: graph)
    monkeypatch.setattr(drug_repurposing, "get_graphrag", lambda **kwargs: GraphRAG(graph))
    drug_repurposing._load_disease_list.clear()

    def render():
        from cartikg.ui.pages.drug_repurposing import render_drug_repurposing
        render_drug_repurposing()

    app = AppTest.from_function(render).run()
    app.checkbox[0].uncheck()
    app.slider[0].set_value(0.0)
    app.button[0].click().run()
    assert not app.exception
    assert app.dataframe[0].value["drug_name"].tolist() == ["Broad", "Narrow"]
    assert app.dataframe[0].value["rank_score"].tolist() == pytest.approx([2.8284271247461903, 1.3])
    app.slider[0].set_value(0.5).run()
    assert app.dataframe[0].value["drug_name"].tolist() == ["Narrow"]
    assert app.dataframe[0].value["rank"].tolist() == [2]
    assert any("no recorded targeting edge in current graph" in m.value for m in app.markdown)
    app.button[1].click().run()
    assert not app.exception
    assert set(app.dataframe[-1].value["Coverage Status"]) == {
        "no recorded targeting edge in current graph"
    }


def test_case_studies_read_only_exports_keep_ranking_families(graph, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    cases = load_script("case_studies")
    add_drug(graph, "Broad", genes=("G1", "G2"), confidence=0.1)
    add_drug(graph, "Narrow", fda=True, confidence=0.99)
    add_drug(graph, "Secondary", genes=("BRIDGE",), confidence=0.9)
    add_pathway(graph, "Shared")
    db_path = graph.db_path
    graph.close()
    results = cases.main(kg_path=db_path, output_dir=tmp_path, read_only=True, use_llm=False)
    assert [r["drug_name"] for r in results["primary_ranking"]] == ["Broad", "Narrow"]
    assert results["secondary_ranking"][0]["drug_name"] == "Secondary"
    assert (tmp_path / "case_studies_results.json").exists()
    assert (tmp_path / "drug_ranking_2hop.csv").exists()
    assert all(h["coverage_status"] == "no recorded targeting edge in current graph"
               for h in results["case_2"]["hypotheses"])


def test_comparison_coverage_never_turns_into_efficacy_auroc(graph):
    benchmark = load_script("drug_benchmark")
    add_drug(graph, "Celecoxib", fda=True)
    for drug in benchmark.NEGATIVE_CONTROLS:
        add_drug(graph, drug)
    results = benchmark.evaluate_rankings(
        GraphTraversal(graph).multi_hop_drug_to_disease("osteoarthritis"), []
    )
    assert results["negative_controls_represented"] == 15
    assert results["auroc"] is None
    assert results["auroc_status"] == "not_estimated"


def test_benchmark_display_alias_collision_keeps_first_production_rank(graph):
    benchmark = load_script("drug_benchmark")
    add_drug(graph, "Ketorolac tromethamine", genes=("G1", "G2"))
    add_drug(graph, "Ketorolac")
    primary = GraphTraversal(graph).multi_hop_drug_to_disease("osteoarthritis")
    results = benchmark.evaluate_rankings(primary, [])
    recovered = results["recovery_2hop"]["recovered_drugs"][0]
    assert recovered["name"] == "Ketorolac"
    assert recovered["primary_rank"] == 1
    assert recovered["primary_rank_score"] == pytest.approx(2.8284271247461903)
    assert results["top_k_primary"][0]["reference_hits"] == 1


def test_read_only_rerun_cannot_mutate_graph_or_default_result_files(graph, tmp_path):
    benchmark = load_script("drug_benchmark")
    add_drug(graph, "Alpha")
    path = graph.db_path
    graph.close()
    raw_results = Path(__file__).parents[1] / "scripts" / "benchmark_results.json"
    before = raw_results.read_bytes()
    result = benchmark.run_benchmark(kg_path=path, read_only=True)
    assert len(result["primary_ranking"]) == 1
    assert raw_results.read_bytes() == before
    assert not list(tmp_path.glob("*.csv"))
    assert not list(tmp_path.glob("*.json"))
    with benchmark.open_benchmark_store(path, read_only=True) as readonly:
        with pytest.raises(RuntimeError, match="(?i)read.only"):
            readonly.conn.execute("CREATE (:Drug {id: 'forbidden'})")


def test_empty_exports_have_same_rank_schema_as_nonempty_exports(graph, tmp_path):
    benchmark = load_script("drug_benchmark")
    add_drug(graph, "Alpha")
    add_pathway(graph, "Shared", genes=("G1", "G2"))
    traversal = GraphTraversal(graph)
    benchmark.write_ranking_exports(
        tmp_path / "full", traversal.multi_hop_drug_to_disease("osteoarthritis"),
        traversal.multi_hop_pathway_path("osteoarthritis"),
    )
    benchmark.write_ranking_exports(tmp_path / "empty", [], [])
    for filename in ("drug_ranking_2hop.csv", "drug_ranking_3hop.csv"):
        with (tmp_path / "full" / filename).open() as full:
            with (tmp_path / "empty" / filename).open() as empty:
                assert next(csv.reader(empty)) == next(csv.reader(full))


def test_llm_synthesis_receives_system_level_ranking_and_gap_constraints(graph):
    from cartikg.llm.base import LLMResponse

    class CapturingLLM:
        def __init__(self):
            self.calls = []

        def is_available(self):
            return True

        def generate(self, system_prompt, user_prompt, **kwargs):
            self.calls.append((system_prompt, user_prompt))
            return LLMResponse(text="{}", model="test", tokens_used=0, cost_usd=0.0)

    add_drug(graph, "Alpha")
    llm = CapturingLLM()
    answer = GraphRAG(graph, llm=llm).answer("Find drugs for osteoarthritis")
    system_prompt, user_prompt = llm.calls[-1]
    assert "no recorded targeting edge in current graph" in system_prompt
    assert "no combined ranking" in system_prompt
    assert "not calibrated" in system_prompt
    assert "2hop_primary" in user_prompt
    assert "rank_score=1.0" in user_prompt
    assert answer.raw_results[0]["rank_score"] == 1.0
