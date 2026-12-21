"""Target-step provenance: fail closed and keep retrieval and citations separate."""
import csv
import hashlib
from importlib.resources import files
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from cartikg.cli.main import cli
from cartikg.graph import GraphTraversal, target_evidence as sources
from cartikg.llm.base import LLMResponse
from cartikg.reasoning import GraphRAG


def test_public_index_inventory():
    root = files("cartikg.data")
    meta = json.loads(root.joinpath("target_sources_v1.json").read_text(encoding="utf-8"))
    data = root.joinpath(sources.INDEX_NAME).read_bytes()
    assert meta["release_sha256"] == sources.RELEASE
    assert hashlib.sha256(data).hexdigest() == meta["index_sha256"]
    reader = csv.DictReader(data.decode("ascii").splitlines())
    assert tuple(reader.fieldnames) == sources.COLUMNS
    rows = list(reader)
    assert len({r["target_offset"] for r in rows}) == len(rows) == meta["links"] == 1579
    assert len({r["pmid"] for r in rows}) == meta["pmids"] == 805
    for row in rows:
        assert all(row[k].isdigit() for k in sources.COLUMNS[:4])
        assert int(row["start"]) < int(row["end"])
        for key in sources.COLUMNS[4:]:
            assert len(bytes.fromhex(row[key])) == 32


@pytest.fixture
def sample(monkeypatch, tmp_path):
    # Deliberately identical names and different graph keys.
    targets = [
        [0, "d", "g", "binds", 0.9, "literature_extraction", "A", "X"],
        [1, "d2", "g", "binds", 0.9, "literature_extraction", "A", "X"],
        [2, "d", "g2", "inhibits", 0.8, "drugbank", "A", "Y"],
    ]
    article = "Alpha: \u03b2-test. End."
    passage = article[7:14]
    csv_file = tmp_path / sources.INDEX_NAME
    with csv_file.open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(sources.COLUMNS)
        writer.writerow([0, 123, 7, 14, sources.text_hash(article), sources.text_hash(passage)])
    meta = dict(format=1, release_sha256=sources.RELEASE, links=1,
                target_table_sha256=sources.table_hash(targets),
                index_sha256=hashlib.sha256(csv_file.read_bytes()).hexdigest())
    (tmp_path / "target_sources_v1.json").write_text(json.dumps(meta), encoding="ascii")
    monkeypatch.setattr(sources, "files", lambda name: tmp_path)
    data = SimpleNamespace(targets=targets, articles=[["123", article]], csv=csv_file)

    def execute(query, params=None):
        if query == sources.TABLE_QUERY:
            return SimpleNamespace(get_all=lambda: data.targets)
        assert params == {"ids": ["123"]}
        return SimpleNamespace(get_all=lambda: data.articles)

    data.conn = SimpleNamespace(execute=execute)
    return data


def test_target_links_require_exact_edge_and_both_hashes(sample):
    traversal = GraphTraversal(sample)
    rows = traversal.target_evidence()
    assert [r["status"] for r in rows] == ["local_excerpt", "not_recovered", "other_source"]
    assert rows[0]["target_excerpt"] == "\u03b2-test."
    assert rows[0]["target_url"] == "https://pubmed.ncbi.nlm.nih.gov/123/"
    assert traversal.target_evidence(drug_id="d2", pmid="123") == []
    assert traversal.target_evidence(gene_id="g", offsets=[1]) == [rows[1]]
    assert traversal.target_evidence(pmid=123) == [rows[0]]
    for articles in [[["123", sample.articles[0][1] + "!"]], []]:
        sample.articles = articles
        row, = traversal.target_evidence(pmid="123")
        assert row["status"] == "pmid_only" and not row["target_excerpt"]
    assert sources._excerpt(dict(abstract_sha256=sources.text_hash("abc"), start=0,
                                 end=1, excerpt_sha256=sources.text_hash("b")), "abc") == ""


def test_wrong_graph_or_corrupt_index_suppresses_citations(sample):
    sample.targets[1][2] = "other gene"
    rows = GraphTraversal(sample).target_evidence()
    assert rows[0]["status"] == "incompatible_graph"
    assert not any(r["target_pmid"] for r in rows)
    sample.targets[1][2] = "g"
    sample.csv.write_bytes(b"corrupt")
    rows = GraphTraversal(sample).target_evidence()
    assert rows[0]["status"] == "index_unavailable"
    assert not any(r["target_pmid"] for r in rows)


def test_overlay_is_not_a_disease_citation_or_a_generation_input(sample):
    target = GraphTraversal(sample).target_evidence(pmid="123")
    graph = {"drug_disease_paths": [dict(drug_name="A", rank=1, gene_symbols=["X"],
             target_evidence=target, evidence_pmids=["456"], evidence_sentences=["Association."])]}
    llm = Mock()
    llm.generate.return_value = LLMResponse(text="OK", model="mock", tokens_used=1, cost_usd=0)
    engine = GraphRAG(sample, llm=llm)
    paths = engine._build_evidence_paths(graph, [], {})
    assert paths[0].target_evidence == target
    assert paths[0].pmids == ["456"]
    assert paths[0].evidence_sentences == ["Association."]
    engine._llm_synthesize("Question", paths, {})
    prompt = llm.generate.call_args.kwargs["user_prompt"]
    assert "PMID:456" in prompt and "gene-disease step only" in prompt
    assert "PMID:123" not in prompt and target[0]["target_excerpt"] not in prompt


def test_cli_json_and_filters(sample, monkeypatch):
    from unittest.mock import MagicMock

    store = MagicMock()
    store.exists.return_value = True
    store.conn = sample.conn
    mock_store = Mock(return_value=store)
    monkeypatch.setattr("cartikg.graph.KuzuStore", mock_store)
    runner = CliRunner()
    assert runner.invoke(cli, ["evidence"]).exit_code == 2
    assert runner.invoke(cli, ["evidence", "--pmid", "abc"]).exit_code == 2
    result = runner.invoke(cli, ["evidence", "--gene", "x", "--pmid", "123", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == GraphTraversal(sample).target_evidence(pmid="123")
    assert mock_store.call_args.kwargs["read_only"] is True
