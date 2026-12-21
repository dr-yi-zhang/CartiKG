"""A question or a generated assertion is not retrieved evidence."""
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from graphrag_eval import QAItem, score_answer


def score(question, expected, *steps, evidence=(), summary=""):
    qa = QAItem(question, "test", expected, [], "", "easy")
    paths = [SimpleNamespace(path=list(steps), evidence_sentences=evidence, pmids=["12345"])] if steps else []
    answer = SimpleNamespace(summary=summary, paths=paths)
    return score_answer(answer, qa)


def test_empty_paths_and_echo_are_not_hits():
    row = score("What is MMP13?", ["MMP13", "Drug"], summary="# Results for: What is MMP13?\nDrug")
    assert row["entity_recall"] == row["core_entity_recall"] == 0
    assert row["unprompted_entity_recall"] == 0
    assert not row["has_answer"]


def test_fields_do_not_cross_boundaries_or_credit_summary():
    row = score("Study OA", ["COMP", "SOX9", "A B", "MMP13", "IL6", "mTOR"],
                {"node": "COMPLETE", "detail":"A"}, {"node":"B"},
                evidence=["MMP13 and SOX9.", "Some mtor.", "IL6"], summary="COMP IL6 A B")
    assert row["entities_found"] == ["SOX9", "MMP13", "mTOR"]
    assert row["entity_recall"] == 0.5


def test_supplied_labels_not_counted_as_new():
    row = score("Which drugs for OA targeting IL-1beta?", ["Osteoarthritis", "IL1B", "Aspirin"],
                {"node":"IL1B", "detail":"Osteoarthritis"})
    assert row["entity_recall"] == 2 / 3
    assert row["unprompted_entity_recall"] == 0
    assert row["unprompted_expected"] == ["Aspirin"]
    assert score("Explain OA", ["Osteoarthritis"], {"node":"OA"})["unprompted_entity_recall"] is None
