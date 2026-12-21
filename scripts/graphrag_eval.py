#!/usr/bin/env python3
"""GraphRAG retrieval coverage benchmark (not factual answer accuracy).

Evaluates CartiKG's GraphRAG engine against curated benchmark questions
across five query types: drug repurposing, target discovery, mechanism explanation,
pathway analysis, and druggable gap identification.
"""

import sys
import argparse
import csv
import json
import re
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cartikg.graph import KuzuStore
from cartikg.reasoning import GraphRAG
from cartikg.data.paths import kuzu_path
from cartikg.llm.base import MockBackend


def get_cloud_backend():
    """Return the first configured cloud backend, preferring the paper model."""
    for factory in [
        lambda: __import__("cartikg.llm.deepseek_backend", fromlist=["DeepSeekBackend"]).DeepSeekBackend(),
        lambda: __import__("cartikg.llm.anthropic_backend", fromlist=["AnthropicBackend"]).AnthropicBackend(),
        lambda: __import__("cartikg.llm.groq_backend", fromlist=["GroqBackend"]).GroqBackend(),
    ]:
        try:
            backend = factory()
            if backend.is_available():
                return backend
        except Exception:
            continue
    return MockBackend()


@dataclass
class QAItem:
    """A curated benchmark question for evaluation."""
    question: str
    query_type: str  # drug_repurposing, target_discovery, mechanism_explanation, pathway_analysis, druggable_gap
    expected_entities: list[str]  # genes/drugs/pathways that should appear
    expected_pmids: list[str]  # optional literature anchors; not used for scoring
    relevance_criteria: str  # description of what makes a good answer
    difficulty: str  # easy, medium, hard
    expected_core_entities: list[str] = field(default_factory=list)
    question_id: str = ""


# Evaluation question-answer pairs curated from OA domain knowledge
EVAL_QUESTIONS = [
    QAItem(
        question="What drugs target MMP13 for osteoarthritis treatment?",
        query_type="drug_repurposing",
        expected_entities=["MMP13", "Kartogenin", "Doxycycline", "Polydatin"],
        expected_pmids=[],
        relevance_criteria="Should identify drugs with evidence of MMP13 targeting and OA relevance. Kartogenin downregulates MMP13. Doxycycline is a known MMP inhibitor tested in OA trials.",
        difficulty="easy",
    ),
    QAItem(
        question="Which genes are associated with cartilage matrix degradation in OA?",
        query_type="target_discovery",
        expected_entities=["MMP13", "ADAMTS5", "ADAMTS4", "MMP1", "MMP3", "COL2A1", "ACAN"],
        expected_pmids=[],
        relevance_criteria="Should identify key matrix-degrading enzymes (MMP13, ADAMTS4/5) and matrix components (COL2A1, ACAN) involved in OA cartilage degradation.",
        difficulty="easy",
    ),
    QAItem(
        question="What is the role of SOX9 in osteoarthritis?",
        query_type="mechanism_explanation",
        expected_entities=["SOX9", "COL2A1", "ACAN", "chondrogenesis"],
        expected_pmids=[],
        relevance_criteria="Should describe SOX9 as master chondrogenic TF regulating COL2A1 and ACAN, with relevance to cartilage maintenance in OA.",
        difficulty="easy",
    ),
    QAItem(
        question="Find druggable targets in OA that have no known drugs.",
        query_type="druggable_gap",
        expected_entities=["IHH", "DKK1", "LOXL2", "FERMT2", "SOX11"],
        expected_pmids=[],
        relevance_criteria="Should identify genes associated with OA that lack drug-target edges, spanning multiple biological processes. FERMT2 is the HGNC symbol for Kindlin-2.",
        difficulty="medium",
    ),
    QAItem(
        question="Which signaling pathways connect drugs to OA disease genes?",
        query_type="pathway_analysis",
        expected_entities=["ECM organization", "collagen degradation", "TGF-beta", "Wnt"],
        expected_pmids=[],
        relevance_criteria="Should identify pathways that bridge drug targets and OA-associated genes (ECM organization, collagen degradation, senescence pathways).",
        difficulty="medium",
    ),
    QAItem(
        question="How does mTOR signaling relate to osteoarthritis and what drugs target this pathway?",
        query_type="mechanism_explanation",
        expected_entities=["MTOR", "Rapamycin", "autophagy", "FOXO3", "SIRT1"],
        expected_pmids=[],
        relevance_criteria="Should explain mTOR hyperactivation in OA chondrocytes, its role in suppressing autophagy, and rapamycin as a candidate therapeutic.",
        difficulty="medium",
    ),
    QAItem(
        question="What drugs could simultaneously address cartilage matrix synthesis and senescence in OA?",
        query_type="drug_repurposing",
        expected_entities=["Isoginkgetin", "Kartogenin", "Dasatinib", "COL2A1", "SIRT1", "NFKB1"],
        expected_pmids=[],
        relevance_criteria="Should identify drugs targeting both ECM anabolism and senescence/SASP pathways. Isoginkgetin and Kartogenin are key candidates.",
        difficulty="hard",
    ),
    QAItem(
        question="Which OA-associated genes in the WNT pathway lack known drugs?",
        query_type="druggable_gap",
        expected_entities=["DKK1", "FRZB", "SFRP3", "WNT3A", "CTNNB1"],
        expected_pmids=[],
        relevance_criteria="Should identify WNT pathway genes associated with OA that lack drug-target edges.",
        difficulty="medium",
    ),
    QAItem(
        question="What evidence supports IL-1beta as a therapeutic target in OA?",
        query_type="mechanism_explanation",
        expected_entities=["IL1B", "MMP13", "MMP1", "MMP3", "NFKB1", "SOX9"],
        expected_pmids=[],
        relevance_criteria="Should describe IL-1beta's role in activating NF-kB, upregulating MMPs, and suppressing SOX9-mediated matrix synthesis. Should mention Anakinra/IL-1RA.",
        difficulty="medium",
    ),
    QAItem(
        question="Which FDA-approved drugs show evidence for OA repurposing?",
        query_type="drug_repurposing",
        expected_entities=["Rapamycin", "Dasatinib", "Ketorolac", "Doxycycline"],
        expected_pmids=[],
        relevance_criteria="Should identify FDA-approved drugs with OA-relevant evidence paths, including rapamycin (mTOR), dasatinib (senolytic), and doxycycline (MMP inhibitor).",
        difficulty="hard",
    ),
]


def load_consensus_questions(annotation_dir: Path) -> list[QAItem]:
    """Load adjudicated GraphRAG expected entities from dual-annotation CSV files."""
    questions_path = annotation_dir / "graphrag_questions_blinded.csv"
    consensus_path = annotation_dir / "consensus" / "graphrag_expected_entities.csv"

    with questions_path.open(newline="", encoding="utf-8") as f:
        question_rows = {row["question_id"]: row for row in csv.DictReader(f)}

    grouped: dict[str, dict[str, list[str]]] = {
        qid: {"all": [], "core": []}
        for qid in question_rows
    }
    with consensus_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row.get("question_id", "").strip()
            entity = row.get("expected_entity", "").strip()
            if not qid or not entity:
                continue
            importance = row.get("importance", "").strip().lower()
            grouped.setdefault(qid, {"all": [], "core": []})
            grouped[qid]["all"].append(entity)
            if importance == "core":
                grouped[qid]["core"].append(entity)

    questions = []
    for qid in sorted(question_rows):
        row = question_rows[qid]
        questions.append(QAItem(
            question=row["question"],
            query_type=row["query_type"],
            expected_entities=grouped[qid]["all"],
            expected_pmids=[],
            relevance_criteria=row.get("relevance_prompt", ""),
            difficulty=row["difficulty"],
            expected_core_entities=grouped[qid]["core"],
            question_id=qid,
        ))
    return questions


def evaluate_graphrag(
    store: KuzuStore,
    use_llm: bool = False,
    questions: list[QAItem] | None = None,
    benchmark_label: str = "original",
) -> dict:
    """Evaluate GraphRAG answer quality across all test questions."""
    print("=" * 70)
    print("CartiKG GraphRAG Answer Quality Evaluation")
    print("=" * 70)

    # Setup GraphRAG with appropriate backend
    if use_llm:
        llm = get_cloud_backend()
    else:
        llm = MockBackend()
    llm_enabled = llm.is_available()

    graphrag = GraphRAG(store=store, llm=llm)

    stats = store.stats()
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    questions = questions or EVAL_QUESTIONS
    print(f"Graph: {total_nodes} nodes, {total_edges} edges")
    print(f"Benchmark: {benchmark_label}")
    print(f"Test questions: {len(questions)}")
    if llm_enabled:
        print(f"LLM evidence summary: enabled ({llm.model_name})")
    else:
        print("LLM evidence summary: disabled (graph-only)")
    print()

    results = []
    for i, qa in enumerate(questions):
        print(f"Q{i+1:02d} [{qa.difficulty:6s}] [{qa.query_type:20s}] {qa.question[:80]}...")

        start = time.time()
        answer = graphrag.answer(qa.question)
        elapsed = time.time() - start

        # Evaluate answer quality
        metrics = score_answer(answer, qa)

        results.append({
            "question": qa.question,
            "query_type": qa.query_type,
            "difficulty": qa.difficulty,
            "paths_found": len(answer.paths),
            "unprompted_entity_recall": metrics["unprompted_entity_recall"],
            "unprompted_expected": metrics["unprompted_expected"],
            "evidence_pmids": metrics["evidence_pmids"],
            "top_path_score": answer.paths[0].score if answer.paths else 0,
            "entity_recall": metrics["entity_recall"],
            "core_entity_recall": metrics["core_entity_recall"],
            "expected_entities": metrics["expected_entities"],
            "expected_core_entities": metrics["expected_core_entities"],
            "entities_found": metrics["entities_found"],
            "entities_missed": metrics["entities_missed"],
            "core_entities_found": metrics["core_entities_found"],
            "core_entities_missed": metrics["core_entities_missed"],
            "pmids_cited": metrics["pmids_cited"],
            "pmids_from_evidence": metrics["pmids_from_evidence"],
            "pmids_fabricated": metrics["pmids_fabricated"],
            "fabricated_list": metrics["fabricated_list"],
            "has_answer": metrics["has_answer"],
            "answer_quality": metrics["answer_quality"],
            "elapsed_sec": elapsed,
            "tokens_used": answer.tokens_used,
        })

        # Brief per-question result
        fab_warn = f" FAB={metrics['pmids_fabricated']}" if metrics['pmids_fabricated'] > 0 else ""
        status = "PASS" if metrics["entity_recall"] >= 0.5 else "PARTIAL" if metrics["has_answer"] else "FAIL"
        print(f"       {status} | paths={len(answer.paths):2d} | entity_recall={metrics['entity_recall']:.0%} | "
              f"core_recall={metrics['core_entity_recall']:.0%} | "
              f"pmids_cited={metrics['pmids_cited']} (verified={metrics['pmids_from_evidence']}){fab_warn} | {elapsed:.1f}s")

    # Aggregate results
    print("\n" + "=" * 70)
    print("Aggregate Results")
    print("=" * 70)

    entity_recalls = [r["entity_recall"] for r in results]
    core_entity_recalls = [r["core_entity_recall"] for r in results]
    paths_found = [r["paths_found"] for r in results]
    qualities = [r["answer_quality"] for r in results]
    pmids_cited_total = sum(r["pmids_cited"] for r in results)
    pmids_fabricated_total = sum(r["pmids_fabricated"] for r in results)
    pmids_from_evidence_total = sum(r["pmids_from_evidence"] for r in results)
    distinct_pmids = len({p for row in results for p in row["evidence_pmids"]})
    eligible = [r["unprompted_entity_recall"] for r in results if r["unprompted_entity_recall"] is not None]
    unprompted_mean = sum(eligible) / len(eligible) if eligible else None

    mean_entity_recall = sum(entity_recalls) / len(entity_recalls)
    mean_core_entity_recall = sum(core_entity_recalls) / len(core_entity_recalls)
    mean_paths = sum(paths_found) / len(paths_found)
    mean_quality = sum(qualities) / len(qualities)
    pass_count = sum(1 for r in results if r["entity_recall"] >= 0.5)

    print(f"  Mean entity recall:       {mean_entity_recall:.1%}")
    print(f"  Mean core entity recall:  {mean_core_entity_recall:.1%}")
    print(f"  Total PMIDs cited:        {pmids_cited_total}")
    print(f"  Question-PMID pairs:      {pmids_from_evidence_total}")
    print(f"  Distinct evidence PMIDs:  {distinct_pmids}")
    if eligible:
        print(f"  Unprompted entity recall: {unprompted_mean:.1%} (n={len(eligible)})")
    print(f"  PMIDs fabricated:         {pmids_fabricated_total}")
    print(f"  Mean paths per query:     {mean_paths:.1f}")
    print(f"  Mean heuristic score:      {mean_quality:.1f}/5.0")
    print(f"  Queries with >=50% entity recall: {pass_count}/{len(results)}")

    # By difficulty
    print("\n  By difficulty:")
    for diff in ["easy", "medium", "hard"]:
        subset = [r for r in results if r["difficulty"] == diff]
        if subset:
            avg_recall = sum(r["entity_recall"] for r in subset) / len(subset)
            avg_core_recall = sum(r["core_entity_recall"] for r in subset) / len(subset)
            avg_paths = sum(r["paths_found"] for r in subset) / len(subset)
            print(f"    {diff:6s} (n={len(subset)}): entity_recall={avg_recall:.1%}, "
                  f"core_recall={avg_core_recall:.1%}, avg_paths={avg_paths:.1f}")

    # By query type
    print("\n  By query type:")
    for qtype in sorted(set(r["query_type"] for r in results)):
        subset = [r for r in results if r["query_type"] == qtype]
        if subset:
            avg_recall = sum(r["entity_recall"] for r in subset) / len(subset)
            avg_core_recall = sum(r["core_entity_recall"] for r in subset) / len(subset)
            print(f"    {qtype:25s} (n={len(subset)}): entity_recall={avg_recall:.1%}, "
                  f"core_recall={avg_core_recall:.1%}")

    # Summary
    print("\n" + "-" * 40)
    print("Summary Statistics:")
    print(f"  {pass_count}/{len(results)} queries reach >=50% evidence entity coverage (not answer correctness)")
    print(f"  Heuristic score: {mean_quality:.1f}/5.0")
    print(f"  Total PMIDs cited: {pmids_cited_total} | From evidence: {pmids_from_evidence_total} | Fabricated: {pmids_fabricated_total}")
    if pmids_fabricated_total > 0:
        all_fab = []
        for r in results:
            all_fab.extend(r.get("fabricated_list", []))
        print(f"  WARNING: {pmids_fabricated_total} fabricated PMIDs detected: {all_fab}")
    print(f"  Average paths per query: {mean_paths:.1f}")
    print(f"  Average response time: {sum(r['elapsed_sec'] for r in results)/len(results):.2f}s")

    aggregate = {
        "benchmark": benchmark_label,
        "scoring": "path_fields_v2",
        "llm_enabled": llm_enabled,
        "llm_model": llm.model_name if llm_enabled else "graph-only",
        "mean_entity_recall": mean_entity_recall,
        "mean_core_entity_recall": mean_core_entity_recall,
        "mean_unprompted_entity_recall": unprompted_mean,
        "unprompted_question_count": len(eligible),
        "total_pmids_cited": pmids_cited_total,
        "pmids_from_evidence": pmids_from_evidence_total,
        "distinct_evidence_pmids": distinct_pmids,
        "pmids_fabricated": pmids_fabricated_total,
        "mean_paths": mean_paths,
        "mean_quality": mean_quality,
        "pass_at_50": pass_count,
        "total": len(results),
        "total_questions": len(results),
    }
    report = {"aggregate": aggregate, "per_question": results}
    # Keep the submitted v1 snapshot intact.
    out_path = Path(__file__).parent / "graphrag_eval_results_v2.json"
    out_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nDetailed results saved to {out_path}")
    return report


def _contains(entity: str, text: str) -> bool:
    name = " ".join(entity.casefold().split())
    haystack = " ".join(text.casefold().split())
    return bool(name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", haystack))


def _supplied(entity: str, question: str) -> bool:
    # Exclusions only: do not expand synonyms to generate evidence hits.
    aliases = {"osteoarthritis": ("oa",), "il1b": ("il-1beta",)}
    names = (entity, *aliases.get(entity.casefold().strip(), ()))
    return any(_contains(name, question) for name in names)


def score_answer(answer, qa: QAItem) -> dict:
    """Measure literal coverage in path fields, never the question echo or generated prose."""
    if not qa.expected_entities:
        raise ValueError("Entity recall requires at least one expected label")
    fields = []
    pmids_from_paths = set()
    for path in answer.paths:
        for step in path.path:
            fields.extend(str(step.get(k) or "") for k in ("node", "detail"))
        fields.extend((path.evidence_sentences or [])[:2])
        pmids_from_paths.update(str(p) for p in (path.pmids or []) if p)

    def found(entity):
        return any(_contains(entity, field) for field in fields if field)

    entities_found = [e for e in qa.expected_entities if found(e)]
    entities_missed = [e for e in qa.expected_entities if e not in entities_found]
    entity_recall = len(entities_found) / len(qa.expected_entities)
    core_entities = qa.expected_core_entities or qa.expected_entities
    core_entities_found = [e for e in core_entities if found(e)]
    core_entities_missed = [e for e in core_entities if e not in core_entities_found]
    core_entity_recall = len(core_entities_found) / len(core_entities)
    unprompted = [e for e in qa.expected_entities if not _supplied(e, qa.question)]
    unprompted_recall = (sum(e in entities_found for e in unprompted) / len(unprompted)
                         if unprompted else None)

    # PMID citation detection via regex — find all [PMID:XXXXX] patterns in the answer
    cited_pmids = set(re.findall(r'\[PMID:\s*(\d+)\]', answer.summary))
    # Also check for "PMID: not available" / "no specific citation" markers
    has_not_available = bool(re.search(
        r'PMID:\s*(not\s*available|N/A|none)',
        answer.summary, re.IGNORECASE
    ))
    num_cited = len(cited_pmids)

    # Verify cited PMIDs against those actually in evidence paths
    if pmids_from_paths:
        verified_pmids = cited_pmids & pmids_from_paths
        fabricated_pmids = cited_pmids - pmids_from_paths
    else:
        # No PMIDs in any evidence path → all cited PMIDs are suspect
        verified_pmids = set()
        fabricated_pmids = cited_pmids

    num_fabricated = len(fabricated_pmids)

    # Has substantive answer (not empty/error)
    has_answer = len(answer.summary) > 50 and len(answer.paths) > 0

    # Answer quality score (0-5)
    quality = 0
    if has_answer:
        quality += 1  # provides answer
    if entity_recall >= 0.5:
        quality += 1  # covers key entities
    if entity_recall >= 0.75:
        quality += 1  # comprehensive coverage
    if num_cited > 0 and num_fabricated == 0:
        quality += 1  # properly cited with no fabrication
    if len(answer.paths) >= 3:
        quality += 1  # multiple evidence paths

    return {
        "entity_recall": entity_recall,
        "evidence_pmids": sorted(pmids_from_paths),
        "unprompted_expected": unprompted,
        "unprompted_entity_recall": unprompted_recall,
        "pmid_recall": None,  # deprecated — use citation metrics below
        "has_answer": has_answer,
        "answer_quality": quality,
        "expected_entities": qa.expected_entities,
        "expected_core_entities": core_entities,
        "entities_found": entities_found,
        "entities_missed": entities_missed,
        "core_entity_recall": core_entity_recall,
        "core_entities_found": core_entities_found,
        "core_entities_missed": core_entities_missed,
        "pmids_cited": num_cited,
        "pmids_from_evidence": len(pmids_from_paths),
        "pmids_fabricated": num_fabricated,
        "fabricated_list": sorted(fabricated_pmids) if fabricated_pmids else [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate CartiKG GraphRAG answer quality on the curated 10-question benchmark."
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Enable optional evidence-bounded LLM summaries when a cloud backend is configured. "
             "The manuscript main benchmark uses the default graph-only mode.",
    )
    parser.add_argument(
        "--consensus",
        action="store_true",
        help="Use the adjudicated dual-annotation expected-entity benchmark.",
    )
    parser.add_argument(
        "--annotation-dir",
        default=str(Path(__file__).resolve().parents[1] / "benchmarks" / "dual_annotation"),
        help="Directory containing dual-annotation consensus files.",
    )
    args = parser.parse_args()

    store = KuzuStore(kuzu_path())
    if not store.exists():
        print("Knowledge graph not found. Build it first.")
        sys.exit(1)

    if args.consensus:
        questions = load_consensus_questions(Path(args.annotation_dir))
        benchmark_label = "dual-annotation consensus"
    else:
        questions = EVAL_QUESTIONS
        benchmark_label = "original curated expected entities"

    results = evaluate_graphrag(
        store,
        use_llm=args.llm,
        questions=questions,
        benchmark_label=benchmark_label,
    )
