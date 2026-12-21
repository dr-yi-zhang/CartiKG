#!/usr/bin/env python3
"""Paper case studies for CartiKG.

Use --read-only --no-llm with the downloaded graph for offline analysis.
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Ensure cartikg is on the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cartikg.graph.traversal import GAP_COVERAGE_STATUS, GraphTraversal
from cartikg.reasoning import GraphRAG
from cartikg.llm.base import MockBackend
from drug_benchmark import open_benchmark_store, write_ranking_exports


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


def case_study_1_mmp13(store=None, use_llm=True):
    """Case Study 1: FDA-approved drugs targeting MMP13."""
    if store is None:
        with open_benchmark_store() as opened:
            return case_study_1_mmp13(opened, use_llm=use_llm)
    print("=" * 60)
    print("Case Study 1: Drugs Targeting MMP13")
    print("=" * 60)

    llm = get_cloud_backend() if use_llm else MockBackend()
    graphrag = GraphRAG(store=store, llm=llm)

    question = ("What FDA-approved drugs target MMP13 or other matrix metalloproteinases "
                "involved in osteoarthritis cartilage degradation?")

    answer = graphrag.answer(question)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer (LLM={answer.has_llm}, {answer.tokens_used} tokens, ${answer.cost_usd:.4f}):")
    print(answer.summary)
    print(f"\nEvidence paths found: {len(answer.paths)}")
    for i, path in enumerate(answer.paths[:5]):
        path_str = " -> ".join(
            step.get("node", step.get("edge", ""))
            for step in path.path
        )
        print(f"  [{path.score:.3f}] {path_str}")
        if path.pmids:
            print(f"       PMIDs: {', '.join(path.pmids)}")
    return asdict(answer)


def case_study_2_druggable_gaps(store=None):
    """Case Study 2: Genes with no recorded targeting edge in current graph."""
    if store is None:
        with open_benchmark_store() as opened:
            return case_study_2_druggable_gaps(opened)
    print("\n" + "=" * 60)
    print("Case Study 2: Graph Coverage-Gap Analysis")
    print("=" * 60)

    traversal = GraphTraversal(store)

    gaps = traversal.find_druggable_gaps("osteoarthritis")
    print(f"\nGraph coverage gaps found: {len(gaps)}")
    print(f"\nGenes associated with OA with {GAP_COVERAGE_STATUS}:")
    print("-" * 92)
    print(f"{'Gene':12s} {'OA edges':>8s} {'PPI':>6s} {'Evidence':45s} {'PMID':12s}")
    print("-" * 92)
    for gap in gaps[:20]:
        symbol = gap.get("symbol", "?")
        oa_edges = gap.get("disease_edge_count", 0)
        ppi_degree = gap.get("ppi_degree", 0)
        evidence = (gap.get("evidence", "") or "")[:45]
        pmid = gap.get("pmid", "") or ""
        print(f"{symbol:12s} {oa_edges:>8d} {ppi_degree:>6d} {evidence:45s} {pmid:12s}")

    # Generate hypotheses
    graphrag = GraphRAG(store=store)
    hypotheses = graphrag.generate_hypotheses("osteoarthritis")
    print(f"\nGenerated {len(hypotheses)} therapeutic hypotheses:")
    for h in hypotheses[:10]:
        print(f"  {h['gene_symbol']}: {h['strategy']}")
    return {"gaps": gaps, "hypotheses": hypotheses, "coverage_status": GAP_COVERAGE_STATUS}


def case_study_3_drug_ranking(store=None, use_llm=True):
    """Case Study 3: Mechanism-based drug ranking for cartilage anabolism."""
    if store is None:
        with open_benchmark_store() as opened:
            return case_study_3_drug_ranking(opened, use_llm=use_llm)
    print("\n" + "=" * 60)
    print("Case Study 3: Drug Repurposing for Cartilage Anabolism")
    print("=" * 60)

    llm = get_cloud_backend() if use_llm else MockBackend()
    graphrag = GraphRAG(store=store, llm=llm)

    question = ("Find drugs that could promote cartilage anabolism or prevent cartilage "
                "degeneration in osteoarthritis. Focus on drugs with known mechanisms "
                "that target chondrocyte biology.")

    answer = graphrag.answer(question)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer (LLM={answer.has_llm}, {answer.tokens_used} tokens, ${answer.cost_usd:.4f}):")
    print(answer.summary)

    # Also do targeted queries
    print("\n" + "-" * 40)
    print("Targeted query: drugs targeting SOX9")
    q2 = "What drugs target SOX9 or modulate chondrogenesis pathways?"
    a2 = graphrag.answer(q2)
    print(f"\n{a2.summary[:500] if a2.summary else 'No results'}...")
    return {"answer": asdict(answer), "targeted_answer": asdict(a2)}


def case_study_4_pathway_analysis(store=None):
    """Case Study 4: Pathway-level mechanism analysis."""
    if store is None:
        with open_benchmark_store() as opened:
            return case_study_4_pathway_analysis(opened)
    print("\n" + "=" * 60)
    print("Case Study 4: Pathway Mechanism Analysis")
    print("=" * 60)

    traversal = GraphTraversal(store)

    # Find all pathway paths for OA
    paths = traversal.multi_hop_pathway_path("osteoarthritis")
    print(f"\nSecondary pathway candidates: {len(paths)}")
    print("Order: unique pathway breadth, then best descriptive path score, then canonical drug.")

    # Group by pathway
    from collections import Counter
    pathway_counts = Counter()
    for p in paths:
        for pw_name in p.get("pathways", []):
            pathway_counts[pw_name] += 1

    print("\nPathways connecting drugs to OA:")
    for pw, count in pathway_counts.most_common(10):
        print(f"  {pw}: {count} drug candidates")
    return {"secondary_ranking": paths, "pathway_drug_counts": dict(pathway_counts)}


def main(kg_path=None, output_dir=None, read_only=False, use_llm=True):
    """Run case studies; explicit output directories keep historical artifacts intact."""
    with open_benchmark_store(kg_path, read_only) as store:
        print("CartiKG - Paper Case Studies")
        print(f"Database: {store.db_path}")
        stats = store.stats()
        total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
        total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
        print(f"KG: {total_nodes} nodes, {total_edges} edges\n")
        results = {"schema_version": "cartikg_ranking_v1", "kg_path": str(store.db_path)}
        for key, run in (
            ("case_1", lambda: case_study_1_mmp13(store, use_llm)),
            ("case_2", lambda: case_study_2_druggable_gaps(store)),
            ("case_3", lambda: case_study_3_drug_ranking(store, use_llm)),
            ("case_4", lambda: case_study_4_pathway_analysis(store)),
        ):
            try:
                results[key] = run()
            except Exception as exc:
                results[key] = {"error": str(exc)}
                print(f"{key} failed: {exc}")
        traversal = GraphTraversal(store)
        results["primary_ranking"] = traversal.multi_hop_drug_to_disease("osteoarthritis")
        results["secondary_ranking"] = traversal.multi_hop_pathway_path("osteoarthritis")
        results["ranking_interpretation"] = "Separate within-family rankings; no combined ranking."
        if output_dir is not None:
            write_ranking_exports(output_dir, results["primary_ranking"], results["secondary_ranking"])
            out_path = Path(output_dir) / "case_studies_results.json"
            with out_path.open("w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg-path", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Explicit rerun directory; omitted means no files written")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--no-llm", dest="use_llm", action="store_false")
    main(**vars(parser.parse_args()))
