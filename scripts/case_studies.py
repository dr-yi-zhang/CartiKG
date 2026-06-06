#!/usr/bin/env python3
"""Paper case studies for CartiKG.

Run after `cartikg build --full` to generate results for the manuscript.
"""
import sys
from pathlib import Path

# Ensure cartikg is on the path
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


def case_study_1_mmp13():
    """Case Study 1: FDA-approved drugs targeting MMP13."""
    print("=" * 60)
    print("Case Study 1: Drugs Targeting MMP13")
    print("=" * 60)

    store = KuzuStore(kuzu_path())
    llm = get_cloud_backend()
    graphrag = GraphRAG(store=store, llm=llm)

    question = ("What FDA-approved drugs target MMP13 or other matrix metalloproteinases "
                "involved in osteoarthritis cartilage degradation?")

    answer = graphrag.answer(question)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer (LLM synthesized, {answer.tokens_used} tokens, ${answer.cost_usd:.4f}):")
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


def case_study_2_druggable_gaps():
    """Case Study 2: Druggable gap analysis."""
    print("\n" + "=" * 60)
    print("Case Study 2: Druggable Gap Analysis")
    print("=" * 60)

    store = KuzuStore(kuzu_path())
    traversal = store.traversal if hasattr(store, 'traversal') else None
    from cartikg.graph.traversal import GraphTraversal
    traversal = GraphTraversal(store)

    gaps = traversal.find_druggable_gaps("osteoarthritis")
    print(f"\nDruggable gaps found: {len(gaps)}")
    print("\nGenes associated with OA but with no known targeting drugs:")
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


def case_study_3_drug_ranking():
    """Case Study 3: Mechanism-based drug ranking for cartilage anabolism."""
    print("\n" + "=" * 60)
    print("Case Study 3: Drug Repurposing for Cartilage Anabolism")
    print("=" * 60)

    store = KuzuStore(kuzu_path())
    llm = get_cloud_backend()
    graphrag = GraphRAG(store=store, llm=llm)

    question = ("Find drugs that could promote cartilage anabolism or prevent cartilage "
                "degeneration in osteoarthritis. Focus on drugs with known mechanisms "
                "that target chondrocyte biology.")

    answer = graphrag.answer(question)
    print(f"\nQuestion: {question}")
    print(f"\nAnswer (LLM synthesized, {answer.tokens_used} tokens, ${answer.cost_usd:.4f}):")
    print(answer.summary)

    # Also do targeted queries
    print("\n" + "-" * 40)
    print("Targeted query: drugs targeting SOX9")
    q2 = "What drugs target SOX9 or modulate chondrogenesis pathways?"
    a2 = graphrag.answer(q2)
    print(f"\n{a2.summary[:500] if a2.summary else 'No results'}...")


def case_study_4_pathway_analysis():
    """Case Study 4: Pathway-level mechanism analysis."""
    print("\n" + "=" * 60)
    print("Case Study 4: Pathway Mechanism Analysis")
    print("=" * 60)

    store = KuzuStore(kuzu_path())
    from cartikg.graph.traversal import GraphTraversal
    traversal = GraphTraversal(store)

    # Find all pathway paths for OA
    paths = traversal.multi_hop_pathway_path("osteoarthritis")
    print(f"\nPathway-mediated drug-disease paths: {len(paths)}")

    # Group by pathway
    from collections import Counter
    pathway_counts = Counter()
    for p in paths:
        for pw_name in p.get("pathways", []):
            pathway_counts[pw_name] += 1

    print("\nPathways connecting drugs to OA:")
    for pw, count in pathway_counts.most_common(10):
        print(f"  {pw}: {count} paths")


def main():
    if not kuzu_path().exists():
        print("Knowledge graph not found. Run 'cartikg build --demo' or 'cartikg build --full' first.")
        sys.exit(1)

    print("CartiKG — Paper Case Studies")
    print(f"Database: {kuzu_path()}")

    # Show KG stats
    store = KuzuStore(kuzu_path())
    stats = store.stats()
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    print(f"KG: {total_nodes} nodes, {total_edges} edges\n")

    try:
        case_study_1_mmp13()
    except Exception as e:
        print(f"Case study 1 failed: {e}")

    try:
        case_study_2_druggable_gaps()
    except Exception as e:
        print(f"Case study 2 failed: {e}")

    try:
        case_study_3_drug_ranking()
    except Exception as e:
        print(f"Case study 3 failed: {e}")

    try:
        case_study_4_pathway_analysis()
    except Exception as e:
        print(f"Case study 4 failed: {e}")


if __name__ == "__main__":
    main()
