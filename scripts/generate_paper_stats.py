#!/usr/bin/env python3
"""Generate paper-ready statistics and tables from the CartiKG knowledge graph."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cartikg.graph import KuzuStore
from cartikg.data.paths import kuzu_path


def main():
    store = KuzuStore(kuzu_path())
    if not store.exists():
        print("KG not found. Run cartikg build --full first.")
        sys.exit(1)

    stats = store.stats()

    # Entity counts
    entities = [(k.replace("node_", ""), v) for k, v in stats.items() if k.startswith("node_")]
    entities.sort(key=lambda x: x[1], reverse=True)

    # Edge counts
    edges = [(k.replace("edge_", ""), v) for k, v in stats.items() if k.startswith("edge_")]
    edges.sort(key=lambda x: x[1], reverse=True)

    total_nodes = sum(v for _, v in entities)
    total_edges = sum(v for _, v in edges)

    print("=" * 60)
    print("CARTIKG KNOWLEDGE GRAPH STATISTICS")
    print("=" * 60)
    print(f"\nTotal Entities:     {total_nodes:,}")
    print(f"Total Relationships: {total_edges:,}")
    print(f"Entity Types:       {len(entities)}")
    print(f"Edge Types:         {len(edges)}")

    print("\n--- Entities ---")
    for name, count in entities:
        bar = "█" * min(count, 50)
        print(f"  {name:20s} {count:>8,}  {bar}")

    print("\n--- Relationships ---")
    for name, count in edges:
        bar = "█" * min(count, 50)
        print(f"  {name:35s} {count:>8,}  {bar}")

    # Top genes by disease associations
    print("\n--- Top Genes by Disease Associations ---")
    try:
        result = store.conn.execute("""
            MATCH (g:Gene)-[e:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
            RETURN g.symbol, d.name, e.confidence, e.evidence_pmid
            ORDER BY e.confidence DESC
            LIMIT 30
        """)
        while result.has_next():
            r = result.get_next()
            symbol, disease, conf, pmid = r[0], r[1], r[2], r[3]
            pmid_str = f"PMID:{pmid}" if pmid else ""
            print(f"  {symbol:12s} -> {disease:30s}  conf={conf:.2f}  {pmid_str}")
    except Exception as e:
        print(f"  Skipped: {e}")

    # Top drugs by targets
    print("\n--- Top Drugs by Number of Gene Targets ---")
    try:
        result = store.conn.execute("""
            MATCH (d:Drug)-[e:DRUG_TARGETS_GENE]->(g:Gene)
            RETURN d.name, count(g) AS n_targets, d.fda_approved
            ORDER BY n_targets DESC
            LIMIT 20
        """)
        while result.has_next():
            r = result.get_next()
            name, n, fda = r[0], r[1], r[2]
            fda_str = "FDA" if fda else ""
            print(f"  {name:30s} {n:>5} targets  {fda_str}")
    except Exception as e:
        print(f"  Skipped: {e}")

    # Pathway connectivity
    print("\n--- Top Pathways by Gene Participation ---")
    try:
        result = store.conn.execute("""
            MATCH (g:Gene)-[e:GENE_PARTICIPATES_IN_PATHWAY]->(p:Pathway)
            RETURN p.name, count(g) AS n_genes
            ORDER BY n_genes DESC
            LIMIT 15
        """)
        while result.has_next():
            r = result.get_next()
            name, n = r[0], r[1]
            print(f"  {name:50s} {n:>5} genes")
    except Exception as e:
        print(f"  Skipped: {e}")

    # Druggable gaps
    print("\n--- Druggable Gaps (OA genes without known drugs) ---")
    try:
        from cartikg.graph.traversal import GraphTraversal
        traversal = GraphTraversal(store)
        gaps = traversal.find_druggable_gaps("osteoarthritis")
        print(f"  Found {len(gaps)} druggable gaps")
        for gap in gaps[:15]:
            print(f"  {gap.get('symbol', '?'):12s}  "
                  f"OA_edges={gap.get('disease_edge_count', 0):>2}  "
                  f"PPI={gap.get('ppi_degree', 0):>3}  "
                  f"PMID:{gap.get('pmid', 'N/A')}")
    except Exception as e:
        print(f"  Skipped: {e}")

    print("\n" + "=" * 60)
    print("Done. Use these numbers for the manuscript Results section.")


if __name__ == "__main__":
    main()
