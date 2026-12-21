#!/usr/bin/env python3
"""Descriptive reference-set recovery using canonical production rankings.

Two-hop rankings are primary; pathway rankings are secondary. Their union is
used only for recovery. Reference membership and comparison-drug retrieval
are not efficacy labels, and missing graph paths are not negative outcomes.
"""

import argparse
import csv
import sys
import json
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cartikg.graph import KuzuStore
from cartikg.graph.gene_normalize import normalize_gene_symbol
from cartikg.graph.traversal import (
    GraphTraversal, RANKING_EXPORT_COLUMNS, _drug_group_key, _is_valid_gene_symbol,
    ranking_export_rows,
)
from cartikg.data.paths import kuzu_path

# Historical OA reference set: heterogeneous treatments and investigational compounds.
# Kept for recovery reproducibility, not used as verified efficacy ground truth.
KNOWN_OA_DRUGS = {
    # FDA-approved OA treatments
    "Ketorolac": {"category": "NSAID (approved)", "targets": ["PTGS2"], "evidence": "FDA-approved for OA pain, COX-2 inhibition [PMID:39665162]"},
    "Celecoxib": {"category": "COX-2 selective (approved)", "targets": ["PTGS2"], "evidence": "FDA-approved COX-2 inhibitor for OA"},
    "Diclofenac": {"category": "NSAID (approved)", "targets": ["PTGS2"], "evidence": "First-line OA pharmacotherapy per ACR guidelines"},
    "Naproxen": {"category": "NSAID (approved)", "targets": ["PTGS2", "PTGS1"], "evidence": "First-line OA pharmacotherapy per ACR guidelines"},
    # Disease-modifying candidates (advanced trials)
    "Lorecivivint": {"category": "DMOAD candidate (Phase 2/3)", "targets": ["CLK2", "DYRK1A"], "evidence": "Wnt pathway modulator; Phase 3 trials for knee OA"},
    "Sprifermin": {"category": "DMOAD candidate (Phase 2)", "targets": ["FGFR3"], "evidence": "Recombinant FGF18; increased cartilage thickness on MRI in Phase 2"},
    "Tanezumab": {"category": "Anti-NGF (Phase 3)", "targets": ["NGF"], "evidence": "Anti-NGF mAb; significant pain reduction but safety concerns"},
    "Lutikizumab": {"category": "Anti-IL-1 biologic (Phase 2)", "targets": ["IL1A", "IL1B"], "evidence": "Dual-variable-domain immunoglobulin targeting IL-1alpha and IL-1beta in inflammatory OA trials"},

    # Known chondroprotective / experimental
    "Kartogenin": {"category": "Experimental chondrogenic", "targets": ["CBFB"], "evidence": "SOX9 activator; chondroprotective in animal models [PMID:34997700]"},
    "Doxycycline": {"category": "MMP inhibitor (clinical trial)", "targets": ["MMP1", "MMP3", "MMP13"], "evidence": "Reduced JSN in 30-month RCT [PMID:16157892]"},
    "Rapamycin": {"category": "mTOR inhibitor (preclinical)", "targets": ["MTOR"], "evidence": "Chondroprotective via autophagy restoration in mouse OA [PMID:31738394]"},
    "Melatonin": {"category": "Antioxidant (preclinical)", "targets": ["MTNR1A"], "evidence": "Chondroprotective via NF-kB/MMP13 suppression [PMID:31915516]"},
    "Isoginkgetin": {"category": "Biflavonoid (preclinical)", "targets": ["NFKB1"], "evidence": "SASP suppression + ECM synthesis promotion [PMID:40545529]"},
    "Polydatin": {"category": "Natural compound (preclinical)", "targets": ["NFKB1"], "evidence": "Resveratrol glucoside, chondroprotective [PMID:40505483]"},
    "Resveratrol": {"category": "Natural compound (preclinical)", "targets": ["SIRT1"], "evidence": "SIRT1 activator, chondroprotective in preclinical models"},
    "Dasatinib": {"category": "Senolytic (FDA-approved for cancer)", "targets": ["BCR", "ABL1"], "evidence": "Senolytic; +Quercetin reduces SASP in OA models [PMID:34921643]"},

    # Intra-articular therapies
    "Triamcinolone": {"category": "Corticosteroid (approved)", "targets": ["NR3C1"], "evidence": "IA corticosteroid for OA flares per guidelines"},
    "Hyaluronic acid": {"category": "Viscosupplementation (approved)", "targets": ["CD44"], "evidence": "Intra-articular viscosupplementation for knee OA"},
    "Avocado soybean unsaponifiables": {"category": "Nutraceutical (symptomatic slow-acting)", "targets": [], "evidence": "Nutraceutical combination with clinical OA literature but no single structured drug-target node"},
}

# Historical comparison list; name retained for compatibility, not validated
# negative efficacy controls. Missing paths indicate graph coverage only.
NEGATIVE_CONTROLS = [
    "Amoxicillin", "Omeprazole",
    "Lisinopril", "Metoprolol", "Levothyroxine", "Warfarin",
    "Albuterol", "Furosemide", "Sertraline",
    "Hydrochlorothiazide", "Amlodipine", "Losartan",
    "Clopidogrel", "Pantoprazole", "Montelukast",
]

# Drug name normalization: maps benchmark drug names to KG drug name substrings
KG_DRUG_NAME_MAP = {
    "Ketorolac": ["ketorolac", "torolac"],
    "Diclofenac": ["diclofenac"],
    "Lorecivivint": ["lorecivivint"],
    "Sprifermin": ["sprifermin"],
    "Lutikizumab": ["lutikizumab", "abT-981", "abt-981"],
    "Doxycycline": ["doxycycline"],
    "Isoginkgetin": ["isoginkgetin"],
    "Triamcinolone": ["triamcinolone"],
    "Hyaluronic acid": ["hyaluronic"],
    "Avocado soybean unsaponifiables": [
        "avocado soybean unsaponifiables",
        "avocado/soybean unsaponifiables",
        "asu",
    ],
}


def resolve_kg_drug_name(benchmark_name: str, all_kg_drugs: list[str]) -> str | None:
    """Resolve a benchmark drug name to the matching KG drug name."""
    # Direct match (case-insensitive)
    all_kg_drugs = sorted(all_kg_drugs, key=lambda name: (_drug_group_key(name), name))
    for kg_name in all_kg_drugs:
        if _drug_group_key(kg_name) == _drug_group_key(benchmark_name):
            return kg_name
    # Substring mapping
    if benchmark_name in KG_DRUG_NAME_MAP:
        for pattern in KG_DRUG_NAME_MAP[benchmark_name]:
            for kg_name in all_kg_drugs:
                if pattern.lower() in kg_name.lower():
                    return kg_name
    return None


@contextmanager
def open_benchmark_store(kg_path=None, read_only=False):
    """Open an existing graph for a rerun, optionally enforcing Kuzu read-only mode."""
    store = KuzuStore(Path(kg_path) if kg_path is not None else kuzu_path(), read_only=read_only)
    if not store.exists():
        raise FileNotFoundError(f"Knowledge graph not found: {store.db_path}")
    try:
        yield store
    finally:
        store.close()


def write_ranking_exports(output_dir, primary, secondary):
    """Export separately ranked families with the same columns used by the UI."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("drug_ranking_2hop.csv", primary), ("drug_ranking_3hop.csv", secondary)):
        flattened = ranking_export_rows(rows)
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=RANKING_EXPORT_COLUMNS)
            writer.writeheader()
            writer.writerows(flattened)


def evaluate_rankings(primary, secondary, *, total_kg_drug_nodes=None):
    """Measure recovery without changing traversal order or combining score scales."""
    primary_by_name = {}
    secondary_by_name = {}
    # Display aliases can collide even when traversal grouping keys differ.
    # Retain the first (best production-ranked) match, never the last record.
    for row in primary:
        primary_by_name.setdefault(row["drug_name"], row)
    for row in secondary:
        secondary_by_name.setdefault(row["drug_name"], row)
    recovered = []
    not_recovered = []
    for name, info in KNOWN_OA_DRUGS.items():
        primary_name = resolve_kg_drug_name(name, list(primary_by_name))
        secondary_name = resolve_kg_drug_name(name, list(secondary_by_name))
        p = primary_by_name.get(primary_name, {})
        s = secondary_by_name.get(secondary_name, {})
        if not p and not s:
            not_recovered.append(name)
            continue
        recovered.append({
            "name": name, "category": info["category"],
            "matched_as": primary_name or secondary_name,
            "primary_rank": p.get("rank"), "secondary_rank": s.get("rank"),
            "primary_canonical_drug": p.get("canonical_drug"),
            "secondary_canonical_drug": s.get("canonical_drug"),
            "primary_rank_score": p.get("rank_score"),
            "primary_score_version": p.get("score_version"),
            "secondary_score_version": s.get("score_version"),
        })

    def recovery(rows):
        found = {r["name"] for r in rows}
        return {
            "recovered_count": len(rows), "total_known_drugs": len(KNOWN_OA_DRUGS),
            "recovery_rate": len(rows) / len(KNOWN_OA_DRUGS),
            "recovered_drugs": rows,
            "not_recovered": [name for name in KNOWN_OA_DRUGS if name not in found],
        }

    primary_recovered = [r for r in recovered if r["primary_rank"] is not None]
    secondary_recovered = [r for r in recovered if r["secondary_rank"] is not None]
    comparison_rows = []
    for name in NEGATIVE_CONTROLS:
        match = resolve_kg_drug_name(name, list(primary_by_name))
        comparison_rows.append({
            "name": name, "matched_as": match,
            "primary_rank": primary_by_name[match]["rank"] if match else None,
            "rank_score": primary_by_name[match]["rank_score"] if match else None,
        })
    pos_scores = [r["primary_rank_score"] for r in primary_recovered]
    neg_scores = [r["rank_score"] for r in comparison_rows if r["rank_score"] is not None]
    pos_mean = sum(pos_scores) / len(pos_scores) if pos_scores else None
    neg_mean = sum(neg_scores) / len(neg_scores) if neg_scores else None
    matched_primary = {
        r["primary_canonical_drug"] for r in primary_recovered
    }
    top_k = []
    for k in (5, 10, 20, 50, 100):
        candidates = primary[:k]
        hits = sum(r["canonical_drug"] in matched_primary for r in candidates)
        top_k.append({
            "k": k, "retrieved_count": len(candidates), "reference_hits": hits,
            "reference_set_fraction": hits / len(candidates) if candidates else None,
        })
    return {
        "schema_version": "cartikg_ranking_v1",
        "primary_ranking": primary,
        "secondary_ranking": secondary,
        "ranking_interpretation": "Separate within-family rankings; no combined ranking.",
        "recovery_2hop": recovery(primary_recovered),
        "recovery_3hop": recovery(secondary_recovered),
        "recovery_union": recovery(recovered),
        # Compatibility fields describe union recovery, never a union rank.
        "recovery_rate": len(recovered) / len(KNOWN_OA_DRUGS),
        "recovered_count": len(recovered),
        "total_known_drugs": len(KNOWN_OA_DRUGS),
        "not_recovered": not_recovered,
        "recovered_drugs": [(r["name"], r["primary_rank_score"], r["category"]) for r in recovered],
        "positive_score_count": len(pos_scores), "positive_mean_score": pos_mean,
        "negative_controls_total": len(NEGATIVE_CONTROLS),
        "negative_controls_represented": len(neg_scores),
        "negative_control_coverage": len(neg_scores) / len(NEGATIVE_CONTROLS),
        "negative_mean_score": neg_mean,
        "descriptive_mean_score_ratio": pos_mean / neg_mean if pos_mean is not None and neg_mean not in (None, 0) else None,
        "comparison_drugs": comparison_rows,
        "comparison_interpretation": (
            "Primary 2-hop graph retrieval only. Historical comparison drugs are not validated "
            "negative efficacy labels; absent paths are missing graph coverage, not evidence of "
            "inefficacy. Reference recovery is not clinical efficacy or predictive validation."
        ),
        "auroc": None, "auroc_status": "not_estimated",
        "auroc_reason": "Reference/comparison membership is not validated efficacy ground truth.",
        "top_k_primary": top_k,
        "primary_mean_reference_rank": sum(r["primary_rank"] for r in primary_recovered) / len(primary_recovered) if primary_recovered else None,
        "total_kg_drugs": total_kg_drug_nodes,
        "total_kg_drugs_definition": "Drug node rows in the complete selected graph, before name grouping",
        "retrieved_unique_drug_candidates": len({r["canonical_drug"] for r in primary + secondary}),
    }


def run_benchmark(kg_path=None, output_dir=None, read_only=False, legacy_ranking=False):
    """Run on an existing graph; write only when an output directory is explicit."""
    with open_benchmark_store(kg_path, read_only) as store:
        return _run_benchmark(store, output_dir, legacy_ranking)


def _run_benchmark(store, output_dir, legacy_ranking):
    print("=" * 70)
    print("CartiKG Drug Repurposing Benchmark")
    print("=" * 70)

    traversal = GraphTraversal(store)

    # Get all drug-disease paths for OA
    print(f"\nDatabase: {store.db_path}")
    stats = store.stats()
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    print(f"Graph: {total_nodes} nodes, {total_edges} edges")

    # --- Benchmark 1: Known OA drug recovery rate ---
    print("\n" + "-" * 40)
    print("OA Reference-Set Recovery (not efficacy validation)")
    print("-" * 40)

    drug_disease_paths = traversal.multi_hop_drug_to_disease(
        "osteoarthritis", legacy_ranking=legacy_ranking
    )
    pathway_paths = traversal.multi_hop_pathway_path("osteoarthritis")

    results = evaluate_rankings(drug_disease_paths, pathway_paths,
                                total_kg_drug_nodes=stats["node_Drug"])
    results["kg_path"] = str(store.db_path)
    results["legacy_ranking"] = legacy_ranking
    for family in ("2hop", "3hop", "union"):
        recovery = results[f"recovery_{family}"]
        print(f"  {family} reference recovery: {recovery['recovered_count']}/"
              f"{recovery['total_known_drugs']} ({recovery['recovery_rate']:.1%})")
    print("\nPrimary 2-hop reference ranks:")
    for rec in sorted(results["recovery_2hop"]["recovered_drugs"], key=lambda r: r["primary_rank"]):
        print(f"  {rec['primary_rank']:4d}. {rec['name']}: {rec['primary_rank_score']:.6f}")
    print("\nSecondary pathway reference ranks (separate lexicographic ranking):")
    for rec in sorted(results["recovery_3hop"]["recovered_drugs"], key=lambda r: r["secondary_rank"]):
        print(f"  {rec['secondary_rank']:4d}. {rec['name']}")
    print(f"\n{results['comparison_interpretation']}")
    print(f"  Comparison-drug primary coverage: {results['negative_controls_represented']}/"
          f"{results['negative_controls_total']}")
    print(f"  AUROC not estimated: {results['auroc_reason']}")
    for metric in results["top_k_primary"]:
        print(f"  Primary top-{metric['k']}: {metric['reference_hits']} reference hits "
              f"among {metric['retrieved_count']} retrieved candidates")

    # Historical expected-gap set: descriptive graph coverage, not efficacy validation.
    print("\n" + "-" * 40)
    print("Graph Coverage: No Recorded Targeting Edge in Current Graph")
    print("-" * 40)

    # Historical expectations are graph-snapshot-specific, not evidence that no drugs exist.
    literature_targets = {
        # Genes expected to have no recorded targeting edge in current graph
        "LOXL2": {"expect_gap": True, "evidence": "Collagen crosslinking enzyme; upregulated in OA, regulates matrix stiffness"},
        "FERMT2": {"expect_gap": True, "evidence": "Kindlin-2; chondroprotective via integrin signaling; loss accelerates OA in mice (PMID:30016600)"},
        "DKK1": {"expect_gap": True, "evidence": "WNT antagonist; increased in OA cartilage, promotes chondrocyte hypertrophy"},
        "FRZB": {"expect_gap": True, "evidence": "WNT antagonist; genetic variant associated with OA risk (PMID:27428952)"},
        "PTHLH": {"expect_gap": True, "evidence": "Parathyroid hormone-related protein; delays chondrocyte hypertrophy"},
        "IHH": {"expect_gap": True, "evidence": "Hedgehog pathway ligand; targetable OA biology with no drug-target edge in current KG"},
        "SOX11": {"expect_gap": True, "evidence": "Chondrocyte transcription factor; no drug-target edge in current KG"},
        "GDF5": {"expect_gap": True, "evidence": "OA GWAS risk locus and cartilage growth factor; no drug-target edge in current KG"},

        # Genes expected to have recorded drug-target interactions in the KG
        "HIF1A": {"expect_gap": False, "evidence": "Hypoxia response factor; targeted by trichostatin A in KG"},
        "FOXO1": {"expect_gap": False, "evidence": "Autophagy TF; targeted by resveratrol in KG"},
        "VEGFA": {"expect_gap": False, "evidence": "Angiogenic factor; targeted by anti-VEGF/biologic entries in current KG"},
        "NFE2L2": {"expect_gap": False, "evidence": "NRF2 pathway; targeted by antioxidant and anti-inflammatory entries in current KG"},
    }

    # Query all graph coverage gaps without the display limit.
    all_gaps_result = store.conn.execute("""
        MATCH (g:Gene)-[a:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
        WHERE lower(d.name) CONTAINS lower($disease_name)
          AND NOT EXISTS { MATCH (:Drug)-[:DRUG_TARGETS_GENE]->(g) }
        RETURN g.symbol, a.confidence
        ORDER BY a.confidence DESC
    """, {"disease_name": "osteoarthritis"})
    all_gap_symbols = set()
    raw_gap_rows = 0
    while all_gaps_result.has_next():
        row = all_gaps_result.get_next()
        raw_gap_rows += 1
        symbol = normalize_gene_symbol(row[0] or "")
        if _is_valid_gene_symbol(symbol):
            all_gap_symbols.add(symbol.upper())
    unique_valid_gaps = len(all_gap_symbols)

    # Also get the top-50 display candidates.
    gaps = traversal.find_druggable_gaps("osteoarthritis")
    top50_gap_symbols = {g.get("symbol", "").upper() for g in gaps}

    print(f"  Raw graph coverage-gap candidate rows: {raw_gap_rows}")
    print(f"  Unique valid graph coverage-gap genes: {unique_valid_gaps}")
    print(f"  Top-50 coverage gaps: {len(gaps)}")

    # Evaluate each literature target
    true_positives = []
    kg_coverage_gaps = []
    true_negatives = []
    false_positives = []

    for gene, info in literature_targets.items():
        in_all_gaps = gene.upper() in all_gap_symbols
        in_top50 = gene.upper() in top50_gap_symbols

        if info["expect_gap"]:
            if in_all_gaps:
                true_positives.append((gene, in_top50, info["evidence"]))
            else:
                kg_coverage_gaps.append((gene, info["evidence"]))
        else:
            if not in_all_gaps:
                true_negatives.append((gene, info["evidence"]))
            else:
                false_positives.append((gene, info["evidence"]))

    print(f"\n  Snapshot coverage check ({unique_valid_gaps} unique valid gap genes):")
    print(f"    Expected coverage gaps retrieved:           {len(true_positives)}")
    for gene, in_top50, evidence in true_positives:
        top50_note = " [in top 50]" if in_top50 else " [outside top 50, rank >50]"
        print(f"      {gene}: {evidence}{top50_note}")
    print(f"    KG coverage gaps (expected gaps, missing):  {len(kg_coverage_gaps)}")
    for gene, evidence in kg_coverage_gaps:
        print(f"      {gene}: {evidence} [not retrieved; graph status requires inspection]")
    print(f"    Expected exclusions absent from gap set:    {len(true_negatives)}")
    for gene, evidence in true_negatives:
        print(f"      {gene}: {evidence}")
    if false_positives:
        print(f"    Unexpected coverage gaps:                   {len(false_positives)}")
        for gene, evidence in false_positives:
            print(f"      {gene}: {evidence}")

    # Absence alone does not establish why a gene was not retrieved.
    expected_gap_target_count = len(true_positives) + len(kg_coverage_gaps)
    expected_gap_target_coverage = (
        len(true_positives) / expected_gap_target_count
        if expected_gap_target_count > 0
        else None
    )

    if expected_gap_target_coverage is not None:
        print(
            "\n  Prespecified expected-gap target coverage: "
            f"{expected_gap_target_coverage:.1%} "
            f"({len(true_positives)}/{expected_gap_target_count})"
        )
    if kg_coverage_gaps:
        print(f"  Note: {len(kg_coverage_gaps)} expected gaps were not retrieved.")
        print("  This can reflect missing disease edges or recorded targeting edges; inspect the graph.")

    print(f"\n  Top 10 graph coverage gaps identified by CartiKG:")
    for i, g in enumerate(gaps[:10]):
        symbol = g.get("symbol", "?")
        name = g.get("gene_name", "")
        oa_edges = g.get("disease_edge_count", 0)
        ppi_degree = g.get("ppi_degree", 0)
        pmid = g.get("pmid", "N/A")
        print(f"    {i+1:2d}. {symbol:10s} (OA_edges={oa_edges}, PPI={ppi_degree}) "
              f"{name}  [PMID:{pmid}]")

    # Summary
    print("\n" + "=" * 70)
    print("Benchmark Summary")
    print("=" * 70)
    print(f"  Union reference recovery: {results['recovery_rate']:.1%}")
    print("  Rankings remain separate; no efficacy AUROC is estimated.")
    coverage_text = (
        f"{expected_gap_target_coverage:.1%}"
        if expected_gap_target_coverage is not None
        else "not estimated"
    )
    print(
        f"  Graph coverage gaps:      {unique_valid_gaps} unique valid genes "
        f"({raw_gap_rows} raw rows), {len(true_positives)}/"
        f"{expected_gap_target_count} prespecified expected-gap targets found "
        f"({coverage_text} coverage)"
    )

    results.update({
        "gap_interpretation": "no recorded targeting edge in current graph",
        "total_druggable_gaps": raw_gap_rows,
        "total_druggable_gap_raw_candidate_rows": raw_gap_rows,
        "unique_valid_druggable_gap_genes": unique_valid_gaps,
        "expected_gap_targets_total": expected_gap_target_count,
        "expected_gap_targets_found": len(true_positives),
        "expected_gap_target_coverage": expected_gap_target_coverage,
        "druggable_gaps_true_positives": [t[0] for t in true_positives],
        "druggable_gaps_coverage_missing": [t[0] for t in kg_coverage_gaps],
    })
    if output_dir is not None:
        write_ranking_exports(output_dir, drug_disease_paths, pathway_paths)
        out_path = Path(output_dir) / "benchmark_results.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, default=str)
        print(f"\nDetailed results saved to {out_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg-path", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Explicit rerun directory; omitted means no files written")
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--legacy-ranking", action="store_true", help="Opt in to historical named-compound prior")
    run_benchmark(**vars(parser.parse_args()))
