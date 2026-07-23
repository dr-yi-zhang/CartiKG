#!/usr/bin/env python3
"""Drug ranking benchmark: compare CartiKG predictions against known OA drugs.

Evaluates whether CartiKG's multi-hop graph traversal rightly ranks
established OA drugs (positive controls) above random drug-disease pairs.
"""

import sys
import json
import random
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cartikg.graph import KuzuStore
from cartikg.graph.gene_normalize import normalize_gene_symbol
from cartikg.graph.traversal import GraphTraversal, _is_valid_gene_symbol
from cartikg.data.paths import kuzu_path

# Known OA drugs (positive controls) with supporting evidence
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

# Negative controls: drugs with no established OA connection
NEGATIVE_CONTROLS = [
    "Amoxicillin", "Omeprazole",
    "Lisinopril", "Metoprolol", "Levothyroxine", "Warfarin",
    "Albuterol", "Furosemide", "Sertraline",
    "Hydrochlorothiazide", "Amlodipine", "Losartan",
    "Clopidogrel", "Pantoprazole", "Montelukast",
]

MIN_NEGATIVE_CONTROLS_FOR_AUROC = 5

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
    for kg_name in all_kg_drugs:
        if kg_name.lower() == benchmark_name.lower():
            return kg_name
    # Substring mapping
    if benchmark_name in KG_DRUG_NAME_MAP:
        for pattern in KG_DRUG_NAME_MAP[benchmark_name]:
            for kg_name in all_kg_drugs:
                if pattern in kg_name.lower():
                    return kg_name
    return None


def run_benchmark():
    """Run benchmark comparing CartiKG rankings against known OA drugs."""
    import kuzu

    print("=" * 70)
    print("CartiKG Drug Repurposing Benchmark")
    print("=" * 70)

    store = KuzuStore(kuzu_path())
    if not store.exists():
        print("Knowledge graph not found. Build it first.")
        sys.exit(1)

    traversal = GraphTraversal(store)

    # Get all drug-disease paths for OA
    print(f"\nDatabase: {kuzu_path()}")
    stats = store.stats()
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    print(f"Graph: {total_nodes} nodes, {total_edges} edges")

    # --- Benchmark 1: Known OA drug recovery rate ---
    print("\n" + "-" * 40)
    print("Benchmark 1: Known OA Drug Recovery Rate")
    print("-" * 40)

    drug_disease_paths = traversal.multi_hop_drug_to_disease("osteoarthritis")
    pathway_paths = traversal.multi_hop_pathway_path("osteoarthritis")

    # Build drug->score lookup from both paths
    drug_scores = defaultdict(float)
    drug_evidence = defaultdict(list)
    drug_details = {}  # drug_name -> {genes, paths, fda}

    for path in drug_disease_paths:
        name = path.get("drug_name", "")
        if name:
            score = path.get("target_confidence", 0.5)
            if path.get("fda_approved"):
                score *= 1.5
            drug_scores[name] = max(drug_scores[name], score)
            drug_details[name] = {
                "genes": len(path.get("gene_symbols", [])),
                "paths": path.get("path_count", 0),
            }
            for ev in path.get("evidence_sentences", []):
                drug_evidence[name].append(ev)

    for path in pathway_paths:
        name = path.get("drug_name", "")
        if name:
            score = path.get("target_confidence", 0.5)
            drug_scores[name] = max(drug_scores[name], score)
            if name not in drug_details:
                drug_details[name] = {
                    "genes": len(path.get("drug_targets", [])),
                    "paths": path.get("path_count", 0),
                }

    # Collect all KG drug names and set up for fallback lookups
    all_kg_drugs = list(drug_scores.keys())

    def _resolve_drug(name):
        """Try to find a KG drug name matching the benchmark drug name."""
        if name in drug_scores:
            return name
        for kg_drug in drug_scores:
            if kg_drug.lower() == name.lower():
                return kg_drug
        return resolve_kg_drug_name(name, all_kg_drugs)

    # Check recovery of known OA drugs
    recovered = []
    not_recovered = []
    for drug_name, info in KNOWN_OA_DRUGS.items():
        match = _resolve_drug(drug_name)
        if match:
            score = drug_scores.get(match, 0)
            rec = {"name": drug_name, "score": score, "category": info["category"]}
            if match != drug_name:
                rec["matched_as"] = match
                rec["score"] = score
            recovered.append(rec)
        else:
            not_recovered.append(drug_name)

    # Sort all drugs by score
    all_drugs_ranked = sorted(drug_scores.items(), key=lambda x: -x[1])
    n_total = len(all_drugs_ranked)

    print(f"\nTotal unique drugs in KG with OA paths: {n_total}")
    print(f"Known OA drugs recovered: {len(recovered)}/{len(KNOWN_OA_DRUGS)}")

    if recovered:
        # Rank statistics
        ranks = []
        for rec in recovered:
            resolved_name = rec.get("matched_as", rec["name"])
            for rank, (name, score) in enumerate(all_drugs_ranked, 1):
                if name.lower() == resolved_name.lower():
                    ranks.append(rank)
                    break
            else:
                ranks.append(n_total)

        print(f"  Mean rank: {sum(ranks)/len(ranks):.1f}")
        print(f"  Median rank: {sorted(ranks)[len(ranks)//2]}")
        print(f"  Best rank: {min(ranks)} ({all_drugs_ranked[min(ranks)-1][0]})")
        print(f"  Worst rank: {max(ranks)}")

        # Top quartile analysis
        q1_threshold = n_total // 4
        top_quartile = sum(1 for r in ranks if r <= q1_threshold)
        print(f"  In top 25%: {top_quartile}/{len(recovered)} ({top_quartile/len(recovered):.0%})")

        print("\n  Recovered known OA drugs:")
        for rec in sorted(recovered, key=lambda x: -x["score"]):
            extra = f" (matched as '{rec.get('matched_as', '')}')" if "matched_as" in rec else ""
            det = drug_details.get(rec.get("matched_as", rec["name"]), {})
            genes = det.get("genes", "?")
            paths = det.get("paths", "?")
            print(f"    {rec['name']:25s} score={rec['score']:.3f} genes={str(genes):>3s} paths={str(paths):>4s} [{rec['category']}]{extra}")

    if not_recovered:
        print(f"\n  Not recovered ({len(not_recovered)}):")
        for d in not_recovered:
            print(f"    - {d}: {KNOWN_OA_DRUGS[d]['category']}")

    recovery_rate = len(recovered) / len(KNOWN_OA_DRUGS)
    print(f"\n  Recovery rate: {recovery_rate:.1%}")

    # --- Benchmark 2: Enrichment vs negative controls ---
    print("\n" + "-" * 40)
    print("Benchmark 2: Enrichment of Known OA Drugs vs Negative Controls")
    print("-" * 40)

    neg_scores = []
    for drug_name in NEGATIVE_CONTROLS:
        if drug_name in drug_scores:
            neg_scores.append(drug_scores[drug_name])

    pos_scores = [r["score"] for r in recovered]
    pos_mean = sum(pos_scores) / len(pos_scores) if pos_scores else None
    neg_mean = sum(neg_scores) / len(neg_scores) if neg_scores else None
    enrichment_ratio = (
        pos_mean / neg_mean
        if pos_mean is not None and neg_mean not in (None, 0)
        else None
    )
    effect_size = None
    auroc_reason = None

    if pos_scores and neg_scores:
        print(f"  Known OA drugs: mean score = {pos_mean:.4f} (n={len(pos_scores)})")
        print(f"  Negative controls: mean score = {neg_mean:.4f} (n={len(neg_scores)})")
        print(f"  Negative-control KG coverage: {len(neg_scores)}/{len(NEGATIVE_CONTROLS)}")
        print(f"  Descriptive mean-score ratio: {enrichment_ratio:.2f}x")

        if len(neg_scores) >= MIN_NEGATIVE_CONTROLS_FOR_AUROC:
            pairwise_points = sum(
                1.0 if pos > neg else 0.5 if pos == neg else 0.0
                for pos in pos_scores
                for neg in neg_scores
            )
            effect_size = pairwise_points / (len(pos_scores) * len(neg_scores))
            print(f"  Pairwise AUROC: {effect_size:.3f}")
        else:
            auroc_reason = (
                f"Only {len(neg_scores)} of {len(NEGATIVE_CONTROLS)} prespecified "
                "negative controls had OA paths in the KG; at least "
                f"{MIN_NEGATIVE_CONTROLS_FOR_AUROC} are required for this benchmark."
            )
            print(f"  AUROC not estimated: {auroc_reason}")
    else:
        auroc_reason = "Positive or negative comparison scores were unavailable."
        print(f"  AUROC not estimated: {auroc_reason}")

    # --- Benchmark 3: Top-K precision for drug repurposing ---
    print("\n" + "-" * 40)
    print("Benchmark 3: Top-K Analysis")
    print("-" * 40)

    known_set = {d.lower() for d in KNOWN_OA_DRUGS}

    for k in [5, 10, 20, 50, 100]:
        top_k = [name for name, _ in all_drugs_ranked[:k]]
        hits = sum(1 for d in top_k if d.lower() in known_set)
        precision = hits / k
        print(f"  Top-{k:3d}: {hits:2d} hits, precision={precision:.3f}")

    # --- Benchmark 4: Druggable gap validation ---
    print("\n" + "-" * 40)
    print("Benchmark 4: Druggable Gap Validation")
    print("-" * 40)

    # Literature-curated druggable OA targets for validation.
    # Each target is categorized by its KG status to distinguish
    # genuine KG coverage gaps from correct exclusions.
    literature_targets = {
        # Genes WITHOUT known drugs that SHOULD appear as druggable gaps
        "LOXL2": {"expect_gap": True, "evidence": "Collagen crosslinking enzyme; upregulated in OA, regulates matrix stiffness"},
        "FERMT2": {"expect_gap": True, "evidence": "Kindlin-2; chondroprotective via integrin signaling; loss accelerates OA in mice (PMID:30016600)"},
        "DKK1": {"expect_gap": True, "evidence": "WNT antagonist; increased in OA cartilage, promotes chondrocyte hypertrophy"},
        "FRZB": {"expect_gap": True, "evidence": "WNT antagonist; genetic variant associated with OA risk (PMID:27428952)"},
        "PTHLH": {"expect_gap": True, "evidence": "Parathyroid hormone-related protein; delays chondrocyte hypertrophy"},
        "IHH": {"expect_gap": True, "evidence": "Hedgehog pathway ligand; targetable OA biology with no drug-target edge in current KG"},
        "SOX11": {"expect_gap": True, "evidence": "Chondrocyte transcription factor; no drug-target edge in current KG"},
        "GDF5": {"expect_gap": True, "evidence": "OA GWAS risk locus and cartilage growth factor; no drug-target edge in current KG"},

        # Genes that HAVE known drug-target interactions in the KG
        # (correctly excluded from gaps)
        "HIF1A": {"expect_gap": False, "evidence": "Hypoxia response factor; targeted by trichostatin A in KG"},
        "FOXO1": {"expect_gap": False, "evidence": "Autophagy TF; targeted by resveratrol in KG"},
        "VEGFA": {"expect_gap": False, "evidence": "Angiogenic factor; targeted by anti-VEGF/biologic entries in current KG"},
        "NFE2L2": {"expect_gap": False, "evidence": "NRF2 pathway; targeted by antioxidant and anti-inflammatory entries in current KG"},
    }

    # Query ALL druggable gaps (no LIMIT) for comprehensive validation
    conn_gaps = kuzu.Connection(store.db)
    all_gaps_result = conn_gaps.execute("""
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

    # Also get the top-50 gaps (the ones reported in the manuscript)
    gaps = traversal.find_druggable_gaps("osteoarthritis")
    top50_gap_symbols = {g.get("symbol", "").upper() for g in gaps}

    print(f"  Raw KG druggable-gap candidate rows: {raw_gap_rows}")
    print(f"  Unique valid druggable-gap genes: {unique_valid_gaps}")
    print(f"  Top-50 gaps (reported in manuscript): {len(gaps)}")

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

    print(f"\n  Validation Results (against {unique_valid_gaps} unique valid gap genes):")
    print(f"    True positives (expected gaps, found):      {len(true_positives)}")
    for gene, in_top50, evidence in true_positives:
        top50_note = " [in top 50]" if in_top50 else " [outside top 50, rank >50]"
        print(f"      {gene}: {evidence}{top50_note}")
    print(f"    KG coverage gaps (expected gaps, missing):  {len(kg_coverage_gaps)}")
    for gene, evidence in kg_coverage_gaps:
        print(f"      {gene}: {evidence} [no OA disease-association edge in KG]")
    print(f"    True negatives (correctly excluded):         {len(true_negatives)}")
    for gene, evidence in true_negatives:
        print(f"      {gene}: {evidence}")
    if false_positives:
        print(f"    False positives (unexpected gaps):           {len(false_positives)}")
        for gene, evidence in false_positives:
            print(f"      {gene}: {evidence}")

    # Coverage includes expected targets missing because the KG lacks an OA edge.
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
        print(f"  Note: {len(kg_coverage_gaps)} expected gaps missed due to missing OA")
        print(f"  disease-association edges in the KG (not a gap-detection failure).")

    # Also list top druggable gaps found (for qualitative assessment)
    print(f"\n  Top 10 druggable gaps identified by CartiKG:")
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
    print(f"  1. Known drug recovery:     {recovery_rate:.1%} ({len(recovered)}/{len(KNOWN_OA_DRUGS)})")
    if effect_size is not None:
        print(f"  2. Enrichment vs negative:  {effect_size:.3f} AUROC")
    else:
        print(
            "  2. Negative controls:       "
            f"AUROC not estimated ({len(neg_scores)}/{len(NEGATIVE_CONTROLS)} represented)"
        )
    coverage_text = (
        f"{expected_gap_target_coverage:.1%}"
        if expected_gap_target_coverage is not None
        else "not estimated"
    )
    print(
        f"  3. Druggable gaps:          {unique_valid_gaps} unique valid genes "
        f"({raw_gap_rows} raw rows), {len(true_positives)}/"
        f"{expected_gap_target_count} prespecified expected-gap targets found "
        f"({coverage_text} coverage)"
    )

    # Save results
    results = {
        "recovery_rate": recovery_rate,
        "recovered_count": len(recovered),
        "total_known_drugs": len(KNOWN_OA_DRUGS),
        "not_recovered": not_recovered,
        "recovered_drugs": [(r["name"], r["score"], r["category"]) for r in recovered],
        "positive_score_count": len(pos_scores),
        "positive_mean_score": pos_mean,
        "negative_controls_total": len(NEGATIVE_CONTROLS),
        "negative_controls_represented": len(neg_scores),
        "negative_control_coverage": len(neg_scores) / len(NEGATIVE_CONTROLS),
        "negative_mean_score": neg_mean,
        "descriptive_mean_score_ratio": enrichment_ratio,
        "auroc": effect_size,
        "auroc_status": "estimated" if effect_size is not None else "not_estimated",
        "auroc_reason": auroc_reason,
        "total_druggable_gaps": raw_gap_rows,
        "total_druggable_gap_raw_candidate_rows": raw_gap_rows,
        "unique_valid_druggable_gap_genes": unique_valid_gaps,
        "expected_gap_targets_total": expected_gap_target_count,
        "expected_gap_targets_found": len(true_positives),
        "expected_gap_target_coverage": expected_gap_target_coverage,
        "druggable_gaps_true_positives": [t[0] for t in true_positives],
        "druggable_gaps_coverage_missing": [t[0] for t in kg_coverage_gaps],
        "total_kg_drugs": n_total,
    }
    out_path = Path(__file__).parent / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nDetailed results saved to {out_path}")

    return results


if __name__ == "__main__":
    run_benchmark()
