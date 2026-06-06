#!/usr/bin/env python3
"""Run LLM extraction evaluation against the curated benchmark corpus.

Usage:
    python -m cartikg.extraction.eval_run --backend deepseek
    python -m cartikg.extraction.eval_run --backend mock  # dry run without API
    python -m cartikg.extraction.eval_run --split test  # evaluate on test set only
"""

import json
import sys
import argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cartikg.extraction.evaluation import (
    GOLD_STANDARD, GOLD_STANDARD_TEST,
    evaluate_extraction, evaluate_extraction_relaxed,
    evaluate_entity_type_accuracy,
    normalize_triplet, _norm,
)
from cartikg.llm.base import LLMBackend, MockBackend


class Article:
    """Minimal article for extraction evaluation."""
    def __init__(self, pmid, title, abstract, mesh_terms=None):
        self.pmid = pmid
        self.title = title
        self.abstract = abstract
        self.mesh_terms = mesh_terms or []


def run_evaluation(backend: LLMBackend, split: str = "all", batch_size: int = 10):
    """Run extraction evaluation against the curated gold standard."""
    from cartikg.extraction.llm_extractor import LLMExtractor

    if split == "train":
        gold_abstracts = GOLD_STANDARD
    elif split == "test":
        gold_abstracts = GOLD_STANDARD_TEST
    else:
        gold_abstracts = GOLD_STANDARD + GOLD_STANDARD_TEST

    extractor = LLMExtractor(backend=backend)

    all_predicted = []
    all_gold = []
    per_abstract_results = []

    articles = [
        Article(pmid=a["pmid"], title=a["title"], abstract=a["abstract"])
        for a in gold_abstracts
    ]

    # Process in batches
    for i in range(0, len(articles), batch_size):
        batch = articles[i:i + batch_size]
        batch_results = extractor.extract_batch(batch)

        for j, result in enumerate(batch_results):
            gold = gold_abstracts[i + j]
            predicted = result.triplets if result.success else []
            gold_triplets = gold["triplets"]

            metrics = evaluate_extraction(predicted, gold_triplets)
            metrics_relaxed = evaluate_extraction_relaxed(predicted, gold_triplets)
            etype_acc = evaluate_entity_type_accuracy(predicted, gold_triplets) if predicted else 0.0

            per_abstract_results.append({
                "record_id": gold["pmid"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "relaxed_precision": metrics_relaxed["precision"],
                "relaxed_recall": metrics_relaxed["recall"],
                "relaxed_f1": metrics_relaxed["f1"],
                "entity_type_accuracy": etype_acc,
                "success": result.success,
                "cost_usd": result.cost_usd,
            })

            all_predicted.extend(predicted)
            all_gold.extend(gold_triplets)

    # Aggregate metrics
    overall = evaluate_extraction(all_predicted, all_gold)
    overall_relaxed = evaluate_extraction_relaxed(all_predicted, all_gold)
    overall_etype_acc = evaluate_entity_type_accuracy(all_predicted, all_gold)

    # Print results
    print("=" * 70)
    print("CartiKG Relation Extraction — Evaluation Results")
    print("=" * 70)
    print(f"Backend: {backend.__class__.__name__}")
    print(f"Split: {split} ({len(gold_abstracts)} records)")
    print(f"Total predicted triplets: {len(all_predicted)}")
    print(f"Total gold triplets: {len(all_gold)}")
    print()
    print("Overall Metrics (Strict Matching):")
    print(f"  Precision: {overall['precision']:.1%} ({overall['tp']}/{overall['tp'] + overall['fp']})")
    print(f"  Recall:    {overall['recall']:.1%} ({overall['tp']}/{overall['tp'] + overall['fn']})")
    print(f"  F1 Score:  {overall['f1']:.1%}")
    print(f"  Entity Type Accuracy: {overall_etype_acc:.1%}")
    print()
    print("Overall Metrics (Relaxed Matching — entity pair only):")
    print(f"  Precision: {overall_relaxed['precision']:.1%} ({overall_relaxed['tp']}/{overall_relaxed['tp'] + overall_relaxed['fp']})")
    print(f"  Recall:    {overall_relaxed['recall']:.1%} ({overall_relaxed['tp']}/{overall_relaxed['tp'] + overall_relaxed['fn']})")
    print(f"  F1 Score:  {overall_relaxed['f1']:.1%}")
    print()

    # Per-abstract summary
    precisions = [r["precision"] for r in per_abstract_results]
    recalls = [r["recall"] for r in per_abstract_results]
    f1s = [r["f1"] for r in per_abstract_results]
    relaxed_f1s = [r["relaxed_f1"] for r in per_abstract_results]

    print("Per-Abstract Summary (Strict):")
    print(f"  Mean Precision: {sum(precisions)/len(precisions):.1%}")
    print(f"  Mean Recall:    {sum(recalls)/len(recalls):.1%}")
    print(f"  Mean F1:        {sum(f1s)/len(f1s):.1%}")
    print(f"  Best F1:        {max(f1s):.1%} (Record: {per_abstract_results[f1s.index(max(f1s))]['record_id']})")
    print(f"  Worst F1:       {min(f1s):.1%} (Record: {per_abstract_results[f1s.index(min(f1s))]['record_id']})")
    print()
    print("Per-Abstract Summary (Relaxed):")
    print(f"  Mean F1:        {sum(relaxed_f1s)/len(relaxed_f1s):.1%}")
    print(f"  Best F1:        {max(relaxed_f1s):.1%}")
    print(f"  Worst F1:       {min(relaxed_f1s):.1%}")
    print()

    # Error analysis
    tp, fp, fn = overall["tp"], overall["fp"], overall["fn"]
    pred_set = {normalize_triplet(t) for t in all_predicted}
    gold_set = {normalize_triplet(t) for t in all_gold}

    false_positives = pred_set - gold_set
    false_negatives = gold_set - pred_set

    if false_positives:
        print("Sample False Positives (predicted but not in gold):")
        for fp_trip in list(false_positives)[:10]:
            print(f"  ({fp_trip[0]}, {fp_trip[2]}, {fp_trip[3]}) [{fp_trip[1]}->{fp_trip[4]}]")

    if false_negatives:
        print("\nSample False Negatives (in gold but not predicted):")
        for fn_trip in list(false_negatives)[:10]:
            print(f"  ({fn_trip[0]}, {fn_trip[2]}, {fn_trip[3]}) [{fn_trip[1]}->{fn_trip[4]}]")

    # Error categories
    print("\n--- Error Category Analysis ---")
    fn_by_type = defaultdict(int)
    for fn_trip in false_negatives:
        fn_by_type[fn_trip[2]] += 1
    print("False negative relation types:")
    for rel, count in sorted(fn_by_type.items(), key=lambda x: -x[1]):
        print(f"  {rel}: {count}")

    # Save results
    results_path = Path(__file__).parent.parent.parent.parent / "scripts" / "eval_results.json"
    results = {
        "overall_strict": overall,
        "overall_relaxed": overall_relaxed,
        "entity_type_accuracy": overall_etype_acc,
        "per_abstract": per_abstract_results,
        "false_positive_count": len(false_positives),
        "false_negative_count": len(false_negatives),
    }
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM relation extraction against gold corpus")
    parser.add_argument("--backend", default="deepseek", choices=["deepseek", "anthropic", "groq", "mock"],
                        help="LLM backend to use")
    parser.add_argument("--split", default="all", choices=["all", "train", "test"],
                        help="Evaluate on training, test, or all abstracts")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Batch size for LLM extraction")
    args = parser.parse_args()

    if args.backend == "deepseek":
        try:
            from cartikg.llm.deepseek_backend import DeepSeekBackend
            backend = DeepSeekBackend()
        except Exception as e:
            print(f"Cannot initialize DeepSeek backend: {e}")
            sys.exit(1)
    elif args.backend == "anthropic":
        try:
            from cartikg.llm.anthropic_backend import AnthropicBackend
            backend = AnthropicBackend()
        except Exception as e:
            print(f"Cannot initialize Anthropic backend: {e}")
            sys.exit(1)
    elif args.backend == "groq":
        try:
            from cartikg.llm.groq_backend import GroqBackend
            backend = GroqBackend()
        except Exception as e:
            print(f"Cannot initialize Groq backend: {e}")
            sys.exit(1)
    else:
        backend = MockBackend()
        print("Using MockBackend. For real evaluation, use --backend deepseek, --backend anthropic, or --backend groq")

    if not isinstance(backend, MockBackend) and not backend.is_available():
        print("LLM backend not available. Set API keys and try again.")
        sys.exit(1)

    run_evaluation(backend, split=args.split, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
