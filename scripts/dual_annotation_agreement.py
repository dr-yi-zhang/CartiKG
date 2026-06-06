#!/usr/bin/env python3
"""Measure agreement between two CartiKG benchmark annotators.

This script reports set-level agreement for open-ended triplet/entity
annotations. For these tasks, positive-agreement F1 and Jaccard are more
interpretable than Cohen's kappa because there is no fixed universe of true
negative triplets.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cartikg" / "src"))

from cartikg.extraction.evaluation import _norm, _normalize_entity_name  # noqa: E402


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def norm_entity(name: str, etype: str) -> tuple[str, str]:
    etype_norm = _norm((etype or "Other").strip())
    name = (name or "").strip()
    if not name:
        return "", etype_norm
    if etype_norm == "Gene":
        return _normalize_entity_name(name, etype_norm), etype_norm
    return name.upper(), etype_norm


def extraction_keys(rows: list[dict], relaxed: bool = False) -> set[tuple[str, ...]]:
    keys = set()
    for row in rows:
        record_id = (row.get("record_id") or "").strip()
        subject = (row.get("subject_name") or "").strip()
        relation = (row.get("relation") or "").strip().upper()
        obj = (row.get("object_name") or "").strip()
        if not (record_id and subject and relation and obj):
            continue
        sub_name, sub_type = norm_entity(subject, row.get("subject_type") or "Other")
        obj_name, obj_type = norm_entity(obj, row.get("object_type") or "Other")
        if relaxed:
            keys.add((record_id, sub_name, sub_type, obj_name, obj_type))
        else:
            keys.add((record_id, sub_name, sub_type, relation, obj_name, obj_type))
    return keys


def graphrag_keys(rows: list[dict]) -> set[tuple[str, ...]]:
    keys = set()
    for row in rows:
        question_id = (row.get("question_id") or "").strip()
        entity = (row.get("expected_entity") or "").strip()
        if not (question_id and entity):
            continue
        entity_name, entity_type = norm_entity(entity, row.get("entity_type") or "Other")
        importance = (row.get("importance") or "").strip().lower() or "unspecified"
        keys.add((question_id, entity_name, entity_type, importance))
    return keys


def set_metrics(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> dict:
    overlap = a & b
    only_a = a - b
    only_b = b - a
    denom_f1 = len(a) + len(b)
    union = a | b
    return {
        "annotator_A_count": len(a),
        "annotator_B_count": len(b),
        "overlap": len(overlap),
        "only_A": len(only_a),
        "only_B": len(only_b),
        "positive_agreement_f1": (2 * len(overlap) / denom_f1) if denom_f1 else 1.0,
        "jaccard": (len(overlap) / len(union)) if union else 1.0,
    }


def grouped_metrics(keys_a: set[tuple[str, ...]], keys_b: set[tuple[str, ...]], id_index: int = 0) -> dict:
    groups = sorted({k[id_index] for k in keys_a | keys_b})
    out = {}
    for group in groups:
        sub_a = {k for k in keys_a if k[id_index] == group}
        sub_b = {k for k in keys_b if k[id_index] == group}
        out[group] = set_metrics(sub_a, sub_b)
    return out


def conflict_rows(label: str, keys_a: set[tuple[str, ...]], keys_b: set[tuple[str, ...]]) -> list[dict]:
    rows = []
    for source, keys in [("A_only", sorted(keys_a - keys_b)), ("B_only", sorted(keys_b - keys_a))]:
        for key in keys:
            rows.append(
                {
                    "benchmark": label,
                    "conflict_type": source,
                    "item_id": key[0] if key else "",
                    "normalized_key": " | ".join(key),
                }
            )
    return rows


def evaluate(annotation_dir: Path) -> dict:
    a_dir = annotation_dir / "annotator_A"
    b_dir = annotation_dir / "annotator_B"

    extraction_a = read_csv(a_dir / "extraction_triplets.csv")
    extraction_b = read_csv(b_dir / "extraction_triplets.csv")
    graphrag_a = read_csv(a_dir / "graphrag_expected_entities.csv")
    graphrag_b = read_csv(b_dir / "graphrag_expected_entities.csv")

    extraction_strict_a = extraction_keys(extraction_a, relaxed=False)
    extraction_strict_b = extraction_keys(extraction_b, relaxed=False)
    extraction_relaxed_a = extraction_keys(extraction_a, relaxed=True)
    extraction_relaxed_b = extraction_keys(extraction_b, relaxed=True)
    graphrag_a_keys = graphrag_keys(graphrag_a)
    graphrag_b_keys = graphrag_keys(graphrag_b)

    report = {
        "extraction_strict": {
            "overall": set_metrics(extraction_strict_a, extraction_strict_b),
            "by_record": grouped_metrics(extraction_strict_a, extraction_strict_b),
        },
        "extraction_relaxed_entity_pair": {
            "overall": set_metrics(extraction_relaxed_a, extraction_relaxed_b),
            "by_record": grouped_metrics(extraction_relaxed_a, extraction_relaxed_b),
        },
        "graphrag_expected_entities": {
            "overall": set_metrics(graphrag_a_keys, graphrag_b_keys),
            "by_question": grouped_metrics(graphrag_a_keys, graphrag_b_keys),
        },
    }

    conflicts = []
    conflicts.extend(conflict_rows("extraction_strict", extraction_strict_a, extraction_strict_b))
    conflicts.extend(conflict_rows("graphrag_expected_entities", graphrag_a_keys, graphrag_b_keys))

    (annotation_dir / "agreement_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    write_csv(
        annotation_dir / "agreement_conflicts.csv",
        ["benchmark", "conflict_type", "item_id", "normalized_key"],
        conflicts,
    )
    return report


def print_summary(report: dict) -> None:
    def fmt(value: float) -> str:
        return f"{value:.1%}"

    for label, section in report.items():
        overall = section["overall"]
        print(label)
        print(f"  A count: {overall['annotator_A_count']}")
        print(f"  B count: {overall['annotator_B_count']}")
        print(f"  overlap: {overall['overlap']}")
        print(f"  positive-agreement F1: {fmt(overall['positive_agreement_f1'])}")
        print(f"  Jaccard: {fmt(overall['jaccard'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation-dir",
        default=str(ROOT / "annotation" / "dual_annotation"),
        help="Directory created by prepare_dual_annotation.py.",
    )
    args = parser.parse_args()

    report = evaluate(Path(args.annotation_dir))
    print_summary(report)
    print(f"Saved agreement report to {Path(args.annotation_dir) / 'agreement_report.json'}")
    print(f"Saved conflicts to {Path(args.annotation_dir) / 'agreement_conflicts.csv'}")


if __name__ == "__main__":
    main()
