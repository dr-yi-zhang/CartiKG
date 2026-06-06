#!/usr/bin/env python3
"""Prepare blinded annotation sheets for CartiKG dual-curator evaluation.

The generated files intentionally do not expose the existing gold labels. Use
them to collect independent annotations, then run dual_annotation_agreement.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cartikg" / "src"))
sys.path.insert(0, str(ROOT / "cartikg" / "scripts"))

from cartikg.extraction.evaluation import GOLD_STANDARD_TEST  # noqa: E402
from graphrag_eval import EVAL_QUESTIONS  # noqa: E402


ALLOWED_ENTITY_TYPES = ["Gene", "Drug", "Disease", "Pathway", "CellType", "GO_Term"]
ALLOWED_RELATIONS = [
    "TREATS",
    "CAUSES",
    "INHIBITS",
    "ACTIVATES",
    "UPREGULATES",
    "DOWNREGULATES",
    "BINDS",
    "ASSOCIATED_WITH",
    "PARTICIPATES_IN",
    "EXPRESSED_IN",
    "IS_MARKER_OF",
    "INTERACTS_WITH",
    "METABOLIZES",
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_protocol(path: Path) -> None:
    text = """# CartiKG Dual Annotation Protocol

## Purpose

These sheets support independent dual-curator annotation for the relation
extraction and GraphRAG benchmarks reported in the CartiKG manuscript.

## Blinding

Annotators should use only the files in this folder and should not inspect
`cartikg/src/cartikg/extraction/evaluation.py`,
`cartikg/scripts/graphrag_eval.py`, model predictions, or current result JSON
files before submitting their annotations.

## Relation Extraction Benchmark

Input file: `extraction_records_blinded.csv`

Annotation files:

- `annotator_A/extraction_triplets.csv`
- `annotator_B/extraction_triplets.csv`

Add one row per biologically supported triplet. Duplicate the record_id row as
needed. Leave the template row blank only if the abstract contains no eligible
triplet.

Required columns:

- `record_id`: use the blinded record ID from the input file.
- `subject_name`, `subject_type`: extracted subject entity and type.
- `relation`: one of the allowed relation labels in `schema.json`.
- `object_name`, `object_type`: extracted object entity and type.
- `evidence_span`: shortest sentence or phrase supporting the triplet.
- `certainty`: high, medium, or low.
- `notes`: optional.

Annotate only relations stated or strongly implied by the abstract. Prefer HGNC
symbols for genes when obvious, but keep common names in notes if useful.

## GraphRAG Expected-Entity Benchmark

Input file: `graphrag_questions_blinded.csv`

Annotation files:

- `annotator_A/graphrag_expected_entities.csv`
- `annotator_B/graphrag_expected_entities.csv`

Add one row per expected entity that a strong graph-grounded answer should
retrieve for the question.

Required columns:

- `question_id`: Q01 to Q10.
- `expected_entity`: gene, drug, pathway, process, or disease entity.
- `entity_type`: Gene, Drug, Disease, Pathway, CellType, GO_Term, or Other.
- `importance`: core or supportive.
- `expected_pmid`: optional PMID anchor if the curator wants to require one.
- `rationale`: short reason this entity is expected.
- `notes`: optional.

## Adjudication

After both files are completed, run:

```bash
PYTHONPATH=cartikg/src python cartikg/scripts/dual_annotation_agreement.py \\
  --annotation-dir annotation/dual_annotation
```

Resolve all conflicts into consensus files before updating manuscript metrics.
Do not claim dual annotation in the manuscript until the consensus labels and
agreement report have been generated and archived.
"""
    path.write_text(text, encoding="utf-8")


def prepare(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    extraction_records = [
        {
            "record_id": record["pmid"],
            "title": record["title"],
            "abstract": record["abstract"],
        }
        for record in GOLD_STANDARD_TEST
    ]
    write_csv(
        out_dir / "extraction_records_blinded.csv",
        ["record_id", "title", "abstract"],
        extraction_records,
    )

    extraction_template = [{"record_id": record["pmid"]} for record in GOLD_STANDARD_TEST]
    extraction_fields = [
        "record_id",
        "subject_name",
        "subject_type",
        "relation",
        "object_name",
        "object_type",
        "evidence_span",
        "certainty",
        "notes",
    ]
    for annotator in ["annotator_A", "annotator_B"]:
        write_csv(out_dir / annotator / "extraction_triplets.csv", extraction_fields, extraction_template)
    write_csv(out_dir / "consensus" / "extraction_triplets.csv", extraction_fields, [])

    question_rows = [
        {
            "question_id": f"Q{i:02d}",
            "question": item.question,
            "query_type": item.query_type,
            "difficulty": item.difficulty,
            "relevance_prompt": item.relevance_criteria,
        }
        for i, item in enumerate(EVAL_QUESTIONS, start=1)
    ]
    write_csv(
        out_dir / "graphrag_questions_blinded.csv",
        ["question_id", "question", "query_type", "difficulty", "relevance_prompt"],
        question_rows,
    )

    graphrag_template = [{"question_id": row["question_id"]} for row in question_rows]
    graphrag_fields = [
        "question_id",
        "expected_entity",
        "entity_type",
        "importance",
        "expected_pmid",
        "rationale",
        "notes",
    ]
    for annotator in ["annotator_A", "annotator_B"]:
        write_csv(
            out_dir / annotator / "graphrag_expected_entities.csv",
            graphrag_fields,
            graphrag_template,
        )
    write_csv(out_dir / "consensus" / "graphrag_expected_entities.csv", graphrag_fields, [])

    schema = {
        "entity_types": ALLOWED_ENTITY_TYPES,
        "graphrag_entity_types": ALLOWED_ENTITY_TYPES + ["Other"],
        "relations": ALLOWED_RELATIONS,
        "certainty": ["high", "medium", "low"],
        "importance": ["core", "supportive"],
    }
    (out_dir / "schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    write_protocol(out_dir / "README.md")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "annotation" / "dual_annotation"),
        help="Directory for generated annotation sheets.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    prepare(out_dir)
    print(f"Prepared dual-annotation package at {out_dir}")


if __name__ == "__main__":
    main()
