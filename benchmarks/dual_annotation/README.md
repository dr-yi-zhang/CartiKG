# CartiKG Dual Annotation Protocol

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
PYTHONPATH=src python scripts/dual_annotation_agreement.py \
  --annotation-dir benchmarks/dual_annotation
```

Resolve all conflicts into consensus files before updating manuscript metrics.
Do not claim dual annotation in the manuscript until the consensus labels and
agreement report have been generated and archived.

## DeepSeek consensus evaluation snapshot

The `deepseek_consensus_eval/` folder contains the locked
`deepseek-v4-pro` held-out prediction snapshot, the scored consensus metrics,
and false-positive/false-negative review tables used for the manuscript. The
SQLite extraction cache is intentionally not included because it is a temporary
runtime artifact.
