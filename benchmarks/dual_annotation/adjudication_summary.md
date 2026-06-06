# Dual Annotation Adjudication Summary

## Inputs

- Relation extraction blinded records: `extraction_records_blinded.csv`
- GraphRAG blinded questions: `graphrag_questions_blinded.csv`
- Annotator files: `annotator_A/` and `annotator_B/`

## Inter-Annotator Agreement

Agreement was computed with:

```bash
PYTHONPATH=cartikg/src python cartikg/scripts/dual_annotation_agreement.py \
  --annotation-dir annotation/dual_annotation
```

| Benchmark | A count | B count | Overlap | Positive-agreement F1 | Jaccard |
|---|---:|---:|---:|---:|---:|
| Relation extraction, strict triplet | 56 | 58 | 23 | 40.4% | 25.3% |
| Relation extraction, relaxed entity pair | 56 | 58 | 27 | 47.4% | 31.0% |
| GraphRAG expected entities | 54 | 60 | 31 | 54.4% | 37.3% |

Counts denote unique normalized labels after entity normalization and duplicate
collapse. This is why they can differ slightly from raw CSV row counts.

## Consensus Outputs

- `consensus/extraction_triplets.csv`: 64 adjudicated triplets across 10 held-out records.
- `consensus/graphrag_expected_entities.csv`: 74 adjudicated expected entities across 10 questions.

Consensus labels favor direct abstract support, HGNC-standardized gene names where possible, and non-duplicative normalized keys. Ambiguous alias pairs such as FRZB/SFRP3 are represented once using the canonical symbol with the alias noted.
