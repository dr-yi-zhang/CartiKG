"""Pre-extracted curated relations for demo/offline builds.

These triplets come from the curated relation-extraction benchmark corpus
(30 OA/cartilage abstract-style records) and represent high-confidence
biomedical relations in OA/cartilage biology. They enable the demo build
to include curated edges without requiring LLM API keys.
"""

from ..extraction.evaluation import GOLD_STANDARD, GOLD_STANDARD_TEST


def get_curated_triplets() -> list[dict]:
    """Return all curated triplets from the benchmark corpus."""
    triplets = []
    for abstract in GOLD_STANDARD + GOLD_STANDARD_TEST:
        record_id = abstract["pmid"]
        for t in abstract["triplets"]:
            triplet = dict(t)
            triplet["source_record_id"] = record_id
            if "evidence" not in triplet:
                triplet["evidence"] = abstract["abstract"]
            triplets.append(triplet)
    return triplets


def get_curated_record_count() -> int:
    """Return the number of benchmark records represented by curated triplets."""
    return len(GOLD_STANDARD) + len(GOLD_STANDARD_TEST)


def get_curated_publications() -> list[dict]:
    """Return PubMed publication metadata for curated benchmark records.

    The benchmark records are not asserted to be PubMed records, so demo/offline
    builds intentionally do not create Publication nodes or PMID provenance from
    this corpus.
    """
    return []
