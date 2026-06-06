"""LLM-based relation extraction from PubMed abstracts."""

import json
import logging
import re
from dataclasses import dataclass, field

from ..llm.base import LLMBackend, MockBackend
from ..llm.prompts import RELATION_EXTRACTION_SYSTEM
from .extraction_cache import ExtractionCache

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    pmid: str
    triplets: list[dict] = field(default_factory=list)
    tokens_used: int = 0
    cost_usd: float = 0.0
    success: bool = False
    error: str = ""
    cached: bool = False


class LLMExtractor:
    """Extracts (subject, relation, object) triplets from PubMed abstracts using LLM.

    Extraction results are cached on disk keyed by PMID + abstract hash,
    so that repeated builds produce identical results without re-calling
    the LLM.
    """

    def __init__(self, backend: LLMBackend | None = None, batch_size: int = 15,
                 cache: ExtractionCache | None = None):
        self.backend = backend or MockBackend()
        self.batch_size = batch_size
        self.cache = cache or ExtractionCache()

    def extract_from_abstract(self, pmid: str, title: str, abstract: str,
                              mesh_terms: list[str] = None) -> ExtractionResult:
        """Extract triplets from a single abstract (with cache check)."""
        # Check cache first
        cached = self.cache.get(pmid, abstract or "")
        if cached is not None:
            return ExtractionResult(pmid=pmid, triplets=cached,
                                    success=True, cached=True)

        if not self.backend.is_available():
            return ExtractionResult(pmid=pmid, success=False, error="LLM backend unavailable")

        mesh_str = ", ".join(mesh_terms) if mesh_terms else "None"
        user_prompt = f"""\
PMID: {pmid}
Title: {title}
MeSH Terms: {mesh_str}

Abstract:
{abstract}

Extract all biomedical (subject, relation, object) triplets from this abstract."""

        try:
            response = self.backend.generate(
                system_prompt=RELATION_EXTRACTION_SYSTEM,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=4096,
            )
            triplets = self._parse_response(response.text, pmid)
            # Save to cache for reproducibility
            if triplets:
                self.cache.put(pmid=pmid, abstract=abstract, triplets=triplets,
                               tokens_used=response.tokens_used, cost_usd=response.cost_usd)
            return ExtractionResult(
                pmid=pmid, triplets=triplets,
                tokens_used=response.tokens_used,
                cost_usd=response.cost_usd,
                success=True,
            )
        except Exception as e:
            logger.error(f"LLM extraction failed for PMID {pmid}: {e}")
            return ExtractionResult(pmid=pmid, success=False, error=str(e))

    def extract_batch(self, articles: list) -> list[ExtractionResult]:
        """Extract triplets from a batch of articles.

        Checks the disk cache first: articles whose abstract hasn't changed
        are returned from cache immediately. Only uncached articles are sent
        to the LLM, making repeated builds fast and deterministic.
        """
        if not articles:
            return []

        # Split into cached and uncached
        cached_results: dict[str, ExtractionResult] = {}
        uncached_articles = []
        for art in articles:
            cached = self.cache.get(art.pmid, art.abstract or "")
            if cached is not None:
                cached_results[art.pmid] = ExtractionResult(
                    pmid=art.pmid, triplets=cached,
                    success=True, cached=True,
                )
            else:
                uncached_articles.append(art)

        # If everything was cached, return immediately
        if not uncached_articles:
            logger.info(
                "Batch fully cached (%d/%d articles from disk)",
                len(articles), len(articles),
            )
            return [cached_results[a.pmid] for a in articles]

        if cached_results:
            logger.info(
                "Cache hit: %d/%d articles, %d to extract",
                len(cached_results), len(articles), len(uncached_articles),
            )

        # Extract uncached articles
        fresh_results = self._extract_batch_uncached(uncached_articles)

        # Save fresh results to cache
        for art, result in zip(uncached_articles, fresh_results):
            if result.success and result.triplets:
                self.cache.put(
                    pmid=art.pmid, abstract=art.abstract or "",
                    triplets=result.triplets,
                    tokens_used=result.tokens_used,
                    cost_usd=result.cost_usd,
                )

        # Merge cached + fresh, preserving original order
        fresh_by_pmid = {r.pmid: r for r in fresh_results}
        all_results = []
        for art in articles:
            if art.pmid in cached_results:
                all_results.append(cached_results[art.pmid])
            else:
                all_results.append(fresh_by_pmid[art.pmid])
        return all_results

    def _extract_batch_uncached(self, articles: list) -> list[ExtractionResult]:
        """Internal: call LLM for a batch of uncached articles."""
        if not self.backend.is_available():
            return [ExtractionResult(pmid=a.pmid, success=False,
                    error="LLM backend unavailable") for a in articles]

        # Filter out articles with empty/missing abstracts
        skipped_pmids = set()
        valid_articles = []
        skipped_results = []
        for a in articles:
            if a.abstract and len(a.abstract.strip()) >= 50:
                valid_articles.append(a)
            else:
                skipped_pmids.add(a.pmid)
                skipped_results.append(ExtractionResult(pmid=a.pmid, success=True, triplets=[]))
        if not valid_articles:
            return skipped_results
        articles = valid_articles

        # Build a combined prompt with all abstracts
        blocks = []
        pmid_set = set()
        for art in articles:
            mesh_str = ", ".join(art.mesh_terms) if art.mesh_terms else "None"
            blocks.append(f"""PMID: {art.pmid}
Title: {art.title}
MeSH Terms: {mesh_str}
Abstract: {art.abstract}""")
            pmid_set.add(art.pmid)

        combined = "\n\n---\n\n".join(blocks)
        user_prompt = f"""Extract all biomedical (subject, relation, object) triplets from each of the following PubMed abstracts. Include the PMID in each triplet.

{combined}

Output a JSON array of all triplets. Each triplet must have keys: subject ({{name, type}}), relation, object ({{name, type}}), evidence, confidence, pmid."""

        try:
            response = self.backend.generate(
                system_prompt=RELATION_EXTRACTION_SYSTEM,
                user_prompt=user_prompt,
                temperature=0.0,
                max_tokens=16384,
            )
            all_triplets = self._parse_response(response.text)
            tokens_per_article = response.tokens_used // len(articles)
            cost_per_article = response.cost_usd / len(articles)

            # Distribute triplets back to their respective PMIDs
            pmid_to_triplets = {a.pmid: [] for a in articles}
            for t in all_triplets:
                t_pmid = str(t.get("pmid", "")).strip()
                if t_pmid in pmid_set:
                    pmid_to_triplets[t_pmid].append(t)
                else:
                    logger.warning(
                        "Triplet has unrecognized PMID %r (batch PMIDs: %s); skipping",
                        t_pmid, ", ".join(sorted(pmid_set)),
                    )

            results = []
            for art in articles:
                triplets = pmid_to_triplets[art.pmid]
                for t in triplets:
                    t["pmid"] = art.pmid
                results.append(ExtractionResult(
                    pmid=art.pmid, triplets=triplets,
                    tokens_used=tokens_per_article,
                    cost_usd=cost_per_article,
                    success=True,
                ))
            return results + skipped_results

        except Exception as e:
            logger.error(f"Batch extraction failed: {e}")
            results = []
            for art in articles:
                # Fall back to single extraction on batch failure
                try:
                    result = self.extract_from_abstract(
                        pmid=art.pmid, title=art.title,
                        abstract=art.abstract, mesh_terms=art.mesh_terms,
                    )
                    results.append(result)
                except Exception:
                    results.append(ExtractionResult(
                        pmid=art.pmid, success=False, error=str(e)))
            return results

    def _parse_response(self, text: str, pmid: str = "") -> list[dict]:
        """Parse LLM JSON response. Handles markdown-fenced JSON and bare JSON."""
        text = text.strip()

        # Try extracting from markdown code fence
        fence_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', text)
        if fence_match:
            text = fence_match.group(1).strip()

        # Try to find JSON array boundaries
        if not text.startswith('['):
            start = text.find('[')
            end = text.rfind(']')
            if start >= 0 and end > start:
                text = text[start:end + 1]

        try:
            triplets = json.loads(text)
            if not isinstance(triplets, list):
                return []
        except json.JSONDecodeError:
            logger.warning(f"Could not parse LLM JSON response for PMID {pmid}")
            return []

        validated = []
        for t in triplets:
            if not isinstance(t, dict):
                continue
            if not all(k in t for k in ("subject", "relation", "object")):
                continue
            subj, obj = t["subject"], t["object"]
            if not all(k in subj for k in ("name", "type")) or not all(k in obj for k in ("name", "type")):
                continue
            validated.append(t)

        return validated
