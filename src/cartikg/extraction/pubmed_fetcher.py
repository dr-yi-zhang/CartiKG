"""PubMed E-utilities client with rate limiting and incremental checkpointing."""

import hashlib
import json
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlencode

import requests
from Bio import Entrez, Medline

logger = logging.getLogger(__name__)

Entrez.email = os.getenv("NCBI_EMAIL") or os.getenv("ENTREZ_EMAIL")
Entrez.api_key = os.getenv("NCBI_API_KEY")
Entrez.tool = "cartikg"


@dataclass
class PubMedArticle:
    pmid: str
    title: str
    abstract: str
    journal: str
    year: int
    mesh_terms: list[str]
    doi: str


# Systematic search queries for comprehensive OA literature coverage.
# Designed to minimize overlap while covering all key OA biological domains.
# Each query independently fetches up to pubmed_max articles; duplicates
# are removed before LLM extraction.
SEARCH_QUERIES = [
    # 1. OA genetics, GWAS, and susceptibility loci
    '(osteoarthritis[MeSH]) AND (genetic susceptibility OR GWAS OR polymorphism OR genome-wide) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 2. Cartilage extracellular matrix biology and degradation
    '(cartilage[MeSH]) AND (extracellular matrix OR collagen degradation OR proteoglycan OR aggrecan) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 3. Chondrocyte biology: hypertrophy, differentiation, apoptosis
    '(chondrocyte[MeSH]) AND (hypertrophy OR differentiation OR apoptosis OR phenotype) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 4. OA drug targets and pharmacological interventions
    '(osteoarthritis/drug therapy[MeSH]) AND (drug target OR inhibitor OR pharmacological) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 5. Drug repurposing and repositioning in OA
    '(drug repurposing OR drug repositioning) AND (osteoarthritis OR cartilage OR chondrocyte)',

    # 6. Inflammation and synovial biology in OA
    '(osteoarthritis[MeSH]) AND (synovial OR synovitis OR inflammation OR IL-1 OR TNF OR NF-kappaB) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 7. Senescence, aging, and autophagy in cartilage
    '(chondrocyte OR cartilage) AND (senescence OR senolytic OR senomorphic OR autophagy OR mTOR OR FOXO OR SIRT1) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 8. TGF-beta, BMP, WNT, and Hedgehog signaling in cartilage
    '(cartilage OR chondrocyte) AND (TGF-beta OR BMP OR Wnt OR Hedgehog OR IHH OR FGF) AND (signaling OR pathway) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 9. Subchondral bone and bone-cartilage crosstalk
    '(osteoarthritis[MeSH]) AND (subchondral bone OR bone-cartilage OR osteochondral OR osteophyte) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 10. Mesenchymal stem cells and cartilage regeneration
    '(mesenchymal stem cells[MeSH]) AND (cartilage OR chondrogenesis OR chondrogenic) AND ("2015"[PDAT]:"2025"[PDAT])',

    # 11. Known OA genes: comprehensive molecular coverage
    '(SOX9 OR COL2A1 OR ACAN OR MMP13 OR ADAMTS4 OR ADAMTS5 OR COMP OR PRG4 OR RUNX2 OR GDF5 OR FRZB OR ASPN) AND (osteoarthritis OR cartilage)',

    # 12. OA biomarkers, clinical trials, and therapeutic outcomes
    '(osteoarthritis[MeSH]) AND (biomarker OR clinical trial OR therapeutic target OR disease-modifying) AND ("2015"[PDAT]:"2025"[PDAT])',
]


class PubMedFetcher:
    """Fetches and parses PubMed articles with checkpointing."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self.cache_dir / "pubmed_cache.sqlite"
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS articles (
                pmid TEXT PRIMARY KEY,
                title TEXT,
                abstract TEXT,
                journal TEXT,
                year INTEGER,
                mesh_terms TEXT,
                doi TEXT,
                fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fetch_state (
                query_hash TEXT PRIMARY KEY,
                total_count INTEGER,
                fetched_count INTEGER,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()

    def search_and_fetch(self, query: str, max_results: int = 500) -> list[PubMedArticle]:
        """Search PubMed and fetch article details."""
        query_hash = hashlib.sha256(query.encode()).hexdigest()

        conn = sqlite3.connect(str(self._db_path))
        state = conn.execute(
            "SELECT fetched_count FROM fetch_state WHERE query_hash = ?",
            (query_hash,),
        ).fetchone()

        logger.info(f"Searching PubMed: {query[:100]}...")

        try:
            handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results,
                                     sort="pub_date", usehistory="y")
            search_results = Entrez.read(handle)
            handle.close()
        except Exception as e:
            logger.error(f"PubMed search failed: {e}")
            conn.close()
            return []

        id_list = search_results.get("IdList", [])
        total = int(search_results.get("Count", 0))
        logger.info(f"PubMed search returned {total} results, fetching {len(id_list)}")

        conn.execute(
            "INSERT OR REPLACE INTO fetch_state VALUES (?, ?, ?, CURRENT_TIMESTAMP)",
            (query_hash, total, len(id_list)),
        )
        conn.commit()

        articles = []
        batch_size = 50
        for i in range(0, len(id_list), batch_size):
            batch = id_list[i:i + batch_size]
            for pmid in batch:
                existing = conn.execute(
                    "SELECT pmid, title, abstract, journal, year, mesh_terms, doi FROM articles WHERE pmid = ?",
                    (pmid,),
                ).fetchone()
                if existing:
                    articles.append(PubMedArticle(
                        pmid=existing[0], title=existing[1], abstract=existing[2],
                        journal=existing[3], year=existing[4],
                        mesh_terms=json.loads(existing[5]), doi=existing[6],
                    ))
                else:
                    article = self._fetch_single(pmid)
                    if article:
                        articles.append(article)
                        conn.execute(
                            "INSERT OR IGNORE INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
                            (article.pmid, article.title, article.abstract,
                             article.journal, article.year,
                             json.dumps(article.mesh_terms), article.doi),
                        )
                        conn.commit()
            if i + batch_size < len(id_list):
                time.sleep(0.34)  # NCBI rate limit: 3/sec

        conn.close()
        return articles

    def _fetch_single(self, pmid: str, max_retries: int = 3) -> Optional[PubMedArticle]:
        """Fetch a single PubMed article by PMID with exponential backoff."""
        for attempt in range(max_retries):
            try:
                handle = Entrez.efetch(db="pubmed", id=pmid, rettype="medline", retmode="text")
                record = Medline.read(handle)
                handle.close()
                break
            except Exception as e:
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    logger.warning(f"Fetch PMID {pmid} failed (attempt {attempt + 1}), retrying in {wait}s: {e}")
                    time.sleep(wait)
                else:
                    logger.error(f"Failed to fetch PMID {pmid} after {max_retries} attempts: {e}")
                    return None

        abstract = record.get("AB", "")
        if not abstract:
            return None

        return PubMedArticle(
            pmid=pmid,
            title=record.get("TI", ""),
            abstract=abstract,
            journal=record.get("JT", record.get("TA", "")),
            year=int(record.get("DP", "0")[:4]) if record.get("DP") else 0,
            mesh_terms=record.get("MH", []),
            doi=record.get("AID", [""])[0] if record.get("AID") else "",
        )

    def get_cached_articles(self, min_abstract_length: int = 100) -> list[PubMedArticle]:
        """Return all cached articles with non-trivial abstracts."""
        conn = sqlite3.connect(str(self._db_path))
        rows = conn.execute(
            "SELECT pmid, title, abstract, journal, year, mesh_terms, doi FROM articles "
            "WHERE abstract IS NOT NULL AND length(abstract) >= ?",
            (min_abstract_length,),
        ).fetchall()
        conn.close()
        return [
            PubMedArticle(
                pmid=r[0], title=r[1], abstract=r[2], journal=r[3],
                year=r[4], mesh_terms=json.loads(r[5]), doi=r[6],
            )
            for r in rows
        ]

    @property
    def article_count(self) -> int:
        conn = sqlite3.connect(str(self._db_path))
        count = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        conn.close()
        return count
