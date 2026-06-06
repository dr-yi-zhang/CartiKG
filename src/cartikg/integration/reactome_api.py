"""Reactome pathway database integration.

Fetches pathway data via the Reactome Content Service REST API.
Focuses on pathways relevant to cartilage biology and OA.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

REACTOME_BASE = "https://reactome.org/ContentService"

# Cartilage/OA-relevant pathways (Reactome stable IDs)
CARTILAGE_PATHWAYS = [
    ("R-HSA-1474244", "Extracellular matrix organization"),
    ("R-HSA-1474228", "Degradation of the extracellular matrix"),
    ("R-HSA-1442490", "Collagen degradation"),
    ("R-HSA-1592389", "Activation of Matrix Metalloproteinases"),
    ("R-HSA-3000178", "ECM proteoglycans"),
    ("R-HSA-2022090", "Assembly of collagen fibrils and other multimeric structures"),
    ("R-HSA-9006934", "Signaling by Receptor Tyrosine Kinases"),
    ("R-HSA-201451", "Signaling by BMP"),
    ("R-HSA-170834", "Signaling by TGF-beta Receptor Complex"),
    ("R-HSA-195721", "Signaling by WNT"),
    ("R-HSA-5357801", "Programmed Cell Death"),
    ("R-HSA-449147", "Signaling by Interleukins"),
    ("R-HSA-6785807", "Interleukin-4 and Interleukin-13 signaling"),
    ("R-HSA-9020702", "Interleukin-1 signaling"),
    ("R-HSA-2559583", "Cellular Senescence"),
    ("R-HSA-2559580", "Oxidative Stress Induced Senescence"),
    ("R-HSA-3371453", "Regulation of RUNX2 expression and activity"),
    ("R-HSA-8949273", "RUNX3 regulates bone/cartilage development"),
    ("R-HSA-5662702", "Hedgehog 'on' state"),
    ("R-HSA-381426", "Regulation of Insulin-like Growth Factor (IGF) transport"),
]


class ReactomeIntegrator:
    """Integrates Reactome pathway data into CartiKG."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_pathway_genes(self, pathway_id: str) -> list[str]:
        """Get all gene symbols participating in a pathway (cached locally)."""
        cache_file = self.data_dir / f"{pathway_id.replace(':', '_')}_genes.json"
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text())
            except (json.JSONDecodeError, OSError):
                pass

        url = f"{REACTOME_BASE}/data/participants/{pathway_id}/referenceEntities"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            genes = set()
            for entity in data:
                gene_names = entity.get("geneName", [])
                if isinstance(gene_names, list) and gene_names:
                    genes.update(gene_names)
            result = sorted(genes)
            cache_file.write_text(json.dumps(result))
            return result
        except Exception as e:
            logger.error(f"Failed to fetch pathway {pathway_id}: {e}")
            return []

    def get_cartilage_pathways(self) -> list[dict]:
        """Get cartilage/OA-relevant pathways with their genes."""
        results = []
        for pid, pname in CARTILAGE_PATHWAYS:
            genes = self.get_pathway_genes(pid)
            results.append({
                "pathway_id": pid,
                "pathway_name": pname,
                "genes": genes,
            })
            if genes:
                logger.info(f"  {pname}: {len(genes)} genes")
        return results

    def get_pathway_hierarchy(self, pathway_id: str) -> list[dict]:
        """Get pathway hierarchy (parents/children)."""
        url = f"{REACTOME_BASE}/data/event/{pathway_id}/ancestors"
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            logger.error(f"Failed to fetch hierarchy for {pathway_id}: {e}")
            return []

    def search_pathways(self, query: str, species: str = "Homo sapiens") -> list[dict]:
        """Search Reactome for pathways matching a query."""
        url = f"{REACTOME_BASE}/search/query"
        params = {"query": query, "species": species, "types": "Pathway"}
        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            results = []
            for entry in data.get("results", [])[:20]:
                for e in entry.get("entries", []):
                    results.append({
                        "id": e.get("stId", ""),
                        "name": e.get("name", ""),
                        "species": e.get("species", ""),
                    })
            return results
        except Exception as e:
            logger.error(f"Pathway search failed: {e}")
            return []
