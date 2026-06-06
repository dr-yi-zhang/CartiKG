"""STRING PPI database integration.

Downloads and parses protein-protein interaction data from STRING (v12).
Filters for interactions relevant to cartilage/OA biology.
"""

import gzip
import logging
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)

STRING_URL = "https://stringdb-downloads.org/download/protein.links.v12.0/"
STRING_INFO_URL = "https://stringdb-downloads.org/download/protein.info.v12.0/"


class STRINGIntegrator:
    """Integrates STRING PPI data into the CartiKG knowledge graph."""

    def __init__(self, data_dir: Path, species: int = 9606):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.species = species  # 9606 = human
        self._alias_map: dict[str, str] = {}  # ENSP -> gene symbol

    def download(self) -> Path:
        """Download STRING PPI links file (if not cached)."""
        url = f"{STRING_URL}{self.species}.protein.links.v12.0.txt.gz"
        local_path = self.data_dir / f"{self.species}.protein.links.v12.0.txt.gz"

        if local_path.exists():
            logger.info(f"STRING data already cached at {local_path}")
            return local_path

        logger.info(f"Downloading STRING PPI data from {url}...")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Downloaded STRING data to {local_path}")
        return local_path

    def download_info(self) -> Path:
        """Download STRING protein info (alias mapping)."""
        url = f"{STRING_INFO_URL}{self.species}.protein.info.v12.0.txt.gz"
        local_path = self.data_dir / f"{self.species}.protein.info.v12.0.txt.gz"

        if local_path.exists():
            return local_path

        logger.info(f"Downloading STRING info from {url}...")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        return local_path

    def load_alias_map(self) -> dict[str, str]:
        """Load ENSP -> gene symbol mapping."""
        if self._alias_map:
            return self._alias_map

        info_path = self.download_info()
        with gzip.open(info_path, "rt") as f:
            for line in f:
                if line.startswith("protein_id"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    ensp = parts[0]
                    symbol = parts[1]
                    self._alias_map[ensp] = symbol
        logger.info(f"Loaded {len(self._alias_map)} STRING protein aliases")
        return self._alias_map

    def get_ppi_edges(self, min_score: int = 700) -> list[dict]:
        """Get high-confidence PPI edges from STRING.

        Returns list of {protein_a: ENSP, protein_b: ENSP, score: int, combined_score: int}
        """
        links_path = self.download()
        edges = []
        with gzip.open(links_path, "rt") as f:
            for line in f:
                if line.startswith("protein1"):
                    continue
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                p1 = parts[0]
                p2 = parts[1]
                score = int(parts[2])
                if score >= min_score:
                    edges.append({
                        "protein_a": p1,
                        "protein_b": p2,
                        "combined_score": score,
                    })
        logger.info(f"Loaded {len(edges)} PPI edges (score >= {min_score})")
        return edges

    def get_ppi_for_genes(self, gene_symbols: set[str], min_score: int = 400) -> list[dict]:
        """Get PPI edges where BOTH proteins map to the given gene symbols.

        Returns edges with gene symbols instead of ENSP IDs.
        """
        alias = self.load_alias_map()
        all_edges = self.get_ppi_edges(min_score=min_score)
        relevant = []
        for edge in all_edges:
            sym_a = alias.get(edge["protein_a"], "")
            sym_b = alias.get(edge["protein_b"], "")
            if sym_a in gene_symbols and sym_b in gene_symbols:
                relevant.append({
                    "symbol_a": sym_a,
                    "symbol_b": sym_b,
                    "ensp_a": edge["protein_a"],
                    "ensp_b": edge["protein_b"],
                    "combined_score": edge["combined_score"],
                })

        logger.info(f"Found {len(relevant)} PPI edges relevant to queried genes")
        return relevant
