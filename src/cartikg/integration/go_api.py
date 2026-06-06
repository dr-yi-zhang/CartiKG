"""Gene Ontology (GO) integration.

Downloads and parses GO annotations for human genes.
Uses the goa_human.gaf.gz file from EBI.
"""

import gzip
import logging
from collections import defaultdict
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

GOA_URL = "https://ftp.ebi.ac.uk/pub/databases/GO/goa/HUMAN/goa_human.gaf.gz"
GO_OBO_URL = "https://purl.obolibrary.org/obo/go.obo"

CHONDROCYTE_GO_TERMS: dict[str, str] = {
    "GO:0051216": "cartilage development",
    "GO:0002062": "chondrocyte differentiation",
    "GO:0003417": "growth plate cartilage development",
    "GO:0032332": "positive regulation of chondrocyte differentiation",
    "GO:0002063": "chondrocyte development",
    "GO:0048705": "skeletal system morphogenesis",
    "GO:0001501": "skeletal system development",
    "GO:0030198": "extracellular matrix organization",
    "GO:0030199": "collagen fibril organization",
    "GO:0030574": "collagen catabolic process",
    "GO:0022617": "extracellular matrix disassembly",
    "GO:0035987": "endochondral ossification",
    "GO:0001958": "endochondral bone morphogenesis",
    "GO:0060173": "limb development",
    "GO:0001503": "ossification",
    "GO:0031012": "extracellular matrix",
    "GO:0005581": "collagen trimer",
    "GO:0005201": "extracellular matrix structural constituent",
    "GO:0005518": "collagen binding",
    "GO:0010468": "regulation of gene expression",
    "GO:0006357": "regulation of transcription by RNA polymerase II",
}

ASPECT_TO_NAMESPACE: dict[str, str] = {
    "P": "biological_process",
    "F": "molecular_function",
    "C": "cellular_component",
}


class GOIntegrator:
    """Integrates Gene Ontology annotations into CartiKG."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_annotations(self) -> Path:
        """Download GOA human annotations file."""
        local_path = self.data_dir / "goa_human.gaf.gz"
        if local_path.exists():
            return local_path

        logger.info(f"Downloading GO annotations from {GOA_URL}...")
        response = requests.get(GOA_URL, stream=True, timeout=600)
        response.raise_for_status()
        with open(local_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info(f"Downloaded to {local_path}")
        return local_path

    def get_chondrocyte_go_terms(self) -> list[str]:
        """Return GO term IDs relevant to cartilage/chondrocyte biology."""
        return list(CHONDROCYTE_GO_TERMS.keys())

    def parse_annotations(self, gene_symbols: set[str] = None) -> dict[str, list[dict]]:
        """Parse GO annotations, optionally filtering by gene symbols.

        Returns: {gene_symbol: [{go_id, go_term, namespace, evidence_code}, ...]}
        """
        gaf_path = self.download_annotations()
        gene_annotations: dict[str, list[dict]] = defaultdict(list)

        with gzip.open(gaf_path, "rt") as f:
            for line in f:
                if line.startswith("!"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 13:
                    continue

                symbol = parts[2]
                go_id = parts[4]
                evidence = parts[6]
                aspect = parts[8] if len(parts) > 8 else ""
                qualifier = parts[3]

                if gene_symbols and symbol not in gene_symbols:
                    continue
                if qualifier.startswith("NOT"):
                    continue

                go_term_name = CHONDROCYTE_GO_TERMS.get(go_id, go_id)
                namespace = ASPECT_TO_NAMESPACE.get(aspect, aspect)

                gene_annotations[symbol].append({
                    "go_id": go_id,
                    "go_term": go_term_name,
                    "namespace": namespace,
                    "evidence_code": evidence,
                })

        logger.info(f"Parsed GO annotations for {len(gene_annotations)} genes")
        return dict(gene_annotations)
