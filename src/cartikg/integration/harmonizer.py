"""Cross-database ID harmonization for CartiKG.

Maps entity identifiers across databases (NCBI Gene, UniProt, DrugBank, MeSH, etc.).
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# OA/Cartilage core gene set (literature-curated)
OA_CORE_GENES = {
    "SOX9": {"entrez": "6662", "uniprot": "P48436", "name": "SRY-box transcription factor 9"},
    "COL2A1": {"entrez": "1280", "uniprot": "P02458", "name": "collagen type II alpha 1 chain"},
    "ACAN": {"entrez": "176", "uniprot": "P16112", "name": "aggrecan"},
    "MMP13": {"entrez": "4322", "uniprot": "P45452", "name": "matrix metallopeptidase 13"},
    "ADAMTS5": {"entrez": "11096", "uniprot": "Q9UNA0", "name": "ADAM metallopeptidase with thrombospondin type 1 motif 5"},
    "ADAMTS4": {"entrez": "9507", "uniprot": "O75173", "name": "ADAM metallopeptidase with thrombospondin type 1 motif 4"},
    "MMP1": {"entrez": "4312", "uniprot": "P03956", "name": "matrix metallopeptidase 1"},
    "MMP3": {"entrez": "4314", "uniprot": "P08254", "name": "matrix metallopeptidase 3"},
    "MMP9": {"entrez": "4318", "uniprot": "P14780", "name": "matrix metallopeptidase 9"},
    "TIMP1": {"entrez": "7076", "uniprot": "P01033", "name": "TIMP metallopeptidase inhibitor 1"},
    "TIMP3": {"entrez": "7078", "uniprot": "P35625", "name": "TIMP metallopeptidase inhibitor 3"},
    "RUNX2": {"entrez": "860", "uniprot": "Q13950", "name": "RUNX family transcription factor 2"},
    "RUNX3": {"entrez": "864", "uniprot": "Q13761", "name": "RUNX family transcription factor 3"},
    "SP7": {"entrez": "121340", "uniprot": "Q8TDD2", "name": "Sp7 transcription factor (Osterix)"},
    "COL10A1": {"entrez": "1300", "uniprot": "Q03692", "name": "collagen type X alpha 1 chain"},
    "IHH": {"entrez": "3549", "uniprot": "Q14623", "name": "Indian hedgehog signaling molecule"},
    "PTHLH": {"entrez": "5744", "uniprot": "P12272", "name": "parathyroid hormone like hormone"},
    "PTH1R": {"entrez": "5745", "uniprot": "Q03431", "name": "parathyroid hormone 1 receptor"},
    "FGF2": {"entrez": "2247", "uniprot": "P09038", "name": "fibroblast growth factor 2"},
    "FGF18": {"entrez": "8817", "uniprot": "O76093", "name": "fibroblast growth factor 18"},
    "FGFR1": {"entrez": "2260", "uniprot": "P11362", "name": "fibroblast growth factor receptor 1"},
    "FGFR3": {"entrez": "2261", "uniprot": "P22607", "name": "fibroblast growth factor receptor 3"},
    "BMP2": {"entrez": "650", "uniprot": "P12643", "name": "bone morphogenetic protein 2"},
    "BMP4": {"entrez": "652", "uniprot": "P12644", "name": "bone morphogenetic protein 4"},
    "BMP7": {"entrez": "655", "uniprot": "P18075", "name": "bone morphogenetic protein 7"},
    "TGFB1": {"entrez": "7040", "uniprot": "P01137", "name": "transforming growth factor beta 1"},
    "TGFB3": {"entrez": "7043", "uniprot": "P10600", "name": "transforming growth factor beta 3"},
    "SMAD2": {"entrez": "4087", "uniprot": "Q15796", "name": "SMAD family member 2"},
    "SMAD3": {"entrez": "4088", "uniprot": "P84022", "name": "SMAD family member 3"},
    "WNT3A": {"entrez": "89780", "uniprot": "P56704", "name": "Wnt family member 3A"},
    "WNT5A": {"entrez": "7474", "uniprot": "P41221", "name": "Wnt family member 5A"},
    "CTNNB1": {"entrez": "1499", "uniprot": "P35222", "name": "catenin beta 1"},
    "GDF5": {"entrez": "8200", "uniprot": "P43026", "name": "growth differentiation factor 5"},
    "COMP": {"entrez": "1311", "uniprot": "P49747", "name": "cartilage oligomeric matrix protein"},
    "MATN3": {"entrez": "4148", "uniprot": "O15232", "name": "matrilin 3"},
    "PRG4": {"entrez": "10216", "uniprot": "Q92954", "name": "proteoglycan 4 (Lubricin)"},
    "IL1B": {"entrez": "3553", "uniprot": "P01584", "name": "interleukin 1 beta"},
    "IL6": {"entrez": "3569", "uniprot": "P05231", "name": "interleukin 6"},
    "TNF": {"entrez": "7124", "uniprot": "P01375", "name": "tumor necrosis factor"},
    "PTGS2": {"entrez": "5743", "uniprot": "P35354", "name": "prostaglandin-endoperoxide synthase 2"},
    "NOS2": {"entrez": "4843", "uniprot": "P35228", "name": "nitric oxide synthase 2"},
    "NFKB1": {"entrez": "4790", "uniprot": "P19838", "name": "nuclear factor kappa B subunit 1"},
    "RELA": {"entrez": "5970", "uniprot": "Q04206", "name": "RELA proto-oncogene, NF-kB subunit"},
    "HIF1A": {"entrez": "3091", "uniprot": "Q16665", "name": "hypoxia inducible factor 1 subunit alpha"},
    "VEGFA": {"entrez": "7422", "uniprot": "P15692", "name": "vascular endothelial growth factor A"},
    "CDKN1A": {"entrez": "1026", "uniprot": "P38936", "name": "cyclin dependent kinase inhibitor 1A (p21)"},
    "CDKN2A": {"entrez": "1029", "uniprot": "P42771", "name": "cyclin dependent kinase inhibitor 2A (p16)"},
    "TP53": {"entrez": "7157", "uniprot": "P04637", "name": "tumor protein p53"},
    "SIRT1": {"entrez": "23411", "uniprot": "Q96EB6", "name": "sirtuin 1"},
    "FOXO1": {"entrez": "2308", "uniprot": "Q12778", "name": "forkhead box O1"},
    "FOXO3": {"entrez": "2309", "uniprot": "O43524", "name": "forkhead box O3"},
    "MTOR": {"entrez": "2475", "uniprot": "P42345", "name": "mechanistic target of rapamycin kinase"},
    "AKT1": {"entrez": "207", "uniprot": "P31749", "name": "AKT serine/threonine kinase 1"},
    "NFE2L2": {"entrez": "4780", "uniprot": "Q16236", "name": "nuclear factor, erythroid 2 like 2 (Nrf2)"},
}


class IDHarmonizer:
    """Maps entity identifiers across databases."""

    def __init__(self):
        self._symbol_to_entrez = {}
        self._symbol_to_uniprot = {}
        self._entrez_to_symbol = {}
        self._uniprot_to_symbol = {}
        self._init_oa_core()

    def _init_oa_core(self):
        for symbol, data in OA_CORE_GENES.items():
            upper = symbol.upper()
            self._symbol_to_entrez[upper] = data["entrez"]
            self._symbol_to_uniprot[upper] = data["uniprot"]
            self._entrez_to_symbol[data["entrez"]] = upper
            self._uniprot_to_symbol[data["uniprot"]] = upper

    def symbol_to_entrez(self, symbol: str) -> str:
        return self._symbol_to_entrez.get(symbol.upper(), "")

    def symbol_to_uniprot(self, symbol: str) -> str:
        return self._symbol_to_uniprot.get(symbol.upper(), "")

    def entrez_to_symbol(self, entrez_id: str) -> str:
        return self._entrez_to_symbol.get(str(entrez_id), "")

    def normalize_gene_id(self, identifier: str) -> dict:
        """Try to normalize a gene identifier to all known formats."""
        identifier = identifier.strip().upper()
        result = {"symbol": identifier, "entrez": "", "uniprot": ""}

        # Check if it's already a known symbol
        if identifier in self._symbol_to_entrez:
            result["entrez"] = self._symbol_to_entrez[identifier]
            result["uniprot"] = self._symbol_to_uniprot.get(identifier, "")
            return result

        # Check if it's an Entrez ID
        if identifier.isdigit() and identifier in self._entrez_to_symbol:
            result["symbol"] = self._entrez_to_symbol[identifier]
            result["entrez"] = identifier
            result["uniprot"] = self._symbol_to_uniprot.get(result["symbol"], "")
            return result

        # Check if it's a UniProt ID
        if identifier in self._uniprot_to_symbol:
            symbol = self._uniprot_to_symbol[identifier]
            result["symbol"] = symbol
            result["entrez"] = self._symbol_to_entrez.get(symbol, "")
            result["uniprot"] = identifier
            return result

        return result

    @property
    def all_oa_genes(self) -> set[str]:
        return set(self._symbol_to_entrez.keys())

    def get_gene_info(self, symbol: str) -> dict:
        return OA_CORE_GENES.get(symbol.upper(), {})
