"""Gene symbol normalization for LLM-extracted entities.

Maps common non-standard gene names (full protein names, alternative
nomenclature, lowercase variants) to canonical HGNC symbols so that
symbol-based matching in multi-hop traversal correctly bridges drug-target
and disease-association edges.
"""

# Mapping from non-standard gene names to HGNC symbols.
# Only includes mappings where the target is unambiguous.
# Names like "MMPs", "matrix-degrading enzymes", "chondrocyte-related genes"
# are intentionally absent — they cannot be mapped to a single gene.
GENE_NAME_NORMALIZE: dict[str, str] = {
    # --- Collagens ---
    "Collagen Type II": "COL2A1",
    "collagen II": "COL2A1",
    "type II collagen": "COL2A1",
    "Col2alpha1": "COL2A1",
    "Collagen Type I": "COL1A1",
    "collagen I": "COL1A1",
    "type I collagen": "COL1A1",
    "Collagen Type III": "COL3A1",
    "Collagen III": "COL3A1",
    "collagen III": "COL3A1",
    "Col10alpha1": "COL10A1",
    "collagen X": "COL10A1",
    "type X collagen": "COL10A1",
    "Collagen Type X": "COL10A1",

    # --- MMPs / ADAMTS ---
    "Matrix Metalloproteinase 13": "MMP13",
    "Matrix Metalloproteinase 1": "MMP1",
    "Matrix Metalloproteinase 2": "MMP2",
    "Matrix Metalloproteinase 3": "MMP3",
    "Matrix Metalloproteinase 9": "MMP9",
    "MT1-MMP": "MMP14",

    # --- Aggrecan ---
    "aggrecan": "ACAN",
    "Aggrecan": "ACAN",

    # --- Transcription factors ---
    "Runx-2": "RUNX2",
    "Runx1": "RUNX1",
    "Runx2": "RUNX2",
    "Nrf2": "NFE2L2",
    "PPARgamma": "PPARG",
    "NF-kappaB": "NFKB1",
    "NF-KappaB": "NFKB1",
    "NF-KappaB Inhibitor alpha": "NFKBIA",
    "c-Fos": "FOS",
    "HIF-2alpha": "EPAS1",
    "PGC1alpha": "PPARGC1A",
    "Sox9": "SOX9",
    "sox9": "SOX9",

    # --- Interleukins / cytokines ---
    "Interleukin-10": "IL10",
    "Interleukin-8": "CXCL8",
    "IL-1beta": "IL1B",
    "IL1-alpha": "IL1A",
    "IL-1Ra": "IL1RN",
    "IL-6": "IL6",
    "IL-1": "IL1B",

    # --- Apoptosis / cell cycle ---
    "Caspase-3": "CASP3",
    "Bcl-2": "BCL2",
    "Bax": "BAX",
    "Beclin-1": "BECN1",
    "Cyclin D1": "CCND1",

    # --- Signaling ---
    "TGF-beta1": "TGFB1",
    "TGFbetaRI": "TGFBR1",
    "TNF-alpha": "TNF",
    "Ihh": "IHH",
    "GSK-3beta": "GSK3B",
    "Src": "SRC",
    "MyD88": "MYD88",
    "iNOS": "NOS2",
    "eNOS": "NOS3",
    "HO-1": "HMOX1",
    "COX-2": "PTGS2",
    "COX2": "PTGS2",

    # --- Growth factors ---
    "Nerve growth factor": "NGF",

    # --- Hormones / receptors ---
    "leptin": "LEP",
    "glucocorticoid receptor": "NR3C1",

    # --- Enzymes ---
    "AMPK": "PRKAA1",
    "C-Reactive Protein": "CRP",
    "15-PGDH": "HPGD",
    "12/15-LOX": "ALOX15",
    "5-LOX": "ALOX5",
    "11beta-HSD2": "HSD11B2",
    "SDF-1": "CXCL12",
    "LOX-1": "OLR1",

    # --- Other common ---
    "TIMP-1": "TIMP1",
    "ASIC1a": "ASIC1",
    "HIF-1alpha": "HIF1A",
    "PPARalpha": "PPARA",
    "PPARdelta": "PPARD",
    "PPARgamma coactivator 1alpha": "PPARGC1A",

    # --- Round 2: additional common non-standard names ---
    "PTHrP": "PTHLH",
    "Rac1": "RAC1",
    "cathepsin K": "CTSK",
    "Piezo1": "PIEZO1",
    "Cnr2": "CNR2",
    "PLCgamma1": "PLCG1",
    "endothelin 1": "EDN1",
    "IL-17a": "IL17A",
    "Connective Tissue Growth Factor": "CCN2",
    "Cyto-c": "CYCS",
    "Cartilage Oligomeric Matrix Protein": "COMP",
    "Atg7": "ATG7",
    "HtrA1": "HTRA1",
    "caspase9": "CASP9",
    "Atg5": "ATG5",
    "Parkin": "PRKN",
    "Interferon gamma": "IFNG",
    "Superoxide Dismutase": "SOD1",
    "TRAcP 5A": "ACP5",
    "Soluble biglycan": "BGN",
    "Nav1.7": "SCN9A",
    "ERK1/2": "MAPK3",
    "mPGES-1": "PTGES",
    "A2A receptor": "ADORA2A",
    "Monoacylglycerol Lipase": "MGLL",
    "A2B receptor": "ADORA2B",
    "A3 receptor": "ADORA3",
    "Caspase-1": "CASP1",
    "Caspase-9": "CASP9",
    "Collagen IV": "COL4A1",
    "Collagen VI": "COL6A1",
    "Collagen IX": "COL9A1",
    "Collagen XI": "COL11A1",
    "Elastin": "ELN",
    "Fibronectin": "FN1",
    "Perlecan": "HSPG2",
    "Decorin": "DCN",
    "COMP protein": "COMP",
    "IGF-1": "IGF1",
    "BMP-2": "BMP2",
    "BMP-7": "BMP7",
    "TGF-beta": "TGFB1",
    "TGF-beta2": "TGFB2",
    "TGF-beta3": "TGFB3",
    "FGF-2": "FGF2",
    "FGF-18": "FGF18",
    "VEGF": "VEGFA",
    "PDGF": "PDGFB",
    "EGF": "EGF",
    "HGF": "HGF",
    "IGF-I": "IGF1",
    "IL-4": "IL4",
    "IL-10": "IL10",
    "IL-13": "IL13",
    "IL-17": "IL17A",
    "MCP-1": "CCL2",
    "RANTES": "CCL5",
    "TGF-alpha": "TGFA",
    "CTGF": "CCN2",
    "Osteocalcin": "BGLAP",
    "Osteopontin": "SPP1",
    "Osteonectin": "SPARC",
    "Alkaline Phosphatase": "ALPL",
    "Lubricin": "PRG4",
    "Fibromodulin": "FMOD",
    "Biglycan": "BGN",
    "Lumican": "LUM",

    # --- Hyphenated / case variants (caught by regex too, but explicit is safer) ---
    "MMP-1": "MMP1",
    "MMP-2": "MMP2",
    "MMP-3": "MMP3",
    "MMP-8": "MMP8",
    "MMP-9": "MMP9",
    "MMP-13": "MMP13",
    "MMP-14": "MMP14",
    "ADAMTS-4": "ADAMTS4",
    "ADAMTS-5": "ADAMTS5",
    "TIMP-3": "TIMP3",
    "COL2": "COL2A1",
    "Col2": "COL2A1",
    "COL-2": "COL2A1",

    # --- Case variants of HGNC symbols ---
    "mTOR": "MTOR",
    "Smad2": "SMAD2",
    "Smad3": "SMAD3",
    "Smad4": "SMAD4",
    "Smad7": "SMAD7",
    "P53": "TP53",
    "p53": "TP53",
    "Akt": "AKT1",
    "Akt1": "AKT1",
    "Akt2": "AKT2",
    "Becn1": "BECN1",
    "BECN-1": "BECN1",

    # --- NF-kB variants ---
    "NF-kappa B": "NFKB1",
    "NF-κB": "NFKB1",
    "NF-kB": "NFKB1",
    "NFkB": "NFKB1",
    "NFkappaB": "NFKB1",

    # --- Protein names → gene symbols ---
    "Activin A": "INHBA",
    "Adiponectin": "ADIPOQ",
    "Alpha-2-macroglobulin": "A2M",
    "Amphiregulin": "AREG",
    "Annexin A1": "ANXA1",
    "Annexin A2": "ANXA2",
    "Asporin": "ASPN",
    "Agrin": "AGRN",
    "Apelin-13": "APLN",
    "ATP citrate lyase": "ACLY",
    "BiP": "HSPA5",
    "C-reactive protein": "CRP",
    "C/EBPbeta": "CEBPB",
    "CEBPB": "CEBPB",
    "Galectin-3": "LGALS3",
    "Resistin": "RETN",
    "Vimentin": "VIM",
    "Clusterin": "CLU",
    "Thrombospondin-1": "THBS1",
    "Tenascin-C": "TNC",
    "Versican": "VCAN",
    "Syndecan-4": "SDC4",
    "Fetuin-A": "AHSG",
    "Adipsin": "CFD",
    "Leptin receptor": "LEPR",

    # --- Receptor/enzyme full names ---
    "AP-2alpha": "TFAP2A",
    "BMP type 1 receptor": "BMPR1A",
    "BMPR-IA": "BMPR1A",
    "BMP-8a": "BMP8A",
    "BMP-9": "GDF2",
    "Ang-1": "ANGPT1",
    "BCL-2": "BCL2",
    "Bcl-x(L)": "BCL2L1",
    "CD25": "IL2RA",
    "C-X-C motif chemokine 9": "CXCL9",
    "C4ST-1": "CHST11",

    # --- microRNAs ---
    "miR-140": "MIR140",
    "miR-146a": "MIR146A",
    "miR-155": "MIR155",
    "miR-124-3p": "MIR124-3",

    # --- Common non-standard names that cause duplicates ---
    "beta-catenin": "CTNNB1",
    "β-catenin": "CTNNB1",
    "b-catenin": "CTNNB1",
    "Filamin A": "FLNA",
    "filamin A": "FLNA",
    "Kindlin-2": "FERMT2",
    "kindlin-2": "FERMT2",
    "Integrin beta1": "ITGB1",
    "integrin beta1": "ITGB1",
    "p16INK4a": "CDKN2A",
    "p16": "CDKN2A",
    "p21": "CDKN1A",
    "p65": "RELA",
    "RelA": "RELA",
    "CBFbeta": "CBFB",
    "CBFβ": "CBFB",
    "IkappaB": "NFKBIA",
    "IκB": "NFKBIA",
    "IKKbeta": "IKBKB",
    "IL-18": "IL18",
    "IL-1alpha": "IL1A",
    "IL-1beta": "IL1B",
    "IL-1β": "IL1B",
    "TrkA": "NTRK1",
    "FGFR-3": "FGFR3",
    "FGFR-1": "FGFR1",
    "ALK5": "TGFBR1",
    "ALK1": "ACVRL1",
    "Wnt3a": "WNT3A",
    "Wnt5a": "WNT5A",
    "Wnt-3a": "WNT3A",
    "Wnt-5a": "WNT5A",
    "SFRP3": "FRZB",
    "sFRP3": "FRZB",
    "stromelysin-1": "MMP3",
    "Stromelysin": "MMP3",
    "collagenase-3": "MMP13",
    "aggrecanase-1": "ADAMTS4",
    "aggrecanase-2": "ADAMTS5",
    "Aggrecanase-1": "ADAMTS4",
    "Aggrecanase-2": "ADAMTS5",

    # --- Receptor names with hyphens ---
    "alpha-Klotho": "KL",
    "alpha-klotho": "KL",
    "PDL-1": "CD274",
    "PD-L1": "CD274",
    "CSF-1": "CSF1",
    "CSF-1R": "CSF1R",
    "CCN4/WISP1": "WISP1",
    "TLR-3": "TLR3",
    "TLR-9": "TLR9",
    "TLR-10": "TLR10",
    "TLR-4": "TLR4",
    "FGFR-2": "FGFR2",
    "RANK": "TNFRSF11A",
    "RANKL": "TNFSF11",
    "OPG": "TNFRSF11B",
    "DKK-1": "DKK1",
    "DKK-3": "DKK3",
    # --- Immune marker aliases ---
    "CD64": "FCGR1A",
    "HLA-DR": "HLA-DRA",
}


_CASE_INSENSITIVE_MAP: dict[str, str] | None = None


def _get_ci_map() -> dict[str, str]:
    global _CASE_INSENSITIVE_MAP
    if _CASE_INSENSITIVE_MAP is None:
        _CASE_INSENSITIVE_MAP = {k.lower(): v for k, v in GENE_NAME_NORMALIZE.items()}
    return _CASE_INSENSITIVE_MAP


import re

_HYPHEN_GENE_RE = re.compile(
    r"^(MMP|ADAMTS|COL|IL|BMP|FGF|TGF|TIMP|CASP|BCL|BECN|ANG|IGF|VEGF|PDGF|"
    r"CXCL|CCL|MIR|SOD|HSD|NFE|NOS|GDF|WNT|FZD|DKK|SFRP|FGFR|BMPR|TGFBR|"
    r"SMAD|RUNX|STAT|JAK|ERK|JNK|SRC|ABL|KIT|TLR|CSF|ADAM)-?(\d+\w*)$",
    re.IGNORECASE,
)

_HGNC_LIKE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{1,14}$")

_PHOSPHO_RE = re.compile(r"^p-(.+)$", re.IGNORECASE)


def normalize_gene_symbol(raw_name: str) -> str:
    """Return the canonical HGNC symbol for a gene name, or the original
    name if no mapping exists.

    Applies three layers of normalization:
    1. Exact dictionary lookup in GENE_NAME_NORMALIZE
    2. Case-insensitive dictionary lookup
    3. Pattern-based rules (hyphen stripping, uppercasing short symbols)
    """
    if not raw_name:
        return raw_name

    # 1. Exact match
    if raw_name in GENE_NAME_NORMALIZE:
        return GENE_NAME_NORMALIZE[raw_name]

    # 2. Case-insensitive match
    ci = _get_ci_map()
    lower = raw_name.lower()
    if lower in ci:
        return ci[lower]

    # 3. Strip "p-" prefix (phosphorylated form → base gene)
    m = _PHOSPHO_RE.match(raw_name)
    if m:
        return normalize_gene_symbol(m.group(1))

    # 4. Remove hyphen in patterns like MMP-13 → MMP13
    m = _HYPHEN_GENE_RE.match(raw_name)
    if m:
        return (m.group(1) + m.group(2)).upper()

    # 5. Short alphanumeric names that look like gene symbols → uppercase
    if _HGNC_LIKE_RE.match(raw_name) and any(c.islower() for c in raw_name):
        candidate = raw_name.upper()
        if candidate != raw_name:
            return candidate

    return raw_name
