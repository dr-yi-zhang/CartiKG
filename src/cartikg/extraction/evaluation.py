"""Evaluation module for LLM relation extraction.

Provides a curated benchmark corpus and scoring functions
for strict/relaxed precision, recall, F1, and entity-type accuracy.
"""

import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from cartikg.graph.gene_normalize import normalize_gene_symbol

logger = logging.getLogger(__name__)


@dataclass
class EvalMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    entity_type_accuracy: float
    edge_mapping_accuracy: float


GOLD_STANDARD = [
    # Benchmark record BENCH-TRAIN-01: MMP13 in OA cartilage
    {
        "pmid": "BENCH-TRAIN-01",
        "title": "MMP13 is a critical mediator of cartilage destruction in osteoarthritis.",
        "abstract": "Matrix metalloproteinase 13 (MMP13) is a major collagenase that degrades type II collagen in articular cartilage. MMP13 expression is upregulated in osteoarthritic chondrocytes and its activity drives cartilage erosion. Selective MMP13 inhibition reduces cartilage degradation in animal models of OA.",
        "triplets": [
            {"subject": {"name": "MMP13", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "MMP13", "type": "Gene"}, "relation": "EXPRESSED_IN", "object": {"name": "chondrocyte", "type": "CellType"}, "confidence": 0.90},
            {"subject": {"name": "MMP13", "type": "Gene"}, "relation": "PARTICIPATES_IN", "object": {"name": "cartilage degradation", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-02: SOX9-COL2A1 axis in cartilage
    {
        "pmid": "BENCH-TRAIN-02",
        "title": "SOX9 directly regulates COL2A1 expression during chondrogenesis.",
        "abstract": "SOX9 is the master transcription factor for chondrogenesis. It directly binds to the enhancer region of COL2A1 and activates its transcription. Mutations in SOX9 cause campomelic dysplasia, characterized by severe cartilage hypoplasia. TGF-beta signaling upregulates SOX9 expression via Smad2/3 phosphorylation.",
        "triplets": [
            {"subject": {"name": "SOX9", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "SOX9", "type": "Gene"}, "relation": "PARTICIPATES_IN", "object": {"name": "chondrogenesis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "SOX9", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "campomelic dysplasia", "type": "Disease"}, "confidence": 0.80},
        ]
    },
    # Benchmark record BENCH-TRAIN-03: Kartogenin chondroprotection
    {
        "pmid": "BENCH-TRAIN-03",
        "title": "Kartogenin promotes chondrocyte differentiation and cartilage repair via SOX9 activation.",
        "abstract": "Kartogenin (KGN) is a small molecule that promotes chondrocyte differentiation by activating SOX9 and downstream cartilage matrix genes including COL2A1 and ACAN. In a rat OA model, intra-articular KGN injection reduced cartilage degeneration scores by 60%. KGN treatment upregulated aggrecan and type II collagen expression while suppressing MMP13 and ADAMTS5 levels.",
        "triplets": [
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "ACTIVATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "ADAMTS5", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-04: Melatonin and OA
    {
        "pmid": "BENCH-TRAIN-04",
        "title": "Melatonin attenuates osteoarthritis progression through inhibition of NF-kappaB and MMP13.",
        "abstract": "Melatonin demonstrates chondroprotective effects in vitro and in vivo. In IL-1beta-stimulated human chondrocytes, melatonin suppressed NF-kappaB activation and reduced MMP13, ADAMTS4, and ADAMTS5 expression. Melatonin also decreased inflammatory cytokines IL6 and TNF production. In a mouse OA model, intraperitoneal melatonin injection reduced OARSI scores and preserved cartilage integrity.",
        "triplets": [
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "NFKB1", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "ADAMTS4", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "ADAMTS5", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "IL6", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "TNF", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Melatonin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-05: Isoginkgetin and OA
    {
        "pmid": "BENCH-TRAIN-05",
        "title": "Isoginkgetin suppresses NF-kappaB signaling and promotes extracellular matrix synthesis in OA chondrocytes.",
        "abstract": "Isoginkgetin, a biflavonoid from Ginkgo biloba, inhibits NF-kappaB nuclear translocation and reduces MMP3 expression in osteoarthritic chondrocytes. Isoginkgetin treatment upregulated COL2A1 and ACAN mRNA levels while suppressing senescence-associated beta-galactosidase activity. These effects were mediated through SIRT1 activation and FOXO3 deacetylation.",
        "triplets": [
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "NFKB1", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP3", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "ACTIVATES", "object": {"name": "SIRT1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Isoginkgetin", "type": "Drug"}, "relation": "ACTIVATES", "object": {"name": "FOXO3", "type": "Gene"}, "confidence": 0.80},
        ]
    },
    # Benchmark record BENCH-TRAIN-06: DKK1 and FRZB in OA
    {
        "pmid": "BENCH-TRAIN-06",
        "title": "WNT signaling antagonists DKK1 and FRZB are downregulated in osteoarthritis cartilage.",
        "abstract": "DKK1 and FRZB are extracellular antagonists of WNT signaling. Both genes show significantly reduced expression in OA cartilage compared to normal cartilage, correlating with increased beta-catenin (CTNNB1) activity. DKK1 expression inversely correlates with OA radiographic severity (Kellgren-Lawrence grade). FRZB polymorphisms are associated with hip OA susceptibility in GWAS. IHH expression is elevated in OA cartilage and correlates with disease grade.",
        "triplets": [
            {"subject": {"name": "DKK1", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "FRZB", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "IHH", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "DKK1", "type": "Gene"}, "relation": "INHIBITS", "object": {"name": "CTNNB1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "FRZB", "type": "Gene"}, "relation": "INHIBITS", "object": {"name": "CTNNB1", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-07: Polydatin in OA
    {
        "pmid": "BENCH-TRAIN-07",
        "title": "Polydatin protects chondrocytes from IL-1beta-induced inflammation and matrix degradation.",
        "abstract": "Polydatin, a resveratrol glucoside, protected human chondrocytes from IL-1beta-induced apoptosis and matrix degradation. Polydatin treatment suppressed COX-2 (PTGS2) and MMP13 expression while restoring COL2A1 and ACAN levels. These chondroprotective effects were mediated through activation of the Nrf2 antioxidant pathway and inhibition of NF-kappaB signaling.",
        "triplets": [
            {"subject": {"name": "Polydatin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "PTGS2", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Polydatin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Polydatin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Polydatin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Polydatin", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "NFKB1", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-08: Ketorolac COX-2 inhibition in OA pain
    {
        "pmid": "BENCH-TRAIN-08",
        "title": "COX-2 selective inhibition by ketorolac provides effective analgesia in knee osteoarthritis.",
        "abstract": "Ketorolac tromethamine is an FDA-approved non-steroidal anti-inflammatory drug (NSAID) that inhibits cyclooxygenase-2 (COX-2/PTGS2). In a randomized controlled trial of knee OA patients, ketorolac significantly reduced WOMAC pain scores compared to placebo. COX-2 inhibition reduces prostaglandin E2 synthesis in inflamed synovial tissue, providing both analgesic and anti-inflammatory effects in OA.",
        "triplets": [
            {"subject": {"name": "Ketorolac", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "PTGS2", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Ketorolac", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TRAIN-09: MMP3 OA biomarker
    {
        "pmid": "BENCH-TRAIN-09",
        "title": "MMP3 as a diagnostic biomarker and therapeutic target in knee osteoarthritis.",
        "abstract": "Matrix metalloproteinase 3 (MMP3/stromelysin-1) levels are significantly elevated in synovial fluid and serum of OA patients compared to healthy controls. MMP3 degrades proteoglycans and activates other MMPs including MMP1 and MMP9. Serum MMP3 levels correlate with radiographic OA progression (joint space narrowing) over 5-year follow-up.",
        "triplets": [
            {"subject": {"name": "MMP3", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "MMP3", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "MMP1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "MMP3", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "MMP9", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-10: Platelet lysate for OA
    {
        "pmid": "BENCH-TRAIN-10",
        "title": "Platelet lysate suppresses MMP13 expression and promotes cartilage matrix synthesis in vitro.",
        "abstract": "Human platelet lysate (hPL) contains growth factors including TGF-beta1, PDGF, and IGF-1. Treatment of OA chondrocytes with hPL significantly reduced MMP13 expression and increased COL2A1 and ACAN mRNA levels. The anabolic effects of hPL were mediated through TGF-beta/Smad2/3 signaling and were partially blocked by TGF-beta receptor inhibitor SB-431542.",
        "triplets": [
            {"subject": {"name": "Platelet lysate", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Platelet lysate", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Platelet lysate", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-11: SOX11 in OA cartilage
    {
        "pmid": "BENCH-TRAIN-11",
        "title": "SOX11 is upregulated in osteoarthritic cartilage and promotes chondrocyte hypertrophy.",
        "abstract": "SOX11, a member of the SOXC transcription factor family, is significantly upregulated in OA cartilage compared to normal cartilage. SOX11 overexpression in primary chondrocytes induced hypertrophic markers including COL10A1 and RUNX2. Knockdown of SOX11 reduced MMP13 expression and partially reversed the hypertrophic phenotype. SOX11 expression correlates with OA severity assessed by Mankin score.",
        "triplets": [
            {"subject": {"name": "SOX11", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "SOX11", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL10A1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "SOX11", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "RUNX2", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "SOX11", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-12: LOXL2 protection in TMJ OA
    {
        "pmid": "BENCH-TRAIN-12",
        "title": "LOXL2 deletion triggers temporomandibular joint osteoarthritis and overexpression is protective.",
        "abstract": "Conditional deletion of LOXL2 in condylar chondrocytes triggered spontaneous TMJ OA in mice, characterized by cartilage erosion, proteoglycan loss, and subchondral bone sclerosis. Conversely, LOXL2 overexpression via AAV-mediated gene delivery protected against surgically induced TMJ OA. LOXL2 catalyzes collagen and elastin crosslinking, maintaining cartilage matrix mechanical integrity. Proteomic analysis revealed that LOXL2 deletion reduced COL2A1 and ACAN protein levels by 40-60%.",
        "triplets": [
            {"subject": {"name": "LOXL2", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "LOXL2", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "LOXL2", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-13: ADAMTS5 as OA target
    {
        "pmid": "BENCH-TRAIN-13",
        "title": "ADAMTS5 is the primary aggrecanase in murine osteoarthritis and a validated therapeutic target.",
        "abstract": "ADAMTS5 (a disintegrin and metalloproteinase with thrombospondin motifs 5) is the major aggrecanase responsible for cartilage proteoglycan loss in OA. ADAMTS5 knockout mice are protected from surgically induced OA, showing preserved aggrecan content and reduced cartilage erosion. ADAMTS4 plays a compensatory but lesser role. Selective ADAMTS5 monoclonal antibodies are in preclinical development as disease-modifying OA drugs.",
        "triplets": [
            {"subject": {"name": "ADAMTS5", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "ADAMTS5", "type": "Gene"}, "relation": "PARTICIPATES_IN", "object": {"name": "cartilage degradation", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "ADAMTS4", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-14: IL-1beta in OA
    {
        "pmid": "BENCH-TRAIN-14",
        "title": "Interleukin-1beta drives cartilage catabolism through NF-kappaB-dependent MMP induction.",
        "abstract": "Interleukin-1beta (IL-1beta) is a master pro-inflammatory cytokine in OA synovial fluid. IL-1beta binding to its receptor (IL1R1) activates NF-kappaB signaling in chondrocytes, leading to transcriptional upregulation of MMP1, MMP3, MMP9, and MMP13. IL-1beta also suppresses COL2A1 and ACAN synthesis through SOX9 downregulation. IL-1 receptor antagonist (IL-1RA/anakinra) partially reverses these catabolic effects in vitro, though clinical trials in OA have shown mixed results.",
        "triplets": [
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "MMP1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "MMP3", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "DOWNREGULATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "Anakinra", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "IL1B", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-15: TGF-beta in cartilage
    {
        "pmid": "BENCH-TRAIN-15",
        "title": "TGF-beta signaling maintains articular cartilage homeostasis through SMAD2/3-dependent SOX9 activation.",
        "abstract": "Transforming growth factor-beta (TGF-beta) signaling through SMAD2/3 is essential for articular cartilage homeostasis. TGF-beta directly activates SOX9 transcription and enhances COL2A1 and ACAN expression. However, TGF-beta signaling is altered in OA, with downstream SMAD1/5/8 (ALK1-mediated) pathways becoming dominant over SMAD2/3 (ALK5-mediated), contributing to chondrocyte hypertrophy and MMP13 expression. BMP2 and BMP7 also signal through SMAD1/5/8 and promote both anabolic matrix synthesis and hypertrophic differentiation.",
        "triplets": [
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "ACAN", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "BMP2", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "BMP7", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.80},
        ]
    },
    # Benchmark record BENCH-TRAIN-16: SIRT1 in chondrocyte senescence
    {
        "pmid": "BENCH-TRAIN-16",
        "title": "SIRT1 activation protects chondrocytes from senescence and preserves cartilage matrix synthesis.",
        "abstract": "SIRT1 (silent mating type information regulation 2 homolog 1) is an NAD+-dependent deacetylase that declines with aging in articular chondrocytes. SIRT1 activation by resveratrol or SRT1720 reduced senescence-associated beta-galactosidase activity, p16INK4a and p21 expression in OA chondrocytes. SIRT1 deacetylates FOXO3, promoting its nuclear localization and transcriptional activity. SIRT1 also deacetylates NF-kappaB p65/RELA, suppressing NF-kappaB transcriptional activity and reducing MMP13 and ADAMTS5 expression.",
        "triplets": [
            {"subject": {"name": "SIRT1", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "FOXO3", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "SIRT1", "type": "Gene"}, "relation": "INHIBITS", "object": {"name": "NFKB1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "SIRT1", "type": "Gene"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "SIRT1", "type": "Gene"}, "relation": "DOWNREGULATES", "object": {"name": "ADAMTS5", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Resveratrol", "type": "Drug"}, "relation": "ACTIVATES", "object": {"name": "SIRT1", "type": "Gene"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TRAIN-17: GDF5 in OA genetics
    {
        "pmid": "BENCH-TRAIN-17",
        "title": "GDF5 is a key OA susceptibility gene regulating chondrogenesis and joint development.",
        "abstract": "Growth differentiation factor 5 (GDF5) is one of the most consistently replicated OA susceptibility loci in GWAS. The rs143383 polymorphism in the GDF5 promoter reduces GDF5 expression. GDF5 is a BMP family member that promotes chondrogenesis through SMAD1/5/8 signaling. GDF5 deficiency in mice leads to joint instability and accelerated OA. Recombinant GDF5 stimulates SOX9, COL2A1, and ACAN expression in mesenchymal stem cells undergoing chondrogenesis.",
        "triplets": [
            {"subject": {"name": "GDF5", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "GDF5", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "GDF5", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "GDF5", "type": "Gene"}, "relation": "PARTICIPATES_IN", "object": {"name": "chondrogenesis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-18: mTOR and OA
    {
        "pmid": "BENCH-TRAIN-18",
        "title": "mTORC1 inhibition promotes autophagy and protects against osteoarthritis in mice.",
        "abstract": "Mechanistic target of rapamycin complex 1 (mTORC1) is hyperactivated in OA chondrocytes, suppressing autophagy and promoting cellular senescence. Rapamycin, an FDA-approved mTORC1 inhibitor, restored autophagic flux in OA chondrocytes and reduced MMP13 and ADAMTS5 expression. In the destabilization of medial meniscus (DMM) mouse model, rapamycin treatment reduced OARSI histological scores by 45% and preserved aggrecan content. mTORC1 signaling inhibits FOXO3 nuclear translocation, linking nutrient sensing to chondrocyte stress resistance.",
        "triplets": [
            {"subject": {"name": "MTOR", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "MTOR", "type": "Gene"}, "relation": "INHIBITS", "object": {"name": "FOXO3", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Rapamycin", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "MTOR", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Rapamycin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Rapamycin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-19: KGN mechanism
    {
        "pmid": "BENCH-TRAIN-19",
        "title": "Kartogenin protects against OA by activating the CBFbeta-RUNX1 transcriptional program.",
        "abstract": "Kartogenin (KGN) activates the core-binding factor beta (CBFbeta)-RUNX1 transcriptional program to promote chondrogenesis. KGN binding to filamin A disrupts its interaction with CBFbeta, releasing CBFbeta to bind RUNX1 and activate chondrogenic gene expression. In a rat ACLT (anterior cruciate ligament transection) OA model, intra-articular KGN significantly reduced cartilage degeneration. KGN also suppressed IL-1beta-induced NF-kappaB activation and COX-2 expression.",
        "triplets": [
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "NFKB1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Kartogenin", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "PTGS2", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TRAIN-20: PRG4 lubricin
    {
        "pmid": "BENCH-TRAIN-20",
        "title": "Lubricin (PRG4) is critical for joint boundary lubrication and chondroprotection.",
        "abstract": "Proteoglycan 4 (PRG4/lubricin) is a mucinous glycoprotein synthesized by superficial zone chondrocytes and synoviocytes that provides boundary lubrication in articular joints. PRG4 mutations cause camptodactyly-arthropathy-coxa vara-pericarditis (CACP) syndrome, characterized by precocious joint failure. PRG4 expression is downregulated in OA cartilage and by inflammatory cytokines IL-1beta and TNF. Intra-articular recombinant lubricin reduced cartilage degeneration in rat OA models. PRG4 gene therapy is in early clinical development.",
        "triplets": [
            {"subject": {"name": "PRG4", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "DOWNREGULATES", "object": {"name": "PRG4", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "TNF", "type": "Gene"}, "relation": "DOWNREGULATES", "object": {"name": "PRG4", "type": "Gene"}, "confidence": 0.85},
        ]
    },
]


GOLD_STANDARD_TEST = [
    # Test benchmark records for evaluation (not used for prompt tuning)
    # Benchmark record BENCH-TEST-01: Doxycycline in OA (known MMP inhibitor)
    {
        "pmid": "BENCH-TEST-01",
        "title": "Doxycycline as a disease-modifying osteoarthritis drug: evidence and mechanisms.",
        "abstract": "Doxycycline is a tetracycline antibiotic that also inhibits matrix metalloproteinases (MMPs) at sub-antimicrobial doses. A 30-month randomized placebo-controlled trial in obese women with knee OA showed that doxycycline 100mg/day significantly reduced joint space narrowing. Doxycycline inhibits MMP1, MMP3, and MMP13 activity through chelation of zinc ions at the catalytic site. However, long-term use may increase risk of adverse events and newer selective MMP13 inhibitors with better safety profiles are under investigation.",
        "triplets": [
            {"subject": {"name": "Doxycycline", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.95},
            {"subject": {"name": "Doxycycline", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "MMP1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Doxycycline", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "MMP3", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Doxycycline", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TEST-02: Sprifermin FGF18
    {
        "pmid": "BENCH-TEST-02",
        "title": "Sprifermin (recombinant FGF18) increases cartilage thickness in knee OA: phase 2 results.",
        "abstract": "Sprifermin is a recombinant human fibroblast growth factor 18 (FGF18) that stimulates chondrocyte proliferation and cartilage matrix synthesis. In a phase 2 dose-finding trial, intra-articular Sprifermin 100mcg every 6 months significantly increased femorotibial cartilage thickness measured by quantitative MRI at 2 years compared to placebo. FGF18 signals through FGFR3 to activate SOX9-mediated transcription of COL2A1 and ACAN. Sprifermin also reduced cartilage loss in the medial compartment, though no significant improvement in WOMAC pain scores was observed.",
        "triplets": [
            {"subject": {"name": "Sprifermin", "type": "Drug"}, "relation": "ACTIVATES", "object": {"name": "FGF18", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "Sprifermin", "type": "Drug"}, "relation": "UPREGULATES", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Sprifermin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "FGF18", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TEST-03: Senolytic therapy for OA
    {
        "pmid": "BENCH-TEST-03",
        "title": "Senolytic drugs reduce senescence burden and attenuate osteoarthritis in aged mice.",
        "abstract": "Cellular senescence contributes to OA pathogenesis through the senescence-associated secretory phenotype (SASP), which includes MMPs and inflammatory cytokines. Dasatinib (a tyrosine kinase inhibitor) plus Quercetin (a flavonoid) combination selectively eliminated senescent chondrocytes in vitro and in aged mice. Senolytic treatment reduced SASP markers including IL6, MMP13, and ADAMTS5, and improved cartilage histological scores. TP53/p53 and CDKN2A/p16 are key regulators of chondrocyte senescence. Senolytic therapy represents a novel disease-modifying strategy for age-related OA.",
        "triplets": [
            {"subject": {"name": "Dasatinib", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
            {"subject": {"name": "Quercetin", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
            {"subject": {"name": "Dasatinib", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "IL6", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "Dasatinib", "type": "Drug"}, "relation": "DOWNREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "TP53", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TEST-04: COMP as OA biomarker
    {
        "pmid": "BENCH-TEST-04",
        "title": "Cartilage oligomeric matrix protein (COMP) as a biomarker and therapeutic target in OA.",
        "abstract": "Cartilage oligomeric matrix protein (COMP) is a pentameric glycoprotein primarily expressed in articular cartilage. Serum COMP levels are elevated in OA patients and correlate with radiographic disease progression, making COMP a candidate prognostic biomarker. COMP interacts with type II collagen, type IX collagen, and aggrecan to stabilize the cartilage extracellular matrix. COMP mutations cause pseudoachondroplasia, a skeletal dysplasia. TGF-beta signaling upregulates COMP expression through SMAD3.",
        "triplets": [
            {"subject": {"name": "COMP", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "COMP", "type": "Gene"}, "relation": "INTERACTS_WITH", "object": {"name": "COL2A1", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "TGFB1", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "COMP", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TEST-05: Wnt signaling OA
    {
        "pmid": "BENCH-TEST-05",
        "title": "Canonical Wnt signaling drives osteoarthritis through beta-catenin-mediated chondrocyte hypertrophy.",
        "abstract": "Excessive canonical Wnt/beta-catenin signaling in articular chondrocytes drives OA progression by inducing chondrocyte hypertrophy, MMP13 expression, and matrix degradation. WNT3A and WNT5A are upregulated in OA cartilage and their expression correlates with disease severity. CTNNB1 (beta-catenin) conditional activation in mouse chondrocytes caused spontaneous OA, while its inhibition reduced OA severity in surgical models. FRZB and SFRP3 are secreted Wnt antagonists that are epigenetically silenced in OA, contributing to pathway overactivation.",
        "triplets": [
            {"subject": {"name": "CTNNB1", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "CTNNB1", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "MMP13", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "FRZB", "type": "Gene"}, "relation": "INHIBITS", "object": {"name": "CTNNB1", "type": "Gene"}, "confidence": 0.90},
            {"subject": {"name": "WNT3A", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TEST-06: Lorecivivint (SM04690)
    {
        "pmid": "BENCH-TEST-06",
        "title": "Lorecivivint (SM04690), a CLK2/DYRK1A inhibitor that modulates Wnt signaling, for knee OA.",
        "abstract": "Lorecivivint (formerly SM04690) is a small molecule inhibitor of CLK2 and DYRK1A kinases that modulates Wnt signaling pathway activity. In a phase 2b trial, intra-articular Lorecivivint improved patient-reported outcomes in knee OA patients. Lorecivivint inhibits intranuclear beta-catenin through CLK2/DYRK1A inhibition while allowing membrane beta-catenin signaling, thus differentially modulating Wnt pathway branches. Preclinical studies showed Lorecivivint promoted chondrogenesis and inhibited cartilage degradation in rat OA models.",
        "triplets": [
            {"subject": {"name": "Lorecivivint", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "Lorecivivint", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "CTNNB1", "type": "Gene"}, "confidence": 0.85},
        ]
    },
    # Benchmark record BENCH-TEST-07: NLRP3 inflammasome
    {
        "pmid": "BENCH-TEST-07",
        "title": "NLRP3 inflammasome activation in osteoarthritis synovial macrophages drives cartilage destruction.",
        "abstract": "The NLRP3 inflammasome is activated in OA synovial macrophages by DAMPs including basic calcium phosphate crystals and hydroxyapatite. NLRP3 activation triggers caspase-1-mediated maturation of IL-1beta and IL-18, amplifying synovial inflammation and cartilage catabolism. NLRP3 knockout mice are protected from surgically induced OA. MCC950, a selective NLRP3 inhibitor, reduced synovitis and cartilage degradation in mouse OA models. IL1B and TNF expression are downstream of NLRP3 activation in OA synovium.",
        "triplets": [
            {"subject": {"name": "MCC950", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.85},
            {"subject": {"name": "IL1B", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TEST-08: HIF1A in cartilage
    {
        "pmid": "BENCH-TEST-08",
        "title": "HIF-1alpha is essential for chondrocyte survival in the hypoxic articular cartilage environment.",
        "abstract": "Hypoxia-inducible factor 1 alpha (HIF1A) is constitutively expressed in articular chondrocytes where it regulates adaptation to the hypoxic joint environment. HIF1A promotes glycolysis and ECM synthesis through SOX9-mediated transcription of COL2A1 and ACAN. Conditional HIF1A deletion in mouse chondrocytes resulted in spontaneous cartilage degeneration and chondrocyte death. VEGFA is a key HIF1A target gene that regulates chondro-osseous junction vascularization. In OA, HIF1A expression paradoxically decreases despite worsening tissue hypoxia, suggesting a failed adaptive response.",
        "triplets": [
            {"subject": {"name": "HIF1A", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.90},
            {"subject": {"name": "HIF1A", "type": "Gene"}, "relation": "ACTIVATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
            {"subject": {"name": "HIF1A", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "VEGFA", "type": "Gene"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TEST-09: Tanezumab NGF
    {
        "pmid": "BENCH-TEST-09",
        "title": "Tanezumab for osteoarthritis pain: efficacy and safety of NGF inhibition.",
        "abstract": "Tanezumab is a humanized monoclonal antibody that neutralizes nerve growth factor (NGF). In phase 3 trials, subcutaneous Tanezumab significantly reduced WOMAC pain scores in knee and hip OA patients compared to NSAIDs. However, higher doses were associated with rapidly progressive OA in a subset of patients, leading to a temporary FDA clinical hold. NGF inhibition reduces TrkA-mediated nociceptor sensitization in OA-affected joints but may also impair physiological joint protection mechanisms.",
        "triplets": [
            {"subject": {"name": "Tanezumab", "type": "Drug"}, "relation": "TREATS", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "Tanezumab", "type": "Drug"}, "relation": "INHIBITS", "object": {"name": "NGF", "type": "Gene"}, "confidence": 0.90},
        ]
    },
    # Benchmark record BENCH-TEST-10: Kindlin-2 in OA
    {
        "pmid": "BENCH-TEST-10",
        "title": "Kindlin-2 ablation in condylar chondrocytes induces temporomandibular joint osteoarthritis.",
        "abstract": "Kindlin-2 (FERMT2) is a focal adhesion protein essential for chondrocyte mechanotransduction. Conditional Kindlin-2 knockout in condylar chondrocytes induced spontaneous TMJ OA in mice, characterized by cartilage degradation, proteoglycan loss, and subchondral bone changes. Kindlin-2 deficiency impaired integrin beta1 activation and reduced SOX9 expression, leading to decreased COL2A1 synthesis. Kindlin-2 expression was also reduced in human OA cartilage, correlating with disease severity.",
        "triplets": [
            {"subject": {"name": "Kindlin-2", "type": "Gene"}, "relation": "ASSOCIATED_WITH", "object": {"name": "osteoarthritis", "type": "Disease"}, "confidence": 0.95},
            {"subject": {"name": "Kindlin-2", "type": "Gene"}, "relation": "UPREGULATES", "object": {"name": "SOX9", "type": "Gene"}, "confidence": 0.85},
        ]
    },
]


def _normalize_entity_name(name: str, etype: str) -> str:
    """Normalize an entity name using gene symbol normalization for Gene entities."""
    name = name.strip()
    if etype == "Gene":
        return normalize_gene_symbol(name)
    return name.upper()


def normalize_triplet(t: dict) -> tuple:
    """Normalize a triplet to a hashable canonical form for comparison."""
    sub_type = _norm(t["subject"]["type"]) if isinstance(t["subject"], dict) else "Gene"
    obj_type = _norm(t["object"]["type"]) if isinstance(t["object"], dict) else "Gene"
    sub_raw = t["subject"]["name"] if isinstance(t["subject"], dict) else str(t["subject"])
    obj_raw = t["object"]["name"] if isinstance(t["object"], dict) else str(t["object"])
    sub_name = _normalize_entity_name(sub_raw, sub_type)
    obj_name = _normalize_entity_name(obj_raw, obj_type)
    rel = t["relation"].strip().upper()
    return (sub_name, sub_type, rel, obj_name, obj_type)


def normalize_triplet_relaxed(t: dict) -> tuple:
    """Normalize a triplet for relaxed matching (entity pair only, ignoring relation type)."""
    sub_type = _norm(t["subject"]["type"]) if isinstance(t["subject"], dict) else "Gene"
    obj_type = _norm(t["object"]["type"]) if isinstance(t["object"], dict) else "Gene"
    sub_raw = t["subject"]["name"] if isinstance(t["subject"], dict) else str(t["subject"])
    obj_raw = t["object"]["name"] if isinstance(t["object"], dict) else str(t["object"])
    sub_name = _normalize_entity_name(sub_raw, sub_type)
    obj_name = _normalize_entity_name(obj_raw, obj_type)
    return (sub_name, sub_type, obj_name, obj_type)


def _norm(etype: str) -> str:
    """Normalize entity type (case-insensitive)."""
    etype = etype.strip().lower()
    if etype in ("gene", "protein"):
        return "Gene"
    if etype in ("drug", "compound", "chemical", "smallmolecule", "small_molecule"):
        return "Drug"
    if etype in ("disease", "diseaseprocess", "disease_process"):
        return "Disease"
    if etype in ("pathway",):
        return "Pathway"
    if etype in ("celltype", "cell", "cell_type"):
        return "CellType"
    if etype in ("go_term", "go", "goterm"):
        return "GO_Term"
    return etype


def match_triplets(predicted: list[dict], gold: list[dict]) -> tuple[set, set, set]:
    """Match predicted triplets to gold standard.

    Uses relaxed matching: (subject_name, relation, object_name) with
    fuzzy entity type normalization.

    Returns (true_positives, false_positives, false_negatives).
    """
    gold_set = set()
    gold_map = {}
    for g in gold:
        key = normalize_triplet(g)
        gold_set.add(key)
        gold_map[key] = g

    pred_set = set()
    pred_map = {}
    for p in predicted:
        key = normalize_triplet(p)
        pred_set.add(key)
        pred_map[key] = p

    tp = pred_set & gold_set
    fp = pred_set - gold_set
    fn = gold_set - pred_set

    return tp, fp, fn


def match_triplets_relaxed(predicted: list[dict], gold: list[dict]) -> tuple[set, set, set]:
    """Match predicted triplets to gold standard using relaxed matching.

    Relaxed matching ignores relation type — a predicted triplet is a TP
    if the (subject, object) entity pair matches a gold triplet regardless
    of the relation label.

    Returns (true_positives, false_positives, false_negatives).
    """
    gold_set = {normalize_triplet_relaxed(g) for g in gold}
    pred_set = {normalize_triplet_relaxed(p) for p in predicted}
    tp = pred_set & gold_set
    fp = pred_set - gold_set
    fn = gold_set - pred_set
    return tp, fp, fn


def _compute_prf(tp_count: int, fp_count: int, fn_count: int) -> dict:
    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
    recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp_count,
        "fp": fp_count,
        "fn": fn_count,
        "total_predicted": tp_count + fp_count,
        "total_gold": tp_count + fn_count,
    }


def evaluate_extraction(predicted_triplets: list[dict],
                        gold_triplets: list[dict]) -> dict:
    """Evaluate extraction performance against gold standard (strict matching).

    Returns dict with precision, recall, f1, and counts.
    """
    tp, fp, fn = match_triplets(predicted_triplets, gold_triplets)
    return _compute_prf(len(tp), len(fp), len(fn))


def evaluate_extraction_relaxed(predicted_triplets: list[dict],
                                gold_triplets: list[dict]) -> dict:
    """Evaluate extraction with relaxed matching (entity pair only, ignoring relation type).

    Returns dict with precision, recall, f1, and counts.
    """
    tp, fp, fn = match_triplets_relaxed(predicted_triplets, gold_triplets)
    return _compute_prf(len(tp), len(fp), len(fn))


def evaluate_entity_type_accuracy(predicted_triplets: list[dict],
                                  gold_triplets: list[dict]) -> float:
    """Evaluate entity type normalization accuracy on matched triplets."""
    tp, _, _ = match_triplets(predicted_triplets, gold_triplets)

    gold_map = {normalize_triplet(g): g for g in gold_triplets}
    pred_map = {normalize_triplet(p): p for p in predicted_triplets}

    correct = 0
    total = 0
    for key in tp:
        if key not in gold_map or key not in pred_map:
            continue
        g = gold_map[key]
        p = pred_map[key]
        g_sub_type = _norm(g["subject"]["type"])
        g_obj_type = _norm(g["object"]["type"])
        p_sub_type = _norm(p["subject"]["type"])
        p_obj_type = _norm(p["object"]["type"])
        total += 2
        if g_sub_type == p_sub_type:
            correct += 1
        if g_obj_type == p_obj_type:
            correct += 1

    return correct / total if total > 0 else 0.0


if __name__ == "__main__":
    print("=== CartiKG Relation Extraction Evaluation ===")
    print(f"Gold standard training set: {len(GOLD_STANDARD)} records")
    print(f"Gold standard test set: {len(GOLD_STANDARD_TEST)} records")

    all_gold = GOLD_STANDARD + GOLD_STANDARD_TEST

    train_triplets = [t for a in GOLD_STANDARD for t in a["triplets"]]
    test_triplets = [t for a in GOLD_STANDARD_TEST for t in a["triplets"]]

    total_gold = len(train_triplets) + len(test_triplets)
    print(f"Total gold triplets: {total_gold}")
    print(f"  Training: {len(train_triplets)} triplets from {len(GOLD_STANDARD)} records")
    print(f"  Test: {len(test_triplets)} triplets from {len(GOLD_STANDARD_TEST)} records")
    print()
    print("Gold corpus ready for LLM extraction evaluation.")
    print("Run: python -m cartikg.extraction.eval_run to execute evaluation.")
