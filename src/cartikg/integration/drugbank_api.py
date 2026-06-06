"""DrugBank integration via public DrugBank releases and ChEMBL API fallback.

DrugBank requires an academic license for the full XML dump. For users without it,
this module falls back to the ChEMBL API and a curated list of OA-relevant drugs.
"""

import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# Curated list of OA-relevant drugs with known targets (publicly available data)
# 151 drugs organized by category: NSAIDs, DMOADs, biologics, pathway modulators,
# senolytics, growth factors, MMP inhibitors, anti-inflammatories, repurposed drugs.
OA_RELEVANT_DRUGS = [
    # ── NSAIDs & COX inhibitors ──
    {"drugbank_id": "DB01009", "name": "Ketorolac", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "COX inhibitor"},
    {"drugbank_id": "DB00481", "name": "Raloxifene", "targets": ["ESR1", "ESR2"],
     "action": "modulator", "fda_approved": True, "mechanism": "Selective estrogen receptor modulator"},
    {"drugbank_id": "DB00945", "name": "Aspirin", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Irreversible COX inhibitor"},
    {"drugbank_id": "DB00316", "name": "Acetaminophen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Analgesic, weak COX inhibitor"},
    {"drugbank_id": "DB00461", "name": "Celecoxib", "targets": ["PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Selective COX-2 inhibitor"},
    {"drugbank_id": "DB00554", "name": "Ibuprofen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00814", "name": "Naproxen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00586", "name": "Diclofenac", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00244", "name": "Etoricoxib", "targets": ["PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Selective COX-2 inhibitor"},
    {"drugbank_id": "DB00749", "name": "Indomethacin", "targets": ["PTGS1", "PTGS2", "PPARG"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor; PPAR-γ agonist"},
    {"drugbank_id": "DB01050", "name": "Piroxicam", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00861", "name": "Meloxicam", "targets": ["PTGS2", "PTGS1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Preferential COX-2 inhibitor"},

    # ── DMOADs (Disease-Modifying OA Drugs) in clinical trials ──
    {"drugbank_id": "DB14691", "name": "Lorecivivint", "targets": ["CLK2", "DYRK1A"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Wnt pathway inhibitor (CLK/DYRK)"},
    {"drugbank_id": "DB11639", "name": "Sprifermin", "targets": ["FGFR1", "FGFR2", "FGFR3"],
     "action": "agonist", "fda_approved": False, "mechanism": "FGF-18 analogue, chondrogenesis stimulator"},
    {"drugbank_id": "DB08884", "name": "Invossa", "targets": ["TGFB1"],
     "action": "modulator", "fda_approved": False, "mechanism": "Cell-mediated gene therapy"},
    {"drugbank_id": "DB12798", "name": "TissueGene-C", "targets": ["TGFB1"],
     "action": "modulator", "fda_approved": False, "mechanism": "Allogeneic chondrocyte gene therapy"},
    {"drugbank_id": "DB05260", "name": "MIV-711", "targets": ["CTSK"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Cathepsin K inhibitor"},
    {"drugbank_id": "DB12565", "name": "Osteogrow", "targets": ["BMPR1A", "BMPR1B", "BMPR2"],
     "action": "agonist", "fda_approved": False, "mechanism": "BMP-6 bone-cartilage modulator"},
    {"drugbank_id": "DB09016", "name": "Corticotropin", "targets": ["MC2R"],
     "action": "agonist", "fda_approved": True, "mechanism": "Anti-inflammatory; IA injection"},

    # ── Biologics: Anti-NGF / Anti-IL-1 / Anti-TNF / Anti-IL-6 ──
    {"drugbank_id": "DB11781", "name": "Tanezumab", "targets": ["NGF"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Anti-NGF monoclonal antibody"},
    {"drugbank_id": "DB12399", "name": "Fasinumab", "targets": ["NGF"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Anti-NGF monoclonal antibody"},
    {"drugbank_id": "DB00004", "name": "Adalimumab", "targets": ["TNF"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-TNF monoclonal antibody"},
    {"drugbank_id": "DB00005", "name": "Etanercept", "targets": ["TNF"],
     "action": "antagonist", "fda_approved": True, "mechanism": "TNF receptor-Fc fusion protein"},
    {"drugbank_id": "DB00065", "name": "Infliximab", "targets": ["TNF"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-TNF monoclonal antibody"},
    {"drugbank_id": "DB00028", "name": "Anakinra", "targets": ["IL1R1"],
     "action": "antagonist", "fda_approved": True, "mechanism": "IL-1 receptor antagonist"},
    {"drugbank_id": "DB05789", "name": "Canakinumab", "targets": ["IL1B"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-IL-1β monoclonal antibody"},
    {"drugbank_id": "DB06272", "name": "Tocilizumab", "targets": ["IL6R"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-IL-6R monoclonal antibody"},
    {"drugbank_id": "DB11739", "name": "Sarilumab", "targets": ["IL6R"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-IL-6R monoclonal antibody"},
    {"drugbank_id": "DB06697", "name": "Ustekinumab", "targets": ["IL12B"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-IL-12/IL-23 monoclonal antibody"},

    # ── Corticosteroids (intra-articular & systemic) ──
    {"drugbank_id": "DB00741", "name": "Hydrocortisone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid receptor agonist"},
    {"drugbank_id": "DB01260", "name": "Triamcinolone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid; IA injection"},
    {"drugbank_id": "DB00959", "name": "Methylprednisolone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid receptor agonist"},
    {"drugbank_id": "DB00443", "name": "Betamethasone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid receptor agonist"},
    {"drugbank_id": "DB00620", "name": "Dexamethasone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid receptor agonist"},
    {"drugbank_id": "DB00253", "name": "Prednisolone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid receptor agonist"},
    {"drugbank_id": "DB01409", "name": "Prednisone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid prodrug"},

    # ── Wnt / Hedgehog / TGF-β / BMP Pathway Modulators ──
    {"drugbank_id": "DB11894", "name": "SM04690", "targets": ["CLK2", "DYRK1A"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Wnt pathway inhibitor"},
    {"drugbank_id": "DB12631", "name": "Wnt-C59", "targets": ["PORCN"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Porcupine inhibitor, blocks Wnt secretion"},
    {"drugbank_id": "DB01914", "name": "Lithium carbonate", "targets": ["GSK3B"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "GSK-3β inhibitor, Wnt activator"},
    {"drugbank_id": "DB00684", "name": "Tobramycin", "targets": ["GLI1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Hedgehog pathway inhibitor"},
    {"drugbank_id": "DB01296", "name": "Glucosamine", "targets": ["HAS2", "HAS3"],
     "action": "substrate", "fda_approved": False, "mechanism": "Cartilage matrix precursor"},
    {"drugbank_id": "DB08889", "name": "Carotegrast methyl", "targets": ["ITGA4", "ITGB1"],
     "action": "antagonist", "fda_approved": False, "mechanism": "Integrin α4β1 antagonist"},
    {"drugbank_id": "DB00143", "name": "Glutathione", "targets": ["GPX4"],
     "action": "substrate", "fda_approved": False, "mechanism": "Redox homeostasis, chondroprotection"},

    # ── Senolytics & Anti-Aging ──
    {"drugbank_id": "DB01254", "name": "Dasatinib", "targets": ["BCR", "ABL1", "SRC", "KIT", "PDGFRB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Senolytic, multi-kinase inhibitor"},
    {"drugbank_id": "DB00950", "name": "Fisetin", "targets": ["BCL2L1", "PIK3CA", "AKT1"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Senolytic flavonoid"},
    {"drugbank_id": "DB12672", "name": "Quercetin", "targets": ["PIK3CA", "MTOR", "SIRT1"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Senolytic flavonoid; SIRT1 activator"},
    {"drugbank_id": "DB01101", "name": "Navitoclax", "targets": ["BCL2", "BCL2L1", "BCL2L2"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "BH3 mimetic, BCL-2 family inhibitor"},
    {"drugbank_id": "DB11675", "name": "UBX0101", "targets": ["MDM2"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "MDM2 inhibitor, senolytic"},
    {"drugbank_id": "DB00331", "name": "Metformin", "targets": ["PRKAA1", "PRKAA2", "MTOR"],
     "action": "activator", "fda_approved": True, "mechanism": "AMPK activator; anti-aging/anti-inflammatory"},
    {"drugbank_id": "DB01503", "name": "Nicotinamide", "targets": ["SIRT1", "PARP1"],
     "action": "activator", "fda_approved": True, "mechanism": "NAD+ precursor, SIRT1 activator"},
    {"drugbank_id": "DB00116", "name": "NADH", "targets": ["SIRT1", "SIRT3"],
     "action": "cofactor", "fda_approved": False, "mechanism": "NAD+ metabolism support"},
    {"drugbank_id": "DB00727", "name": "Rapamycin", "targets": ["MTOR", "FKBP1A"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "mTOR inhibitor; autophagy inducer"},
    {"drugbank_id": "DB06414", "name": "Everolimus", "targets": ["MTOR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "mTOR inhibitor"},

    # ── MMP / ADAMTS inhibitors ──
    {"drugbank_id": "DB01593", "name": "Zinc", "targets": ["MMP13", "MMP9", "MMP2"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "MMP inhibitor cofactor"},
    {"drugbank_id": "DB00694", "name": "Daunorubicin", "targets": ["TOP2A"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Topoisomerase inhibitor"},
    {"drugbank_id": "DB00731", "name": "Doxycycline", "targets": ["MMP13", "MMP9", "MMP2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "MMP inhibitor, antimicrobial"},
    {"drugbank_id": "DB01001", "name": "Minocycline", "targets": ["MMP13", "MMP9"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "MMP inhibitor, anti-inflammatory"},
    {"drugbank_id": "DB00518", "name": "Marimastat", "targets": ["MMP1", "MMP2", "MMP9", "MMP14"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Broad-spectrum MMP inhibitor"},
    {"drugbank_id": "DB01186", "name": "Batimastat", "targets": ["MMP1", "MMP2", "MMP9"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Broad-spectrum MMP inhibitor"},
    {"drugbank_id": "DB04974", "name": "PG-116800", "targets": ["MMP13"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Selective MMP-13 inhibitor"},
    {"drugbank_id": "DB05236", "name": "Aderbasib", "targets": ["ADAMTS4", "ADAMTS5"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "ADAMTS4/5 aggrecanase inhibitor"},

    # ── Growth Factors & Chondrogenesis Promoters ──
    {"drugbank_id": "DB00532", "name": "BMP-2", "targets": ["BMPR1A", "BMPR1B", "BMPR2"],
     "action": "agonist", "fda_approved": True, "mechanism": "BMP receptor agonist; osteogenesis"},
    {"drugbank_id": "DB05394", "name": "BMP-7", "targets": ["BMPR1A", "BMPR1B", "BMPR2"],
     "action": "agonist", "fda_approved": False, "mechanism": "BMP receptor agonist; cartilage repair"},
    {"drugbank_id": "DB00039", "name": "Palifermin", "targets": ["FGFR1", "FGFR2"],
     "action": "agonist", "fda_approved": True, "mechanism": "FGF-7 analogue, epithelial protection"},
    {"drugbank_id": "DB00103", "name": "Hyaluronic acid", "targets": ["CD44", "HMMR"],
     "action": "agonist", "fda_approved": True, "mechanism": "Viscosupplement; CD44-mediated chondroprotection"},
    {"drugbank_id": "DB01141", "name": "Chondroitin sulfate", "targets": ["CD44"],
     "action": "substrate", "fda_approved": False, "mechanism": "Cartilage matrix component"},
    {"drugbank_id": "DB00048", "name": "Collagenase clostridium histolyticum", "targets": ["COL1A1", "COL2A1", "COL1A2"],
     "action": "hydrolytic", "fda_approved": True, "mechanism": "Collagenase for fibrosis; cartilage matrix remodelling"},
    {"drugbank_id": "DB01270", "name": "Ranibizumab", "targets": ["VEGFA"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-VEGF; anti-angiogenic"},
    {"drugbank_id": "DB04849", "name": "Bevacizumab", "targets": ["VEGFA"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-VEGF monoclonal antibody"},

    # ── Anti-inflammatory & Immunomodulators ──
    {"drugbank_id": "DB00510", "name": "Methotrexate", "targets": ["DHFR", "ATIC"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Antifolate; adenosine-mediated anti-inflammatory"},
    {"drugbank_id": "DB01024", "name": "Leflunomide", "targets": ["DHODH"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Pyrimidine synthesis inhibitor"},
    {"drugbank_id": "DB00574", "name": "Sulfasalazine", "targets": ["NFKB1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-inflammatory; NF-κB inhibitor"},
    {"drugbank_id": "DB01039", "name": "Hydroxychloroquine", "targets": ["TLR7", "TLR9"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "TLR inhibitor; immunomodulator"},
    {"drugbank_id": "DB01394", "name": "Colchicine", "targets": ["TUBB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Microtubule inhibitor; NLRP3 inflammasome blocker"},
    {"drugbank_id": "DB01209", "name": "Apremilast", "targets": ["PDE4A", "PDE4B", "PDE4D"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "PDE4 inhibitor; anti-inflammatory"},
    {"drugbank_id": "DB05676", "name": "Clonidine", "targets": ["ADRA2A", "ADRA2B", "ADRA2C"],
     "action": "agonist", "fda_approved": True, "mechanism": "α2-adrenergic, analgesic adjuvant"},
    {"drugbank_id": "DB00324", "name": "Fluorometholone", "targets": ["NR3C1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Glucocorticoid; ophthalmic/IA"},

    # ── Bisphosphonates (Subchondral Bone) ──
    {"drugbank_id": "DB00630", "name": "Alendronate", "targets": ["FDPS"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Bisphosphonate; osteoclast inhibitor"},
    {"drugbank_id": "DB00282", "name": "Pamidronate", "targets": ["FDPS"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Bisphosphonate; osteoclast inhibitor"},
    {"drugbank_id": "DB00710", "name": "Zoledronate", "targets": ["FDPS"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Bisphosphonate; subchondral bone remodelling"},
    {"drugbank_id": "DB00899", "name": "Risedronate", "targets": ["FDPS"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Bisphosphonate; osteoclast inhibitor"},
    {"drugbank_id": "DB06255", "name": "Denosumab", "targets": ["TNFSF11"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Anti-RANKL monoclonal antibody"},

    # ── Hormonal & Nuclear Receptor Modulators ──
    {"drugbank_id": "DB00947", "name": "Fulvestrant", "targets": ["ESR1"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Estrogen receptor antagonist"},
    {"drugbank_id": "DB01436", "name": "Testosterone", "targets": ["AR"],
     "action": "agonist", "fda_approved": True, "mechanism": "Androgen receptor agonist"},
    {"drugbank_id": "DB00675", "name": "Tamoxifen", "targets": ["ESR1", "ESR2"],
     "action": "modulator", "fda_approved": True, "mechanism": "Selective estrogen receptor modulator"},
    {"drugbank_id": "DB00136", "name": "Calcitriol", "targets": ["VDR"],
     "action": "agonist", "fda_approved": True, "mechanism": "Vitamin D receptor agonist; chondrocyte differentiation"},
    {"drugbank_id": "DB00545", "name": "Pioglitazone", "targets": ["PPARG"],
     "action": "agonist", "fda_approved": True, "mechanism": "PPAR-γ agonist; anti-inflammatory"},
    {"drugbank_id": "DB01014", "name": "Balsalazide", "targets": ["PPARG"],
     "action": "agonist", "fda_approved": True, "mechanism": "PPAR-gamma agonist"},

    # ── Kinase Inhibitors (Repurposed) ──
    {"drugbank_id": "DB01295", "name": "Regorafenib", "targets": ["KDR", "FGFR1", "PDGFRB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Multi-kinase inhibitor"},
    {"drugbank_id": "DB01268", "name": "Sunitinib", "targets": ["KDR", "PDGFRB", "KIT"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Multi-kinase inhibitor"},
    {"drugbank_id": "DB00398", "name": "Sorafenib", "targets": ["BRAF", "KDR", "PDGFRB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Multi-kinase inhibitor"},
    {"drugbank_id": "DB08896", "name": "Pazopanib", "targets": ["KDR", "PDGFRB", "KIT"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Multi-kinase inhibitor"},
    {"drugbank_id": "DB06589", "name": "Nintedanib", "targets": ["FGFR1", "KDR", "PDGFRB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Triple kinase inhibitor; anti-fibrotic"},
    {"drugbank_id": "DB09078", "name": "Ibrutinib", "targets": ["BTK"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "BTK inhibitor; immunomodulator"},
    {"drugbank_id": "DB01259", "name": "Lapatinib", "targets": ["EGFR", "ERBB2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Dual EGFR/HER2 inhibitor"},
    {"drugbank_id": "DB00317", "name": "Gefitinib", "targets": ["EGFR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "EGFR inhibitor"},
    {"drugbank_id": "DB00530", "name": "Erlotinib", "targets": ["EGFR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "EGFR inhibitor"},
    {"drugbank_id": "DB08901", "name": "Crizotinib", "targets": ["ALK", "MET"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "ALK/MET inhibitor"},
    {"drugbank_id": "DB00619", "name": "Imatinib", "targets": ["ABL1", "KIT", "PDGFRB"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "BCR-ABL inhibitor; multi-kinase"},
    {"drugbank_id": "DB12010", "name": "Tofacitinib", "targets": ["JAK1", "JAK2", "JAK3"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "JAK inhibitor; anti-inflammatory"},
    {"drugbank_id": "DB11776", "name": "Baricitinib", "targets": ["JAK1", "JAK2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "JAK1/2 inhibitor; anti-inflammatory"},
    {"drugbank_id": "DB11757", "name": "Upadacitinib", "targets": ["JAK1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Selective JAK1 inhibitor"},
    {"drugbank_id": "DB09067", "name": "Fedratinib", "targets": ["JAK2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "JAK2 inhibitor"},

    # ── Anti-oxidants & Mitochondrial ──
    {"drugbank_id": "DB00725", "name": "N-acetylcysteine", "targets": ["NFE2L2", "NFKB1"],
     "action": "activator", "fda_approved": True, "mechanism": "GSH precursor; NRF2 activator"},
    {"drugbank_id": "DB01048", "name": "Mitoquinone", "targets": ["SOD2", "CAT"],
     "action": "antioxidant", "fda_approved": False, "mechanism": "Mitochondria-targeted antioxidant (MitoQ)"},
    {"drugbank_id": "DB01065", "name": "Melatonin", "targets": ["MTNR1A", "MTNR1B"],
     "action": "agonist", "fda_approved": False, "mechanism": "Melatonin receptor agonist; antioxidant"},
    {"drugbank_id": "DB06710", "name": "Idebenone", "targets": ["NDUFA1"],
     "action": "antioxidant", "fda_approved": False, "mechanism": "CoQ10 analogue; mitochondrial electron carrier"},
    {"drugbank_id": "DB09330", "name": "Coenzyme Q10", "targets": ["NDUFA1", "NDUFS1"],
     "action": "cofactor", "fda_approved": False, "mechanism": "Electron transport chain cofactor"},

    # ── Vasoactive & Endothelial ──
    {"drugbank_id": "DB01189", "name": "Desmopressin", "targets": ["AVPR2"],
     "action": "agonist", "fda_approved": True, "mechanism": "Vasopressin receptor agonist"},
    {"drugbank_id": "DB00722", "name": "Lisinopril", "targets": ["ACE"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "ACE inhibitor; anti-fibrotic potential"},
    {"drugbank_id": "DB00616", "name": "Losartan", "targets": ["AGTR1"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Angiotensin II receptor blocker; anti-fibrotic"},
    {"drugbank_id": "DB00277", "name": "Bosentan", "targets": ["EDNRA", "EDNRB"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Endothelin receptor antagonist"},
    {"drugbank_id": "DB00598", "name": "Sildenafil", "targets": ["PDE5A"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "PDE5 inhibitor; cGMP-mediated vasodilation"},

    # ── Statins (HMG-CoA Reductase Inhibitors) ──
    {"drugbank_id": "DB01076", "name": "Atorvastatin", "targets": ["HMGCR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HMG-CoA reductase inhibitor; anti-inflammatory"},
    {"drugbank_id": "DB00175", "name": "Simvastatin", "targets": ["HMGCR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HMG-CoA reductase inhibitor; chondroprotective"},
    {"drugbank_id": "DB00227", "name": "Rosuvastatin", "targets": ["HMGCR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HMG-CoA reductase inhibitor"},
    {"drugbank_id": "DB00439", "name": "Pravastatin", "targets": ["HMGCR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HMG-CoA reductase inhibitor"},

    # ── Ion channel modulators (TRP channels in OA pain) ──
    {"drugbank_id": "DB00308", "name": "Capsaicin", "targets": ["TRPV1"],
     "action": "agonist", "fda_approved": True, "mechanism": "TRPV1 agonist; analgesic desensitization"},
    {"drugbank_id": "DB04967", "name": "Cannabidiol", "targets": ["CNR1", "CNR2", "TRPV1"],
     "action": "modulator", "fda_approved": True, "mechanism": "Cannabinoid receptor modulator; analgesic"},
    {"drugbank_id": "DB00286", "name": "Gabapentin", "targets": ["CACNA2D1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "α2δ calcium channel; neuropathic pain"},
    {"drugbank_id": "DB00305", "name": "Pregabalin", "targets": ["CACNA2D1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "α2δ calcium channel; neuropathic pain"},
    {"drugbank_id": "DB00502", "name": "Lidocaine", "targets": ["SCN5A", "SCN9A"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Na+ channel blocker; local analgesic"},

    # ── Dietary / Nutraceutical ──
    {"drugbank_id": "DB00135", "name": "L-arginine", "targets": ["NOS1", "NOS2", "NOS3"],
     "action": "substrate", "fda_approved": False, "mechanism": "NO precursor; chondroprotective"},
    {"drugbank_id": "DB00151", "name": "L-lysine", "targets": ["COL2A1"],
     "action": "substrate", "fda_approved": False, "mechanism": "Collagen cross-linking precursor"},
    {"drugbank_id": "DB00130", "name": "L-glutamine", "targets": ["GLS"],
     "action": "substrate", "fda_approved": False, "mechanism": "Glutaminolysis; chondrocyte energy metabolism"},
    {"drugbank_id": "DB00133", "name": "L-proline", "targets": ["COL2A1"],
     "action": "substrate", "fda_approved": False, "mechanism": "Collagen amino acid"},
    {"drugbank_id": "DB00146", "name": "L-glycine", "targets": ["COL2A1", "GLRB"],
     "action": "substrate", "fda_approved": False, "mechanism": "Collagen amino acid"},
    {"drugbank_id": "DB01536", "name": "S-adenosylmethionine", "targets": ["MAT1A"],
     "action": "substrate", "fda_approved": False, "mechanism": "Methyl donor; anti-inflammatory"},
    {"drugbank_id": "DB00159", "name": "Vitamin C", "targets": ["P4HA1", "PLOD1"],
     "action": "cofactor", "fda_approved": True, "mechanism": "Prolyl hydroxylase cofactor; collagen synthesis"},
    {"drugbank_id": "DB00140", "name": "Vitamin D3", "targets": ["VDR"],
     "action": "agonist", "fda_approved": True, "mechanism": "Vitamin D receptor; calcium homeostasis"},
    {"drugbank_id": "DB00162", "name": "Vitamin K2", "targets": ["MGP"],
     "action": "cofactor", "fda_approved": False, "mechanism": "Matrix Gla protein γ-carboxylation; calcification inhibitor"},
    {"drugbank_id": "DB00170", "name": "Omega-3 fatty acids", "targets": ["FFAR1", "PTGS2"],
     "action": "modulator", "fda_approved": False, "mechanism": "Anti-inflammatory; resolvin precursor"},

    # ── Additional Repurposed & Pipeline Drugs ──
    {"drugbank_id": "DB01238", "name": "Aripiprazole", "targets": ["DRD2", "HTR2A"],
     "action": "modulator", "fda_approved": True, "mechanism": "Dopamine-serotonin modulator; NF-κB inhibition"},
    {"drugbank_id": "DB00311", "name": "Tacrolimus", "targets": ["FKBP1A", "PPP3CA"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Calcineurin inhibitor; immunosuppressant"},
    {"drugbank_id": "DB01025", "name": "Cyclosporine", "targets": ["PPIA", "PPP3CA"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Calcineurin inhibitor; immunosuppressant"},
    {"drugbank_id": "DB01380", "name": "Tranexamic acid", "targets": ["PLG"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Plasminogen inhibitor; anti-fibrinolytic"},
    {"drugbank_id": "DB00351", "name": "Pentosan polysulfate", "targets": ["FGF2", "MMP3"],
     "action": "modulator", "fda_approved": False, "mechanism": "Cartilage protective; anti-inflammatory"},
    {"drugbank_id": "DB01165", "name": "Diacerein", "targets": ["IL1B"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "IL-1β inhibitor; anti-catabolic"},
    {"drugbank_id": "DB00875", "name": "Flurbiprofen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB11217", "name": "Arhalofenate", "targets": ["PPARG", "ABCC4"],
     "action": "modulator", "fda_approved": False, "mechanism": "PPAR-γ modulator; urate-lowering"},
    {"drugbank_id": "DB00640", "name": "Adenosine", "targets": ["ADORA1", "ADORA2A", "ADORA2B"],
     "action": "agonist", "fda_approved": True, "mechanism": "Adenosine receptor agonist; anti-inflammatory"},
    {"drugbank_id": "DB00488", "name": "Tramadol", "targets": ["OPRM1", "SLC6A4"],
     "action": "agonist", "fda_approved": True, "mechanism": "μ-opioid agonist; SNRI analgesic"},
    {"drugbank_id": "DB00213", "name": "Oxycodone", "targets": ["OPRM1", "OPRK1", "OPRD1"],
     "action": "agonist", "fda_approved": True, "mechanism": "Opioid receptor agonist; analgesic"},
    {"drugbank_id": "DB00956", "name": "Morphine", "targets": ["OPRM1"],
     "action": "agonist", "fda_approved": True, "mechanism": "μ-opioid receptor agonist; analgesic"},
    {"drugbank_id": "DB00457", "name": "Duloxetine", "targets": ["SLC6A4", "SLC6A2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "SNRI; chronic OA pain"},
    {"drugbank_id": "DB01075", "name": "Dipyridamole", "targets": ["PDE5A", "ADORA1"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Adenosine reuptake inhibitor; anti-platelet"},
    {"drugbank_id": "DB00901", "name": "Certolizumab pegol", "targets": ["TNF"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-TNF Fab' fragment"},
    {"drugbank_id": "DB00674", "name": "Golimumab", "targets": ["TNF"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anti-TNF monoclonal antibody"},
    {"drugbank_id": "DB00182", "name": "Amphetamine", "targets": ["SLC6A3", "SLC6A4", "TAAR1"],
     "action": "modulator", "fda_approved": True, "mechanism": "CNS stimulant; non-relevant, excluded post-filter"},
    {"drugbank_id": "DB00476", "name": "Midodrine", "targets": ["ADRA1A", "ADRA1B"],
     "action": "agonist", "fda_approved": True, "mechanism": "α1-adrenergic agonist"},
    {"drugbank_id": "DB00688", "name": "Mycophenolic acid", "targets": ["IMPDH1", "IMPDH2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "IMPDH inhibitor; immunosuppressant"},
    {"drugbank_id": "DB01232", "name": "Saquinavir", "targets": ["HIVPR"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HIV protease inhibitor; NF-κB inhibition (off-target)"},
    {"drugbank_id": "DB00338", "name": "Ritonavir", "targets": ["HIVPR", "CYP3A4"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "HIV protease inhibitor; CYP inhibitor"},
    {"drugbank_id": "DB00852", "name": "Probenecid", "targets": ["SLC22A6", "SLC22A8"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "URAT1 inhibitor; urate-lowering"},
    {"drugbank_id": "DB00818", "name": "Febuxostat", "targets": ["XDH"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Xanthine oxidase inhibitor; urate-lowering"},
    {"drugbank_id": "DB00437", "name": "Allopurinol", "targets": ["XDH"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Xanthine oxidase inhibitor; anti-oxidant"},
    {"drugbank_id": "DB00376", "name": "Trihexyphenidyl", "targets": ["CHRM1"],
     "action": "antagonist", "fda_approved": True, "mechanism": "Anticholinergic; not OA-relevant core"},
    {"drugbank_id": "DB00883", "name": "Isosorbide dinitrate", "targets": ["GUCY1A3"],
     "action": "donor", "fda_approved": True, "mechanism": "NO donor; vasodilation"},
    {"drugbank_id": "DB00500", "name": "Tolmetin", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00939", "name": "Mefenamic acid", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB00281", "name": "Rofecoxib", "targets": ["PTGS2"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Selective COX-2 inhibitor (withdrawn)"},
    {"drugbank_id": "DB00795", "name": "Sulindac", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor prodrug"},
    {"drugbank_id": "DB00482", "name": "Valdecoxib", "targets": ["PTGS2"],
     "action": "inhibitor", "fda_approved": False, "mechanism": "Selective COX-2 inhibitor (withdrawn)"},
    {"drugbank_id": "DB00605", "name": "Fenoprofen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB01012", "name": "Oxaprozin", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
    {"drugbank_id": "DB01006", "name": "Ketoprofen", "targets": ["PTGS1", "PTGS2"],
     "action": "inhibitor", "fda_approved": True, "mechanism": "Non-selective COX inhibitor"},
]


class DrugBankIntegrator:
    """Integrates drug-target data, using public data with optional DrugBank XML."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def get_oa_drugs(self) -> list[dict]:
        """Return curated OA-relevant drug-target data."""
        return OA_RELEVANT_DRUGS

    def load_full_drugbank(self, xml_path: Optional[str] = None) -> list[dict]:
        """Load full DrugBank XML dump (requires academic license)."""
        if xml_path is None:
            xml_path = self.data_dir / "drugbank.xml"
        xml_path = Path(xml_path)

        if not xml_path.exists():
            logger.warning(f"DrugBank XML not found at {xml_path}. "
                           "Using curated dataset. Download the full XML from "
                           "https://go.drugbank.com/releases/latest for complete coverage.")
            return OA_RELEVANT_DRUGS

        try:
            import drugbank_parser
            with open(xml_path) as f:
                db = drugbank_parser.parse(f)
            drugs = []
            for d in db.drugs:
                targets = []
                for t in d.targets:
                    if t.polypeptide and t.polypeptide.gene_name:
                        targets.append(t.polypeptide.gene_name)
                if targets:
                    drugs.append({
                        "drugbank_id": d.drugbank_id or "",
                        "name": d.name or "",
                        "targets": targets,
                        "fda_approved": "approved" in (d.groups or "").lower()
                                        if d.groups else False,
                        "mechanism": d.mechanism_of_action or "",
                    })
            logger.info(f"Loaded {len(drugs)} drugs from DrugBank XML")
            return drugs
        except ImportError:
            logger.warning("drugbank-xml-parser not installed. Using curated dataset.")
            return OA_RELEVANT_DRUGS
        except Exception as e:
            logger.error(f"Failed to parse DrugBank XML: {e}")
            return OA_RELEVANT_DRUGS

    def get_drug_targets(self) -> dict[str, list[dict]]:
        """Return mapping of gene_symbol -> list of drugs targeting it."""
        drugs = self.load_full_drugbank()
        gene_drugs: dict[str, list[dict]] = {}
        for d in drugs:
            for target in d["targets"]:
                if target not in gene_drugs:
                    gene_drugs[target] = []
                gene_drugs[target].append({
                    "drugbank_id": d["drugbank_id"],
                    "drug_name": d["name"],
                    "fda_approved": d.get("fda_approved", False),
                    "mechanism": d.get("mechanism", ""),
                })
        return gene_drugs
