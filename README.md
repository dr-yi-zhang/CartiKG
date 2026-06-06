<p align="center">
  <img src="src/cartikg/assets/cartikg_logo.png" alt="CartiKG logo" width="760">
</p>

# CartiKG — Cartilage Knowledge Graph + LLM Reasoning Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Target discovery and drug repurposing for osteoarthritis research.**

CartiKG is an open-source, pip-installable-from-GitHub knowledge graph and GraphRAG reasoning engine purpose-built for osteoarthritis (OA) drug discovery. It integrates seven biomedical databases into a unified graph and uses LLM-powered relation extraction to populate structured relationships from PubMed literature. Drug recommendations are traceable to graph evidence paths, with PMID links shown when citation-bearing edges are available.

## Key Features

- **Pre-built KG support** — Download the released KG archive from GitHub Releases, with optional Zenodo mirroring
- **Domain-specific knowledge graph** — 7 entity types, 11 relationship types designed for cartilage/OA biology
- **GraphRAG reasoning engine** — Multi-hop graph traversal (up to 3 hops) with optional LLM evidence summarization
- **Evidence traceability** — Recommendations include graph evidence paths, evidence sentences, and PMIDs when available
- **Druggable gap analysis** — Prioritizes top OA-associated genes with no known targeting drugs (50 characterized)
- **Dual-mode LLM** — Cloud (DeepSeek/Claude/Groq) or fully local (no API costs)
- **Zero-server deployment** — Embedded Kuzu graph DB + LanceDB vector store, no external services
- **Streamlit web UI** — Interactive query chat, drug repurposing dashboard, graph explorer, statistics

## Installation

```bash
pip install git+https://github.com/dr-yi-zhang/CartiKG.git
```

For optional features:
```bash
pip install "cartikg[cloud] @ git+https://github.com/dr-yi-zhang/CartiKG.git"      # DeepSeek + Claude + Groq backends
pip install "cartikg[local] @ git+https://github.com/dr-yi-zhang/CartiKG.git"      # Local llama-cpp-python
pip install "cartikg[ui] @ git+https://github.com/dr-yi-zhang/CartiKG.git"         # Streamlit web interface
```

## Quick Start

### Option A: Download the released KG

This gives you the paper-ready KG (17,907 entities, 74,359 relationships, with PMID evidence where available) with no API keys and no build time.

```bash
pip install git+https://github.com/dr-yi-zhang/CartiKG.git

# Download the pre-built KG from the v0.1.0 GitHub Release
cartikg download

# Or download from an explicit Zenodo/GitHub mirror URL
cartikg download --url https://...

# Start querying immediately
cartikg query "What drugs target MMP13 in osteoarthritis?"
cartikg query "Which genes are associated with cartilage degradation in OA?"
cartikg query "Find OA-associated genes with no known targeting drugs"
cartikg query "What is the role of SOX9 in osteoarthritis?"
cartikg query "Which pathways connect drugs to OA disease genes?"

# Optional LLM evidence summarization (needs DEEPSEEK_API_KEY, ANTHROPIC_API_KEY, or GROQ_API_KEY)
cartikg query --llm "What drugs target MMP13 in osteoarthritis?"

# Launch the web interface
# Requires the UI extra above, or: python -m pip install "streamlit>=1.30"
cartikg serve

# View KG statistics
cartikg stats
```

### Option B: Build from scratch

If the pre-built KG isn't available yet or you need custom data:

```bash
# Fast demo build with curated OA data (~40 s, no API, no network after first run)
cartikg build --demo

# Full build with PubMed literature extraction
# Needs NCBI_EMAIL and DEEPSEEK_API_KEY; runtime is typically hours
cartikg build --full --llm-backend deepseek

# DeepSeek backend default: official API model ID deepseek-v4-pro
# Override if needed: export CARTIKG_DEEPSEEK_MODEL=deepseek-v4-pro

# Full build WITHOUT LLM extraction (structured databases only, no API key)
cartikg build --full --llm-backend none
```

### Getting a KG: decision tree

```
Do you just want to query a released OA KG?
  ├─ Yes → cartikg download    (pre-built, no API key)
  └─ No, I need custom data:
       ├─ cartikg build --demo  (curated data, fast, offline)
       └─ cartikg build --full  (PubMed + LLM, needs API key)
```

### Query modes

CartiKG supports two query modes:

| Mode | Command | What it does | API key |
|------|---------|--------------|---------|
| **Rule-based** (default) | `cartikg query "..."` | Keyword-based query parsing + multi-hop graph traversal + structured results | Not needed |
| **LLM evidence summary** | `cartikg query --llm "..."` | Graph evidence retrieval plus DeepSeek/Claude/Groq summarization constrained to retrieved evidence paths; PMIDs are used when available | `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, or `GROQ_API_KEY` |

The rule-based mode uses keyword detection to identify query types (drug repurposing, target discovery, mechanism explanation, pathway analysis, druggable gap), then runs multi-hop graph traversal. Results are returned as a ranked list with evidence paths and confidence scores. No API key, no network, no cost. The optional LLM mode summarizes retrieved evidence paths only; if no KG evidence path is found, CartiKG reports no graph evidence rather than asking the model to answer from parametric knowledge.

## Architecture

```
User Query → Query Parsing (rule-based by default; optional LLM)
           → Multi-hop Graph Traversal (Kuzu, up to 3 hops)
           → Vector Evidence Retrieval (LanceDB)
           → Path Ranking & Assembly
           → Optional evidence-bounded summary (PMIDs when available)
           → Streamlit Web UI or CLI Output
```

## Data Sources

| Source | Content | Integration |
|--------|---------|-------------|
| PubMed | OA/cartilage/chondrocyte literature | LLM triple extraction |
| STRING v12 | Protein-protein interactions | High-confidence (>700) edges |
| DrugBank | Drug-target interactions, FDA status | OA-relevant drug set |
| Reactome | Cartilage-relevant pathways | 20 curated pathways |
| Gene Ontology | Chondrocyte biology GO terms | GOA human annotations |
| MeSH | Disease terminology | OA, cartilage degeneration |
| Curated | 54 OA core genes | Literature + GWAS compilation |

## Case Studies

1. **Drug repositioning via multi-hop graph traversal** — Quercetin ranked top candidate connecting to 14 OA-associated genes through 26 evidence paths; 17 of 19 benchmark OA drugs recovered (89.5%)
2. **Druggable gap analysis** — 50 prioritized OA-associated genes without known targeting drugs characterized across four biological process categories (ECM/cartilage structure, inflammatory signaling, metabolic/signaling, cellular stress/other)
3. **Pathway-intersection drug ranking** — 3-hop traversal (Drug→Gene→Pathway←Gene→Disease) identified nanocapsulized Curcumin, Tanshinone IIA, and Cinnamaldehyde as candidates converging on ECM degradation and IL signaling pathways shared with OA disease genes

## Benchmarks and Audit Files

- `benchmarks/dual_annotation/` contains the blinded annotation inputs, two annotator files, consensus labels, agreement report, and the locked `deepseek-v4-pro` held-out prediction snapshot.
- `scripts/eval_results.json` summarizes the current extraction benchmark used in the manuscript and points to the full consensus scoring tables.
- `scripts/benchmark_results.json` contains known-OA-drug recovery and druggable-gap benchmark outputs.
- `scripts/graphrag_eval_results.json` contains the graph-only GraphRAG answer-quality evaluation reported in the manuscript.

## Citation

If you use CartiKG in your research, please cite:

```bibtex
@software{zhang2026cartikg,
  title={CartiKG: A Knowledge Graph--Enhanced Reasoning Engine for Drug Repurposing in Osteoarthritis},
  author={Zhang, Yi},
  year={2026},
  version={0.1.0}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Project Structure

```
repo root/
├── benchmarks/        # Dual-annotation consensus and evaluation snapshots
├── src/cartikg/
│   ├── cli/           # Click CLI (build, download, query, serve, stats)
│   ├── extraction/    # PubMed fetcher, LLM relation extraction
│   ├── integration/   # STRING, DrugBank, Reactome, GO, ID harmonizer
│   ├── graph/         # Kuzu schema, builder, traversal, algorithms
│   ├── embeddings/    # SentenceTransformer + LanceDB vector index
│   ├── reasoning/     # GraphRAG orchestrator, path ranker
│   ├── llm/           # DeepSeek/Anthropic/Groq/local LLM backends
│   └── ui/            # Streamlit multi-page interface
├── scripts/           # Benchmarking, figure, and release-support scripts
└── tests/             # Test suite
```
