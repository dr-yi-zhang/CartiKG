<p align="center">
  <img src="src/cartikg/assets/cartikg_logo.png" alt="CartiKG logo" width="760">
</p>

# CartiKG — Cartilage Knowledge Graph + LLM Reasoning Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Target discovery and drug repurposing for osteoarthritis research.**

CartiKG v0.2.0 is a Python toolkit for exploring the evidence behind osteoarthritis (OA) drug hypotheses. It combines a local graph, ranked retrieval and optional LLM summaries. Graph scores do not estimate efficacy. The [v0.1.0 graph](https://github.com/dr-yi-zhang/CartiKG/releases/tag/v0.1.0) is unchanged; the [target source index v1](TARGET_SOURCES.md) is a separate retrospective lookup.

## Key Features

- **Pre-built KG support**: Download the graph from GitHub Releases. Kuzu 0.11.3 is pinned for this snapshot.
- **Domain-specific knowledge graph** — 7 entity types, 11 relationship types designed for cartilage/OA biology
- **GraphRAG reasoning engine** — Two-edge and pathway-mediated four-edge graph traversal with optional LLM evidence summarization
- **Evidence traceability** — Recommendations include graph evidence paths, evidence sentences, and PMIDs when available
- **Graph coverage-gap analysis** — Prioritizes OA-associated genes with no drug-target edge recorded in the selected CartiKG snapshot; this is not evidence of global absence of targeting drugs
- **Offline retrieval**: Graph lookup and source inspection require no API key. Cloud summaries are optional.
- **Zero-server deployment** — Embedded Kuzu graph DB + LanceDB vector store, no external services
- **Streamlit web UI** — Interactive query chat, drug repurposing dashboard, graph explorer, statistics

## Installation

Use a fresh Python environment (tested with Python 3.12). This installs the CLI and web interface:

```bash
python -m pip install "cartikg[ui] @ git+https://github.com/dr-yi-zhang/CartiKG.git@v0.2.0"
```

Omit `[ui]` for CLI only, or use `[ui,cloud]` for optional API-backed summaries.

## Quick Start

### Option A: Download the released KG

The pre-built graph contains 17,907 entities and 74,359 relationships. The bundled source index requires no second installation.

```bash
# Download the pre-built KG from the v0.1.0 GitHub Release
cartikg download

# Start querying immediately
cartikg query "What drugs target MMP13 in osteoarthritis?"
cartikg query "Which genes are associated with cartilage degradation in OA?"
cartikg query "Find OA-associated genes with no recorded targeting edge in CartiKG"
cartikg query "What is the role of SOX9 in osteoarthritis?"
cartikg query "Which pathways connect drugs to OA disease genes?"

# Optional LLM evidence summarization (needs DEEPSEEK_API_KEY, ANTHROPIC_API_KEY, or GROQ_API_KEY)
cartikg query --llm "What drugs target MMP13 in osteoarthritis?"

# Launch the web interface
# Requires the UI extra above, or: python -m pip install "streamlit>=1.36"
cartikg serve

# View KG statistics
cartikg stats
```

### Option B: Build from scratch

For custom data, use a separate KG path. The released evidence index will not be applied to a different target table.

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

### Drug-to-gene sources

```sh
cartikg evidence --drug Quercetin
cartikg evidence --gene MMP13 --json
cartikg evidence --pmid 40963712
```

The [target source index v1](TARGET_SOURCES.md) is bundled with this software.
It links 1,579 of 1,739 literature-labelled targeting rows from the v0.1.0 KG to
805 PMIDs. Graph Explorer shows all targeting rows for the selected entity;
Drug Repurposing shows only rows used for a selected ranking. Query Chat keeps
target sources separate from gene-to-disease citations. A retrospective link
is not a validation of binding or efficacy. No ranking change, additional
download, model call or API key is required for source lookup.

## Architecture

```
User Query → Query Parsing (rule-based by default; optional LLM)
           → Graph Traversal (Kuzu, two-edge and four-edge routes)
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

1. **Drug ranking**: On the released KG without the FDA filter, quercetin ranks first in the primary OA analysis (14 genes, 26 paths). Of the 14 targeting rows contributing to this result, 11 were literature-labelled and all 11 have retrospective source links.
2. **Graph coverage-gap analysis** — 50 prioritized OA-associated genes with no targeting edge recorded in CartiKG, characterized across four biological process categories (ECM/cartilage structure, inflammatory signaling, metabolic/signaling, cellular stress/other). Incomplete coverage prevents interpreting these as globally untargeted or experimentally druggable genes.
3. **Pathway-intersection drug ranking** — Four-edge traversal (Drug→Gene→Pathway←Gene→Disease) retrieves compounds whose recorded targets share pathways with OA-associated genes. The legacy API calls this the "3-hop" route; it is not evidence of efficacy or a novel therapeutic prediction.

## Benchmarks and Audit Files

- `benchmarks/dual_annotation/` contains the blinded annotation inputs, two annotator files, consensus labels, agreement report, and the locked `deepseek-v4-pro` held-out prediction snapshot.
- `scripts/eval_results.json`, `scripts/benchmark_results.json`, and `scripts/graphrag_eval_results.json` are historical submitted-result snapshots, not results of the revised ranking implementation.
- The 17/19 recovery is an internal positive-control retrieval check, not independent drug-repurposing or efficacy validation.
- Run `python scripts/drug_benchmark.py --read-only --output-dir results` to export the two ranking families separately. Use `python scripts/graphrag_eval.py --consensus` for literal coverage in returned path fields. This excludes the question echo, generated prose and post hoc target excerpts.
- Revised primary drug ranking uses gene breadth * backing * sqrt(min(path count, 50)), without a named OA-compound bonus. Returned `ranking_components`, `rank_score`, and `score_version` reproduce the order; `target_confidence` remains a descriptive path score, not a calibrated probability. Pathway-based candidates have a separate lexicographic ranking.
- Legacy edge-table names are broader than direct biological evidence: `DRUG_TARGETS_GENE` includes expression modulation, and `DRUG_TREATS_DISEASE` can include associations. The released target-edge schema does not retain a PMID/evidence span for every edge. Inspect source evidence before drawing mechanistic conclusions; revised ranking and prompts do not repair or revalidate the underlying KG.

## Citation

If you use CartiKG in your research, please cite:

```bibtex
@software{zhang2026cartikg,
  title={CartiKG: A Knowledge Graph--Enhanced Reasoning Engine for Drug Repurposing in Osteoarthritis},
  author={Zhang, Yi},
  year={2026},
  version={0.2.0}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

## Project Structure

```
repo root/
├── benchmarks/        # Dual-annotation consensus and evaluation snapshots
├── src/cartikg/
│   ├── cli/           # Click CLI (build, download, query, evidence, serve, stats)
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
