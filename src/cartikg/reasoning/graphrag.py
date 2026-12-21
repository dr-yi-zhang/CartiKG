"""GraphRAG orchestrator: the core reasoning engine for CartiKG.

Combines graph traversal (structured retrieval) with vector search (semantic retrieval)
and optional evidence-bounded LLM summarization.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..graph.kuzu_store import KuzuStore
from ..graph.traversal import GAP_COVERAGE_STATUS, GraphTraversal
from ..data.druggable_gaps import get_gap_annotation
from ..llm.base import LLMBackend, MockBackend
from ..llm.prompts import ANSWER_SYNTHESIS_SYSTEM, QUERY_PARSING_SYSTEM

logger = logging.getLogger(__name__)


@dataclass
class EvidencePath:
    """A KG path; score is descriptive retrieval support, not probability.

    Drug candidates retain their production within-family rank separately.
    """
    path: list[dict]  # list of (node, edge, node, edge, ...)
    score: float
    evidence_sentences: list[str] = field(default_factory=list)
    pmids: list[str] = field(default_factory=list)
    ranking_family: str = "context"
    rank: Optional[int] = None
    rank_score: Optional[float] = None
    ranking_components: dict = field(default_factory=dict)
    score_version: str = "context_retrieval_v1"
    target_evidence: list[dict] = field(default_factory=list)


@dataclass
class Answer:
    """Structured answer from the reasoning engine."""
    question: str
    summary: str
    paths: list[EvidencePath]
    raw_results: list[dict]
    has_llm: bool = False
    tokens_used: int = 0
    cost_usd: float = 0.0
    intent: dict = field(default_factory=dict)


class GraphRAG:
    """Hybrid graph+vector retrieval with optional evidence-bounded LLM summary."""

    def __init__(
        self,
        store: KuzuStore,
        vector_store=None,
        embedder=None,
        llm: Optional[LLMBackend] = None,
        *, include_target_evidence: bool = False,
    ):
        self.traversal = GraphTraversal(store, include_target_evidence=include_target_evidence)
        self.vector_store = vector_store
        self.embedder = embedder
        self.llm = llm or MockBackend()

    def answer(self, question: str, intent_overrides: Optional[dict] = None) -> Answer:
        """Answer a natural language biomedical question."""
        # Step 1: Parse query intent (LLM or rule-based)
        intent = self._parse_query(question)
        if intent_overrides:
            intent = self._apply_intent_overrides(intent, intent_overrides)

        # Step 2: Multi-hop graph traversal
        graph_results = self._graph_retrieval(intent)

        # Step 3: Vector retrieval for supporting evidence
        vector_chunks = self._vector_retrieval(question, intent)

        # Step 4: Build and rank evidence paths
        paths = self._build_evidence_paths(graph_results, vector_chunks, intent)

        # Step 5: Summarize answer. LLM is only used when KG evidence exists.
        if self.llm.is_available() and paths:
            answer = self._llm_synthesize(question, paths, intent)
        else:
            answer = self._format_results(question, paths, intent)

        # Records are tagged by family; this concatenation is not a combined rank.
        answer.raw_results = (
            graph_results["drug_disease_paths"] + graph_results["pathway_paths"]
        )
        return answer

    def _apply_intent_overrides(self, intent: dict, overrides: dict) -> dict:
        """Merge structured UI/CLI overrides into a parsed query intent."""
        merged = dict(intent)
        if overrides.get("query_type"):
            merged["query_type"] = overrides["query_type"]
        if overrides.get("seed_entities"):
            existing = list(merged.get("seed_entities", []))
            seen = {(e.get("type"), e.get("name")) for e in existing}
            for entity in overrides["seed_entities"]:
                key = (entity.get("type"), entity.get("name"))
                if key not in seen:
                    existing.append(entity)
                    seen.add(key)
            merged["seed_entities"] = existing
        if overrides.get("filters"):
            filters = dict(merged.get("filters", {}))
            filters.update(overrides["filters"])
            merged["filters"] = filters
        return merged

    def _parse_query(self, question: str) -> dict:
        """Parse NL question into structured query intent."""
        # Rule-based fallback (always works, no LLM needed)
        intent = self._rule_based_parse(question)

        # LLM enhancement if available
        if self.llm.is_available():
            try:
                response = self.llm.generate(
                    system_prompt=QUERY_PARSING_SYSTEM,
                    user_prompt=question,
                    temperature=0.0,
                    max_tokens=1024,
                )
                parsed = json.loads(response.text)
                intent.update(parsed)
                intent["_llm_parsed"] = True
            except Exception as e:
                logger.warning(f"LLM query parsing failed, using rule-based: {e}")
                intent["_llm_parsed"] = False
        return intent

    def _rule_based_parse(self, question: str) -> dict:
        """Simple rule-based query parsing."""
        q = question.lower()
        q_upper = question.upper()
        intent = {
            "query_type": "drug_repurposing",
            "seed_entities": [],
            "target_relation": "TREATS",
            "max_hops": 2,
            "filters": {"fda_approved_only": False},
        }

        # Detect query type
        if any(w in q for w in (
            "coverage gap", "no recorded targeting edge", "without recorded targeting edge",
            # Retain historical input phrasings; output is always graph-scoped.
            "druggable gap", "druggable gaps", "no known drug", "no known targeting drug",
            "without known drug", "without known targeting drug", "lack known drug",
            "lack known targeting drug", "lacking known drug", "no drug", "undrugged",
            "lack drug", "not targeted by drug", "没有已知药物", "无已知药物", "未成药",
            "无药物", "成药缺口", "可成药缺口",
        )):
            intent["query_type"] = "druggable_gap"
        elif any(w in q for w in (
            "which pathway", "which signaling pathway", "pathway connect",
            "pathway connection", "pathway links", "signaling pathway",
            "通路", "信号通路",
        )):
            intent["query_type"] = "pathway_analysis"
        elif any(w in q for w in ("drug repurpos", "drug reposition", "find drug", "what drug",
                                 "which drug", "drug candidate", "medicine", "compound",
                                 "therapeutic", "therapy", "treat", "inhibitor", "agonist",
                                 "antagonist", "pharmac", "药物", "治疗", "化合物")):
            intent["query_type"] = "drug_repurposing"
        elif any(w in q for w in ("mechanism", "how does", "how do", "role of",
                                   "what is the role", "evidence support", "tell me about",
                                   "explain", "contribute", "作用", "机制", "如何")):
            intent["query_type"] = "mechanism_explanation"
        elif any(w in q for w in ("pathway", "signaling", "通路", "信号")):
            intent["query_type"] = "pathway_analysis"
        elif any(w in q for w in ("target", "gene involv", "what gene", "which gene",
                                   "gene associat", "genes associated", "基因", "靶点")):
            intent["query_type"] = "target_discovery"

        # Check for FDA filter
        if any(w in q for w in ("fda approved", "fda-approved", "approved drug")):
            intent["filters"]["fda_approved_only"] = True

        # Check for cell type filter
        if "chondrocyte" in q:
            intent["filters"]["cell_type"] = "chondrocyte"
        elif "msc" in q or "mesenchymal" in q or "stem cell" in q:
            intent["filters"]["cell_type"] = "MSC"

        # Try to extract gene names from the question
        # This list includes all 30 OA core genes + common literature genes
        for gene in ["SOX9", "COL2A1", "MMP13", "MMP1", "MMP3", "MMP9",
                     "ACAN", "RUNX2", "TGFB1", "BMP2", "BMP7",
                     "IL1B", "IL6", "TNF", "NFKB1", "NFKB", "CTNNB1",
                     "ADAMTS5", "ADAMTS4", "COL10A1",
                     "MTOR", "SIRT1", "FOXO", "FOXO3", "TP53", "CDKN",
                     "VEGF", "VEGFA", "HIF1A",
                     "GDF5", "COMP", "PRG4", "FGF2", "FGF18", "IHH",
                     "PTHLH", "SP7", "NFE2L2", "PTGS2", "NOS2", "RELA"]:
            if self._symbol_in_text(gene, q_upper):
                intent["seed_entities"].append({
                    "name": gene.upper(),
                    "type": "Gene",
                    "id": f"GENE:placeholder",
                })

        # Check for disease mentions
        for disease in ["osteoarthritis", "oa", "cartilage degeneration",
                        "chondrocyte hypertroph", "cartilage repair", "骨关节炎"]:
            if self._term_in_text(disease, q):
                intent["seed_entities"].append({
                    "name": "osteoarthritis",
                    "type": "Disease",
                    "id": "MESH:D010003",
                })
                break

        return intent

    def _symbol_in_text(self, symbol: str, text_upper: str) -> bool:
        """Match a gene symbol without matching substrings inside other words."""
        match = re.fullmatch(r"([A-Z]+)(\d+)", symbol)
        if match:
            pattern = rf"(?<![A-Z0-9]){match.group(1)}[-\s]?{match.group(2)}(?![A-Z0-9])"
        else:
            pattern = rf"(?<![A-Z0-9]){re.escape(symbol)}(?![A-Z0-9])"
        return re.search(pattern, text_upper) is not None

    def _term_in_text(self, term: str, text_lower: str) -> bool:
        """Match a short biomedical term without accidental word-substring hits."""
        if re.fullmatch(r"[a-z0-9]+", term):
            return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text_lower) is not None
        return term in text_lower

    def _graph_retrieval(self, intent: dict) -> dict:
        """Execute multi-hop graph queries based on intent."""
        results = {
            "drug_disease_paths": [], "druggable_gaps": [],
            "pathway_paths": [], "gene_disease_assocs": [],
            "gene_drugs": {}, "gene_ppi_partners": {},
            "gene_pathways": {}, "gene_disease_direct": {},
        }

        disease_name = "osteoarthritis"
        seed_genes = []
        fda_only = intent.get("filters", {}).get("fda_approved_only", False)
        for entity in intent.get("seed_entities", []):
            if entity["type"] == "Disease":
                disease_name = entity["name"]
            if entity["type"] == "Gene":
                seed_genes.append(entity["name"])

        if intent["query_type"] == "drug_repurposing":
            results["drug_disease_paths"] = self.traversal.multi_hop_drug_to_disease(
                disease_name, fda_only=fda_only
            )
            results["pathway_paths"] = self.traversal.multi_hop_pathway_path(
                disease_name, fda_only=fda_only
            )
            results["druggable_gaps"] = self.traversal.find_druggable_gaps(disease_name)

        elif intent["query_type"] == "target_discovery":
            results["gene_disease_assocs"] = self.traversal.find_genes_associated_with_disease(
                disease_name
            )
            results["drug_disease_paths"] = self.traversal.multi_hop_drug_to_disease(
                disease_name, fda_only=fda_only
            )

        elif intent["query_type"] == "mechanism_explanation":
            # For mechanism questions, fetch global data plus seed-gene-specific data
            results["gene_disease_assocs"] = self.traversal.find_genes_associated_with_disease(
                disease_name
            )
            results["drug_disease_paths"] = self.traversal.multi_hop_drug_to_disease(
                disease_name, fda_only=fda_only
            )
            results["pathway_paths"] = self.traversal.multi_hop_pathway_path(
                disease_name, fda_only=fda_only
            )
            # Fetch seed-gene-specific data
            for gene in seed_genes:
                results["gene_ppi_partners"][gene] = self.traversal.find_ppi_partners(
                    gene, disease_filter=disease_name
                )
                results["gene_pathways"][gene] = self.traversal.find_gene_pathways(gene)
                results["gene_disease_direct"][gene] = self.traversal.find_gene_disease_direct(
                    gene, disease_name
                )

        elif intent["query_type"] == "pathway_analysis":
            results["pathway_paths"] = self.traversal.multi_hop_pathway_path(
                disease_name, fda_only=fda_only
            )
            results["drug_disease_paths"] = self.traversal.multi_hop_drug_to_disease(
                disease_name, fda_only=fda_only
            )

        elif intent["query_type"] == "druggable_gap":
            results["druggable_gaps"] = self.traversal.find_druggable_gaps(disease_name)
            results["drug_disease_paths"] = self.traversal.multi_hop_drug_to_disease(
                disease_name, fda_only=fda_only
            )

        # Gene-specific drug search for any query with seed genes
        for entity in intent.get("seed_entities", []):
            if entity["type"] == "Gene":
                gene_name = entity["name"]
                results["gene_drugs"][gene_name] = \
                    self.traversal.find_drugs_targeting_gene(gene_name, fda_only=fda_only)

        return results

    def _vector_retrieval(self, question: str, intent: dict) -> list[dict]:
        """Semantic search over literature chunks."""
        if self.vector_store is None or self.embedder is None:
            return []
        try:
            qv = self.embedder.embed_query(question)
            return self.vector_store.search(qv, top_k=20)
        except Exception as e:
            logger.warning(f"Vector retrieval failed: {e}")
            return []

    def _build_evidence_paths(self, graph_results: dict, chunks: list[dict],
                              intent: dict) -> list[EvidencePath]:
        """Build evidence paths, preserving each production drug-ranking family.

        Context paths retain intent-aware retrieval ordering. Primary two-hop
        and secondary pathway candidates are never confidence/FDA-rescored or
        mixed into a cross-family numerical ranking.
        """
        query_type = intent.get("query_type", "drug_repurposing")

        # Boost factors: the primary result type for each query gets a 2x boost
        boost = {
            "drug_repurposing": {"drug_disease": 2.0, "pathway": 1.5, "gene_disease": 1.0, "gap": 1.0, "gene_drug": 1.5},
            "target_discovery": {"drug_disease": 1.0, "pathway": 1.0, "gene_disease": 2.0, "gap": 1.0, "gene_drug": 1.0},
            "mechanism_explanation": {"drug_disease": 1.2, "pathway": 1.5, "gene_disease": 2.0, "gap": 1.0, "gene_drug": 1.5},
            "pathway_analysis": {"drug_disease": 1.0, "pathway": 2.0, "gene_disease": 1.0, "gap": 1.0, "gene_drug": 1.0},
            "druggable_gap": {"drug_disease": 0.8, "pathway": 1.0, "gene_disease": 1.0, "gap": 2.5, "gene_drug": 1.0},
        }
        b = boost.get(query_type, boost["drug_repurposing"])

        paths = []

        for ddp in graph_results.get("drug_disease_paths", []):
            gene_symbols = ddp.get("gene_symbols", [])
            evidence = ddp.get("evidence_sentences", [])
            pmids = ddp.get("evidence_pmids", [])
            score = ddp.get("target_confidence", 0.5)

            paths.append(EvidencePath(
                path=[{"node": ddp.get("drug_name", "?"), "type": "Drug"},
                      {"edge": "targets", "detail": ", ".join(ddp.get("target_actions", []))},
                      {"node": ", ".join(gene_symbols), "type": "Gene"},
                      {"edge": "associated_with"},
                      {"node": "osteoarthritis", "type": "Disease"}],
                score=score,
                evidence_sentences=evidence[:3],
                pmids=pmids,
                ranking_family="2hop_primary",
                rank=ddp.get("rank"),
                rank_score=ddp.get("rank_score"),
                ranking_components=ddp.get("ranking_components", {}),
                score_version=ddp.get("score_version", "unversioned"),
                target_evidence=ddp.get("target_evidence", []),
            ))

        for pw in graph_results.get("pathway_paths", []):
            drug_targets = pw.get("drug_targets", [])
            disease_genes = pw.get("disease_genes", [])
            pathways = pw.get("pathways", [])
            drug_target = drug_targets[0] if drug_targets else "?"
            disease_gene = disease_genes[0] if disease_genes else "?"
            pathway_name = pathways[0] if pathways else "?"
            score = pw.get("target_confidence", 0.5)
            paths.append(EvidencePath(
                path=[{"node": pw.get("drug_name", "?"), "type": "Drug"},
                      {"edge": "targets", "detail": ", ".join(drug_targets[:5])},
                      {"node": drug_target, "type": "Gene"},
                      {"edge": "participates_in"},
                      {"node": pathway_name, "type": "Pathway"},
                      {"edge": "participates_in"},
                      {"node": disease_gene, "type": "Gene"},
                      {"edge": "associated_with"},
                      {"node": "osteoarthritis", "type": "Disease"}],
                score=score,
                pmids=[],
                ranking_family="3hop_secondary",
                rank=pw.get("rank"),
                rank_score=None,
                ranking_components=pw.get("ranking_components", {}),
                score_version=pw.get("score_version", "unversioned"),
                target_evidence=pw.get("target_evidence", []),
            ))

        for ga in graph_results.get("gene_disease_assocs", []):
            score = ga.get("confidence", 0.5) * b["gene_disease"]
            pmid = ga.get("pmid", "")
            evidence = ga.get("evidence", "")
            paths.append(EvidencePath(
                path=[{"node": ga.get("symbol", "?"), "type": "Gene"},
                      {"edge": "associated_with"},
                      {"node": "osteoarthritis", "type": "Disease"}],
                score=score,
                evidence_sentences=[evidence] if evidence else [],
                pmids=[pmid] if pmid else [],
            ))

        for gap in graph_results.get("druggable_gaps", []):
            score = gap.get("confidence", 0.3) * b["gap"]
            pmid = gap.get("pmid", "")
            evidence = gap.get("evidence", "")
            paths.append(EvidencePath(
                path=[{"node": gap.get("symbol", "?"), "type": "Gene (graph coverage gap)"},
                      {"edge": f"associated_with ({GAP_COVERAGE_STATUS})"},
                      {"node": "osteoarthritis", "type": "Disease"}],
                score=score,
                evidence_sentences=[evidence] if evidence else [],
                pmids=[pmid] if pmid else [],
            ))

        for gene_name, drugs in graph_results.get("gene_drugs", {}).items():
            for d in drugs:
                score = d.get("confidence", 0.5) * b["gene_drug"]
                if d.get("fda_approved"):
                    score *= 1.5
                paths.append(EvidencePath(
                    path=[{"node": d.get("drug_name", "?"), "type": "Drug"},
                          {"edge": d.get("action", "targets")},
                          {"node": gene_name, "type": "Gene"}],
                    score=score,
                    evidence_sentences=[],
                    pmids=[],
                    target_evidence=d.get("target_evidence", []),
                ))

        # --- Seed-gene-specific paths ---
        seed_genes = set()
        for entity in intent.get("seed_entities", []):
            if entity["type"] == "Gene":
                seed_genes.add(entity["name"].upper())

        if seed_genes:
            # Direct gene-disease edges for the seed gene
            for gene, direct_hits in graph_results.get("gene_disease_direct", {}).items():
                for dh in direct_hits:
                    paths.append(EvidencePath(
                        path=[{"node": gene, "type": "Gene"},
                              {"edge": "associated_with (confirmed)"},
                              {"node": "osteoarthritis", "type": "Disease"}],
                        score=dh.get("confidence", 0.5) * 4.0,
                        evidence_sentences=[dh.get("evidence", "")] if dh.get("evidence") else [],
                        pmids=[dh.get("pmid", "")] if dh.get("pmid") else [],
                    ))

            # Pathway memberships of the seed gene
            for gene, pathways in graph_results.get("gene_pathways", {}).items():
                for pw in pathways:
                    paths.append(EvidencePath(
                        path=[{"node": gene, "type": "Gene"},
                              {"edge": "participates_in"},
                              {"node": pw.get("pathway", "?"), "type": "Pathway"}],
                        score=pw.get("confidence", 0.5) * 3.5,
                        evidence_sentences=[],
                        pmids=[],
                    ))

            # PPI partners of the seed gene (especially those also OA-associated)
            for gene, partners in graph_results.get("gene_ppi_partners", {}).items():
                for p in partners:
                    partner = p.get("partner_symbol", "?")
                    score = p.get("ppi_confidence", 0.5) * 2.5
                    evidence = []
                    pmids = []
                    is_oa_linked = "assoc_confidence" in p
                    edge_label = "interacts_with"
                    if is_oa_linked:
                        score = max(score, p.get("assoc_confidence", 0.5) * 3.0)
                        edge_label = "interacts_with (both OA-associated)"
                        evidence = [p.get("evidence", "")] if p.get("evidence") else []
                        pmids = [p.get("pmid", "")] if p.get("pmid") else []
                    paths.append(EvidencePath(
                        path=[{"node": gene, "type": "Gene"},
                              {"edge": edge_label},
                              {"node": partner, "type": "Gene"}],
                        score=score,
                        evidence_sentences=evidence,
                        pmids=pmids,
                    ))

        # Apply seed-gene boosting to all existing paths
        # Paths that mention a seed gene get a bonus
        if seed_genes:
            for p in paths:
                if p.ranking_family != "context":
                    continue
                for step in p.path:
                    node_name = str(step.get("node", "")).upper()
                    if node_name in seed_genes:
                        p.score *= 3.0
                        break

        primary = [p for p in paths if p.ranking_family == "2hop_primary"]
        secondary = [p for p in paths if p.ranking_family == "3hop_secondary"]
        context = sorted(
            (p for p in paths if p.ranking_family == "context"),
            key=lambda p: p.score, reverse=True,
        )
        # Separate display groups, with original traversal order inside each.
        if query_type == "drug_repurposing":
            return primary[:10] + secondary[:10] + context[:10]
        if query_type == "pathway_analysis":
            return secondary[:10] + primary[:10] + context[:10]
        return context[:10] + primary[:10] + secondary[:10]

    def _llm_synthesize(self, question: str, paths: list[EvidencePath],
                        intent: dict) -> Answer:
        """Use LLM to synthesize a coherent answer from retrieved evidence paths."""
        # Build context for the LLM
        path_summaries = []
        for i, p in enumerate(paths[:15]):
            path_str = " -> ".join(
                f"{step.get('node', step.get('edge', '?'))}({step.get('type', '?')})"
                for step in p.path
            )
            evidence = "; ".join(p.evidence_sentences[:2]) if p.evidence_sentences else "N/A"
            pmids = ", ".join(f"PMID:{pmid}" for pmid in p.pmids[:3]) if p.pmids else "N/A"
            path_summaries.append(
                f"Path {i+1} (family={p.ranking_family}, within-family rank={p.rank}, "
                f"rank_score={p.rank_score}, descriptive path score={p.score:.3f}, "
                f"score_version={p.score_version}, components={p.ranking_components}): {path_str}\n"
                f"  Evidence: {evidence}\n"
                f"  Sources: {pmids}"
                + (" (gene-disease step only, not drug targeting)" if p.ranking_family == "2hop_primary" else "")
            )

        context = "\n\n".join(path_summaries) if path_summaries else "No paths found in the knowledge graph."

        user_prompt = f"""\
Question: {question}

Query intent: {json.dumps(intent, default=str)}

Evidence Paths from the Cartilage Knowledge Graph (separate ranking families):
{context}

Synthesize a scientific analysis answering the question. For each drug or gene candidate:
1. State the mechanistic rationale
2. Cite PMID sources using [PMID:XXXXX] format — ONLY cite PMIDs that appear in the "Sources:" lines above. If a path shows "Sources: N/A", you MUST state "no specific citation available" for that claim rather than inventing a PMID.
3. Describe support without interpreting scores as calibrated probabilities or efficacy
4. Note limitations

Preserve the primary 2-hop ranking and secondary pathway ranking separately.
Never construct a combined ranking or infer efficacy from graph retrieval.
Coverage gaps mean "no recorded targeting edge in current graph", not that no drugs exist.

CRITICAL RULE: You MUST NOT fabricate, guess, or hallucinate PMID citations. Only use PMIDs explicitly listed in the evidence paths above. Fabricating citations is scientific misconduct. If no PMID is provided for a claim, write "[PMID: not available]" to indicate the evidence lacks specific citation."""

        try:
            response = self.llm.generate(
                system_prompt=ANSWER_SYNTHESIS_SYSTEM + (
                    "\nRanking constraints take precedence over generic evidence-strength ordering: "
                    "preserve the supplied primary 2-hop and secondary pathway ranks separately; "
                    "no combined ranking. Scores are not calibrated probabilities or efficacy. "
                    f"Coverage gaps mean {GAP_COVERAGE_STATUS}, not that no drugs exist."
                ),
                user_prompt=user_prompt,
                temperature=0.3,
                max_tokens=4096,
            )
            return Answer(
                question=question,
                summary=response.text,
                paths=paths,
                raw_results=[],
                has_llm=True,
                tokens_used=response.tokens_used,
                cost_usd=response.cost_usd,
                intent=intent,
            )
        except Exception as e:
            logger.error(f"LLM synthesis failed: {e}")
            return self._format_results(question, paths, intent)

    def _format_results(self, question: str, paths: list[EvidencePath],
                        intent: dict) -> Answer:
        """Format results without LLM (structured table)."""
        lines = [f"# Results for: {question}\n"]
        lines.append(f"Query type: {intent.get('query_type', 'unknown')}\n")

        if not paths:
            lines.append("No results found in the knowledge graph.")
            return Answer(question=question, summary="\n".join(lines), paths=[], raw_results=[], intent=intent)

        lines.append("Scores describe graph support; they are not calibrated probabilities or efficacy.\n")
        if intent.get("query_type") == "druggable_gap":
            lines.append(f"Graph coverage gaps: {GAP_COVERAGE_STATUS}.\n")
        family_labels = {
            "2hop_primary": "Primary 2-hop Candidates",
            "3hop_secondary": "Secondary Pathway Candidates (historical 3-hop; four graph edges)",
            "context": "Supporting Context",
        }
        previous_family = None
        for i, p in enumerate(paths):
            if p.ranking_family != previous_family:
                lines.append(f"## {family_labels[p.ranking_family]}\n")
                previous_family = p.ranking_family
            path_str = " → ".join(
                s for s in (step.get("node") or step.get("edge") or "" for step in p.path) if s
            )
            if p.ranking_family == "2hop_primary" and p.rank_score is not None:
                score_label = f"Composite rank score: {p.rank_score:.3f}; path score: {p.score:.3f}"
            elif p.ranking_family == "3hop_secondary":
                breadth = p.ranking_components.get("unique_pathway_breadth", "?")
                score_label = f"Pathway breadth: {breadth}; path score: {p.score:.3f}"
            else:
                score_label = f"Descriptive retrieval score: {p.score:.3f}"
            lines.append(f"{p.rank or i+1}. **{score_label}** - {path_str}")
            for ev in p.evidence_sentences[:2]:
                lines.append(f"   > {ev}")
            if p.pmids:
                label = "Gene-disease sources" if p.ranking_family == "2hop_primary" else "Sources"
                lines.append(f"   {label}: {', '.join(p.pmids)}")
            lines.append("")

        return Answer(
            question=question,
            summary="\n".join(lines),
            paths=paths,
            raw_results=[],
            intent=intent,
        )

    def generate_hypotheses(self, disease_name: str = "osteoarthritis",
                            limit: int = 50) -> list[dict]:
        """Generate hypotheses for genes with no recorded targeting edge in current graph."""
        if limit <= 0:
            return []

        gaps = self.traversal.find_druggable_gaps(disease_name, limit=limit)
        if not gaps:
            return []

        hypotheses = []
        for rank, gap in enumerate(gaps, start=1):
            symbol = gap.get("symbol", "")
            annotation = get_gap_annotation(symbol)
            hyp = {
                "rank": rank,
                "gene_symbol": symbol,
                "coverage_status": GAP_COVERAGE_STATUS,
                "gene_name": gap.get("gene_name", ""),
                "category": annotation.get("category", "Uncategorized"),
                "disease_association_confidence": gap.get("confidence", 0),
                "disease_edge_count": gap.get("disease_edge_count", 0),
                "ppi_degree": gap.get("ppi_degree", 0),
                "evidence_pmid": gap.get("pmid") or annotation.get("pmid", ""),
                "evidence": gap.get("evidence") or annotation.get("relevance", ""),
                "strategy": self._suggest_strategy(symbol),
            }
            hypotheses.append(hyp)

        return hypotheses

    def _suggest_strategy(self, gene_symbol: str) -> str:
        """Suggest a therapeutic strategy based on gene function."""
        annotation = get_gap_annotation(gene_symbol)
        if annotation.get("strategy"):
            return annotation["strategy"]

        # Literature-curated OA gene strategies
        strategies = {
            "SOX9": "Activation — SOX9 is the master chondrogenic TF. Gene therapy or small molecule activation could promote cartilage anabolism.",
            "COL2A1": "Upregulation — Enhancing COL2A1 expression promotes cartilage matrix synthesis.",
            "ACAN": "Upregulation — Aggrecan is essential for cartilage compressive resistance.",
            "MMP13": "Inhibition — MMP13 is the key collagenase in OA cartilage degradation.",
            "ADAMTS5": "Inhibition — Major aggrecanase in OA. Selective ADAMTS5 inhibitors are in development.",
            "RUNX2": "Modulation — RUNX2 drives chondrocyte hypertrophy. Partial inhibition may prevent OA progression.",
            "IHH": "Inhibition — IHH signaling drives chondrocyte hypertrophy. IHH pathway blockade is a therapeutic strategy.",
            "COL10A1": "Downregulation — COL10A1 is a marker of hypertrophic chondrocytes in OA.",
            "IL1B": "Inhibition — IL-1β is a major catabolic cytokine in OA. IL-1 receptor antagonists exist.",
            "TNF": "Inhibition — TNF drives synovial inflammation in OA. Anti-TNF biologics are FDA-approved for RA.",
            "NFKB1": "Inhibition — NF-κB pathway is central to OA inflammation and catabolism.",
            "SIRT1": "Activation — SIRT1 promotes chondrocyte survival and matrix synthesis. Resveratrol and other sirtuin activators exist.",
            "MTOR": "Inhibition — mTORC1 inhibition promotes autophagy and chondroprotection. Rapamycin/rapalogs available.",
            "FOXO3": "Activation — FOXO3 promotes chondrocyte stress resistance and autophagy.",
            "PRG4": "Upregulation — Lubricin is critical for joint lubrication. PRG4 gene therapy is in clinical trials.",
            "COMP": "Upregulation — COMP is a key cartilage matrix protein, biomarker of cartilage turnover.",
        }
        return strategies.get(gene_symbol, "Further investigation needed to determine optimal strategy.")
