"""CartiKG CLI entry point."""

import os
import sys
import click
import importlib.util
from pathlib import Path

from .. import __version__
from ..data.paths import data_dir, kuzu_path


def _resolve_kg_path(kg_path: str | None) -> Path:
    """Resolve KG path from explicit option, env var, or default."""
    if kg_path:
        p = Path(kg_path).expanduser().resolve()
        os.environ["CARTIKG_KG_PATH"] = str(p)
        return p
    return kuzu_path()


@click.group()
@click.version_option(version=__version__, prog_name="cartikg")
@click.option("--kg-path", default=None, metavar="PATH",
              help="Path to the Kuzu knowledge graph directory (default: ~/.cache/cartikg/cartikg.kuzu). "
                   "Also settable via CARTIKG_KG_PATH environment variable.")
@click.pass_context
def cli(ctx, kg_path):
    """CartiKG: Cartilage Knowledge Graph + LLM Reasoning Engine.

    Target discovery and drug repurposing for osteoarthritis research.
    """
    ctx.ensure_object(dict)
    ctx.obj["kg_path"] = kg_path


# Default download URL for the pre-built KG.
# CARTIKG_DOWNLOAD_URL can override this for a mirror.
_CARTIKG_DOWNLOAD_URL = os.getenv(
    "CARTIKG_DOWNLOAD_URL",
    "https://github.com/dr-yi-zhang/CartiKG/releases/download/v0.1.0/"
    "cartikg-kg-full-v0.1.0.zip",
)


@cli.command()
@click.option("--demo", is_flag=True, help="Build a demo KG with curated data (fast, no API needed).")
@click.option("--full", is_flag=True, help="Build full KG from PubMed + external DBs (slow, needs API).")
@click.option("--clean", is_flag=True, help="Delete existing KG before building (ensures a fresh, reproducible build).")
@click.option("--pubmed-max", default=800, help="Max PubMed articles per search query (--full mode).")
@click.option("--llm-backend", default="deepseek", type=click.Choice(["deepseek", "anthropic", "groq", "none"]),
              help="LLM backend for relation extraction.")
@click.pass_context
def build(ctx, demo: bool, full: bool, clean: bool, pubmed_max: int, llm_backend: str):
    """Build the CartiKG knowledge graph from source data.

    For most users, 'cartikg download' is recommended instead — it
    downloads the pre-built, paper-ready KG with no API keys needed.
    """
    kg_path = _resolve_kg_path(ctx.obj.get("kg_path")) if ctx.obj else kuzu_path()

    if not demo and not full:
        click.echo("Use 'cartikg build --demo' for a quick offline build, or")
        click.echo("'cartikg build --full' for the complete PubMed + LLM pipeline.")
        click.echo("Tip: 'cartikg download' fetches the pre-built KG (no API keys, no wait).")
        return

    click.echo("🦴 CartiKG — Building Knowledge Graph")

    import shutil
    from ..graph import KuzuStore, GraphBuilder
    from ..integration import IDHarmonizer, DrugBankIntegrator

    if clean and kg_path.exists():
        click.echo(f"Cleaning existing KG at {kg_path}...")
        if kg_path.is_dir():
            shutil.rmtree(kg_path)
        else:
            kg_path.unlink()

    store = KuzuStore(kg_path)
    builder = GraphBuilder(store)

    click.echo("Initializing schema...")
    builder.init_schema()

    harmonizer = IDHarmonizer()
    click.echo(f"Loading {len(harmonizer.all_oa_genes)} OA core genes...")

    # Add OA core genes
    click.echo("Adding OA core genes...")
    for gene_info in sorted(harmonizer._symbol_to_entrez):
        data = harmonizer.get_gene_info(gene_info)
        builder.merge_gene(
            gene_id=f"GENE:{data.get('entrez', gene_info)}",
            symbol=gene_info,
            name=data.get("name", ""),
            uniprot_id=data.get("uniprot", ""),
            source="cartikg_core",
        )

    click.echo(f"Added {builder.get_stats()['node_Gene']} genes.")

    # Add OA disease node
    builder.merge_disease(
        disease_id="MESH:D010003",
        name="osteoarthritis",
        category="OA",
        source="MeSH",
    )
    builder.merge_disease(
        # A local phenotype, not the MeSH descriptor for Serrate-Jagged proteins.
        disease_id="CARTIKG:cartilage_degeneration",
        name="cartilage degeneration",
        category="cartilage_degeneration",
        source="cartikg_core",
    )
    click.echo("Added disease nodes.")

    # Add drugs from DrugBank
    click.echo("Loading drug data...")
    drugbank = DrugBankIntegrator(data_dir())
    drugs = drugbank.get_oa_drugs()
    drugbank_target_genes: set[str] = set()
    for d in drugs:
        builder.merge_drug(
            drug_id=f"DRUGBANK:{d['drugbank_id']}",
            name=d["name"],
            fda_approved=d.get("fda_approved", False),
            mechanism=d.get("mechanism", ""),
            source="drugbank",
        )

        # Add drug-target edges
        for target in d.get("targets", []):
            drugbank_target_genes.add(target)
            ent_id = harmonizer.symbol_to_entrez(target)
            if not ent_id:
                ent_id = target
            # Ensure gene node exists
            builder.merge_gene(
                gene_id=f"GENE:{ent_id}",
                symbol=target,
                source="drugbank_target",
            )
            # Add targeting edge
            from ..graph.schema import EDGE_TYPES
            builder.add_edge(
                "DRUG_TARGETS_GENE",
                f"DRUGBANK:{d['drugbank_id']}",
                f"GENE:{ent_id}",
                from_type="Drug",
                to_type="Gene",
                action=d.get("action", ""),
                confidence=0.9,
                source="drugbank",
            )

    click.echo(f"Added {builder.get_stats()['node_Drug']} drugs with targets.")

    # Link ALL OA core genes to osteoarthritis disease
    click.echo("Linking OA core genes to osteoarthritis...")
    oa_associated_genes = sorted(harmonizer._symbol_to_entrez.keys())
    for gene in oa_associated_genes:
        ent_id = harmonizer.symbol_to_entrez(gene)
        if not ent_id:
            ent_id = gene
        builder.add_edge(
            "GENE_ASSOCIATED_WITH_DISEASE",
            f"GENE:{ent_id}",
            "MESH:D010003",
            from_type="Gene",
            to_type="Disease",
            confidence=0.85,
            source="cartikg_core",
            evidence_pmid="",
            evidence_sentence="",
        )
    click.echo(f"Linked {len(oa_associated_genes)} genes to osteoarthritis.")

    # --- Collect Reactome gene symbols for STRING (cached, no download) ---
    reactome_gene_symbols: set[str] = set()
    try:
        from ..integration import ReactomeIntegrator
        reactome_dir = data_dir() / "reactome"
        reactome_int = ReactomeIntegrator(reactome_dir)
        pathways = reactome_int.get_cartilage_pathways()
        for pw in pathways:
            for gene_sym in pw.get("genes", []):
                reactome_gene_symbols.add(gene_sym)
    except Exception:
        pass  # Reactome genes are additive; STRING still works without them

    # --- STRING PPI Integration ---
    click.echo("\n--- STRING PPI Integration ---")
    try:
        from ..integration import STRINGIntegrator

        string_dir = data_dir() / "string"
        string_int = STRINGIntegrator(string_dir)

        click.echo("Fetching high-confidence PPI data for OA-relevant genes...")
        all_gene_symbols = (set(oa_associated_genes)
                            | set(harmonizer._symbol_to_entrez.keys())
                            | drugbank_target_genes
                            | reactome_gene_symbols)
        click.echo(f"  Using {len(all_gene_symbols)} gene symbols for STRING PPI filtering")
        ppi_edges = string_int.get_ppi_for_genes(all_gene_symbols, min_score=700)

        click.echo(f"Found {len(ppi_edges)} high-confidence PPI edges for OA-relevant genes")
        # Batch-merge all unique genes first
        unique_genes = set()
        for edge in ppi_edges:
            if edge["symbol_a"] and edge["symbol_b"]:
                unique_genes.add(edge["symbol_a"])
                unique_genes.add(edge["symbol_b"])
        for sym in unique_genes:
            ent_id = harmonizer.symbol_to_entrez(sym) or sym
            builder.merge_gene(gene_id=f"GENE:{ent_id}", symbol=sym, source="string_ppi")
        click.echo(f"  Merged {len(unique_genes)} genes from STRING PPI network")

        ppi_added = 0
        for edge in ppi_edges:
            sym_a, sym_b = edge["symbol_a"], edge["symbol_b"]
            if not sym_a or not sym_b:
                continue
            ent_a = harmonizer.symbol_to_entrez(sym_a) or sym_a
            ent_b = harmonizer.symbol_to_entrez(sym_b) or sym_b
            score_norm = edge["combined_score"] / 1000.0
            score = edge["combined_score"]
            interaction_type = "high_confidence" if score >= 900 else "medium_confidence"
            if builder.add_edge(
                "GENE_INTERACTS_WITH_GENE",
                f"GENE:{ent_a}", f"GENE:{ent_b}",
                from_type="Gene", to_type="Gene",
                interaction_type=interaction_type,
                confidence=score_norm,
                source="string_v12",
            ):
                ppi_added += 1

        click.echo(f"  Added {ppi_added} STRING PPI edges to graph.")
    except Exception as e:
        click.echo(f"ERROR: STRING integration failed: {e}", err=True)
        click.echo("STRING PPI is a core data source. Use --skip-string to bypass.", err=True)
        raise SystemExit(1)

    # --- Reactome Pathway Integration ---
    click.echo("\n--- Reactome Pathway Integration ---")
    try:
        from ..integration import ReactomeIntegrator

        reactome_dir = data_dir() / "reactome"
        reactome_int = ReactomeIntegrator(reactome_dir)

        click.echo("Fetching cartilage-relevant pathways from Reactome...")
        pathways = reactome_int.get_cartilage_pathways()
        pathway_edges_added = 0
        for pw in pathways:
            pid = pw["pathway_id"]
            pname = pw["pathway_name"]
            genes = pw["genes"]
            if not genes:
                continue
            # Add pathway node
            builder.merge_pathway(
                pathway_id=pid, name=pname,
                species="Homo sapiens", source="reactome",
            )
            # Link genes to pathway
            for gene_sym in genes:
                ent_id = harmonizer.symbol_to_entrez(gene_sym)
                if not ent_id:
                    ent_id = gene_sym
                # Ensure gene node exists
                builder.merge_gene(
                    gene_id=f"GENE:{ent_id}", symbol=gene_sym,
                    source="reactome",
                )
                if builder.add_edge(
                    "GENE_PARTICIPATES_IN_PATHWAY",
                    f"GENE:{ent_id}", pid,
                    from_type="Gene", to_type="Pathway",
                    role="participant",
                    confidence=0.9,
                    source="reactome",
                ):
                    pathway_edges_added += 1

        click.echo(f"  Added {len(pathways)} pathways with {pathway_edges_added} gene-pathway links.")
    except Exception as e:
        click.echo(f"Reactome integration skipped: {e}", err=True)

    # --- Curated Literature Relations (both demo and full modes) ---
    click.echo("\n--- Curated Literature Relations ---")
    try:
        from ..data.curated_extractions import (
            get_curated_triplets,
            get_curated_publications,
            get_curated_record_count,
        )

        curated_pubs = get_curated_publications()
        for pub in curated_pubs:
            builder.merge_publication(
                pmid=pub["pmid"], title=pub["title"],
                abstract=pub["abstract"], source="gold_standard",
            )

        curated_triplets = get_curated_triplets()
        curated_record_count = get_curated_record_count()
        curated_stats = builder.ingest_extraction(curated_triplets)
        click.echo(f"  Ingested {len(curated_triplets)} curated triplets from "
                   f"{curated_record_count} benchmark records")
        click.echo(f"  Nodes: {curated_stats['nodes_added']}, "
                   f"Edges: {curated_stats['edges_added']}, "
                   f"Errors: {curated_stats['errors']}")
    except Exception as e:
        click.echo(f"Curated literature ingestion failed: {e}", err=True)

    if full:
        # Full pipeline with PubMed extraction
        click.echo(f"\n--- Full PubMed + LLM Pipeline ---")

        from ..extraction import PubMedFetcher, LLMExtractor
        from ..extraction.pubmed_fetcher import SEARCH_QUERIES

        cache_dir = data_dir() / "pubmed_cache"
        fetcher = PubMedFetcher(cache_dir)

        # Fetch from all search queries (pubmed-max is per-query limit)
        all_articles = []
        for query in SEARCH_QUERIES:
            articles = fetcher.search_and_fetch(query, max_results=pubmed_max)
            all_articles.extend(articles)
            # Show total available vs fetched
            click.echo(f"  Fetched {len(articles)} articles for query: {query[:100]}...")

        # Deduplicate
        seen = set()
        unique_articles = []
        for a in all_articles:
            if a.pmid not in seen:
                seen.add(a.pmid)
                unique_articles.append(a)
        all_articles = unique_articles
        click.echo(f"\nTotal unique articles: {len(all_articles)}")

        # Add publications to KG
        click.echo("Adding publication nodes...")
        for art in all_articles:
            builder.merge_publication(
                pmid=art.pmid, title=art.title, year=art.year,
                journal=art.journal, abstract=art.abstract, source="pubmed",
            )
        click.echo(f"Added {builder.get_stats()['node_Publication']} publications.")

        # --- GO Annotation Integration (full mode) ---
        click.echo("\n--- GO Annotation Integration ---")
        try:
            from ..integration import GOIntegrator

            go_dir = data_dir() / "go"
            go_int = GOIntegrator(go_dir)

            # Collect all gene symbols in the KG so far
            go_gene_symbols = set(oa_associated_genes) | set(harmonizer._symbol_to_entrez.keys())
            click.echo(f"Loading GO annotations for {len(go_gene_symbols)} genes...")
            go_annotations = go_int.parse_annotations(gene_symbols=go_gene_symbols)
            chondro_terms = set(go_int.get_chondrocyte_go_terms())

            go_edges_added = 0
            go_terms_added = 0
            for gene_sym, anns in go_annotations.items():
                ent_id = harmonizer.symbol_to_entrez(gene_sym)
                if not ent_id:
                    ent_id = gene_sym
                for ann in anns:
                    go_id = ann["go_id"]
                    # Add all GO terms; highlight chondrocyte-relevant ones
                    builder.merge_gene(
                        gene_id=f"GENE:{ent_id}", symbol=gene_sym,
                        source="go_annotations",
                    )
                    # We use a lightweight approach: only add edges for chondrocyte-relevant terms
                    if go_id in chondro_terms:
                        # Ensure GO term node exists (we lazily create them)
                        try:
                            builder.store.conn.execute(
                                """
                                MERGE (g:GO_Term {id: $id})
                                ON CREATE SET g.name = $name, g.namespace = $ns, g.source = 'go'
                                ON MATCH SET g.name = $name
                                """,
                                {"id": go_id, "name": ann["go_term"], "ns": ann["namespace"]},
                            )
                            go_terms_added += 1
                        except Exception:
                            pass
                        if builder.add_edge(
                            "GENE_HAS_GO_ANNOTATION",
                            f"GENE:{ent_id}", go_id,
                            from_type="Gene", to_type="GO_Term",
                            evidence_code=ann["evidence_code"],
                            confidence=0.85,
                            source="goa",
                        ):
                            go_edges_added += 1

            click.echo(f"  Added {go_terms_added} GO terms, {go_edges_added} gene-GO edges.")
        except Exception as e:
            import traceback
            click.echo(f"GO integration skipped: {e}", err=True)

        # LLM extraction
        if llm_backend == "none":
            click.echo("Skipping LLM extraction (--llm-backend none).")
        else:
            click.echo(f"\nRunning LLM extraction ({llm_backend})...")
            try:
                if llm_backend == "deepseek":
                    from ..llm.deepseek_backend import DeepSeekBackend
                    llm = DeepSeekBackend()
                elif llm_backend == "anthropic":
                    from ..llm.anthropic_backend import AnthropicBackend
                    llm = AnthropicBackend()
                elif llm_backend == "groq":
                    from ..llm.groq_backend import GroqBackend
                    llm = GroqBackend()
                else:
                    from ..llm.base import MockBackend
                    llm = MockBackend()

                if not llm.is_available():
                    click.echo("LLM backend not available. Skipping extraction.", err=True)
                else:
                    extractor = LLMExtractor(backend=llm)
                    cache_stats = extractor.cache.stats()
                    if cache_stats["cached_articles"] > 0:
                        click.echo(
                            f"Extraction cache: {cache_stats['cached_articles']} articles, "
                            f"${cache_stats['cached_cost']:.3f} saved"
                        )
                    total_cost = 0.0
                    total_triplets = 0
                    articles_processed = 0
                    cached_count = 0

                    # Process in batches (true batching: 1 API call per batch)
                    batch_size = 15
                    for i in range(0, len(all_articles), batch_size):
                        batch = all_articles[i:i + batch_size]
                        results = extractor.extract_batch(batch)
                        for r in results:
                            if r.success and r.triplets:
                                ig_stats = builder.ingest_extraction(r.triplets)
                                total_triplets += len(r.triplets)
                                if not getattr(r, "cached", False):
                                    total_cost += r.cost_usd
                                else:
                                    cached_count += 1
                            articles_processed += 1

                        if (i // batch_size + 1) % 5 == 0 or i + batch_size >= len(all_articles):
                            click.echo(
                                f"  [{min(i + batch_size, len(all_articles))}/{len(all_articles)}] "
                                f"{total_triplets} triplets, ${total_cost:.3f} spent"
                            )

                    click.echo(f"\nExtraction complete: {total_triplets} triplets from "
                               f"{articles_processed} articles, "
                               f"{cached_count} from cache, "
                               f"cost: ${total_cost:.3f}")

            except Exception as e:
                import traceback
                click.echo(f"LLM extraction failed: {e}", err=True)
                traceback.print_exc()

    # Final stats
    stats = builder.get_stats()
    click.echo(f"\n--- Knowledge Graph Built ---")
    click.echo(f"Total entities: {sum(v for k, v in stats.items() if k.startswith('node_'))}")
    click.echo(f"Total relationships: {sum(v for k, v in stats.items() if k.startswith('edge_'))}")
    click.echo(f"Database: {kg_path}")


@cli.command()
@click.option("--pubmed-max", default=500, help="Max PubMed articles per search query.")
@click.option("--llm-backend", default="deepseek", type=click.Choice(["deepseek", "anthropic", "groq", "none"]),
              help="LLM backend for relation extraction.")
@click.option("--output", default=None, metavar="PATH",
              help="Export extracted triplets to JSON file.")
@click.option("--query", default=None, help="Custom PubMed search query (overrides built-in queries).")
@click.option("--stats-only", is_flag=True, help="Show extraction cache stats without running extraction.")
@click.pass_context
def extract(ctx, pubmed_max: int, llm_backend: str, output: str | None,
            query: str | None, stats_only: bool):
    """Run PubMed literature extraction independently.

    Fetches articles from PubMed, extracts biomedical relations using LLM,
    and caches results. Use 'cartikg build --full' to ingest into the KG.

    Examples:
        cartikg extract                          # full extraction with all queries
        cartikg extract --stats-only             # show cache stats
        cartikg extract --query "SOX9 AND OA"    # custom query
        cartikg extract --output triplets.json   # export to JSON
    """
    import json
    from ..data.paths import data_dir
    from ..extraction import PubMedFetcher, LLMExtractor
    from ..extraction.extraction_cache import ExtractionCache

    cache = ExtractionCache()

    if stats_only:
        cs = cache.stats()
        click.echo(f"Extraction cache: {cs['cached_articles']} articles, "
                   f"{cs['cached_tokens']:,} tokens, ${cs['cached_cost']:.3f} total cost")
        return

    click.echo("--- CartiKG Literature Extraction ---")

    cache_dir = data_dir() / "pubmed_cache"
    fetcher = PubMedFetcher(cache_dir)

    if query:
        queries = [query]
    else:
        from ..extraction.pubmed_fetcher import SEARCH_QUERIES
        queries = SEARCH_QUERIES

    all_articles = []
    for q in queries:
        articles = fetcher.search_and_fetch(q, max_results=pubmed_max)
        all_articles.extend(articles)
        click.echo(f"  Fetched {len(articles)} articles: {q[:80]}...")

    seen = set()
    unique = []
    for a in all_articles:
        if a.pmid not in seen:
            seen.add(a.pmid)
            unique.append(a)
    all_articles = unique
    click.echo(f"\nTotal unique articles: {len(all_articles)}")

    if llm_backend == "none":
        click.echo("LLM extraction skipped (--llm-backend none). Articles cached for later use.")
        return

    click.echo(f"\nRunning LLM extraction ({llm_backend})...")
    try:
        if llm_backend == "deepseek":
            from ..llm.deepseek_backend import DeepSeekBackend
            llm = DeepSeekBackend()
        elif llm_backend == "anthropic":
            from ..llm.anthropic_backend import AnthropicBackend
            llm = AnthropicBackend()
        elif llm_backend == "groq":
            from ..llm.groq_backend import GroqBackend
            llm = GroqBackend()
        else:
            from ..llm.base import MockBackend
            llm = MockBackend()

        if not llm.is_available():
            click.echo("LLM backend not available. Set the appropriate API key and retry.", err=True)
            return

        extractor = LLMExtractor(backend=llm, cache=cache)
        cs = cache.stats()
        if cs["cached_articles"] > 0:
            click.echo(f"Cache: {cs['cached_articles']} articles already extracted, "
                       f"${cs['cached_cost']:.3f} saved")

        total_cost = 0.0
        total_triplets = 0
        cached_count = 0
        all_triplets = []

        batch_size = 15
        for i in range(0, len(all_articles), batch_size):
            batch = all_articles[i:i + batch_size]
            results = extractor.extract_batch(batch)
            for r in results:
                if r.success and r.triplets:
                    total_triplets += len(r.triplets)
                    all_triplets.extend(r.triplets)
                    if not getattr(r, "cached", False):
                        total_cost += r.cost_usd
                    else:
                        cached_count += 1

            if (i // batch_size + 1) % 5 == 0 or i + batch_size >= len(all_articles):
                click.echo(f"  [{min(i + batch_size, len(all_articles))}/{len(all_articles)}] "
                           f"{total_triplets} triplets, ${total_cost:.3f} spent")

        click.echo(f"\nExtraction complete: {total_triplets} triplets from "
                   f"{len(all_articles)} articles, {cached_count} from cache, "
                   f"cost: ${total_cost:.3f}")

        if output:
            with open(output, "w") as f:
                json.dump(all_triplets, f, indent=2, ensure_ascii=False)
            click.echo(f"Exported {len(all_triplets)} triplets to {output}")

    except Exception as e:
        import traceback
        click.echo(f"Extraction failed: {e}", err=True)
        traceback.print_exc()


@cli.command()
@click.option("--url", default=None, help="Custom download URL (overrides default GitHub Release).")
@click.option("--force", is_flag=True, help="Re-download even if KG already exists.")
@click.pass_context
def download(ctx, url: str | None, force: bool):
    """Download the pre-built CartiKG knowledge graph.

    Fetches the v0.1.0 KG (17,907 entities, 74,359 relationships) from GitHub
    Releases. No API key or literature extraction is required.
    """
    import zipfile
    import shutil
    import tempfile
    import urllib.request

    download_url = url or _CARTIKG_DOWNLOAD_URL

    if not download_url:
        click.echo("No official download URL configured yet.")
        click.echo("")
        click.echo("Other options:")
        click.echo("  1. cartikg build --demo     Fast offline build with curated data (~40s)")
        click.echo("  2. cartikg build --full     Full PubMed + LLM pipeline (needs API key)")
        click.echo("  3. cartikg download --url <URL>   Download from a custom URL")
        return

    kg_path = _resolve_kg_path(ctx.obj.get("kg_path")) if ctx.obj else kuzu_path()
    kg_exists = (
        kg_path.is_file()
        or (kg_path.is_dir() and any(kg_path.iterdir()))
    )
    if kg_exists and not force:
        click.echo(f"Knowledge graph already exists at {kg_path}")
        click.echo("Use --force to re-download. Or use 'cartikg stats' to inspect it.")
        return

    click.echo(f"Downloading pre-built CartiKG from {download_url} ...")
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_root = Path(tmp_dir)
            tmp_zip = tmp_root / "cartikg-kg.zip"
            extract_root = tmp_root / "extract"
            extract_root.mkdir()

            with urllib.request.urlopen(download_url) as resp:
                with tmp_zip.open("wb") as fh:
                    shutil.copyfileobj(resp, fh)

            click.echo("Extracting...")
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                _safe_extract_zip(zf, extract_root)

            candidates = [
                p for p in extract_root.rglob("cartikg.kuzu")
                if p.is_file()
            ]
            if not candidates:
                raise RuntimeError("Archive does not contain a cartikg.kuzu database file.")

            if kg_path.exists():
                if kg_path.is_dir():
                    shutil.rmtree(kg_path)
                else:
                    kg_path.unlink()
            kg_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(candidates[0]), str(kg_path))

        from ..graph import KuzuStore
        store = KuzuStore(kg_path)
        if store.exists():
            stats = store.stats()
            total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
            total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
            click.echo(f"Downloaded and verified: {total_nodes:,} entities, {total_edges:,} relationships")
            click.echo(f"Run 'cartikg stats' for details or 'cartikg query \"...\"' to explore.")
        else:
            click.echo("Extraction succeeded but KG appears empty. Try again or use --url.", err=True)

    except urllib.error.URLError as e:
        click.echo(f"Download failed: {e}", err=True)
        click.echo("Check your network connection or try a different URL with --url.")
    except zipfile.BadZipFile:
        click.echo("Downloaded file is not a valid ZIP. Try a different URL with --url.", err=True)
    except Exception as e:
        click.echo(f"Unexpected error: {e}", err=True)


def _safe_extract_zip(zf, dest: Path):
    """Extract a ZIP archive without allowing path traversal."""
    dest_resolved = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not target.is_relative_to(dest_resolved):
            raise RuntimeError(f"Unsafe archive member path: {member.filename}")
    zf.extractall(dest)


@cli.command()
@click.argument("question")
@click.option("--llm/--no-llm", default=False, help="Use LLM to summarize retrieved KG evidence.")
@click.option("--max-paths", default=10, help="Max evidence paths to show.")
@click.pass_context
def query(ctx, question: str, llm: bool, max_paths: int):
    """Query the knowledge graph with a natural language question."""
    from ..graph import KuzuStore
    from ..reasoning import GraphRAG

    kg_path = _resolve_kg_path(ctx.obj.get("kg_path")) if ctx.obj else kuzu_path()
    store = KuzuStore(kg_path, read_only=True)
    ctx.call_on_close(store.close)
    if not store.exists():
        click.echo("Knowledge graph not found. Try:\n  cartikg build --demo    (fast, local, no API)\n  cartikg download        (pre-built paper-ready KG)", err=True)
        sys.exit(1)

    # Setup LLM if requested: prefer the paper model, then other cloud backends.
    llm_backend = None
    if llm:
        for factory in [
            lambda: __import__("cartikg.llm.deepseek_backend", fromlist=["DeepSeekBackend"]).DeepSeekBackend(),
            lambda: __import__("cartikg.llm.anthropic_backend", fromlist=["AnthropicBackend"]).AnthropicBackend(),
            lambda: __import__("cartikg.llm.groq_backend", fromlist=["GroqBackend"]).GroqBackend(),
        ]:
            try:
                backend = factory()
                if backend.is_available():
                    llm_backend = backend
                    break
            except Exception:
                continue
        if llm_backend is None:
            click.echo("No LLM backend available. Running graph-only evidence search.")

    from ..llm.base import MockBackend
    graphrag = GraphRAG(store=store, llm=llm_backend or MockBackend(), include_target_evidence=True)
    answer = graphrag.answer(question)

    click.echo(f"\n{'='*60}")
    click.echo(answer.summary)
    click.echo(f"{'='*60}\n")

    if answer.paths:
        click.echo(f"Found {len(answer.paths)} evidence paths:")
        for i, path in enumerate(answer.paths[:max_paths]):
            path_str = " -> ".join(
                step.get("node", step.get("edge", ""))
                for step in path.path
            )
            click.echo(f"  [{path.score:.3f}] {path_str}")
            if path.pmids:
                label = "Gene-disease PMIDs" if path.ranking_family == "2hop_primary" else "PMIDs"
                click.echo(f"       {label}: {', '.join(path.pmids)}")
            for row in path.target_evidence:
                if row["target_pmid"]:
                    click.echo(f"       Target source: {row['gene_symbol']} ({row['action']}) "
                               f"PMID:{row['target_pmid']} [{row['status']}]")


@cli.command()
@click.option("--drug", help="Drug name (substring) or exact graph ID.")
@click.option("--gene", help="Gene symbol or exact graph ID.")
@click.option("--pmid", help="Recovered target-step PMID.")
@click.option("--json", "as_json", is_flag=True, help="Return machine-readable targeting rows.")
@click.pass_context
def evidence(ctx, drug, gene, pmid, as_json):
    """Look up retrospective target sources without running an LLM."""
    import json
    from ..graph import GraphTraversal, KuzuStore

    if not any((drug, gene, pmid)):
        raise click.UsageError("Specify --drug, --gene or --pmid.")
    if pmid and not pmid.isdigit():
        raise click.BadParameter("Expected a numeric PMID.", param_hint="--pmid")
    store = KuzuStore(_resolve_kg_path(ctx.obj.get("kg_path")), read_only=True)
    if not store.exists():
        raise click.ClickException("Knowledge graph not found. Run cartikg download first.")
    with store:
        rows = GraphTraversal(store).target_evidence()
    if any(r["status"] in {"incompatible_graph", "index_unavailable"} for r in rows):
        click.echo("No compatible target source index. No recovered links attached.", err=True)
    matches = [
        r for r in rows
        if (not pmid or r["target_pmid"] == pmid)
        and (not drug or drug == r["drug_id"] or drug.casefold() in (r["drug_name"] or "").casefold())
        and (not gene or gene == r["gene_id"] or gene.casefold() == (r["gene_symbol"] or "").casefold())
    ]
    if as_json:
        click.echo(json.dumps(matches, ensure_ascii=False))
    elif not matches:
        click.echo("No matching target rows.")
    else:
        click.echo("Target-step provenance only. Not confirmation of binding or efficacy.")
        for r in matches:
            click.echo(f"{r['drug_name']} | {r['action']} | {r['gene_symbol']} | "
                       f"{r['source']} | {r['status']}")
            if r["target_pmid"]:
                click.echo(f"  PMID:{r['target_pmid']}  {r['target_url']}")
            if r["target_excerpt"]:
                click.echo("  " + r["target_excerpt"])


@cli.command()
@click.pass_context
def serve(ctx):
    """Launch the Streamlit web interface."""
    import subprocess
    import os

    kg_path = _resolve_kg_path(ctx.obj.get("kg_path")) if ctx.obj else kuzu_path()
    ui_path = Path(__file__).parent.parent / "ui" / "app.py"

    if importlib.util.find_spec("streamlit") is None:
        click.echo("Streamlit is not installed, so the web interface cannot start.", err=True)
        click.echo("", err=True)
        click.echo("Install the UI extra and try again:", err=True)
        click.echo(
            '  python -m pip install "cartikg[ui] @ git+https://github.com/dr-yi-zhang/CartiKG.git" --upgrade',
            err=True,
        )
        click.echo("", err=True)
        click.echo("If CartiKG is already installed, this is also sufficient:", err=True)
        click.echo('  python -m pip install "streamlit>=1.36"', err=True)
        raise SystemExit(1)

    click.echo(f"🦴 Starting CartiKG web interface...")
    click.echo(f"KG path: {kg_path}")
    click.echo(f"Open http://localhost:8501 in your browser.")

    env = os.environ.copy()
    env["CARTIKG_KG_PATH"] = str(kg_path)
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(ui_path),
        "--server.headless", "true",
    ], env=env)


@cli.command()
@click.pass_context
def stats(ctx):
    """Show knowledge graph statistics."""
    from ..graph import KuzuStore

    kg_path = _resolve_kg_path(ctx.obj.get("kg_path")) if ctx.obj else kuzu_path()
    store = KuzuStore(kg_path)
    if not store.exists():
        click.echo("Knowledge graph not found. Try:\n  cartikg build --demo    (fast, local, no API)\n  cartikg download        (pre-built paper-ready KG)", err=True)
        sys.exit(1)

    stats = store.stats()
    click.echo("\n📊 CartiKG Knowledge Graph Statistics\n")

    click.echo("Entities:")
    for k, v in stats.items():
        if k.startswith("node_"):
            click.echo(f"  {k.replace('node_', ''):30s}: {v:>8,}")

    click.echo("\nRelationships:")
    for k, v in stats.items():
        if k.startswith("edge_"):
            click.echo(f"  {k.replace('edge_', ''):30s}: {v:>8,}")

    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    total_edges = sum(v for k, v in stats.items() if k.startswith("edge_"))
    click.echo(f"\n  {'Total Entities':30s}: {total_nodes:>8,}")
    click.echo(f"  {'Total Relationships':30s}: {total_edges:>8,}")


@cli.command(name="eval")
@click.option("--backend", default="deepseek", type=click.Choice(["deepseek", "anthropic", "groq", "mock"]),
              help="LLM backend for extraction.")
@click.option("--split", default="all", type=click.Choice(["all", "train", "test"]),
              help="Evaluate on training, test, or all gold-standard abstracts.")
def eval_cmd(backend: str, split: str):
    """Evaluate LLM extraction against gold-standard annotated corpus.

    Runs the extraction pipeline on 30 expert-annotated PubMed abstracts
    and reports precision, recall, and F1 score.
    """
    from ..extraction.eval_run import run_evaluation, Article

    click.echo("--- CartiKG Extraction Evaluation ---")
    if backend == "deepseek":
        try:
            from ..llm.deepseek_backend import DeepSeekBackend
            llm = DeepSeekBackend()
        except Exception as e:
            click.echo(f"DeepSeek backend unavailable: {e}", err=True)
            return
    elif backend == "anthropic":
        try:
            from ..llm.anthropic_backend import AnthropicBackend
            llm = AnthropicBackend()
        except Exception as e:
            click.echo(f"Anthropic backend unavailable: {e}", err=True)
            return
    elif backend == "groq":
        try:
            from ..llm.groq_backend import GroqBackend
            llm = GroqBackend()
        except Exception as e:
            click.echo(f"Groq backend unavailable: {e}", err=True)
            return
    else:
        from ..llm.base import MockBackend
        llm = MockBackend()
        click.echo("Using MockBackend — for real evaluation, use --backend deepseek, --backend anthropic, or --backend groq")

    if not isinstance(llm, MockBackend) and not llm.is_available():
        click.echo("LLM backend not available. Set the appropriate API key and retry.", err=True)
        return

    run_evaluation(llm, split=split)


if __name__ == "__main__":
    cli()
