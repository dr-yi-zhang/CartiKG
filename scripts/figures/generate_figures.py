#!/usr/bin/env python3
"""Generate publication-quality figures for CartiKG manuscript.

Output: 300 DPI PNGs with consistent professional styling.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from cartikg.graph import KuzuStore
from cartikg.data.paths import kuzu_path

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "manuscript" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
})

# Colour palette
C_GENE     = "#2171b5"
C_DISEASE  = "#cb181d"
C_DRUG     = "#238b45"
C_PATHWAY  = "#d95f02"
C_CELLTYPE = "#1b9e77"
C_GO       = "#7570b3"
C_PUB      = "#969696"
C_EDGE     = "#6baed6"
C_DARK     = "#2c3e50"
C_GREY     = "#636363"
C_LIGHT    = "#bdbdbd"
C_CAT      = ["#08519c", "#cb181d", "#d95f02", "#238b45", "#7570b3"]
C_PMID_OK  = "#2ecc71"
C_PMID_NO  = "#e74c3c"

ENTITY_COLORS = {
    "Gene": C_GENE, "Disease": C_DISEASE, "Drug": C_DRUG,
    "Pathway": C_PATHWAY, "CellType": C_CELLTYPE,
    "GO_Term": C_GO, "Publication": C_PUB,
}


def figure_2_kg_overview(store):
    """Fig. 2: KG composition — entities + relationships as side-by-side bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    stats = store.stats()

    # --- Entities ---
    ents = {k.replace("node_", "").replace("_", " ").title(): v
            for k, v in sorted(stats.items())
            if k.startswith("node_") and v > 0}
    names = list(ents.keys())
    counts = list(ents.values())
    colors = [ENTITY_COLORS.get(n.replace(" ","_"), C_GREY) for n in names]

    bars1 = ax1.barh(range(len(names)), counts, color=colors, height=0.7,
                     edgecolor="white", linewidth=0.5)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=10)
    ax1.set_xlabel("Count", fontsize=11, color=C_GREY)
    ax1.set_title("Entity Nodes", fontsize=13, fontweight="bold", loc="left", color=C_DARK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(counts) * 1.22)
    ax1.grid(axis="x", alpha=0.2, linewidth=0.5)
    for i, v in enumerate(counts):
        ax1.text(v + max(counts)*0.02, i, f"{v:,}", va="center", fontsize=9.5, color=C_GREY)

    # --- Relationships ---
    edges = {k.replace("edge_", ""): v for k, v in sorted(stats.items())
             if k.startswith("edge_") and v > 0}
    enames_long = [n.replace("GENE_","").replace("DRUG_","").replace("DISEASE_","")
                    .replace("CELLTYPE_","").replace("COMPOUND_","").replace("_"," ")
                    .title().replace("Go ", "GO ") for n in edges.keys()]
    ecounts = list(edges.values())

    bars2 = ax2.barh(range(len(enames_long)), ecounts, color=C_EDGE, height=0.7,
                     edgecolor="white", linewidth=0.5)
    ax2.set_yticks(range(len(enames_long)))
    ax2.set_yticklabels(enames_long, fontsize=9)
    ax2.set_xlabel("Count", fontsize=11, color=C_GREY)
    ax2.set_title("Relationship Types", fontsize=13, fontweight="bold", loc="left", color=C_DARK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(ecounts) * 1.22)
    ax2.grid(axis="x", alpha=0.2, linewidth=0.5)
    for i, v in enumerate(ecounts):
        ax2.text(v + max(ecounts)*0.02, i, f"{v:,}", va="center", fontsize=9, color=C_GREY)

    fig.suptitle("CartiKG Knowledge Graph Composition", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure2_kg_overview.png")
    plt.close()
    print("  Figure 2: KG Overview saved")


def figure_3_druggable_gaps(store):
    """Fig. 4: Druggable gaps — lollipop plot showing disease-association edge
    count and PPI degree for OA-associated genes lacking known targeting drugs.

    X-axis encodes disease-association edge count (quantitative).
    Dot size encodes PPI partner count (second quantitative dimension).
    Genes are grouped by biological process category as faceted subplots.
    Color distinguishes the biological process category for each facet.
    """
    from cartikg.graph.gene_normalize import normalize_gene_symbol
    from cartikg.graph.traversal import GraphTraversal, _is_valid_gene_symbol
    from cartikg.data.druggable_gaps import get_gap_annotation

    traversal = GraphTraversal(store)
    gaps = traversal.find_druggable_gaps("osteoarthritis", limit=50)

    conn = store.conn

    raw_result = conn.execute("""
        MATCH (g:Gene)-[a:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
        WHERE lower(d.name) CONTAINS 'osteoarthritis'
          AND NOT EXISTS { MATCH (:Drug)-[:DRUG_TARGETS_GENE]->(g) }
        RETURN g.symbol
        ORDER BY a.confidence DESC
    """)
    raw_gap_rows = 0
    unique_valid_gap_symbols = set()
    while raw_result.has_next():
        raw_gap_rows += 1
        symbol = normalize_gene_symbol(raw_result.get_next()[0] or "")
        if _is_valid_gene_symbol(symbol):
            unique_valid_gap_symbols.add(symbol.upper())
    total_unique_valid_gaps = len(unique_valid_gap_symbols)

    gap_symbols = {g.get("symbol", "").upper(): g for g in gaps}

    category_labels = [
        ("ECM/cartilage structure", "ECM & Cartilage Structure"),
        ("Inflammatory signaling", "Inflammatory Signaling"),
        ("Metabolic/signaling", "Metabolic & Signaling"),
        ("Cellular stress/other", "Cellular Stress & Other"),
    ]
    categories = {}
    for annotation_key, display_name in category_labels:
        genes = [
            gap.get("symbol", "")
            for gap in gaps
            if get_gap_annotation(gap.get("symbol", "")).get("category") == annotation_key
        ]
        if genes:
            categories[display_name] = genes
    uncategorized = [
        gap.get("symbol", "")
        for gap in gaps
        if not get_gap_annotation(gap.get("symbol", "")).get("category")
    ]
    if uncategorized:
        categories["Uncategorized"] = uncategorized

    height_ratios = [max(len(genes), 4) for genes in categories.values()]
    fig_height = max(9, 0.32 * sum(height_ratios) + 1.8)
    fig, axes = plt.subplots(
        len(categories), 1, figsize=(11, fig_height),
        gridspec_kw={"hspace": 0.45, "height_ratios": height_ratios},
    )
    if len(categories) == 1:
        axes = [axes]

    cat_colors = [C_GENE, C_DISEASE, C_PATHWAY, "#7570b3", C_DRUG]

    for idx, (ax, (cat_name, cat_genes)) in enumerate(zip(axes, categories.items())):
        cat_color = cat_colors[idx % len(cat_colors)]
        gene_data = []
        for gene in cat_genes:
            info = gap_symbols.get(gene.upper())
            in_kg = info is not None
            disease_edges = info.get("disease_edge_count", 0) if in_kg else 0
            ppi_degree = info.get("ppi_degree", 0) if in_kg else 0
            gene_data.append({
                "gene": gene, "in_kg": in_kg,
                "disease_edges": max(disease_edges, 1) if in_kg else 0,
                "ppi_degree": ppi_degree,
            })

        gene_data.sort(key=lambda x: (-x["disease_edges"], -x["ppi_degree"]))

        y_positions = list(range(len(gene_data)))
        for i, gd in enumerate(gene_data):
            if not gd["in_kg"]:
                ax.plot([0], [i], 'x', color=C_LIGHT, markersize=6, alpha=0.4)
                ax.text(-0.3, i, gd["gene"], va="center", ha="right",
                        fontsize=9, color=C_LIGHT, fontstyle="italic")
                continue

            color = cat_color
            ax.hlines(y=i, xmin=0, xmax=gd["disease_edges"],
                      color=color, linewidth=1.5, alpha=0.7)
            dot_size = max(30, min(250, gd["ppi_degree"] * 3))
            ax.scatter(gd["disease_edges"], i, s=dot_size, color=color,
                       edgecolors="white", linewidth=0.8, zorder=5,
                       alpha=0.9)
            ax.text(-0.3, i, gd["gene"], va="center", ha="right",
                    fontsize=9.5, fontfamily="monospace", fontweight="bold")
            if gd["ppi_degree"] > 0:
                ax.text(gd["disease_edges"] + 0.15, i,
                        f"PPI={gd['ppi_degree']}", va="center",
                        fontsize=7, color=C_GREY)

        n_in_kg = sum(1 for gd in gene_data if gd["in_kg"])
        ax.set_yticks(y_positions)
        ax.set_yticklabels([])
        ax.set_xlabel("Disease-Association Edges", fontsize=9, color=C_GREY)
        max_x = max((gd["disease_edges"] for gd in gene_data), default=1)
        ax.set_xlim(-0.1, max(max_x * 1.5, 3))
        ax.set_title(f"{cat_name}  ({n_in_kg}/{len(cat_genes)} in top 50 gaps)",
                     fontsize=11, fontweight="bold", loc="left", color=C_DARK)
        ax.invert_yaxis()
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis="x", alpha=0.15, linewidth=0.5)

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GREY,
                   markersize=6, label="Small dot = few PPI partners"),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GREY,
                   markersize=14, label="Large dot = many PPI partners"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2,
               fontsize=8.5, framealpha=0.9, edgecolor=C_LIGHT,
               bbox_to_anchor=(0.5, 0.02))

    fig.suptitle(
        "Druggable Gaps: Reported OA-Associated Genes Without Known Targeting Drugs\n"
        f"({len(gaps)} reported candidates selected from {total_unique_valid_gaps} unique valid genes; "
        f"{raw_gap_rows} raw KG candidate rows; dot size $\\propto$ PPI degree)",
        fontsize=13, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.92, bottom=0.08, hspace=0.55)
    fig.savefig(OUTPUT_DIR / "figure3_druggable_gaps.png")
    fig.savefig(OUTPUT_DIR / "figure4_druggable_gaps.png")
    plt.close()
    print("  Figure 4: Druggable Gaps (lollipop) saved")


def figure_4_top_genes(store):
    """Fig. 3: Top OA-associated genes by disease-edge count."""
    HGNC_NORMALIZE = {
        "Tumor Necrosis Factor-alpha": "TNF",
        "Tumor Necrosis Factor": "TNF",
        "TNF-alpha": "TNF",
        "TNF-α": "TNF",
        "Collagen Type II": "COL2A1",
        "Col2": "COL2A1",
        "Collagen II": "COL2A1",
        "Col10": "COL10A1",
        "C-Reactive Protein": "CRP",
        "MMP-1": "MMP1",
        "MMP-3": "MMP3",
        "MMP-13": "MMP13",
        "IL-6": "IL6",
        "IL-1β": "IL1B",
        "IL-1Ra": "IL1RN",
        "Smad2": "SMAD2",
        "Aggrecan": "ACAN",
        "VEGF": "VEGFA",
        "PPAR-gamma": "PPARG",
        "Matrix Gla Protein": "MGP",
        "Leptin receptor": "LEPR",
        "p53": "TP53",
        "P63": "TP63",
    }

    fig, ax = plt.subplots(figsize=(10, 6.5))

    result = store.conn.execute("""
        MATCH (g:Gene)-[e:GENE_ASSOCIATED_WITH_DISEASE]->(d:Disease)
        WHERE lower(d.name) CONTAINS 'osteo'
        RETURN g.symbol, count(e) AS n_assoc, g.name
        ORDER BY n_assoc DESC
        LIMIT 20
    """)

    genes, counts, names = [], [], []
    while result.has_next():
        r = result.get_next()
        symbol = r[0]
        symbol = HGNC_NORMALIZE.get(symbol, symbol)
        genes.append(symbol)
        counts.append(r[1])
        names.append(r[2] or "")

    colors = [C_DISEASE if c >= 5 else C_PATHWAY if c >= 3 else C_GENE for c in counts]

    ax.barh(range(len(genes)), counts, color=colors, height=0.65,
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels(genes, fontsize=10.5, fontfamily="monospace")
    ax.set_xlabel("OA Disease-Association Edges", fontsize=11, color=C_GREY)
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.3)
    ax.grid(axis="x", alpha=0.2, linewidth=0.5)

    for i, (g, c, n) in enumerate(zip(genes, counts, names)):
        ax.text(c + max(counts)*0.03, i, str(c), va="center", fontsize=9.5, color=C_GREY)

    legend = [
        mpatches.Patch(color=C_DISEASE, label=">=5 edges  (high connectivity)"),
        mpatches.Patch(color=C_PATHWAY, label="3-4 edges  (medium)"),
        mpatches.Patch(color=C_GENE, label="1-2 edges  (low)"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=9, framealpha=0.9,
              edgecolor=C_LIGHT)

    ax.set_title("Top 20 OA-Associated Genes by Disease-Edge Connectivity",
                 fontsize=14, fontweight="bold", loc="left", color=C_DARK)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure3_top_genes.png")
    fig.savefig(OUTPUT_DIR / "figure4_top_genes.png")
    plt.close()
    print("  Figure 3: Top Genes saved")


def figure_s1_data_sources(store):
    """Supplementary Fig. S1: Gene data source origin."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    result = store.conn.execute("""
        MATCH (g:Gene) RETURN g.source, count(g) AS n ORDER BY n DESC
    """)
    raw_sources = {}
    while result.has_next():
        r = result.get_next()
        source = (r[0] or "unknown").strip().lower()
        raw_sources[source] = raw_sources.get(source, 0) + r[1]

    mapping = {
        "string": "STRING PPI", "reactome": "Reactome", "drugbank": "DrugBank",
        "go": "Gene Ontology", "cartikg_curated": "Curated (OA core)",
        "literature_pubmed": "PubMed/LLM", "pubmed_literature": "PubMed/LLM",
        "literature": "PubMed/LLM", "pubmed": "PubMed/LLM",
    }
    sources = {}
    for k, v in raw_sources.items():
        name = mapping.get(k, k.replace("_", " ").title())
        sources[name] = sources.get(name, 0) + v

    labels, values = zip(*sorted(sources.items(), key=lambda x: -x[1]))
    pie_colors = plt.cm.Set2(np.linspace(0.05, 0.95, len(labels)))

    wedges, texts, autotexts = ax1.pie(
        values, autopct="%1.1f%%", colors=pie_colors, startangle=140,
        pctdistance=0.82, explode=(0.02,) * len(labels),
    )
    for t in autotexts:
        t.set_fontsize(8.5)
    ax1.set_title("Gene Origin Distribution", fontsize=12, fontweight="bold", loc="left", color=C_DARK)

    ax2.axis("off")
    legend_labels = [f"{l}  ({v:,})" for l, v in zip(labels, values)]
    ax2.legend(wedges, legend_labels, title="Data Source", loc="center",
               fontsize=9.5, title_fontsize=10.5, framealpha=0.9)
    ax2.set_title("Legend", fontsize=12, fontweight="bold", loc="left", color=C_DARK)

    fig.suptitle("Gene Data Source Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_s1_data_sources.png")
    plt.close()
    print("  Figure S1: Data Sources saved")


def figure_s2_graphrag_eval():
    """Supplementary Fig. S2: GraphRAG evaluation results."""
    query_types = ["Target\ndiscovery", "Mechanism\nexplanation", "Druggable\ngap",
                    "Drug\nrepurposing", "Pathway\nanalysis"]
    recall_by_type = [71.4, 55.6, 32.1, 61.9, 50.0]
    n_by_type = [1, 3, 2, 3, 1]

    difficulty = ["Easy", "Medium", "Hard"]
    recall_by_diff = [67.1, 46.2, 52.8]
    n_by_diff = [3, 5, 2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    type_colors = ["#2171b5", "#238b45", "#d95f02", "#cb181d", "#7570b3"]
    bars = ax1.bar(range(len(query_types)), recall_by_type, color=type_colors,
                   width=0.6, edgecolor="white", linewidth=0.5)
    ax1.set_xticks(range(len(query_types)))
    ax1.set_xticklabels(query_types, fontsize=9)
    ax1.set_ylabel("Mean Expected-Entity Recall (%)", fontsize=11, color=C_GREY)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax1.set_title("By Query Type", fontsize=12, fontweight="bold", loc="left", color=C_DARK)
    for bar, v, n in zip(bars, recall_by_type, n_by_type):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2.5,
                 f"{v:.1f}%\n(n={n})", ha="center", fontsize=9, color=C_GREY)
    ax1.axhline(y=53.8, color=C_GREY, linestyle="--", linewidth=0.8, alpha=0.5)
    ax1.text(4.7, 55.5, "Overall\n53.8%", fontsize=8, color=C_GREY, va="bottom")

    diff_colors = ["#238b45", "#d95f02", "#cb181d"]
    bars = ax2.bar(range(len(difficulty)), recall_by_diff, color=diff_colors,
                   width=0.55, edgecolor="white", linewidth=0.5)
    ax2.set_xticks(range(len(difficulty)))
    ax2.set_xticklabels(difficulty, fontsize=11)
    ax2.set_ylabel("Mean Expected-Entity Recall (%)", fontsize=11, color=C_GREY)
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", alpha=0.2, linewidth=0.5)
    ax2.set_title("By Difficulty", fontsize=12, fontweight="bold", loc="left", color=C_DARK)
    for bar, v, n in zip(bars, recall_by_diff, n_by_diff):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2.5,
                 f"{v:.1f}%\n(n={n})", ha="center", fontsize=10, color=C_GREY)

    fig.suptitle("GraphRAG Answer Quality Evaluation (Graph-only, evidence-bounded)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "figure_s2_graphrag_eval.png")
    plt.close()
    print("  Figure S2: GraphRAG Eval saved")


def main():
    store = KuzuStore(kuzu_path())
    if not store.exists():
        print("KG not found. Run `cartikg build --full` first.")
        sys.exit(1)

    stats = store.stats()
    total_nodes = sum(v for k, v in stats.items() if k.startswith("node_"))
    print(f"CartiKG: {total_nodes:,} entities\n")

    figure_2_kg_overview(store)
    figure_3_druggable_gaps(store)
    figure_4_top_genes(store)
    figure_s1_data_sources(store)
    figure_s2_graphrag_eval()
    print(f"\nAll figures -> {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
