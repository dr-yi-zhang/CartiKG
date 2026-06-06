#!/usr/bin/env python3
"""Generate graphical abstract / TOC figure for CartiKG manuscript.

Compact visual summary for journal Table of Contents.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "manuscript" / "figures"

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.set_xlim(0, 8)
ax.set_ylim(0, 6)
ax.axis("off")

# Colour palette
C_BG = "#f8f9fa"
C_STAGE = ["#3498db", "#e67e22", "#2ecc71", "#9b59b6", "#e74c3c"]
C_DARK = "#2c3e50"
C_MUTED = "#7f8c8d"
C_ACCENT = "#c0392b"

# Title
ax.text(4, 5.75, "CartiKG: Knowledge Graph-Enhanced Drug Repurposing for Osteoarthritis",
        ha="center", va="center", fontsize=14, fontweight="bold", color=C_DARK)
ax.text(4, 5.35, "Graph-first reasoning with evidence-path traceability | pip install cartikg",
        ha="center", va="center", fontsize=9, color=C_MUTED, fontstyle="italic")

# --- Pipeline row ---
stages = ["1. Integrate\n7 Databases", "2. Extract\nLLM + PubMed", "3. Build KG\nKuzu DB",
          "4. Reason\nGraphRAG", "5. Discover\nDrugs + Gaps"]
box_w = 1.25
box_h = 1.1
y_pipe = 3.8
gap = 0.22
start_x = 0.55

for i, (stage, color) in enumerate(zip(stages, C_STAGE)):
    x = start_x + i * (box_w + gap)
    rect = FancyBboxPatch((x, y_pipe - box_h/2), box_w, box_h,
                          boxstyle="round,pad=0.1", facecolor=color,
                          edgecolor="white", alpha=0.15, linewidth=1.5)
    ax.add_patch(rect)
    ax.text(x + box_w/2, y_pipe + box_h/2 - 0.18, f"{i+1}",
            ha="center", va="center", fontsize=18, fontweight="bold",
            color=color, alpha=0.35)
    ax.text(x + box_w/2, y_pipe + 0.05, stage, ha="center", va="center",
            fontsize=8, fontweight="bold", color=C_DARK, linespacing=1.2)
    if i < 4:
        ax.annotate("", xy=(x + box_w + 0.04, y_pipe),
                    xytext=(x + box_w - 0.02, y_pipe),
                    arrowprops=dict(arrowstyle="->", color="#bdc3c7", lw=1.5))

# Key metrics below pipeline
metrics = [
    ("17,907", "Entities"),
    ("74,359", "Relationships"),
    ("7 Types", "Nodes"),
    ("11 Types", "Edges"),
    ("89.5%", "Drug Recovery"),
]
for i, (num, label) in enumerate(metrics):
    x = 1.0 + i * 1.5
    ax.text(x, 2.55, num, ha="center", va="center", fontsize=16,
            fontweight="bold", color=C_STAGE[min(i, 4)])
    ax.text(x, 2.1, label, ha="center", va="center", fontsize=8, color=C_MUTED)

# --- Bottom: Three key outputs ---
outputs = [
    ("Drug Repurposing\nQuercetin: 14 genes, 26 paths\n89.5% benchmark drugs recovered",
     C_STAGE[3], "DRUG"),
    ("Druggable Gaps\n50 prioritized genes\nGDF5, ADIPOQ, ALDH1A2",
     C_STAGE[4], "GAP"),
    ("Evidence Traceability\nPaths + available PMIDs\nZero fabricated citations",
     C_STAGE[0], "EVIDENCE"),
]
out_w = 2.2
out_h = 1.3
y_out = 1.05
for i, (text, color, label) in enumerate(outputs):
    x = 0.7 + i * (out_w + 0.4)
    rect = FancyBboxPatch((x, y_out - out_h/2), out_w, out_h,
                          boxstyle="round,pad=0.12", facecolor="white",
                          edgecolor=color, alpha=0.9, linewidth=1.8)
    ax.add_patch(rect)
    # Label badge
    badge = FancyBboxPatch((x + 0.08, y_out + out_h/2 - 0.35), 0.55, 0.22,
                           boxstyle="round,pad=0.03", facecolor=color,
                           edgecolor="none", alpha=0.85)
    ax.add_patch(badge)
    ax.text(x + 0.08 + 0.275, y_out + out_h/2 - 0.24, label,
            ha="center", va="center", fontsize=5.5, fontweight="bold",
            color="white")
    ax.text(x + out_w/2, y_out - 0.05, text, ha="center", va="center",
            fontsize=7.5, color=C_DARK, linespacing=1.25)

# Bottom tagline
ax.text(4, 0.12, "Zero-server | Embedded Kuzu DB | pip install cartikg | github.com/user/cartikg",
        ha="center", va="center", fontsize=7, color=C_MUTED, fontstyle="italic")

fig.tight_layout(pad=0.8)
fig.savefig(OUTPUT_DIR / "figure_ga_graphical_abstract.png", dpi=300,
            bbox_inches="tight", facecolor="white", edgecolor="none")
plt.close()
print("Graphical abstract saved: figure_ga_graphical_abstract.png")
