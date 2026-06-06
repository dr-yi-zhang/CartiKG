#!/usr/bin/env python3
"""Generate CartiKG architecture diagram for manuscript Figure 1.

Uses TikZ (pdflatex) for perfect alignment and vector output.
Fallback: matplotlib raster version.
"""

import subprocess
import shutil
import os

OUTPUT_DIR = "/Volumes/ySanDisk/macmini2/manuscript/figures"
TIKZ_SRC = os.path.join(OUTPUT_DIR, "fig_architecture.tex")

def build_tikz():
    """Compile TikZ figure → PDF, then use directly (vector)."""
    print("Compiling TikZ architecture figure...")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "fig_architecture.tex"],
        cwd=OUTPUT_DIR, capture_output=True, text=True
    )
    if result.returncode != 0:
        print("TikZ compilation FAILED:")
        print(result.stderr[-2000:])
        return False

    src = os.path.join(OUTPUT_DIR, "fig_architecture.pdf")
    dst = os.path.join(OUTPUT_DIR, "figure0_architecture.pdf")
    shutil.copy(src, dst)
    print(f"TikZ figure saved: figure0_architecture.pdf (vector)")
    return True

if __name__ == "__main__":
    if not os.path.exists(TIKZ_SRC):
        print("TikZ source not found, regenerating...")
        # The TikZ .tex file should be manually maintained at fig_architecture.tex
        print("ERROR: fig_architecture.tex not found at", TIKZ_SRC)
        print("Please create the TikZ source file first.")
    else:
        build_tikz()
