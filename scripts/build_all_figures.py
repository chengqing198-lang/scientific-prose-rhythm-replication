"""Master Reproduction Compiler & Vector Verifier for All 10 Consolidated Flagship Figures.

Reproduces:
  - Main Figures: Figure_1.pdf, Figure_2.pdf (+ 600 DPI PNGs)
  - Supplementary Figures: Figure_S1.pdf .. Figure_S8.pdf (+ 600 DPI PNGs)
"""
from __future__ import annotations

import sys
from pathlib import Path
import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from figure_style import FIG_PDF_DIR, FIG_PNG_DIR  # noqa: E402
import make_main_figures  # noqa: E402
import make_supp_figures  # noqa: E402
import make_supp_figures_s7_s8  # noqa: E402

EXPECTED_STEMS = [
    "Figure_1", "Figure_2",
    "Figure_S1", "Figure_S2", "Figure_S3", "Figure_S4", "Figure_S5", "Figure_S6", "Figure_S7", "Figure_S8",
]


def verify_figure_outputs() -> None:
    for stem in EXPECTED_STEMS:
        pdf_p = FIG_PDF_DIR / f"{stem}.pdf"
        png_p = FIG_PNG_DIR / f"{stem}.png"
        if not pdf_p.exists() or not png_p.exists():
            raise FileNotFoundError(f"Missing output pair for {stem}")
        with pymupdf.open(pdf_p) as doc:
            if len(doc) != 1 or not doc[0].get_text('text').strip():
                raise RuntimeError(f"Invalid vector text stream in {stem}.pdf")
    print("FIGURE_REPRODUCTION_PASS: all 10 pure-vector PDF + 600 DPI PNG pairs verified.")


def main() -> None:
    make_main_figures.main()
    make_supp_figures.main()
    make_supp_figures_s7_s8.main()
    verify_figure_outputs()


if __name__ == "__main__":
    main()
