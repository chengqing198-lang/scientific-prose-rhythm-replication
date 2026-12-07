"""Shared Publication-Standard Publication Figure Style Configuration (159.20 mm ISO A4).

Enforces 1:1 print-scale parity across all main and supplementary statistical charts:
  - Exact 159.20 mm (6.2677165 in) width without tight-bbox rescaling
  - 100% embedded Times New Roman TrueType (pdf.fonttype = 42, ps.fonttype = 42, >= 7.1 pt)
  - Indigo (#1F3A73) & Ochre (#C85A17) CVD-safe palette + neutral slate (#495057, #6E7781)
  - 4-side framed analytical spines (0.70 pt, #495057) & solid analytical grid (0.55 pt, #ECEFF3)
  - Lattice-aligned bold lowercase outside-top-left panel tags (a, b, c, d)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES_40 = ROOT / "data_summaries"
RES_60 = ROOT / "figures"
RES_70 = ROOT / "data_summaries"
RES_10 = ROOT / "data_summaries"

OUT_ROOT = ROOT
FIG_PDF_DIR = ROOT / "figures"
FIG_PNG_DIR = ROOT / "figures"
AUDIT_DIR = ROOT / "audits"

WIDTH_MM = 159.20
WIDTH_IN = WIDTH_MM / 25.4          # 6.2677165 in
HEIGHT_2X2_IN = 136.0 / 25.4        # 5.3543307 in (exact match to Figure_1)

C_INDIGO = "#1F3A73"
C_OCHRE = "#C85A17"
C_SLATE = "#495057"
C_MUTED = "#6E7781"
C_STEEL = "#4A6FA5"
C_GRID = "#ECEFF3"
C_BG = "#FFFFFF"


def configure_rc() -> None:
    """Apply locked Publication-Standard Matplotlib rcParams matching Figure_1."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "font.size": 7.4,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 7.1,
        "axes.linewidth": 0.70,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
    })


def style_ax(ax, show_grid: bool = True) -> None:
    """Format an axis with 4-side framed analytical spines and subtle solid grid."""
    ax.set_facecolor(C_BG)
    if show_grid:
        ax.grid(True, linestyle="-", linewidth=0.55, color=C_GRID)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.70)
        sp.set_color(C_SLATE)


def place_lattice_tags_2x2(fig, axes_2x2, x_left: float = 0.014, x_right: float = 0.518, y_top: float = 0.968, y_bot: float = 0.478) -> None:
    """Place exact lattice-aligned bold lowercase panel tags (a, b, c, d) in figure coordinates.

    Using figure coordinates guarantees 0.00 pt row-baseline and column-left-edge alignment.
    """
    coords = [
        ("a", x_left, y_top),
        ("b", x_right, y_top),
        ("c", x_left, y_bot),
        ("d", x_right, y_bot),
    ]
    for tag, xf, yf in coords:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color="#111827")


def save_fig_pair(fig, stem: str) -> tuple[Path, Path]:
    """Save pure-vector PDF and 600 DPI PNG at exact 1:1 canvas dimensions."""
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_PDF_DIR / f"{stem}.pdf"
    png_p = FIG_PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", metadata={"Title": stem, "Creator": "Matplotlib"})
    fig.savefig(png_p, format="png", dpi=600)
    plt.close(fig)
    return pdf_p, png_p
