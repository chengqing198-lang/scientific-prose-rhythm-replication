"""Shared Flagship Publication Figure Style Configuration (159.20 mm ISO A4).

Locked Triad Color-Clash Palette:
  - Forest Green (#005C47): Pre-LLM human baseline / surface lexical gate
  - Mandarin Orange (#FD550A): Post-2022 LLM phase jump / HoloCadence-1D hero
  - Crest Yellow (#E0F354): Stationary ±2σ bands, IMRaD ribbons, phase-space orbit,
    #005C47-rimmed 3rd-series markers/bars, and highlight chips
  - Deep Forest Ink (#0B332A): 4-side analytical spines (0.70 pt) & typography anchor
  - Subtle analytical grid (0.45 pt < 0.55 pt, #E8EFEA)
  - 100% embedded Times New Roman TrueType (pdf.fonttype = 42, ps.fonttype = 42, >= 7.1 pt)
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
HEIGHT_2X2_IN = 136.0 / 25.4        # 5.3543307 in

C_INDIGO = "#005C47"      # Forest Green (primary baseline)
C_OCHRE = "#FD550A"       # Mandarin Orange (clash jump / HoloCadence-1D)
C_CREST = "#E0F354"       # Crest Yellow (triad highlight)
C_SLATE = "#0B332A"       # Deep Forest Ink (spines & frame)
C_MUTED = "#63786F"       # Muted sage-slate (connectors)
C_STEEL = "#4D7C0F"       # Printable dark lime-olive for thin 3rd-series lines
C_STEEL_FILL = "#E0F354"  # Raw Crest Yellow fill for 3rd-series bars & markers
C_STEEL_EDGE = "#005C47"  # Forest Green rim around Crest Yellow fills
C_GRID = "#EAE2D3"        # V2 warm linen analytical grid
C_BG = "#FCF7EE"          # V2 warm poster-cream axis interior

C_BAND = "#E0F354"
BAND_ALPHA = 0.45
C_RIBBON = "#E0F354"
RIBBON_ALPHA = 0.46
C_CHIP_HI_BG = "#E0F354"
C_CHIP_HI_EDGE = "#FD550A"
C_CHIP_HI_TEXT = "#005C47"


def configure_rc() -> None:
    """Apply locked 1:1 ISO A4 Times New Roman rcParams."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "font.size": 7.4,
        "axes.titlesize": 7.9,
        "axes.labelsize": 7.4,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 7.1,
        "axes.linewidth": 0.70,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    })


def style_ax(ax, show_grid: bool = True) -> None:
    """Format an axis with 4-side framed analytical spines and subtle solid grid."""
    ax.set_facecolor(C_BG)
    if show_grid:
        ax.grid(True, linestyle="-", linewidth=0.45, color=C_GRID)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.70)
        sp.set_color(C_SLATE)


def place_lattice_tags_2x2(fig, axes_2x2, x_left: float = 0.014, x_right: float = 0.518, y_top: float = 0.968, y_bot: float = 0.478) -> None:
    """Place exact lattice-aligned bold lowercase panel tags (a, b, c, d) in figure coordinates."""
    coords = [
        ("a", x_left, y_top),
        ("b", x_right, y_top),
        ("c", x_left, y_bot),
        ("d", x_right, y_bot),
    ]
    for tag, xf, yf in coords:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_SLATE)


def save_fig_pair(fig, stem: str) -> tuple[Path, Path]:
    """Save pure-vector PDF and 600 DPI PNG at exact 1:1 canvas dimensions."""
    FIG_PDF_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PNG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = FIG_PDF_DIR / f"{stem}.pdf"
    png_p = FIG_PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", facecolor="#FFFFFF", metadata={"Title": stem, "Creator": "Matplotlib"})
    fig.savefig(png_p, format="png", dpi=600, facecolor="#FFFFFF")
    plt.close(fig)
    return pdf_p, png_p
