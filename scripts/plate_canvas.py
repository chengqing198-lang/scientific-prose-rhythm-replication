"""Physical plate geometry and typography for the released figures."""
from pathlib import Path
import warnings
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES = REPO_ROOT / "data" / "replication_tables"
PANELS = REPO_ROOT / "data" / "panels_and_oof"
WIDTH_MM = 159.20
WIDTH_PT = WIDTH_MM * 72.0 / 25.4  # 451.27559 pt

PALETTES = {
    # Variant A: Nature Human Behaviour / Nature Minimalist Direct-Labeled Editorial
    "A": {
        "primary": "#1D4E89",
        "warm": "#C84B31",
        "accent": "#2A7B6F",
        "plum": "#6D3B5E",
        "ochre": "#A86428",
        "muted": "#6E7B8B",
        "light_bg": "#F7F9FB",
    },
    # Variant B: Science Advances / PNAS High-Precision Statistical Geometry (Okabe-Ito)
    "B": {
        "primary": "#0072B2",
        "warm": "#D55E00",
        "accent": "#009E73",
        "plum": "#A63670",
        "ochre": "#B86B00",
        "muted": "#566573",
        "light_bg": "#F4F7F9",
    },
    # Variant C: Computational Social Science & Econometrics Classic Facet / Dot-Interval
    "C": {
        "primary": "#2C4257",
        "warm": "#8C2F39",
        "accent": "#0B7A75",
        "plum": "#5B3E7A",
        "ochre": "#B86B27",
        "muted": "#64748B",
        "light_bg": "#F3F5F7",
    },
}

def setup_rc() -> None:
    warnings.filterwarnings("error", message=r"Glyph .* missing from .*font")
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.bbox": None,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#222222",
        "text.color": "#1F2328",
        "axes.labelcolor": "#1F2328",
        "xtick.color": "#33383E",
        "ytick.color": "#33383E",
        "font.size": 8.5,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 3.2,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    })
    


class PageCanvas:
    """Point-exact 159.20-mm A4 figure canvas (coordinates in pt from top-left)."""

    def __init__(self, height_mm: float, style: str):
        setup_rc()
        self.style = style
        self.pal = PALETTES[style]
        self.w = WIDTH_PT
        self.h = height_mm * 72.0 / 25.4
        self.height_mm = height_mm
        self.fig = plt.figure(figsize=(self.w / 72.0, self.h / 72.0), dpi=150, facecolor="#FFFFFF")

    def txt(self, x: float, y: float, s: str, size: float = 8.5, va: str = "center", **kw):
        return self.fig.text(x / self.w, 1.0 - y / self.h, s, fontsize=size, va=va, **kw)

    def panel_title(self, x: float, y: float, tag: str, title: str):
        bare = self.style in ("A", "B")
        tag_str = tag if bare else f"({tag})"
        self.txt(x, y, tag_str, size=12.0, weight="bold", color="#111111", gid="panel-tag")
        self.txt(x + (13.5 if bare else 21.0), y, title, size=10.2, weight="bold", color="#111111", gid="panel-title")

    def add_ax(self, x: float, y: float, w: float, h: float):
        return self.fig.add_axes([x / self.w, 1.0 - (y + h) / self.h, w / self.w, h / self.h])

    def facet_banner(self, x: float, y: float, w: float, h: float, label: str, size: float = 8.7):
        self.fig.patches.append(Rectangle(
            (x / self.w, 1.0 - (y + h) / self.h), w / self.w, h / self.h,
            transform=self.fig.transFigure, facecolor=self.pal["light_bg"], edgecolor="none", zorder=0,
        ))
        self.txt(x + w / 2.0, y + h / 2.0, label, size=size, weight="bold", ha="center", color="#22272E")

    def key_item(self, x: float, y: float, label: str, color: str, marker: str = "o",
                 hollow: bool = False, ms: float = 4.3, line: str | None = None):
        if line:
            self.fig.add_artist(Line2D(
                [(x - 6.0) / self.w, (x + 6.0) / self.w], [1.0 - y / self.h] * 2,
                transform=self.fig.transFigure, color=color, lw=1.3, ls=line,
                marker=marker if marker != "none" else None, ms=ms, mec=color,
                mfc="white" if hollow else color, mew=0.85,
            ))
            self.txt(x + 10.0, y, label, size=8.5)
        else:
            self.fig.add_artist(Line2D(
                [x / self.w], [1.0 - y / self.h], transform=self.fig.transFigure,
                marker=marker, ms=ms, color=color, mec=color, mew=0.85,
                mfc="white" if hollow else color, ls="none",
            ))
            self.txt(x + 8.0, y, label, size=8.5)
