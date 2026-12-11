"""Compile the Two Consolidated Flagship Main Manuscript Plates (Figure_1 & Figure_2)
in the Locked Mandarin Orange (#FD550A) × Forest Green (#005C47) × Crest Yellow (#E0F354) Triad.

Exact User-Specified Consolidation:
  - Figure_1 (159.20 × 140.0 mm):
      * Top Row (3 panels side-by-side):
          a: 126-yr first-order time derivative (dψ₁/dt & dP/dt, 1900–2026) [original Fig. 1a]
          b: 7 historical shocks quasi-causal ITS velocity breaks (β₃) [original Fig. 1b]
          c: 2D phase-space attractor escape (ψ₁(t), dψ₁/dt) [original Fig. 6a top-right]
      * Bottom Row (full-width panel):
          d: 5,000-yr civilizational recording media, scientific lingua francas & 7 audited shifts [original Fig. 6b]
  - Figure_2 (159.20 × 200.0 mm):
      * Top Band (full-width native vector architecture plate):
          a: HoloCadence-1D symbolic-spectral & Haar wavelet dual-subspace architecture [compact original Fig. 4]
      * Bottom 2×2 Empirical Efficacy & Mechanism Grid:
          b: Nine-tier logarithmic sample-size scaling law (10³ → 1.066×10⁶) [original Fig. 1d]
          c: Four-fold econometric debiasing of 16-sentence local IQR compression (B1–B4) [original Fig. 2a]
          d: Paired complete IMRaD sectional 1D V-trough (N = 8,945, χ² = 4,078.4) [original Fig. 2c]
          e: 20-vigintile normalized manuscript positional trajectory (N = 93.7k) [original Fig. 2d]
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from figure_style import (  # noqa: E402
    BAND_ALPHA,
    C_BAND,
    C_BG,
    C_CHIP_HI_BG,
    C_CHIP_HI_EDGE,
    C_CHIP_HI_TEXT,
    C_CREST,
    C_INDIGO,
    C_MUTED,
    C_OCHRE,
    C_RIBBON,
    C_SLATE,
    C_STEEL,
    C_STEEL_EDGE,
    C_STEEL_FILL,
    FIG_PDF_DIR,
    FIG_PNG_DIR,
    OUT_ROOT,
    RES_40,
    RES_70,
    RIBBON_ALPHA,
    WIDTH_IN,
    configure_rc,
    save_fig_pair,
    style_ax,
)
import isometric_primitives as iso  # noqa: E402



def _blend_hex(c_a: str, c_b: str, t: float) -> str:
    ra = np.asarray(to_rgb(c_a), dtype=float)
    rb = np.asarray(to_rgb(c_b), dtype=float)
    return to_hex((1.0 - t) * ra + t * rb)


def compute_precision_weighted_derivatives(c1m: dict, fine_modern_pre: bool = False) -> dict[str, np.ndarray]:
    """Compute inverse-variance precision-weighted local linear state & first-order time derivative
    (ψ₁(t), dψ₁/dt, dP_1D/dt) across 1900–2026 respecting the 2023 regime boundary."""
    ann = c1m["manifold_geometry_1900_2026"]["annual_series_1900_2026"]
    yrs = np.asarray([int(k) for k in sorted(ann, key=int)], dtype=float)
    psi = np.asarray([float(ann[str(int(y))]["psi_1_within_journal_fe_mean"]) for y in yrs], dtype=float)
    se = np.asarray([float(ann[str(int(y))]["psi_1_within_journal_fe_se"]) for y in yrs], dtype=float)
    p1d = np.asarray([float(ann[str(int(y))]["neural_structural_prob_mean"]) for y in yrs], dtype=float)

    if fine_modern_pre:
        grid_pre = np.concatenate([
            np.arange(1902, 2018, 5, dtype=float),
            np.asarray([2019.0, 2020.0, 2021.0, 2022.0]),
        ])
    else:
        grid_pre = np.concatenate([np.arange(1902, 2022, 5, dtype=float), np.asarray([2022.0])])
    grid_post = np.asarray([2023.0, 2024.0, 2025.0, 2026.0], dtype=float)
    grid_t = np.concatenate([grid_pre, grid_post])

    psi_hat, dpsi_dt, dpsi_se, dp1d_dt = [], [], [], []
    for t0 in grid_t:
        if t0 <= 2022.0:
            m = yrs <= 2022.0
            h = 7.5
        else:
            m = yrs >= 2022.0
            h = 2.0
        dt = yrs[m] - t0
        w = np.exp(-0.5 * (dt / h) ** 2) / np.maximum(se[m] ** 2, 1e-6)
        w_sum = float(np.sum(w))
        t_bar = float(np.sum(w * dt)) / w_sum
        y_bar = float(np.sum(w * psi[m])) / w_sum
        s_xx = float(np.sum(w * (dt - t_bar) ** 2))
        slope = float(np.sum(w * (dt - t_bar) * (psi[m] - y_bar))) / s_xx
        intercept = y_bar - slope * t_bar
        slope_se = float(np.sqrt(1.0 / s_xx))

        p_bar = float(np.sum(w * p1d[m])) / w_sum
        p_slope = float(np.sum(w * (dt - t_bar) * (p1d[m] - p_bar))) / s_xx

        psi_hat.append(intercept)
        dpsi_dt.append(slope)
        dpsi_se.append(slope_se)
        dp1d_dt.append(p_slope)

    return {
        "t": grid_t,
        "psi_hat": np.asarray(psi_hat),
        "dpsi_dt": np.asarray(dpsi_dt),
        "dpsi_se": np.asarray(dpsi_se),
        "dp1d_dt": np.asarray(dp1d_dt),
    }


def _map_year_piecewise(y: np.ndarray | float, split_yr: float = 2020.0, split_x: float = 0.56) -> np.ndarray | float:
    """Piecewise two-epoch horizontal coordinate:
    - [1900, 2020] -> [0.00, 0.56] (120-yr pre-LLM historical baseline)
    - [2020, 2026] -> [0.56, 0.98] (expanded annual modern & post-LLM evasion window)
    """
    arr = np.asarray(y, dtype=float)
    out = np.where(
        arr <= split_yr,
        (arr - 1900.0) / (split_yr - 1900.0) * split_x,
        split_x + (arr - split_yr) / (2026.0 - split_yr) * (0.98 - split_x),
    )
    if np.ndim(y) == 0:
        return float(out)
    return out


def _extract_piecewise_series(rep: dict, mean_col: str, se_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (years, mapped_x, y_mean, y_se) using 5-yr lustrums for 1900-2015 and annual points for 2018-2026."""
    lus = rep["five_year_lustrum_series_1900_2025"]
    ann = rep["annual_series_1900_2026"]
    yrs, ys, ses = [], [], []
    for k in sorted(lus, key=int):
        yr = int(k)
        if yr <= 2015 and lus[k].get(mean_col) is not None:
            yrs.append(float(yr + 2.0))
            ys.append(float(lus[k][mean_col]))
            ses.append(float(lus[k][se_col] or 0.0))
    for y in range(2018, 2027):
        yk = str(y)
        if yk in ann and ann[yk].get(mean_col) is not None:
            yrs.append(float(y))
            ys.append(float(ann[yk][mean_col]))
            ses.append(float(ann[yk][se_col] or 0.0))
    yrs_a = np.asarray(yrs, dtype=float)
    return yrs_a, _map_year_piecewise(yrs_a), np.asarray(ys, dtype=float), np.asarray(ses, dtype=float)


def build_figure_1() -> tuple[Path, Path]:
    """Flagship Figure 1 (159.20 x 184.0 mm, Left-3 / Right-2 / Bottom-1 Architecture):
      - Left Synchronized 126-Yr Time-Series Stack (Equal Length, Shared Piecewise Zoom on 2020–2026):
          a: First-order 1D velocity dψ₁/dt & dP/dt (122-yr ±2σ stationarity + sustained 2023–26 jump)
          b: AIGC word-bag surface foam (12-decade pre-LLM human FPR + 2024–25 boom & 2026 washing crash)
          c: Word & subword perplexity dual shattering (century neologism drift + 2023 dip & 2024–26 +65% PPL surge)
      - Right Quasi-Causal & Dynamical Stack:
          d: 3-metric quasi-causal ITS breaks (1946–2020 + 2023 Gen-LLM positive onset + 2024–26 Washing reversal of BoW & PPL vs. invariant positive 1D ψ₁ trend)
          e: 2D phase-space attractor escape (ψ₁(t), dψ₁/dt)
      - Bottom Full-Width Row:
          f: 5,000-yr civilizational recording media, scientific lingua francas & 7 audited regime shifts
    """
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    bow_ppl_path = RES_40 / "century_1m_bow_perplexity_vs_manifold_summary.json"
    rep = json.loads(bow_ppl_path.read_text(encoding="utf-8"))

    deriv_fine = compute_precision_weighted_derivatives(c1m, fine_modern_pre=True)
    deriv_phase = compute_precision_weighted_derivatives(c1m, fine_modern_pre=False)

    fig = plt.figure(figsize=(WIDTH_IN, 184.0 / 25.4))

    # Left synchronized 3-panel time-series stack (exact equal axis width = 0.422, aligned top=0.956, bot=0.336)
    ax_a = fig.add_axes([0.088, 0.784, 0.422, 0.172])
    ax_b = fig.add_axes([0.088, 0.560, 0.422, 0.172])
    ax_c = fig.add_axes([0.088, 0.336, 0.422, 0.172])

    # Right 2-panel econometric & phase-space stack (aligned top=0.956, bot=0.336)
    ax_d = fig.add_axes([0.652, 0.656, 0.328, 0.300])
    ax_e = fig.add_axes([0.652, 0.336, 0.328, 0.244])

    # Bottom full-width 5,000-yr civilizational recording media band
    ax_f = fig.add_axes([0.032, 0.024, 0.948, 0.232])

    for ax in (ax_a, ax_b, ax_c, ax_d, ax_e):
        style_ax(ax, show_grid=True)
    style_ax(ax_f, show_grid=False)

    x_split = float(_map_year_piecewise(2020.0))
    x_llm = float(_map_year_piecewise(2023.0))
    tick_yrs = [1910, 1950, 1990, 2020, 2023, 2026]
    tick_xs = [float(_map_year_piecewise(y)) for y in tick_yrs]
    tick_lbs = [str(y) for y in tick_yrs]

    # --- Panel a (Left-Top): 126-yr First-Order 1D Velocity dψ₁/dt & dP/dt (Stretched 2020–2026 Axis) ---
    tx = deriv_fine["t"]
    tx_m = _map_year_piecewise(tx)
    dpsi = deriv_fine["dpsi_dt"]
    dse = deriv_fine["dpsi_se"]
    dp1d = deriv_fine["dp1d_dt"]
    pre_i = tx <= 2022.0
    hist_sd = float(np.std(deriv_phase["dpsi_dt"][deriv_phase["t"] <= 2022.0], ddof=1))

    ax_a.axvspan(x_llm, 1.005, color=C_BAND, alpha=0.18, linewidth=0)
    ax_a.axhspan(-2.0 * hist_sd, 2.0 * hist_sd, color=C_BAND, alpha=BAND_ALPHA, linewidth=0)
    ax_a.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.70)
    for ev_yr in (1946, 1979, 1992, 2007, 2017):
        ax_a.axvline(float(_map_year_piecewise(ev_yr)), color=C_MUTED, linestyle=":", linewidth=0.56, alpha=0.62)
    ax_a.axvline(x_split, color=C_SLATE, linestyle="-.", linewidth=0.72, alpha=0.80)
    ax_a.axvline(x_llm, color=C_OCHRE, linestyle="--", linewidth=0.88)

    ax_a.fill_between(tx_m[pre_i], dpsi[pre_i] - 1.96 * dse[pre_i], dpsi[pre_i] + 1.96 * dse[pre_i], color=C_INDIGO, alpha=0.16, linewidth=0)
    h_p1_pre, = ax_a.plot(tx_m[pre_i], dpsi[pre_i], color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.2, markevery=2, label="1900–22 dψ₁/dt")
    h_1d_pre, = ax_a.plot(tx_m[pre_i], dp1d[pre_i], color=C_SLATE, linewidth=1.00, linestyle="--", label="1900–22 dP/dt")

    join_i = (~pre_i) | (tx == 2022.0)
    ax_a.fill_between(tx_m[~pre_i], dpsi[~pre_i] - 1.96 * dse[~pre_i], dpsi[~pre_i] + 1.96 * dse[~pre_i], color=C_OCHRE, alpha=0.20, linewidth=0)
    h_p1_post, = ax_a.plot(tx_m[join_i], dpsi[join_i], color=C_OCHRE, linewidth=1.55, marker="D", markersize=2.9, label="2023–26 jump")
    ax_a.plot(tx_m[join_i], dp1d[join_i], color=C_OCHRE, linewidth=1.15, linestyle="--")

    ax_a.text(0.32, 2.0 * hist_sd + 0.0022, "1900–22 ±2σ band", fontsize=7.0, ha="center", va="bottom", color=C_INDIGO)
    ax_a.text(0.875, 0.023, "+0.050/yr ↑\n(p=3e−10)", fontsize=7.0, ha="center", va="center", color=C_OCHRE, fontweight="bold")

    ax_a.set_xlim(-0.015, 1.005)
    ax_a.set_xticks(tick_xs)
    ax_a.set_xticklabels(tick_lbs)
    ax_a.set_ylim(-0.018, 0.072)
    ax_a.set_yticks([-0.01, 0.00, 0.03, 0.06])
    ax_a.set_title("First-order 1D velocity dψ₁/dt (sustained post-2023 jump)", pad=3.8, fontweight="bold")
    ax_a.set_ylabel("Velocity (SD/yr)")
    ax_a.legend(handles=[h_p1_pre, h_1d_pre, h_p1_post], loc="upper left", frameon=False, handlelength=1.05, borderaxespad=0.14, labelspacing=0.14)

    # --- Panel b (Left-Middle): AIGC Word-Bag Surface Foam (Pre-LLM False Alarms & 2024–26 Washing Crash) ---
    _, xp, yp, sep = _extract_piecewise_series(rep, "psi_1_sd_fe_mean", "psi_1_sd_fe_se")
    _, xb, yb, seb = _extract_piecewise_series(rep, "bow_aigc_total_sd_fe_mean", "bow_aigc_total_sd_fe_se")
    _, xr, yr_rlhf, ser = _extract_piecewise_series(rep, "bow_rlhf_sd_fe_mean", "bow_rlhf_sd_fe_se")

    ax_b.axvspan(x_llm, 1.005, color=C_BAND, alpha=0.20, linewidth=0)
    ax_b.axhline(0.0, color=C_SLATE, linewidth=0.68)
    for ev_y in (1946, 1979, 1992, 2007, 2017):
        ax_b.axvline(float(_map_year_piecewise(ev_y)), color=C_MUTED, linestyle=":", linewidth=0.56, alpha=0.62)
    ax_b.axvline(x_split, color=C_SLATE, linestyle="-.", linewidth=0.72, alpha=0.80)
    ax_b.axvline(x_llm, color=C_OCHRE, linestyle="--", linewidth=0.88)

    ax_b.fill_between(xb, yb - 1.96 * seb, yb + 1.96 * seb, color=C_INDIGO, alpha=0.14, linewidth=0)
    ax_b.fill_between(xr, yr_rlhf - 1.96 * ser, yr_rlhf + 1.96 * ser, color=C_STEEL, alpha=0.12, linewidth=0)
    ax_b.fill_between(xp, yp - 1.96 * sep, yp + 1.96 * sep, color=C_OCHRE, alpha=0.18, linewidth=0)

    hp_b, = ax_b.plot(xp, yp, color=C_OCHRE, linestyle="-", linewidth=1.45, marker="D", markersize=2.3, markevery=2, label="1D manifold ψ₁")
    hb_b, = ax_b.plot(xb, yb, color=C_INDIGO, linestyle="--", linewidth=1.22, marker="o", markersize=2.2, markevery=2, label="2-tier AIGC word-bag")
    hr_b, = ax_b.plot(
        xr, yr_rlhf, color=C_STEEL, linestyle="-.", linewidth=1.16, marker="s", markersize=2.2,
        markerfacecolor=C_CREST, markeredgecolor=C_INDIGO, markevery=2, label="RLHF buzzwords"
    )

    fpr = rep["pre_llm_12_decades_commercial_fpr_audit"]["overall_1900_2019_12_decades_pooled_fpr"]
    hyb = float(fpr["comm_hybrid_aigc_20pct_redline"]["fpr_pct"])
    bow_fpr = float(fpr["comm_wordbag_para_20pct_redline"]["fpr_pct"])
    h1d_fpr = float(fpr["holocadence_1d_conformal_5pct"]["fpr_pct"])
    ax_b.text(
        0.018,
        -0.335,
        f"1900s–2010s FPR: {hyb:.1f}% hybrid\n({bow_fpr:.1f}% BoW) vs {h1d_fpr:.1f}% 1D",
        fontsize=7.0,
        ha="left",
        va="bottom",
        color=C_SLATE,
        bbox={"facecolor": "#FFFDF7", "edgecolor": C_INDIGO, "linewidth": 0.56, "boxstyle": "round,pad=0.20"},
    )
    ax_b.text(0.845, 0.355, "2024–25 boom", fontsize=7.0, ha="center", va="bottom", color=C_INDIGO, fontweight="bold")
    ax_b.text(0.980, -0.335, "2026 washing\ncrash (z=−22.2)", fontsize=7.0, ha="right", va="bottom", color=C_INDIGO, fontweight="bold")

    ax_b.set_xlim(-0.015, 1.005)
    ax_b.set_xticks(tick_xs)
    ax_b.set_xticklabels(tick_lbs)
    ax_b.set_ylim(-0.37, 0.49)
    ax_b.set_yticks([-0.2, 0.0, 0.2, 0.4])
    ax_b.set_title("AIGC word-bag: pre-LLM false alarms & washing crash", pad=3.8, fontweight="bold")
    ax_b.set_ylabel("Level Z (SD)")
    ax_b.legend(handles=[hp_b, hb_b, hr_b], loc="upper left", frameon=False, handlelength=1.08, labelspacing=0.14, borderaxespad=0.14)

    # --- Panel c (Left-Bottom): Word & Subword Perplexity Century Drift & 2024–26 Inversion ---
    _, xw, yw, sew = _extract_piecewise_series(rep, "word_predictability_sd_fe_mean", "word_predictability_sd_fe_se")
    _, xc, yc, sec = _extract_piecewise_series(rep, "char4_predictability_sd_fe_mean", "char4_predictability_sd_fe_se")

    ax_c.axvspan(x_llm, 1.005, color=C_BAND, alpha=0.20, linewidth=0)
    ax_c.axhline(0.0, color=C_SLATE, linewidth=0.68)
    for ev_y in (1946, 1979, 1992, 2007, 2017):
        ax_c.axvline(float(_map_year_piecewise(ev_y)), color=C_MUTED, linestyle=":", linewidth=0.56, alpha=0.62)
    ax_c.axvline(x_split, color=C_SLATE, linestyle="-.", linewidth=0.72, alpha=0.80)
    ax_c.axvline(x_llm, color=C_OCHRE, linestyle="--", linewidth=0.88)

    ax_c.fill_between(xw, yw - 1.96 * sew, yw + 1.96 * sew, color=C_INDIGO, alpha=0.14, linewidth=0)
    ax_c.fill_between(xc, yc - 1.96 * sec, yc + 1.96 * sec, color=C_STEEL, alpha=0.13, linewidth=0)
    ax_c.fill_between(xp, yp - 1.96 * sep, yp + 1.96 * sep, color=C_OCHRE, alpha=0.18, linewidth=0)

    hp_c, = ax_c.plot(xp, yp, color=C_OCHRE, linestyle="-", linewidth=1.45, marker="D", markersize=2.3, markevery=2, label="1D manifold ψ₁")
    hw_c, = ax_c.plot(
        xw, yw, color=C_INDIGO, linestyle="--", linewidth=1.22, marker="^", markersize=2.4,
        markerfacecolor=C_CREST, markeredgecolor=C_INDIGO, markevery=2, label="−log₂ Word PPL"
    )
    hc_c, = ax_c.plot(xc, yc, color=C_STEEL, linestyle="-.", linewidth=1.18, marker="v", markersize=2.2, markevery=2, label="−log₂ Subword PPL")

    ax_c.text(0.275, -0.545, "Neologism drift (PPL 325→1,130)", fontsize=7.0, ha="center", va="bottom", color=C_INDIGO)
    ax_c.text(float(_map_year_piecewise(2022.7)), 0.145, "2023 dip\n(1,040)", fontsize=7.0, ha="right", va="bottom", color=C_INDIGO)
    ax_c.annotate(
        "PPL→1,713\n(z=−47.3)",
        xy=(float(_map_year_piecewise(2025.85)), -0.435),
        xytext=(0.666, -0.385),
        fontsize=7.0,
        fontweight="bold",
        color=C_STEEL,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": C_STEEL, "lw": 0.72, "shrinkA": 1.5, "shrinkB": 2.0},
    )

    ax_c.set_xlim(-0.015, 1.005)
    ax_c.set_xticks(tick_xs)
    ax_c.set_xticklabels(tick_lbs)
    ax_c.set_ylim(-0.58, 0.42)
    ax_c.set_yticks([-0.4, -0.2, 0.0, 0.2])
    ax_c.set_title("Word & subword PPL: drift & 2024–26 inversion", pad=3.8, fontweight="bold")
    ax_c.set_xlabel("Publication year")
    ax_c.set_ylabel("−log₂ PPL (SD)")
    ax_c.legend(handles=[hp_c, hw_c, hc_c], loc="upper left", frameon=False, handlelength=1.08, labelspacing=0.14, borderaxespad=0.14)

    # --- Panel d (Right-Top): 8-Regime ITS Breaks (1946–2020 + 2023 Gen-LLM Onset + 2024–26 Washing Reversal) ---
    ev_map = rep["quasi_causal_7_historical_events"]
    pre_events = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "1946 WWII"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "1979 IMRaD"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "1992 LaTeX"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "2007 OA/SCI"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "2017 Wave-1"),
        ("E6_2020_COVID19_EmergencyFastTrack_Placebo", "2020 COVID"),
    ]
    row_labels = [lb for _, lb in pre_events] + ["2023 Gen-LLM", "2024–26 Washing"]
    y_rows = np.arange(len(row_labels))

    ax_d.axhspan(5.54, 7.55, color=C_BAND, alpha=0.22, linewidth=0)
    ax_d.axhline(5.54, color=C_OCHRE, linestyle="--", linewidth=0.72, alpha=0.85)
    ax_d.axvline(0.0, color=C_SLATE, linewidth=0.75, zorder=2)

    series_specs = [
        (-0.22, "psi_1_sd", C_OCHRE, "D", C_OCHRE),
        (0.00, "bow_aigc_total_sd", C_INDIGO, "o", C_INDIGO),
        (0.22, "word_predictability_sd", C_INDIGO, "^", C_CREST),
    ]

    # Rows 0..5: Pre-LLM historical shocks post-event rate breaks β₃ (SD/yr)
    for yi, (ek, _) in enumerate(pre_events):
        its = ev_map[ek]["within_journal_genre_modality_its"]
        for off, key, col, fmt, mfc in series_specs:
            val = float(its[key]["slope_kink_beta3_per_yr"])
            ci = 1.96 * float(its[key]["slope_kink_se"])
            ax_d.errorbar(val, yi + off, xerr=ci, fmt=fmt, color=col, markerfacecolor=mfc, markersize=2.8, elinewidth=0.88, capsize=1.4, capthick=0.68)

    # Row 6: 2023 Gen-LLM initial generative onset jump (β₂, 1-yr onset step at t₀=2023)
    its_e7 = ev_map["E7_2023_Wave2_Generative_LLM_Discontinuity"]["within_journal_genre_modality_its"]
    onset_pts = {}
    for off, key, col, fmt, mfc in series_specs:
        val = float(its_e7[key]["level_jump_beta2"])
        ci = 1.96 * float(its_e7[key]["level_jump_se"])
        onset_pts[key] = (val, 6.0 + off)
        ax_d.errorbar(val, 6.0 + off, xerr=ci, fmt=fmt, color=col, markerfacecolor=mfc, markersize=3.1, elinewidth=0.95, capsize=1.5, capthick=0.72)

    # Row 7: 2024–26 Washing post-onset annual rate change (β₃, SD/yr across 2024–2026)
    wash_pts = {}
    for off, key, col, fmt, mfc in series_specs:
        val = float(its_e7[key]["slope_kink_beta3_per_yr"])
        ci = 1.96 * float(its_e7[key]["slope_kink_se"])
        wash_pts[key] = (val, 7.0 + off)
        ax_d.errorbar(val, 7.0 + off, xerr=ci, fmt=fmt, color=col, markerfacecolor=mfc, markersize=3.1, elinewidth=0.95, capsize=1.5, capthick=0.72)

    # Subtle trajectory connectors from Row 6 (2023 Gen-LLM) -> Row 7 (2024–26 Washing)
    ax_d.plot(
        [onset_pts["bow_aigc_total_sd"][0], wash_pts["bow_aigc_total_sd"][0]],
        [onset_pts["bow_aigc_total_sd"][1], wash_pts["bow_aigc_total_sd"][1]],
        color=C_INDIGO, linestyle=":", linewidth=0.85, alpha=0.80,
    )
    ax_d.plot(
        [onset_pts["word_predictability_sd"][0], wash_pts["word_predictability_sd"][0]],
        [onset_pts["word_predictability_sd"][1], wash_pts["word_predictability_sd"][1]],
        color=C_STEEL, linestyle=":", linewidth=0.85, alpha=0.85,
    )
    ax_d.plot(
        [onset_pts["psi_1_sd"][0], wash_pts["psi_1_sd"][0]],
        [onset_pts["psi_1_sd"][1], wash_pts["psi_1_sd"][1]],
        color=C_OCHRE, linestyle="-", linewidth=1.05, alpha=0.90,
    )

    hd1, = ax_d.plot([], [], marker="D", linestyle="none", color=C_OCHRE, markersize=3.0, label="ψ₁")
    hd2, = ax_d.plot([], [], marker="o", linestyle="none", color=C_INDIGO, markersize=3.0, label="BoW")
    hd3, = ax_d.plot([], [], marker="^", linestyle="none", color=C_INDIGO, markerfacecolor=C_CREST, markersize=3.2, label="−log₂PPL")

    ax_d.set_xscale("symlog", linthresh=0.06, linscale=1.15)
    ax_d.text(0.118, 4.95, "COVID\nBoW*", fontsize=7.0, ha="left", va="center", color=C_INDIGO)
    ax_d.text(-0.065, 7.62, "← BoW/PPL flip", fontsize=7.0, ha="right", va="center", color=C_INDIGO, fontweight="bold")
    ax_d.text(0.052, 7.62, "ψ₁ holds +", fontsize=7.0, ha="left", va="center", color=C_OCHRE, fontweight="bold")

    ax_d.set_yticks(y_rows)
    ax_d.set_yticklabels(row_labels)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-0.42, 0.80)
    ax_d.set_xticks([-0.25, -0.05, 0.0, 0.05, 0.50])
    ax_d.set_xticklabels(["−0.25", "−0.05", "0", "+0.05", "+0.50"])
    ax_d.set_ylim(8.05, -0.68)
    ax_d.set_title("ITS breaks & 2024–26 washing reversal", pad=3.8, fontweight="bold")
    ax_d.set_xlabel("Within-journal regime shift (SD or SD/yr)")
    ax_d.legend(
        handles=[hd1, hd2, hd3],
        loc="upper right",
        ncol=1,
        frameon=False,
        handlelength=0.80,
        handletextpad=0.35,
        labelspacing=0.20,
        borderaxespad=0.22,
    )

    # --- Panel e (Right-Bottom): 2D Phase-Space Attractor Escape (ψ₁(t), dψ₁/dt) ---
    tx_p = deriv_phase["t"]
    psi_s = deriv_phase["psi_hat"]
    dpsi_p = deriv_phase["dpsi_dt"]
    pre_d = tx_p <= 2022.0
    join_d = (~pre_d) | (tx_p == 2022.0)

    ax_e.axhline(0.0, color=C_MUTED, linestyle=":", linewidth=0.50)
    ax_e.axvline(0.0, color=C_MUTED, linestyle=":", linewidth=0.50)
    cx_h = float(np.mean(psi_s[pre_d]))
    cy_h = float(np.mean(dpsi_p[pre_d]))
    wx_h = 4.6 * float(np.std(psi_s[pre_d], ddof=1))
    wy_h = 4.6 * float(np.std(dpsi_p[pre_d], ddof=1))
    ell = Ellipse((cx_h, cy_h), width=wx_h, height=wy_h, facecolor=C_BAND, alpha=BAND_ALPHA, edgecolor=C_INDIGO, linewidth=0.80, linestyle="--")
    ax_e.add_patch(ell)
    ax_e.plot(psi_s[pre_d], dpsi_p[pre_d], color=C_INDIGO, linewidth=1.10, marker="o", markersize=2.3, label="1900–22 basin")
    ax_e.plot(psi_s[join_d], dpsi_p[join_d], color=C_OCHRE, linewidth=1.55, marker="D", markersize=3.3, label="2023–26 escape")
    ax_e.text(cx_h, -0.0138, "1900–22 orbit", fontsize=7.0, ha="center", color=C_INDIGO, bbox={"facecolor": C_BG, "edgecolor": "none", "pad": 0.22})
    ax_e.text(psi_s[-2] - 0.004, dpsi_p[-2] + 0.0052, "2025–26", fontsize=7.0, ha="center", color=C_OCHRE, fontweight="bold")
    ax_e.set_xlim(-0.11, 0.135)
    ax_e.set_ylim(-0.017, 0.066)
    ax_e.set_xticks([-0.08, 0.00, 0.08])
    ax_e.set_yticks([-0.01, 0.00, 0.02, 0.04, 0.06])
    ax_e.set_title("Phase-space escape (ψ₁, dψ₁/dt)", pad=3.8, fontweight="bold")
    ax_e.set_xlabel("Within-journal state ψ₁ (SD)")
    ax_e.set_ylabel("Velocity dψ₁/dt (SD/yr)")
    ax_e.legend(loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.14, labelspacing=0.16)

    # --- Panel f (Bottom Full-Width): 5,000-Year Continuum of Recording Media, Scientific Lingua Francas & 7 Shifts ---
    ax_f.set_xlim(0, 100)
    ax_f.set_ylim(0, 100)
    ax_f.set_xticks([])
    ax_f.set_yticks([])
    ax_f.set_title("Civilizational recording media, scientific lingua francas & audited 1900–2026 regime shifts", pad=4.0, fontweight="bold")

    def draw_chip(x0: float, y0: float, w: float, h: float, text: str, highlight: bool = False) -> None:
        if highlight:
            ec = C_CHIP_HI_EDGE or C_INDIGO
            fc = C_CHIP_HI_BG or C_CREST
            tc = C_CHIP_HI_TEXT or C_INDIGO
            lw = 1.00
        else:
            ec = C_INDIGO
            fc = _blend_hex(C_INDIGO, C_BG, 0.89)
            tc = C_INDIGO
            lw = 0.72
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.22,rounding_size=1.05", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_f.add_patch(box)
        ax_f.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.1, fontweight="bold" if highlight else "normal", color=tc)

    ax_f.text(1.2, 83.0, "Media", ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_SLATE)
    media = ["Murals", "Carving", "Clay Tablets", "Bamboo Slips", "Papermaking", "Print & TeX", "Gen-LLMs"]
    x_start, w_m, gap_m = 10.5, 11.4, 1.25
    for idx, m_txt in enumerate(media):
        xi = x_start + idx * (w_m + gap_m)
        draw_chip(xi, 75.0, w_m, 16.0, m_txt, highlight=(idx == 6))
        if idx < len(media) - 1:
            ax_f.plot([xi + w_m + 0.18, xi + w_m + gap_m - 0.18], [83.0, 83.0], color=C_SLATE, linewidth=0.90)

    ax_f.text(1.2, 55.0, "Lingua", ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_SLATE)
    linguas = ["Greek", "Latin", "Arabic", "French/German", "Global English", "Multilingual\nEra"]
    w_l, gap_l = 13.45, 1.38
    for idx, l_txt in enumerate(linguas):
        xi = x_start + idx * (w_l + gap_l)
        draw_chip(xi, 47.0, w_l, 16.0, l_txt, highlight=(idx == 5))
        if idx < len(linguas) - 1:
            ax_f.plot([xi + w_l + 0.18, xi + w_l + gap_l - 0.18], [55.0, 55.0], color=C_SLATE, linewidth=0.90)

    ax_f.plot([76.5, 11.5], [46.2, 42.2], color=C_INDIGO, linestyle="--", linewidth=0.90, alpha=0.80)
    ax_f.plot([11.5, 11.5], [42.2, 31.5], color=C_INDIGO, linestyle="--", linewidth=0.90, alpha=0.80)
    ax_f.plot([98.0, 98.0], [46.2, 31.5], color=C_OCHRE, linestyle="--", linewidth=0.95)
    ax_f.text(54.5, 36.2, "126-yr audited scientific corpus (N = 1,065,777; 12,833 journals)", ha="center", va="center", fontsize=7.1, color=C_SLATE)

    ax_f.text(1.2, 18.0, "Shifts", ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_SLATE)
    ax_f.plot([12.5, 96.5], [27.5, 27.5], color=C_INDIGO, linewidth=1.00, zorder=2)
    events_7 = [
        ("1946 E1", "Big Science"),
        ("1979 E2", "IMRaD Std."),
        ("1992 E3", "LaTeX/arXiv"),
        ("2007 E4", "OA / SCI"),
        ("2017 E5", "Wave-1 MT"),
        ("2020 E6", "Fast-Track"),
        ("2023 E7", "Gen-LLM"),
    ]
    for idx, (e_top, e_bot) in enumerate(events_7):
        xi = x_start + idx * (w_m + gap_m)
        cx = xi + w_m / 2
        hi = idx == 6
        ax_f.plot([cx], [27.5], marker="D", markersize=4.0 if hi else 3.2, color=C_OCHRE if hi else C_INDIGO, zorder=4)
        draw_chip(xi, 4.2, w_m, 19.0, f"{e_top}\n{e_bot}", highlight=hi)

    # Exact lattice-aligned bold lowercase panel tags:
    # Left synchronized column: a, b, c; Right column: d, e; Bottom full-width: f
    for tag, xf, yf in [
        ("a", 0.012, 0.984),
        ("b", 0.012, 0.760),
        ("c", 0.012, 0.536),
        ("d", 0.532, 0.984),
        ("e", 0.532, 0.608),
        ("f", 0.012, 0.282),
    ]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_SLATE)

    return save_fig_pair(fig, "Figure_1")


def _build_triad_arch_thumbnails() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load audited content-erased |Sigma|=48 demo matrices for Figure 2a thumbnails."""
    dm = json.loads((RES_70 / "holocadence_arch_demo_matrices.json").read_text(encoding="utf-8"))
    sym_mat = np.asarray(dm["sym_mat_16x24"], dtype=float)
    scalogram = np.asarray(dm["scalogram_22x28"], dtype=float)
    tmat = np.asarray(dm["tmat_8x8"], dtype=float)
    up_sym = np.kron(iso.stretch_percentiles(sym_mat, 1, 99), np.ones((14, 10)))[:220, :220]
    rgb_sym = iso.colorize_array(up_sym, ["#F2F8F5", "#6BB39B", C_INDIGO, "#062E24"])
    up_haar = np.kron(iso.stretch_percentiles(scalogram, 2, 98), np.ones((10, 8)))[:220, :220]
    rgb_haar = iso.colorize_array(up_haar, ["#FFFDF2", C_CREST, C_OCHRE, "#7C1D05"])
    up_trans = np.kron(iso.stretch_percentiles(np.log1p(tmat), 2, 98), np.ones((28, 28)))[:224, :224]
    rgb_trans = iso.colorize_array(up_trans, ["#F6FBE4", C_CREST, "#1E8E68", C_INDIGO])
    return rgb_sym, rgb_haar, rgb_trans


def _draw_compact_holocadence_arch_on_ax(ax_arch) -> None:
    """Draw compact native-vector HoloCadence-1D architecture directly onto ax_arch (451.28 × 282 pt)."""
    w_pt, h_pt = iso.A4_WIDTH_PT, 282.0
    ax_arch.set_xlim(0.0, w_pt)
    ax_arch.set_ylim(h_pt, 0.0)
    ax_arch.axis("off")

    # Attach lightweight IsoPlate drawing helpers directly onto ax_arch so 100% vector primitives run natively
    iso.INK = C_SLATE
    iso.GRAY = "#465E57"
    iso.PALETTES["C"] = {
        "name": "Mandarin-Forest-Crest V2 Warm Cream Triad",
        "accents": [C_INDIGO, C_OCHRE, "#0A7E5C", "#D94100"],
        "cube": [C_OCHRE, C_CREST, C_INDIGO],
        "enclosure": C_BG,
        "readout_bg": "#FFFDF8",
        "lowercase_tags": False,
    }
    iso.PASTEL_ZONES.update({
        "A": (_blend_hex(C_INDIGO, C_BG, 0.88), _blend_hex(C_INDIGO, "#FFFFFF", 0.48)),
        "B": (_blend_hex(C_INDIGO, C_BG, 0.89), _blend_hex(C_INDIGO, "#FFFFFF", 0.50)),
        "C": (_blend_hex(C_CREST, C_BG, 0.50), "#A3B818"),
        "D": (C_BG, _blend_hex(C_INDIGO, "#FFFFFF", 0.55)),
        "E": (_blend_hex(C_OCHRE, C_BG, 0.88), _blend_hex(C_OCHRE, "#FFFFFF", 0.46)),
    })

    p = iso.IsoPlate(height_pt=h_pt, width_pt=w_pt, palette="C", min_font_pt=7.2)
    plt.close(p.fig)  # close scratch canvas and redirect p.ax to our composite ax_arch!
    p.ax = ax_arch
    c0, c1, c2, c3 = p.c
    rgb_sym, rgb_haar, rgb_trans = _build_triad_arch_thumbnails()

    p.text(w_pt / 2.0, 9.5, "HoloCadence-1D: Content-Erased Symbolic-Spectral & Haar Wavelet Architecture", size=9.6, bold=True)

    # Top Band (Zones A & B: y = 18..126, h = 108)
    y_top, h_top = 18.0, 108.0
    p.zone("A", 14.0, y_top, 184.0, h_top, "Symbolic Skeleton Stream")
    p.tile(rgb_sym, 34.0, y_top + 49.0, 29.0)
    p.text(34.0, y_top + 71.5, "|Σ| = 48", size=7.3, bold=True)
    p.arrow([(50.0, y_top + 49.0), (59.5, y_top + 49.0)], lw=0.72)
    p.prism(61.0, y_top + 36.0, 15.0, 25.0, 5.5, c0, slices=3)
    p.text(69.5, y_top + 71.5, "S Tensor", size=7.2, color=iso.GRAY)
    p.arrow([(82.5, y_top + 49.0), (91.0, y_top + 49.0)], lw=0.72)
    p.funnel(92.0, y_top + 49.0, encoder=True, label="E1")
    p.arrow([(105.5, y_top + 49.0), (114.0, y_top + 49.0)], lw=0.72)
    p.chip(153.0, y_top + 31.0, 68.0, 13.0, "Open 1:5 Slot", c0, size=7.3, bold=True)
    p.chip(153.0, y_top + 49.0, 68.0, 13.0, "Trunk Mean", c2, size=7.3, bold=True)
    p.chip(153.0, y_top + 67.0, 68.0, 13.0, "Tail -ing Slot", c1, size=7.3, bold=True)
    p.box(20.0, y_top + 86.0, 172.0, 15.0, fill="#FFFDF8", edge=iso.mix(c0, iso.INK, 0.3), r=2.8, lw=0.6)
    p.text(106.0, y_top + 93.5, "100% Open-Stem Erasure (Topic-Blind)", size=7.3, bold=True)

    p.arrow([(194.0, y_top + 49.0), (208.0, y_top + 49.0)], lw=0.82)

    p.zone("B", 204.0, y_top, 239.0, h_top, "Orthogonal Dual-Subspace Readout")
    p.prism(212.0, y_top + 36.0, 14.0, 25.0, 5.5, c2, slices=2)
    p.text(219.5, y_top + 71.5, "H (M×36)", size=7.2, bold=True)
    p.arrow([(232.5, y_top + 49.0), (242.5, y_top + 49.0)], lw=0.72)
    p.cube(244.0, y_top + 42.0, w=12.0, h=14.0, d=5.5)
    p.text(250.5, y_top + 65.5, "g (64d)", size=7.2, bold=True)

    p.box(266.0, y_top + 22.0, 127.0, 80.0, fill="#FFFDF8", edge=iso.mix(c2, iso.INK, 0.35), r=4.0, lw=0.68)
    p.text(299.0, y_top + 31.5, "z_regime", size=8.6, bold=True)
    p.line([(326.0, y_top + 34.5), (333.5, y_top + 34.5)], color=iso.INK, lw=1.0, z=6.0)
    p.line([(329.8, y_top + 34.5), (329.8, y_top + 28.0)], color=iso.INK, lw=1.0, z=6.0)
    p.text(361.0, y_top + 31.5, "z_author", size=8.6, bold=True)
    p.chip(313.5, y_top + 48.5, 80.0, 13.5, "z_regime + Flux Φ", c1, size=7.3, bold=True)
    p.funnel(360.0, y_top + 48.5, encoder=False, label="D1")
    p.chip(313.5, y_top + 73.5, 80.0, 13.5, "z_author (W >= 50)", c2, size=7.3, bold=True)
    p.funnel(360.0, y_top + 73.5, encoder=False, label="D2")
    p.text(329.5, y_top + 93.0, "Fracture Δ_intra Coupling", size=7.2, italic=True, color=iso.GRAY)

    p.arrow([(374.5, y_top + 48.5), (398.0, y_top + 42.0)], lw=0.70)
    p.tile(rgb_haar, 418.5, y_top + 40.0, 28.0)
    p.text(418.5, y_top + 59.5, "Hybrid 99.2%", size=7.2, bold=True)

    p.arrow([(374.5, y_top + 73.5), (398.0, y_top + 81.0)], lw=0.70)
    p.tile(rgb_trans, 418.5, y_top + 82.0, 28.0)
    p.text(418.5, y_top + 101.5, "Lab 90.8%", size=7.2, bold=True)

    # Bottom 3 Columns inside Panel a (Zones C, D, E: y = 132..276, h = 144)
    yb, hb = 132.0, 144.0

    # Zone C: Coupled Loss & Split-Conformal FWER (Crest Yellow card!)
    p.zone("C", 14.0, yb, 136.0, hb, "Coupled Loss & FWER")
    p.box(20.0, yb + 22.0, 124.0, 29.0, fill="#FFFDF8", edge=iso.mix(c1, iso.INK, 0.3), r=3.5, lw=0.62)
    p.text(82.0, yb + 31.0, "L_CE + λ₁ L_SupCon", size=7.5, bold=True)
    p.text(82.0, yb + 43.0, "+ λ₂ ||W_reg W_auth^T||²", size=7.2, color=iso.GRAY)

    xs_c = np.linspace(23.0, 139.0, 50)
    un_c = (xs_c - 23.0) / 116.0
    yc_b = yb + 99.0
    p.line([(21.0, yc_b), (141.0, yc_b)], color=iso.LINE, lw=0.62)
    p.line(list(zip(xs_c, yc_b - 24.0 * np.exp(-((un_c - 0.28) ** 2) / 0.028))), color=c0, lw=1.25)
    p.line(list(zip(xs_c, yc_b - 21.0 * np.exp(-((un_c - 0.74) ** 2) / 0.032))), color=c3, lw=1.25)
    p.line([(89.0, yb + 66.0), (89.0, yc_b + 2.5)], color=iso.INK, lw=0.80, ls=(0, (2.5, 2.0)))
    p.text(52.0, yb + 63.0, "Human", size=7.2, bold=True, color=c0)
    p.text(118.0, yb + 63.0, "Hybrid", size=7.2, bold=True, color=c3)
    p.chip(82.0, yb + 117.0, 120.0, 14.5, "Conformal FWER <= 5%", c0, size=7.3, bold=True)
    p.text(82.0, yb + 134.5, "0.0000 Label-Flip Drift", size=7.2, italic=True, color=iso.GRAY)

    # Zone D: 1D Spectral-Wavelet Operators
    p.zone("D", 156.0, yb, 140.0, hb, "1D Spectral Operators")
    d_items = [
        ("skip", "Dilated TCN (d=1,2,4)", c0, yb + 34.0),
        ("wave", "1D rFFT Log-Spectrum", c2, yb + 68.0),
        ("attn", "Haar Flux max_u |ΔU|", c1, yb + 102.0),
    ]
    for gk, lbl, col, ry in d_items:
        p.box(162.0, ry - 12.0, 128.0, 24.0, fill="#FFFDF8", edge=iso.mix(col, iso.INK, 0.35), r=3.5, lw=0.62)
        p.glyph(gk, 174.0, ry, scale=0.76, color=col)
        p.text(186.5, ry, lbl, size=7.4, bold=True, ha="left")
    p.chip(226.0, yb + 129.0, 124.0, 14.5, "Bilinear Adjacent U_m*U_{m+1}", c2, size=7.2, bold=True)

    # Zone E: IG Attribution & Multi-Peak Haar Switch Localizer
    p.zone("E", 302.0, yb, 141.0, hb, "IG & Switch Localizer")
    p.chip(372.5, yb + 31.0, 124.0, 15.0, "32-Step 15-Ch Midpoint IG", c0, size=7.3, bold=True)
    p.chip(372.5, yb + 53.0, 124.0, 15.0, "Multi-Peak Haar + Grad NMS", c2, size=7.2, bold=True)
    p.arrow([(372.5, yb + 61.5), (372.5, yb + 70.5)], lw=0.75)
    p.box(309.5, yb + 72.0, 126.0, 44.0, fill="#FFFDF8", edge=iso.mix(c3, iso.INK, 0.25), r=4.0, lw=0.75)
    p.text(372.5, yb + 82.5, "3-Class Cadence Head", size=7.8, bold=True)
    p.text(372.5, yb + 94.5, "Stealth OOF: 0.9697", size=7.4, bold=True, color=c3)
    p.text(372.5, yb + 106.5, "arXiv PDF FPR: 2.08%", size=7.4, bold=True, color=c2)
    p.chip(372.5, yb + 129.0, 124.0, 14.5, "Nyquist Gate: W >= 50", c1, size=7.3, bold=True)


def build_figure_2() -> tuple[Path, Path]:
    """Consolidated Figure 2: Top [a: Compact HoloCadence-1D Architecture] + Bottom 2×2 [b: Scaling, c: Debiased IQR, d: IMRaD V-Trough, e: 20-Vigintile Curve]."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    deb = json.loads((RES_40 / "data_cleaning_and_debias_100k_audit.json").read_text(encoding="utf-8"))
    p7a = json.loads((RES_40 / "paper7a_100k_v28_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(WIDTH_IN, 198.0 / 25.4))

    # Top Band (Panel a): Compact Full-Width Vector HoloCadence-1D Architecture
    ax_arch = fig.add_axes([0.00, 0.495, 1.00, 0.492])
    _draw_compact_holocadence_arch_on_ax(ax_arch)

    # Bottom 2×2 Empirical Efficacy & Mechanism Grid (Panels b, c, d, e)
    ax_b = fig.add_axes([0.115, 0.285, 0.355, 0.162])
    ax_c = fig.add_axes([0.625, 0.285, 0.355, 0.162])
    ax_d = fig.add_axes([0.115, 0.052, 0.355, 0.162])
    ax_e = fig.add_axes([0.625, 0.052, 0.355, 0.162])

    for ax in (ax_b, ax_c, ax_d, ax_e):
        style_ax(ax, show_grid=True)

    # --- Panel b: Nine-Tier Logarithmic Scaling Law (10³ → 1.066×10⁶) [from original Fig. 1d] ---
    tiers_map = c1m["scaling_law_1k_to_1m"]["tiers"]
    alpha_info = c1m["scaling_law_1k_to_1m"]["power_law_fit"]
    t_ns, t_ses = [], []
    for tk in sorted(tiers_map, key=lambda s: int(s)):
        t_ns.append(float(tiers_map[tk]["total_corpus_scale_N"]))
        t_ses.append(float(tiers_map[tk]["within_fe_psi1_clustered_se_mean"]))
    xd = np.log10(np.asarray(t_ns))
    yd_se = np.log10(np.maximum(np.asarray(t_ses), 1e-6))
    alp = float(alpha_info["se_decay_exponent_alpha"])
    r2_s = float(alpha_info["log_log_r2"])
    coef = np.polyfit(xd, yd_se, 1)
    x_line = np.linspace(float(xd.min()), float(xd.max()), 50)
    ax_b.plot(x_line, np.polyval(coef, x_line), color=C_OCHRE, linestyle="--", linewidth=1.20, label=f"Fit N^(−{alp:.2f})")
    ax_b.plot(xd, yd_se, color=C_INDIGO, linestyle="none", marker="D", markersize=3.9, markerfacecolor=C_CREST, markeredgecolor=C_INDIGO, markeredgewidth=1.0, label="Empirical SE(N)")
    ylo_d, yhi_d = float(yd_se.min()), float(yd_se.max())
    sp_d = max(yhi_d - ylo_d, 0.4)
    ax_b.set_ylim(ylo_d - 0.14 * sp_d, yhi_d + 0.30 * sp_d)
    ax_b.set_title(f"Scaling 10³→10⁶ (α={alp:.2f}, R²={r2_s:.2f})", pad=4.2, fontweight="bold")
    ax_b.set_xlabel("Corpus scale log₁₀(N) (papers)")
    ax_b.set_ylabel("Clustered log₁₀(SE)")
    ax_b.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.22)

    # --- Panel c: Econometric Debiasing Persistence of 16-Sentence Local IQR Compression [from original Fig. 2a] ---
    eb = deb["econometric_debiasing_b1_to_b4"]
    g_f16 = eb["global_fulltext_raw_vs_journal_genre_fe_vs_reweighted"]["fixed16_iqr_median"]
    zl_f16 = eb["zero_lag_received_date_subcohort_sensitivity"]["overall_fixed16_iqr"]
    sl_f16 = eb["zero_lag_received_date_subcohort_sensitivity"]["slow_review_econ_soc_eco_subcohort"]
    c_labels = [
        "Raw Δ (76.7k)",
        "433-cell J×G FE",
        "181-stratum EBal",
        "Zero-lag (20.4k)",
        "Slow-rev. (6.9k)",
    ]
    c_vals = [
        float(g_f16["raw_unadjusted_delta"]),
        float(g_f16["within_journal_x_genre_fe_delta"]),
        float(g_f16["covariate_balanced_reweighted_delta"]),
        float(zl_f16["within_journal_x_genre_fe_delta"]),
        float(sl_f16["within_journal_x_genre_fe_delta"]),
    ]
    yc = np.arange(len(c_labels))
    ax_c.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    cols_c = [C_INDIGO] + [C_OCHRE] * 4
    ax_c.barh(yc, c_vals, height=0.54, color=cols_c, alpha=0.90, edgecolor=cols_c, linewidth=0.75)
    for yi, val in zip(yc, c_vals):
        ax_c.text(val - 0.035, yi, f"−{abs(val):.2f}", va="center", ha="right", fontsize=7.1, color=C_SLATE)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labels)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-1.28, 0.08)
    ax_c.set_ylim(len(c_labels) - 0.35, -0.65)
    ax_c.set_title("Debiased 16-sent IQR compression", pad=4.2, fontweight="bold")
    ax_c.set_xlabel("Post−Pre shift ΔIQR₁₆ (words)")

    # --- Panel d: Paired Complete IMRaD Sectional 1D V-Trough [from original Fig. 2c] ---
    sec_map = p7a["within_paper_sectional_1d_baseline"]
    fw_info = p7a["within_paper_friedman_and_wilcoxon"]
    roles = ["Abstract", "Introduction", "Methods", "Results", "Discussion", "Conclusion"]
    d_labs = ["Abs", "Intro", "Meth", "Res", "Disc", "Conc"]
    pre_sec = np.asarray([float(sec_map[r]["pre_llm_intrinsic_baseline_prob"]) for r in roles])
    post_sec = np.asarray([float(sec_map[r]["post_llm_prob"]) for r in roles])
    xd_sec = np.arange(len(d_labs))
    ax_d.fill_between(xd_sec, pre_sec, post_sec, color=C_RIBBON, alpha=RIBBON_ALPHA, linewidth=0)
    ax_d.plot(xd_sec, pre_sec, color=C_INDIGO, linewidth=1.35, marker="D", markersize=3.3, label="Pre-LLM (≤2022)")
    ax_d.plot(xd_sec, post_sec, color=C_OCHRE, linewidth=1.45, marker="o", markersize=3.4, label="Post-LLM (2023+)")
    ax_d.set_xticks(xd_sec)
    ax_d.set_xticklabels(d_labs)
    ax_d.set_ylim(0.24, 0.82)
    ax_d.set_yticks([0.3, 0.45, 0.6, 0.75])
    ax_d.set_title("IMRaD sectional 1D V-trough", pad=4.2, fontweight="bold")
    ax_d.set_xlabel("Canonical manuscript section")
    ax_d.set_ylabel("1D structural prob.")
    ax_d.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.18, labelspacing=0.20)
    n_imrad = int(fw_info["n_complete_pre_llm_imrad_papers"])
    chi2_v = float(fw_info["friedman_chi2_structural_prob"])
    ax_d.text(0.03, 0.05, f"Paired N={n_imrad:,}; χ²={chi2_v:,.1f}", transform=ax_d.transAxes, fontsize=7.0, color=C_SLATE)

    # --- Panel e: 20-Vigintile Normalized Manuscript Positional Trajectory [from original Fig. 2d] ---
    pos_map = p7a["positional_20_vigintile_curves_by_harmonized_genre"]
    pcts = np.arange(5, 105, 5, dtype=float)
    w_pre, w_post, curves_pre, curves_post = [], [], [], []
    for _, ginfo in sorted(pos_map.items()):
        w_pre.append(float(ginfo["n_pre"]))
        w_post.append(float(ginfo["n_post"]))
        curves_pre.append(np.asarray(ginfo["pre_curve_20bins"], dtype=float))
        curves_post.append(np.asarray(ginfo["post_curve_20bins"], dtype=float))
    w_pre_a = np.asarray(w_pre)[:, None]
    w_post_a = np.asarray(w_post)[:, None]
    c_pre_m = np.vstack(curves_pre)
    c_post_m = np.vstack(curves_post)
    mean_pre = (c_pre_m * w_pre_a).sum(axis=0) / w_pre_a.sum()
    mean_post = (c_post_m * w_post_a).sum(axis=0) / w_post_a.sum()
    sd_pre = np.sqrt(((c_pre_m - mean_pre) ** 2 * w_pre_a).sum(axis=0) / w_pre_a.sum())
    sd_post = np.sqrt(((c_post_m - mean_post) ** 2 * w_post_a).sum(axis=0) / w_post_a.sum())

    ax_e.fill_between(pcts, mean_pre, mean_post, color=C_RIBBON, alpha=0.26, linewidth=0)
    ax_e.fill_between(pcts, mean_pre - sd_pre, mean_pre + sd_pre, color=C_INDIGO, alpha=0.14, linewidth=0)
    ax_e.fill_between(pcts, mean_post - sd_post, mean_post + sd_post, color=C_OCHRE, alpha=0.15, linewidth=0)
    ax_e.plot(pcts, mean_pre, color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.4, markevery=2, label="Pre-LLM (68.5k)")
    ax_e.plot(pcts, mean_post, color=C_OCHRE, linewidth=1.45, marker="o", markersize=2.5, markevery=2, label="Post-LLM (25.2k)")
    ax_e.set_xlim(2, 103)
    ax_e.set_xticks([10, 30, 50, 70, 90])
    ax_e.set_xticklabels(["10%", "30%", "50%", "70%", "90%"])
    ax_e.set_ylim(0.25, 0.78)
    ax_e.set_yticks([0.3, 0.45, 0.6, 0.75])
    ax_e.set_title("20-vigintile positional trajectory", pad=4.2, fontweight="bold")
    ax_e.set_xlabel("Normalized manuscript position")
    ax_e.set_ylabel("1D structural prob.")
    ax_e.legend(loc="upper left", frameon=False, handlelength=1.2, borderaxespad=0.18, labelspacing=0.20)

    # Bold lowercase lattice-aligned panel tags (a; b, c; d, e)
    for tag, xf, yf in [
        ("a", 0.010, 0.988),
        ("b", 0.012, 0.474),
        ("c", 0.506, 0.474),
        ("d", 0.012, 0.240),
        ("e", 0.506, 0.240),
    ]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_SLATE)

    return save_fig_pair(fig, "Figure_2")


def main() -> None:
    # Remove retired standalone Figure_3..Figure_6 from main output folders so only Figure_1 and Figure_2 remain
    for old_stem in ("Figure_3", "Figure_4", "Figure_5", "Figure_6"):
        for d, ext in ((FIG_PDF_DIR, ".pdf"), (FIG_PNG_DIR, ".png")):
            fp = d / f"{old_stem}{ext}"
            if fp.exists():
                fp.unlink()

    f1 = build_figure_1()
    f2 = build_figure_2()
    print("COMPILED_CONSOLIDATED_MAIN_FIGURES:", [f1[0].name, f2[0].name])


if __name__ == "__main__":
    main()
