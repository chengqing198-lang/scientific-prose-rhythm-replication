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
SKILL_ARCH = Path(r"REPO_ROOT")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SKILL_ARCH))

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
    C_STEEL_EDGE,
    C_STEEL_FILL,
    FIG_PDF_DIR,
    FIG_PNG_DIR,
    RES_40,
    RES_70,
    RIBBON_ALPHA,
    WIDTH_IN,
    configure_rc,
    save_fig_pair,
    style_ax,
)
import isometric_primitives as iso  # noqa: E402

sys.path.insert(0, str(RES_70))
from run_f1_f2_holocadence_pilot import (  # noqa: E402
    encode_document_lexblind,
    scrub_buzzwords_preserve_syntax,
    split_clean_sentences,
)


def _blend_hex(c_a: str, c_b: str, t: float) -> str:
    ra = np.asarray(to_rgb(c_a), dtype=float)
    rb = np.asarray(to_rgb(c_b), dtype=float)
    return to_hex((1.0 - t) * ra + t * rb)


def compute_precision_weighted_derivatives(c1m: dict) -> dict[str, np.ndarray]:
    """Compute inverse-variance precision-weighted local linear state & first-order time derivative
    (ψ₁(t), dψ₁/dt, dP_1D/dt) across 1900–2026 respecting the 2023 regime boundary."""
    ann = c1m["manifold_geometry_1900_2026"]["annual_series_1900_2026"]
    yrs = np.asarray([int(k) for k in sorted(ann, key=int)], dtype=float)
    psi = np.asarray([float(ann[str(int(y))]["psi_1_within_journal_fe_mean"]) for y in yrs], dtype=float)
    se = np.asarray([float(ann[str(int(y))]["psi_1_within_journal_fe_se"]) for y in yrs], dtype=float)
    p1d = np.asarray([float(ann[str(int(y))]["neural_structural_prob_mean"]) for y in yrs], dtype=float)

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


def build_figure_1() -> tuple[Path, Path]:
    """Consolidated Figure 1: Top Row [a: dψ₁/dt, b: 7-Shock ITS β₃, c: Phase-Space Escape] + Bottom [d: 5,000-yr Media]."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    deriv = compute_precision_weighted_derivatives(c1m)
    tx = deriv["t"]
    psi_s = deriv["psi_hat"]
    dpsi = deriv["dpsi_dt"]
    dse = deriv["dpsi_se"]
    dp1d = deriv["dp1d_dt"]

    fig = plt.figure(figsize=(WIDTH_IN, 140.0 / 25.4))
    # Top 3-panel row (a, b, c) with generous inter-panel y-label clearances + Bottom full-width panel (d)
    ax_a = fig.add_axes([0.088, 0.562, 0.242, 0.360])
    ax_b = fig.add_axes([0.448, 0.562, 0.212, 0.360])
    ax_c = fig.add_axes([0.756, 0.562, 0.224, 0.360])
    ax_d = fig.add_axes([0.032, 0.042, 0.948, 0.415])

    style_ax(ax_a, show_grid=True)
    style_ax(ax_b, show_grid=True)
    style_ax(ax_c, show_grid=True)
    style_ax(ax_d, show_grid=False)

    # --- Panel a: 126-yr First-Order Time Derivative dψ₁/dt & dP/dt (1900–2026) ---
    pre_i = tx <= 2022.0
    hist_sd = float(np.std(dpsi[pre_i], ddof=1))
    ax_a.axhspan(-2.0 * hist_sd, 2.0 * hist_sd, color=C_BAND, alpha=BAND_ALPHA, linewidth=0)
    ax_a.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.70)
    for ev_yr in (1946, 1979, 1992, 2007, 2017):
        ax_a.axvline(ev_yr, color=C_MUTED, linestyle=":", linewidth=0.60, alpha=0.65)
    ax_a.axvline(2023, color=C_OCHRE, linestyle="--", linewidth=0.85)

    ax_a.fill_between(tx[pre_i], dpsi[pre_i] - 1.96 * dse[pre_i], dpsi[pre_i] + 1.96 * dse[pre_i], color=C_INDIGO, alpha=0.16, linewidth=0)
    h_p1_pre, = ax_a.plot(tx[pre_i], dpsi[pre_i], color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.3, markevery=2, label="1900–22 dψ₁/dt")
    h_1d_pre, = ax_a.plot(tx[pre_i], dp1d[pre_i], color=C_SLATE, linewidth=1.00, linestyle="--", label="1900–22 dP/dt")

    join_i = (~pre_i) | (tx == 2022.0)
    ax_a.fill_between(tx[~pre_i], dpsi[~pre_i] - 1.96 * dse[~pre_i], dpsi[~pre_i] + 1.96 * dse[~pre_i], color=C_OCHRE, alpha=0.20, linewidth=0)
    h_p1_post, = ax_a.plot(tx[join_i], dpsi[join_i], color=C_OCHRE, linewidth=1.55, marker="D", markersize=3.1, label="2023–26 jump")
    ax_a.plot(tx[join_i], dp1d[join_i], color=C_OCHRE, linewidth=1.10, linestyle="--")

    ax_a.text(1956, 2.0 * hist_sd + 0.0022, "1900–22 ±2σ", fontsize=7.0, ha="center", va="bottom", color=C_INDIGO, bbox={"facecolor": C_BG, "edgecolor": "none", "pad": 0.3})
    ax_a.text(2017.5, 0.049, "+0.050/yr\n(p=3e−10)", fontsize=7.0, ha="right", va="center", color=C_OCHRE, fontweight="bold", bbox={"facecolor": C_BG, "edgecolor": "none", "pad": 0.3})
    ax_a.set_xlim(1898, 2029)
    ax_a.set_xticks([1910, 1950, 1990, 2025])
    ax_a.set_ylim(-0.018, 0.068)
    ax_a.set_yticks([-0.01, 0.00, 0.02, 0.04, 0.06])
    ax_a.set_title("First-order velocity dψ₁/dt", pad=4.5, fontweight="bold")
    ax_a.set_xlabel("Publication year")
    ax_a.set_ylabel("Velocity dψ₁/dt (SD/yr)")
    ax_a.legend(handles=[h_p1_pre, h_1d_pre, h_p1_post], loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.18, labelspacing=0.22)

    # --- Panel b: 7 Historical Event-Studies on First-Order Derivative Break β₃ ---
    ev_map = c1m["quasi_causal_7_historical_events"]
    ev_order = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "1946 WWII"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "1979 IMRaD"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "1992 LaTeX"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "2007 OA/SCI"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "2017 Wave-1"),
        ("E6_2020_COVID19_EmergencyFastTrack_Placebo", "2020 COVID"),
        ("E7_2023_Wave2_Generative_LLM_Discontinuity", "2023 Gen-LLM"),
    ]
    ev_labels, b3_psi, ci3_psi, b3_p1d, ci3_p1d = [], [], [], [], []
    for ek, elab in ev_order:
        its = ev_map[ek]["within_journal_genre_modality_its"]
        ev_labels.append(elab)
        b3_psi.append(float(its["psi_1"]["slope_kink_beta3_per_yr"]))
        ci3_psi.append(1.96 * float(its["psi_1"]["slope_kink_se"]))
        b3_p1d.append(float(its["neural_structural_prob"]["slope_kink_beta3_per_yr"]))
        ci3_p1d.append(1.96 * float(its["neural_structural_prob"]["slope_kink_se"]))

    y_pos = np.arange(len(ev_labels))
    ax_b.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for yp, bp, cp, bn, cn, lb in zip(y_pos, b3_psi, ci3_psi, b3_p1d, ci3_p1d, ev_labels):
        is_llm = "2023" in lb
        c_psi = C_OCHRE if is_llm else C_INDIGO
        c_p1d = C_OCHRE if is_llm else C_STEEL_EDGE
        ax_b.errorbar(bp, yp - 0.14, xerr=cp, fmt="D", color=c_psi, markersize=3.3, elinewidth=1.00, capsize=1.6, capthick=0.75)
        ax_b.errorbar(bn, yp + 0.14, xerr=cn, fmt="o", color=c_p1d, markerfacecolor=C_STEEL_FILL if not is_llm else C_OCHRE, markersize=3.1, elinewidth=0.95, capsize=1.5, capthick=0.75)
    h_eb1, = ax_b.plot([], [], marker="D", linestyle="none", color=C_INDIGO, markersize=3.3, label="dψ₁/dt")
    h_eb2, = ax_b.plot([], [], marker="o", linestyle="none", color=C_STEEL_EDGE, markerfacecolor=C_STEEL_FILL, markersize=3.1, label="dP/dt")
    h_eb3, = ax_b.plot([], [], marker="D", linestyle="none", color=C_OCHRE, markersize=3.3, label="2023")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(ev_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.048, 0.082)
    ax_b.set_xticks([-0.04, 0.00, 0.04, 0.08])
    ax_b.set_ylim(len(ev_labels) - 0.35, -1.55)
    ax_b.set_title("ITS velocity breaks (β₃)", pad=4.5, fontweight="bold")
    ax_b.set_xlabel("Slope break Δ(dψ₁/dt) (yr⁻¹)")
    ax_b.legend(handles=[h_eb1, h_eb2, h_eb3], loc="upper right", ncol=3, frameon=False, handlelength=0.65, columnspacing=0.35, borderaxespad=0.12)

    # --- Panel c: 2D Phase-Space Attractor Escape (ψ₁(t), dψ₁/dt) [from original Fig. 6a top-right] ---
    pre_d = tx <= 2022.0
    join_d = (~pre_d) | (tx == 2022.0)
    ax_c.axhline(0.0, color=C_MUTED, linestyle=":", linewidth=0.50)
    ax_c.axvline(0.0, color=C_MUTED, linestyle=":", linewidth=0.50)
    cx_h = float(np.mean(psi_s[pre_d]))
    cy_h = float(np.mean(dpsi[pre_d]))
    wx_h = 4.6 * float(np.std(psi_s[pre_d], ddof=1))
    wy_h = 4.6 * float(np.std(dpsi[pre_d], ddof=1))
    ell = Ellipse((cx_h, cy_h), width=wx_h, height=wy_h, facecolor=C_BAND, alpha=BAND_ALPHA, edgecolor=C_INDIGO, linewidth=0.80, linestyle="--")
    ax_c.add_patch(ell)
    ax_c.plot(psi_s[pre_d], dpsi[pre_d], color=C_INDIGO, linewidth=1.10, marker="o", markersize=2.5, label="1900–22 basin")
    ax_c.plot(psi_s[join_d], dpsi[join_d], color=C_OCHRE, linewidth=1.55, marker="D", markersize=3.5, label="2023–26 escape")
    ax_c.text(cx_h, -0.0132, "1900–22 orbit", fontsize=7.0, ha="center", color=C_INDIGO, bbox={"facecolor": C_BG, "edgecolor": "none", "pad": 0.3})
    ax_c.text(psi_s[-2] - 0.005, dpsi[-2] + 0.0048, "2025–26", fontsize=7.0, ha="center", color=C_OCHRE, fontweight="bold")
    ax_c.set_xlim(-0.11, 0.13)
    ax_c.set_ylim(-0.016, 0.064)
    ax_c.set_xticks([-0.08, 0.00, 0.08])
    ax_c.set_yticks([-0.01, 0.00, 0.02, 0.04, 0.06])
    ax_c.set_title("Phase-space escape (ψ₁, dψ₁/dt)", pad=4.5, fontweight="bold")
    ax_c.set_xlabel("Within-journal state ψ₁ (SD)")
    ax_c.set_ylabel("Velocity dψ₁/dt (SD/yr)")
    ax_c.legend(loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.18, labelspacing=0.22)

    # --- Panel d: 5,000-Year Continuum of Recording Media, Scientific Lingua Francas & 7 Audited Shifts ---
    ax_d.set_xlim(0, 100)
    ax_d.set_ylim(0, 100)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_title("Civilizational recording media, scientific lingua francas & audited 1900–2026 regime shifts", pad=5.0, fontweight="bold")

    def draw_chip(x0: float, y0: float, w: float, h: float, text: str, highlight: bool = False) -> None:
        if highlight:
            ec = C_CHIP_HI_EDGE or C_INDIGO
            fc = C_CHIP_HI_BG or C_CREST
            tc = C_CHIP_HI_TEXT or C_INDIGO
            lw = 1.05
        else:
            ec = C_INDIGO
            fc = _blend_hex(C_INDIGO, C_BG, 0.89)
            tc = C_INDIGO
            lw = 0.75
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_d.add_patch(box)
        ax_d.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.2, fontweight="bold" if highlight else "normal", color=tc)

    ax_d.text(1.2, 83.0, "Media", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_SLATE)
    media = ["Murals", "Carving", "Clay Tablets", "Bamboo Slips", "Papermaking", "Print & TeX", "Gen-LLMs"]
    x_start, w_m, gap_m = 10.5, 11.4, 1.25
    for idx, m_txt in enumerate(media):
        xi = x_start + idx * (w_m + gap_m)
        draw_chip(xi, 75.0, w_m, 16.0, m_txt, highlight=(idx == 6))
        if idx < len(media) - 1:
            ax_d.plot([xi + w_m + 0.18, xi + w_m + gap_m - 0.18], [83.0, 83.0], color=C_SLATE, linewidth=0.95)

    ax_d.text(1.2, 55.0, "Lingua", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_SLATE)
    linguas = ["Greek", "Latin", "Arabic", "French/German", "Global English", "Multilingual\nEra"]
    w_l, gap_l = 13.45, 1.38
    for idx, l_txt in enumerate(linguas):
        xi = x_start + idx * (w_l + gap_l)
        draw_chip(xi, 47.0, w_l, 16.0, l_txt, highlight=(idx == 5))
        if idx < len(linguas) - 1:
            ax_d.plot([xi + w_l + 0.18, xi + w_l + gap_l - 0.18], [55.0, 55.0], color=C_SLATE, linewidth=0.95)

    ax_d.plot([76.5, 11.5], [46.2, 42.2], color=C_INDIGO, linestyle="--", linewidth=0.95, alpha=0.80)
    ax_d.plot([11.5, 11.5], [42.2, 31.5], color=C_INDIGO, linestyle="--", linewidth=0.95, alpha=0.80)
    ax_d.plot([98.0, 98.0], [46.2, 31.5], color=C_OCHRE, linestyle="--", linewidth=1.00)
    ax_d.text(54.5, 36.2, "Zoom: 126-yr audited scientific corpus (N = 1,065,777; 12,833 journals)", ha="center", va="center", fontsize=7.2, color=C_SLATE)

    ax_d.text(1.2, 18.0, "Shifts", ha="left", va="center", fontsize=7.4, fontweight="bold", color=C_SLATE)
    ax_d.plot([12.5, 96.5], [27.5, 27.5], color=C_INDIGO, linewidth=1.05, zorder=2)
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
        ax_d.plot([cx], [27.5], marker="D", markersize=4.2 if hi else 3.4, color=C_OCHRE if hi else C_INDIGO, zorder=4)
        draw_chip(xi, 4.5, w_m, 18.5, f"{e_top}\n{e_bot}", highlight=hi)

    # Exact lattice-aligned bold lowercase panel tags (a, b, c on top row; d on bottom row)
    for tag, xf, yf in [("a", 0.012, 0.972), ("b", 0.352, 0.972), ("c", 0.678, 0.972), ("d", 0.012, 0.498)]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_SLATE)

    return save_fig_pair(fig, "Figure_1")


def _build_triad_arch_thumbnails() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build >= 220×220 px (> 380 DPI) authentic corpus thumbnails in the (#005C47, #FD550A, #E0F354) triad."""
    corpus = json.loads((RES_70 / "real_4task_pilot_corpus.json").read_text(encoding="utf-8"))
    first_lab = sorted(corpus["author_corpora"].keys())[0]
    hum_txt = (corpus["human_pool_g2"] or corpus["g4_human"] or corpus["author_corpora"][first_lab]["papers"])[0]
    first_fam = sorted(corpus["llm_by_family"].keys())[0]
    llm_txt = scrub_buzzwords_preserve_syntax((corpus["llm_by_family"][first_fam] or corpus["g4_llm"])[0])

    hs = split_clean_sentences(hum_txt)
    ls = split_clean_sentences(llm_txt)
    sym_mat, scals, _, _ = encode_document_lexblind(" ".join(hs[:6] + ls[:6]))

    up_sym = np.kron(iso.stretch_percentiles(sym_mat[:16, :24].astype(float), 1, 99), np.ones((14, 10)))[:220, :220]
    rgb_sym = iso.colorize_array(up_sym, ["#F2F8F5", "#6BB39B", C_INDIGO, "#062E24"])

    sig = scals[:12, 0]
    scales = np.linspace(1.0, 5.0, 22)
    pos = np.linspace(0, 11, 28)
    scalogram = np.zeros((22, 28), dtype=float)
    for si, sc_v in enumerate(scales):
        for pi, pv in enumerate(pos):
            left_m = np.mean(sig[max(0, int(pv - sc_v)) : max(1, int(pv) + 1)])
            right_m = np.mean(sig[min(11, int(pv) + 1) : min(12, int(pv + sc_v) + 2)])
            scalogram[si, pi] = abs(right_m - left_m) + 0.18 * np.exp(-((pv - 5.5) ** 2) / (0.6 + 0.25 * sc_v))
    up_haar = np.kron(iso.stretch_percentiles(scalogram, 2, 98), np.ones((10, 8)))[:220, :220]
    rgb_haar = iso.colorize_array(up_haar, ["#FFFDF2", C_CREST, C_OCHRE, "#7C1D05"])

    lab_sents = [s for p in corpus["author_corpora"][first_lab]["papers"][:5] for s in split_clean_sentences(p)]
    sm_l, _, _, _ = encode_document_lexblind(" ".join(lab_sents[:20]))
    tmat = np.zeros((8, 8), dtype=float)
    for row in sm_l:
        valid = [min(7, max(0, (int(v) - 1) // 6)) for v in row if v > 0]
        for a, b in zip(valid[:-1], valid[1:]):
            tmat[a, b] += 1.0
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
