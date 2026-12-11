"""Reproduce Supplementary Figures S7 and S8 from century_1m_bow_perplexity_vs_manifold_summary.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Locked Science-V2 Warm-Cream Poster Triad (#FCF7EE x #005C47 x #FD550A x #E0F354)
C_FOREST = "#005C47"      # Forest Green (Bag-of-Words / commercial lexical gate)
C_MANDARIN = "#FD550A"    # Mandarin Orange (1D Structural Manifold hero / post-2022 singularity)
C_CREST = "#E0F354"       # Crest Yellow (stationary ±2sigma band / marker fills)
C_OLIVE = "#4D7C0F"       # Printable dark lime-olive (Word/Subword Perplexity 3rd series line)
C_INK = "#0B332A"         # Deep Forest Ink (4-side analytical spines & typography)
C_MUTED = "#63786F"       # Muted sage-slate (event guide lines)
C_BG = "#FCF7EE"          # Warm poster-cream axis interior
C_GRID = "#EAE2D3"        # Warm linen analytical grid

WIDTH_MM = 159.20
WIDTH_IN = WIDTH_MM / 25.4


def configure_en_rc() -> None:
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
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.72,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    })


def configure_cn_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Noto Serif SC", "STZhongsong", "SimSun", "Times New Roman"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "font.size": 8.3,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.80,
        "xtick.major.width": 0.70,
        "ytick.major.width": 0.70,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
    })


def style_ax(ax, show_grid: bool = True, lw: float = 0.72) -> None:
    ax.set_facecolor(C_BG)
    if show_grid:
        ax.grid(True, linestyle="-", linewidth=0.45, color=C_GRID)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)
        sp.set_color(C_INK)


def save_pair(fig, out_dir: Path, stem: str, dpi: int = 600) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", facecolor="#FFFFFF", metadata={"Title": stem, "Creator": "Matplotlib"})
    fig.savefig(png_p, format="png", dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    return pdf_p, png_p


def _extract_smooth_century_trajectory(rep: dict, mean_col: str, se_col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use 5-year lustrums for 1900-2015 + annual resolution for 2018-2026 so 126-yr curves are crisp and uncrowded."""
    lus = rep["five_year_lustrum_series_1900_2025"]
    ann = rep["annual_series_1900_2026"]
    xs, ys, ses = [], [], []
    for k in sorted(lus, key=int):
        yr = int(k)
        if yr <= 2015 and lus[k].get(mean_col) is not None:
            xs.append(yr + 2.0)
            ys.append(float(lus[k][mean_col]))
            ses.append(float(lus[k][se_col] or 0.0))
    for y in range(2018, 2027):
        yk = str(y)
        if yk in ann and ann[yk].get(mean_col) is not None:
            xs.append(float(y))
            ys.append(float(ann[yk][mean_col]))
            ses.append(float(ann[yk][se_col] or 0.0))
    return np.asarray(xs), np.asarray(ys), np.asarray(ses)


# ---------------- PLATE 1 (ENGLISH SCIENCE SI): 159.20 mm 2x2 BoW & PERPLEXITY VS 1D MANIFOLD ----------------
def build_en_fig_s7(rep: dict, pdf_dir: Path, png_dir: Path) -> tuple[Path, Path]:
    configure_en_rc()
    fig = plt.figure(figsize=(WIDTH_IN, 140.0 / 25.4))

    ax_a = fig.add_axes([0.095, 0.568, 0.378, 0.372])
    ax_b = fig.add_axes([0.588, 0.568, 0.384, 0.372])
    ax_c = fig.add_axes([0.135, 0.088, 0.338, 0.375])
    ax_d = fig.add_axes([0.588, 0.088, 0.384, 0.375])
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax, show_grid=True, lw=0.70)

    # Panel a: 126-yr Within-Journal Standardized Level Trajectories (1900-2026)
    x_p, y_p, se_p = _extract_smooth_century_trajectory(rep, "psi_1_sd_fe_mean", "psi_1_sd_fe_se")
    x_b, y_b, se_b = _extract_smooth_century_trajectory(rep, "bow_aigc_total_sd_fe_mean", "bow_aigc_total_sd_fe_se")
    x_w, y_w, se_w = _extract_smooth_century_trajectory(rep, "word_predictability_sd_fe_mean", "word_predictability_sd_fe_se")

    ax_a.axhline(0.0, color=C_INK, linewidth=0.65)
    for ev_y in (1946, 1979, 1992, 2007, 2017, 2020):
        ax_a.axvline(ev_y, color=C_MUTED, linestyle=":", linewidth=0.55, alpha=0.65)
    ax_a.axvline(2023, color=C_MANDARIN, linestyle="--", linewidth=0.85)

    ax_a.fill_between(x_b, y_b - 1.96 * se_b, y_b + 1.96 * se_b, color=C_FOREST, alpha=0.14, linewidth=0)
    ax_a.fill_between(x_w, y_w - 1.96 * se_w, y_w + 1.96 * se_w, color=C_OLIVE, alpha=0.13, linewidth=0)
    ax_a.fill_between(x_p, y_p - 1.96 * se_p, y_p + 1.96 * se_p, color=C_MANDARIN, alpha=0.18, linewidth=0)

    hb, = ax_a.plot(x_b, y_b, color=C_FOREST, linestyle="--", linewidth=1.20, marker="o", markersize=2.3, markevery=2, label="AIGC word-bag Z")
    hw, = ax_a.plot(x_w, y_w, color=C_OLIVE, linestyle="-.", linewidth=1.15, marker="^", markersize=2.5, markerfacecolor=C_CREST, markeredgecolor=C_FOREST, markevery=2, label="−log₂ Word PPL Z")
    hp, = ax_a.plot(x_p, y_p, color=C_MANDARIN, linestyle="-", linewidth=1.45, marker="D", markersize=2.6, markevery=2, label="1D manifold ψ₁ Z")

    ylo_a = min(float(np.min(y_p)), float(np.min(y_b)), float(np.min(y_w)), -0.25) - 0.10
    yhi_a = max(float(np.max(y_p)), float(np.max(y_b)), float(np.max(y_w)), 0.35) + 0.16
    ax_a.set_xlim(1898, 2028)
    ax_a.set_xticks([1910, 1950, 1990, 2025])
    ax_a.set_ylim(ylo_a, yhi_a)
    ax_a.set_title("126-yr within-journal trajectories (N=1.06M)", pad=4.2, fontweight="bold")
    ax_a.set_xlabel("Publication year (1900–2026)")
    ax_a.set_ylabel("Within-journal level (SD)")
    ax_a.legend(handles=[hp, hb, hw], loc="upper left", frameon=False, handlelength=1.2, labelspacing=0.20, borderaxespad=0.18)

    # Panel b: 126-yr First-Order Rate of Change dZ/dt (SD/yr)
    der = rep["first_order_velocity_derivatives_1900_2026"]
    tx = np.asarray(der["psi_1_sd"]["grid_t"], dtype=float)
    dp = np.asarray(der["psi_1_sd"]["velocity_dZ_dt"], dtype=float)
    db = np.asarray(der["bow_aigc_total_sd"]["velocity_dZ_dt"], dtype=float)
    dw = np.asarray(der["word_predictability_sd"]["velocity_dZ_dt"], dtype=float)
    sd_pre_p = float(der["psi_1_sd"]["pre_2022_velocity_sd"])

    ax_b.axhspan(-2.0 * sd_pre_p, 2.0 * sd_pre_p, color=C_CREST, alpha=0.45, linewidth=0)
    ax_b.axhline(0.0, color=C_INK, linewidth=0.65)
    for ev_y in (1946, 1979, 1992, 2007, 2017, 2020):
        ax_b.axvline(ev_y, color=C_MUTED, linestyle=":", linewidth=0.55, alpha=0.65)
    ax_b.axvline(2023, color=C_MANDARIN, linestyle="--", linewidth=0.85)

    hb_v, = ax_b.plot(tx, db, color=C_FOREST, linestyle="--", linewidth=1.20, marker="o", markersize=2.2, markevery=2, label="d(Word-bag)/dt")
    hw_v, = ax_b.plot(tx, dw, color=C_OLIVE, linestyle="-.", linewidth=1.15, marker="^", markersize=2.4, markerfacecolor=C_CREST, markeredgecolor=C_FOREST, markevery=2, label="d(−log₂ PPL)/dt")
    hp_v, = ax_b.plot(tx, dp, color=C_MANDARIN, linestyle="-", linewidth=1.45, marker="D", markersize=2.5, markevery=2, label="dψ₁/dt (1D)")

    ylo_b = min(float(np.min(dp)), float(np.min(db)), float(np.min(dw)), -0.03) - 0.015
    yhi_b = max(float(np.max(dp)), float(np.max(db)), float(np.max(dw)), 0.05) + 0.025
    ax_b.set_xlim(1898, 2028)
    ax_b.set_xticks([1910, 1950, 1990, 2025])
    ax_b.set_ylim(ylo_b, yhi_b)
    ax_b.set_title("First-order change rate dZ/dt (1900–2026)", pad=4.2, fontweight="bold")
    ax_b.set_xlabel("Publication year (1900–2026)")
    ax_b.set_ylabel("Change rate dZ/dt (SD/yr)")
    ax_b.legend(handles=[hp_v, hb_v, hw_v], loc="upper left", frameon=False, handlelength=1.2, labelspacing=0.20, borderaxespad=0.18)

    # Panel c: 7 Historical Events ITS Post-Event Rate-of-Change Break beta_3 (SD/yr)
    ev_map = rep["quasi_causal_7_historical_events"]
    ev_order = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "1946 WWII"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "1979 IMRaD"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "1992 LaTeX"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "2007 OA/SCI"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "2017 Wave-1"),
        ("E6_2020_COVID19_EmergencyFastTrack_Placebo", "2020 COVID"),
        ("E7_2023_Wave2_Generative_LLM_Discontinuity", "2023 Gen-LLM"),
    ]
    yp = np.arange(len(ev_order))
    ax_c.axvline(0.0, color=C_INK, linewidth=0.72)

    all_vals_c = []
    for yi, (ek, _) in enumerate(ev_order):
        its = ev_map[ek]["within_journal_genre_modality_its"]
        for off, key, col, fmt, mfc in [
            (-0.22, "psi_1_sd", C_MANDARIN, "D", C_MANDARIN),
            (0.00, "bow_aigc_total_sd", C_FOREST, "o", C_FOREST),
            (0.22, "word_predictability_sd", C_FOREST, "^", C_CREST),
        ]:
            if key in its:
                b3 = float(its[key]["slope_kink_beta3_per_yr"])
                ci = 1.96 * float(its[key]["slope_kink_se"])
                all_vals_c.extend([b3 - ci, b3 + ci])
                ax_c.errorbar(b3, yi + off, xerr=ci, fmt=fmt, color=col, markerfacecolor=mfc, markersize=2.9, elinewidth=0.90, capsize=1.4, capthick=0.70)

    hc1, = ax_c.plot([], [], marker="D", linestyle="none", color=C_MANDARIN, markersize=3.0, label="ψ₁")
    hc2, = ax_c.plot([], [], marker="o", linestyle="none", color=C_FOREST, markersize=3.0, label="BoW")
    hc3, = ax_c.plot([], [], marker="^", linestyle="none", color=C_FOREST, markerfacecolor=C_CREST, markersize=3.2, label="−logPPL")
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([lb for _, lb in ev_order])
    ax_c.invert_yaxis()
    xmin_c = min(all_vals_c + [-0.05]) * 1.15
    xmax_c = max(all_vals_c + [0.06]) * 1.18
    ax_c.set_xlim(xmin_c, xmax_c)
    ax_c.set_ylim(len(ev_order) - 0.35, -1.35)
    ax_c.set_title("7-shock ITS rate break β₃ (SD/yr)", pad=4.2, fontweight="bold")
    ax_c.set_xlabel("Post-shock slope kink β₃ (SD/yr)")
    ax_c.legend(handles=[hc1, hc2, hc3], loc="upper right", ncol=3, frameon=False, handlelength=0.6, columnspacing=0.4, borderaxespad=0.12)

    # Panel d: Post-2022 Sub-Period Split (2023-24 Initial Shock vs 2025-26 Lexical Evasion Era)
    sub = rep["post_2022_evasion_subperiod_split"]
    d_items = [
        ("psi_1_sd", "1D manifold ψ₁", C_MANDARIN),
        ("bow_rlhf_sd", "RLHF buzzword bag", C_FOREST),
        ("bow_aigc_total_sd", "2-tier AIGC word-bag", C_FOREST),
        ("word_predictability_sd", "−log₂ Word PPL", C_OLIVE),
        ("char4_predictability_sd", "−log₂ Subword PPL", C_OLIVE),
    ]
    x_pos = np.arange(len(d_items))
    w_bar = 0.34
    v_23 = [float(sub[k]["jump_2023_2024_vs_2018_2022_sd"]) for k, _, _ in d_items]
    s_23 = [1.96 * float(sub[k]["jump_2023_2024_se"]) for k, _, _ in d_items]
    v_25 = [float(sub[k]["jump_2025_2026_vs_2018_2022_sd"]) for k, _, _ in d_items]
    s_25 = [1.96 * float(sub[k]["jump_2025_2026_se"]) for k, _, _ in d_items]

    ax_d.axhline(0.0, color=C_INK, linewidth=0.68)
    b1 = ax_d.bar(x_pos - w_bar / 2, v_23, width=w_bar, color=C_CREST, edgecolor=C_FOREST, linewidth=0.75, yerr=s_23, capsize=1.6, error_kw={"elinewidth": 0.8, "ecolor": C_INK}, label="2023–24 vs 2018–22")
    b2 = ax_d.bar(x_pos + w_bar / 2, v_25, width=w_bar, color=C_MANDARIN, edgecolor=C_INK, linewidth=0.70, yerr=s_25, capsize=1.6, error_kw={"elinewidth": 0.8, "ecolor": C_INK}, label="2025–26 vs 2018–22")

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(["1D ψ₁", "RLHF\nBoW", "Total\nBoW", "Word\n−logPPL", "Char4\n−logPPL"])
    all_d = v_23 + v_25
    ax_d.set_ylim(min(0.0, min(all_d) - 0.12), max(all_d) * 1.28 + 0.08)
    ax_d.set_title("Post-LLM lexical evasion vs. 1D persistence", pad=4.2, fontweight="bold")
    ax_d.set_ylabel("Within-journal shift vs. 2018–22 (SD)")
    ax_d.legend(handles=[b1, b2], loc="upper right", frameon=False, handlelength=1.1, labelspacing=0.20, borderaxespad=0.15)

    for tag, xf, yf in [("a", 0.014, 0.976), ("b", 0.514, 0.976), ("c", 0.014, 0.486), ("d", 0.514, 0.486)]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_INK)

    return save_pair_dual(fig, pdf_dir, png_dir, "Figure_S7", dpi=600)


# ---------------- PLATE 2 (ENGLISH SCIENCE SI): 159.20 mm 12 PRE-LLM DECADES COMMERCIAL FPR ----------------
def build_en_fig_s8(rep: dict, pdf_dir: Path, png_dir: Path) -> tuple[Path, Path]:
    configure_en_rc()
    fig = plt.figure(figsize=(WIDTH_IN, 118.0 / 25.4))

    ax_a = fig.add_axes([0.095, 0.555, 0.875, 0.375])
    ax_b = fig.add_axes([0.222, 0.095, 0.285, 0.355])
    ax_c = fig.add_axes([0.590, 0.095, 0.380, 0.355])
    for ax in (ax_a, ax_b, ax_c):
        style_ax(ax, show_grid=True, lw=0.70)

    fpr_d = rep["pre_llm_12_decades_commercial_fpr_audit"]["by_decade_1900s_to_2020s"]
    dec_keys = [f"{d}s" for d in range(1900, 2020, 10) if f"{d}s" in fpr_d]
    x_dec = np.arange(len(dec_keys))

    hyb20 = np.asarray([float(fpr_d[k]["comm_hybrid_aigc_20pct_redline"]["fpr_pct"]) for k in dec_keys])
    hyb20_lo = np.asarray([float(fpr_d[k]["comm_hybrid_aigc_20pct_redline"]["wilson_95ci"][0]) for k in dec_keys])
    hyb20_hi = np.asarray([float(fpr_d[k]["comm_hybrid_aigc_20pct_redline"]["wilson_95ci"][1]) for k in dec_keys])

    bow20 = np.asarray([float(fpr_d[k]["comm_wordbag_para_20pct_redline"]["fpr_pct"]) for k in dec_keys])
    bow20_lo = np.asarray([float(fpr_d[k]["comm_wordbag_para_20pct_redline"]["wilson_95ci"][0]) for k in dec_keys])
    bow20_hi = np.asarray([float(fpr_d[k]["comm_wordbag_para_20pct_redline"]["wilson_95ci"][1]) for k in dec_keys])

    rlhf_any = np.asarray([float(fpr_d[k]["any_hallmark_rlhf_word_hit"]["fpr_pct"]) for k in dec_keys])
    h1d_5 = np.asarray([float(fpr_d[k]["holocadence_1d_conformal_5pct"]["fpr_pct"]) for k in dec_keys])
    h1d_1 = np.asarray([float(fpr_d[k]["holocadence_1d_conformal_1pct"]["fpr_pct"]) for k in dec_keys])

    ax_a.axhline(5.0, color=C_MANDARIN, linestyle=":", linewidth=0.75)
    ax_a.fill_between(x_dec, hyb20_lo, hyb20_hi, color=C_FOREST, alpha=0.15, linewidth=0)
    ax_a.fill_between(x_dec, bow20_lo, bow20_hi, color=C_OLIVE, alpha=0.14, linewidth=0)

    l1, = ax_a.plot(x_dec, hyb20, color=C_FOREST, linewidth=1.40, marker="o", markersize=3.2, label="Commercial hybrid AIGC 20% redline")
    l2, = ax_a.plot(x_dec, bow20, color=C_FOREST, linestyle="--", linewidth=1.25, marker="s", markersize=2.9, markerfacecolor=C_CREST, label="Commercial word-bag 20% para redline")
    l3, = ax_a.plot(x_dec, rlhf_any, color=C_OLIVE, linestyle="-.", linewidth=1.15, marker="^", markersize=3.0, label="≥1 'RLHF buzzword' hit in pure human text")
    l4, = ax_a.plot(x_dec, h1d_5, color=C_MANDARIN, linewidth=1.45, marker="D", markersize=3.0, label="1D structural conformal (5% tier)")
    l5, = ax_a.plot(x_dec, h1d_1, color=C_MANDARIN, linestyle="--", linewidth=1.10, marker="v", markersize=2.7, label="1D structural conformal (1% tier)")

    ax_a.set_xticks(x_dec)
    ax_a.set_xticklabels(dec_keys)
    ax_a.set_ylim(0, max(float(np.max(hyb20_hi)), float(np.max(bow20_hi)), float(np.max(rlhf_any)), 18.0) * 1.24)
    n_12 = rep["pre_llm_12_decades_commercial_fpr_audit"]["n_total_12_decades_1900_2019_pure_human"]
    ax_a.set_title(f"Pre-LLM 12 decades (1900s–2010s) ground-truth false positive rates (N = {n_12:,} pure human papers)", pad=4.2, fontweight="bold")
    ax_a.set_ylabel("False positive rate on human prose (%)")
    ax_a.legend(handles=[l1, l2, l3, l4, l5], loc="upper left", ncol=2, frameon=False, handlelength=1.25, columnspacing=0.9, labelspacing=0.20)

    # Panel b: Pooled 1900-2019 12-Decade FPR Comparison across Detector Architectures
    ov = rep["pre_llm_12_decades_commercial_fpr_audit"]["overall_1900_2019_12_decades_pooled_fpr"]
    b_rows = [
        ("Comm. hybrid 20%", float(ov["comm_hybrid_aigc_20pct_redline"]["fpr_pct"]), C_FOREST),
        ("Comm. word-bag 20%", float(ov["comm_wordbag_para_20pct_redline"]["fpr_pct"]), C_CREST),
        ("Doc word-bag ≥3.5/1k", float(ov["comm_doc_wordbag_3p5_per_1k"]["fpr_pct"]), C_CREST),
        ("≥1 RLHF word hit", float(ov["any_hallmark_rlhf_word_hit"]["fpr_pct"]), C_FOREST),
        ("1D conformal (5%)", float(ov["holocadence_1d_conformal_5pct"]["fpr_pct"]), C_MANDARIN),
        ("1D conformal (1%)", float(ov["holocadence_1d_conformal_1pct"]["fpr_pct"]), C_MANDARIN),
    ]
    yb = np.arange(len(b_rows))
    ax_b.axvline(5.0, color=C_MANDARIN, linestyle=":", linewidth=0.75)
    for yi, (_, val, col) in enumerate(b_rows):
        ec = C_FOREST if col == C_CREST else C_INK
        ax_b.barh(yi, val, height=0.58, color=col, edgecolor=ec, linewidth=0.70)
        ax_b.text(val + max(v for _, v, _ in b_rows) * 0.025, yi, f"{val:.1f}%", va="center", ha="left", fontsize=7.0, fontweight="bold" if yi >= 4 or yi == 0 else "normal", color=C_INK)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in b_rows])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, max(v for _, v, _ in b_rows) * 1.26 + 3.0)
    ax_b.set_title("Pooled 1900–2019 human FPR", pad=4.0, fontweight="bold")
    ax_b.set_xlabel("12-decade human false positive rate (%)")

    # Panel c: Pre-2020 Author L1 Equity Disparity (Anglophone vs Greater China vs Other L2)
    l1_d = rep["pre_llm_12_decades_commercial_fpr_audit"]["pre_2020_author_l1_false_positive_disparity"]
    l1_groups = [
        ("Anglophone_Core_1900_2019", "Anglophone\n(1900–2019)"),
        ("Other_NonAnglophone_1900_2019", "Other L2\n(1900–2019)"),
        ("Greater_China_1900_2019", "Greater China\n(1900–2019)"),
    ]
    xc = np.arange(len(l1_groups))
    wc = 0.26
    v_hyb = [float(l1_d[gk]["comm_hybrid_20pct_fpr"]) for gk, _ in l1_groups]
    v_bow = [float(l1_d[gk]["comm_wordbag_20pct_fpr"]) for gk, _ in l1_groups]
    v_1d = [float(l1_d[gk]["holocadence_1d_5pct_fpr"]) for gk, _ in l1_groups]

    ax_c.axhline(5.0, color=C_MANDARIN, linestyle=":", linewidth=0.75)
    c1 = ax_c.bar(xc - wc, v_hyb, width=wc, color=C_FOREST, edgecolor=C_INK, linewidth=0.65, label="Hybrid 20%")
    c2 = ax_c.bar(xc, v_bow, width=wc, color=C_CREST, edgecolor=C_FOREST, linewidth=0.70, label="Word-bag 20%")
    c3 = ax_c.bar(xc + wc, v_1d, width=wc, color=C_MANDARIN, edgecolor=C_INK, linewidth=0.65, label="1D (5%)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lb for _, lb in l1_groups])
    ax_c.set_ylim(0, max(v_hyb + v_bow + [10.0]) * 1.28)
    ax_c.set_title("Pre-2020 L1 false-positive bias", pad=4.0, fontweight="bold")
    ax_c.set_ylabel("Pre-2020 human FPR (%)")
    ax_c.legend(handles=[c1, c2, c3], loc="upper left", frameon=False, handlelength=1.0, labelspacing=0.18, borderaxespad=0.14)

    for tag, xf, yf in [("a", 0.014, 0.976), ("b", 0.014, 0.478), ("c", 0.514, 0.478)]:
        fig.text(xf, yf, tag, fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color=C_INK)

    return save_pair_dual(fig, pdf_dir, png_dir, "Figure_S8", dpi=600)



def save_pair_dual(fig, pdf_dir: Path, png_dir: Path, stem: str, dpi: int = 600) -> tuple[Path, Path]:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = pdf_dir / f"{stem}.pdf"
    png_p = png_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", facecolor="#FFFFFF", metadata={"Title": stem, "Creator": "Matplotlib"})
    fig.savefig(png_p, format="png", dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)
    return pdf_p, png_p


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    rep = json.loads((root / "data_summaries" / "century_1m_bow_perplexity_vs_manifold_summary.json").read_text(encoding="utf-8"))
    fig_dir = root / "figures"
    p7 = build_en_fig_s7(rep, fig_dir, fig_dir)
    p8 = build_en_fig_s8(rep, fig_dir, fig_dir)
    print("COMPILED_SUPP_S7_S8:", p7[0].name, p8[0].name)


if __name__ == "__main__":
    main()
