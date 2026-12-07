"""Compile Main Manuscript Figures (Figure_1 .. Figure_6) in Locked Publication-Standard Grammar.

Incorporates the First-Order Time Derivative (dψ₁/dt & dP_1D/dt) and Phase-Space Escape
(ψ₁(t), dψ₁/dt) geometry computed deterministically from century_1m_manifold_and_events_summary.json.

Reads 100% audited empirical JSON outputs from read-only upstream directories:
  - 40_spark_100k_results/
  - 70_lexicon_blind_1d_manifold_dl_funnel/
  - 10_discovery_funnel/
Writes ONLY into 90_flagship_manuscript_and_github_release/{figures,figures_png_600dpi}.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from figure_style import (  # noqa: E402
    C_BG,
    C_GRID,
    C_INDIGO,
    C_MUTED,
    C_OCHRE,
    C_SLATE,
    C_STEEL,
    FIG_PDF_DIR,
    FIG_PNG_DIR,
    HEIGHT_2X2_IN,
    RES_10,
    RES_40,
    RES_70,
    WIDTH_IN,
    configure_rc,
    place_lattice_tags_2x2,
    save_fig_pair,
    style_ax,
)


def compute_precision_weighted_derivatives(c1m: dict) -> dict[str, np.ndarray]:
    """Compute inverse-variance precision-weighted local linear state & first-order time derivative
    (ψ₁(t), dψ₁/dt, dP_1D/dt) across 1900-2026 respecting the 2023 regime boundary."""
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
    """Figure 1: 1.066M-Paper First-Order Derivative Discontinuity, ITS Breaks, Arena Showdown & Scaling Law."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    arena = json.loads((RES_40 / "holocadence_v30_same_arena_summary.json").read_text(encoding="utf-8"))

    deriv = compute_precision_weighted_derivatives(c1m)
    tx = deriv["t"]
    dpsi = deriv["dpsi_dt"]
    dse = deriv["dpsi_se"]
    dp1d = deriv["dp1d_dt"]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.125, right=0.980, top=0.922, bottom=0.115, wspace=0.40, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: First-Order Time Derivative dψ₁/dt & 1D Cadence Velocity (1900-2026)
    pre_i = tx <= 2022.0
    hist_sd = float(np.std(dpsi[pre_i], ddof=1))
    ax_a.axhspan(-2.0 * hist_sd, 2.0 * hist_sd, color=C_INDIGO, alpha=0.12, linewidth=0)
    ax_a.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.70)
    for ev_yr in (1946, 1979, 1992, 2007, 2017):
        ax_a.axvline(ev_yr, color=C_MUTED, linestyle=":", linewidth=0.65, alpha=0.65)
    ax_a.axvline(2023, color=C_OCHRE, linestyle="--", linewidth=0.85)

    # Historical 1900-2022 velocity curves
    ax_a.fill_between(tx[pre_i], dpsi[pre_i] - 1.96 * dse[pre_i], dpsi[pre_i] + 1.96 * dse[pre_i], color=C_INDIGO, alpha=0.18, linewidth=0)
    h_p1_pre, = ax_a.plot(tx[pre_i], dpsi[pre_i], color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.5, markevery=2, label="1900–22 dψ₁/dt")
    h_1d_pre, = ax_a.plot(tx[pre_i], dp1d[pre_i], color=C_SLATE, linewidth=1.05, linestyle="--", label="1900–22 dP/dt")

    # 2022 -> 2023-2026 step-jump impulse
    join_i = (~pre_i) | (tx == 2022.0)
    ax_a.fill_between(tx[~pre_i], dpsi[~pre_i] - 1.96 * dse[~pre_i], dpsi[~pre_i] + 1.96 * dse[~pre_i], color=C_OCHRE, alpha=0.20, linewidth=0)
    h_p1_post, = ax_a.plot(tx[join_i], dpsi[join_i], color=C_OCHRE, linewidth=1.60, marker="D", markersize=3.3, label="2023–26 LLM jump")
    ax_a.plot(tx[join_i], dp1d[join_i], color=C_OCHRE, linewidth=1.15, linestyle="--")

    ax_a.text(1960, 2.0 * hist_sd + 0.0025, "1900–2022 ±2σ band", fontsize=7.1, ha="center", va="bottom", color=C_INDIGO, bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.4})
    ax_a.text(2019.0, 0.051, "+0.050 SD/yr\n(z=6.3, p=3e−10)", fontsize=7.1, ha="right", va="center", color=C_OCHRE, fontweight="bold", bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.4})
    ax_a.set_xlim(1898, 2029)
    ax_a.set_ylim(-0.018, 0.068)
    ax_a.set_yticks([-0.01, 0.00, 0.02, 0.04, 0.06])
    ax_a.set_title("126-yr first-order derivative (dψ₁/dt)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Publication year (1900–2026)")
    ax_a.set_ylabel("Annual velocity dψ₁/dt (SD/yr)")
    ax_a.legend(handles=[h_p1_pre, h_1d_pre, h_p1_post], loc="upper left", frameon=False, handlelength=1.25, borderaxespad=0.2)

    # Panel b: 7 Quasi-Causal Historical Event-Studies on First-Order Derivative Break β₃
    ev_map = c1m["quasi_causal_7_historical_events"]
    ev_order = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "1946 Post-WWII"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "1979 IMRaD"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "1992 LaTeX"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "2007 OA/SCI"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "2017 Wave-1 MT"),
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
        c_p1d = C_OCHRE if is_llm else C_SLATE
        ax_b.errorbar(bp, yp - 0.14, xerr=cp, fmt="D", color=c_psi, markersize=3.5, elinewidth=1.00, capsize=1.8, capthick=0.80)
        ax_b.errorbar(bn, yp + 0.14, xerr=cn, fmt="o", color=c_p1d, markerfacecolor="#FFFFFF" if not is_llm else C_OCHRE, markersize=3.3, elinewidth=0.95, capsize=1.6, capthick=0.75)
    h_eb1, = ax_b.plot([], [], marker="D", linestyle="none", color=C_INDIGO, markersize=3.5, label="Δ(dψ₁/dt)")
    h_eb2, = ax_b.plot([], [], marker="o", linestyle="none", color=C_SLATE, markerfacecolor="#FFFFFF", markersize=3.3, label="Δ(dP/dt)")
    h_eb3, = ax_b.plot([], [], marker="D", linestyle="none", color=C_OCHRE, markersize=3.5, label="2023 jump")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(ev_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-0.048, 0.082)
    ax_b.set_xticks([-0.04, 0.00, 0.04, 0.08])
    ax_b.set_ylim(len(ev_labels) - 0.35, -1.55)
    ax_b.set_title("Quasi-causal ITS velocity breaks (β₃)", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Slope break Δ(dψ₁/dt) (yr⁻¹, ±95% CI)")
    ax_b.legend(handles=[h_eb1, h_eb2, h_eb3], loc="upper right", ncol=3, frameon=False, handlelength=0.8, columnspacing=0.45, borderaxespad=0.15)

    # Panel c: Same-Arena 3-Generation Showdown (v2.2 vs v2.3 OOF vs v3.0 HoloCadence-1D OOF)
    v23_val = json.loads((RES_40 / "proshield_v23_100k_validation_summary.json").read_text(encoding="utf-8"))
    v23_stealth_oof_auc = float(v23_val["external_multi_llm_and_zero_buzzword_benchmarks"]["strict_zero_buzzword_stealth_subset"]["v23_oof_roc_auc"])
    sp_all = arena["arena_A_pre_llm_oof_specificity"]["overall_pre_llm"]
    sp_pdf = arena["arena_A_pre_llm_oof_specificity"]["arxiv_2col_compiled_pdfs_pre_2021"]
    st_llm = arena["arena_B_zero_buzzword_stealth_5family_llm"]
    hy_ft = arena["arena_C_zero_buzzword_fulltext_human_llm_hybrids"]["all_fulltext_hybrids_vs_pre_llm_fulltexts"]
    c_cats = ["Pre-LLM\n100%−FPR", "arXiv PDF\n100%−FPR", "Stealth\nAUROC", "FT Hybrid\nAUROC"]
    v22_bars = [
        100.0 - float(sp_all["v22_fpr_5pct"]),
        100.0 - float(sp_pdf["v22_fpr_5pct"]),
        100.0 * float(st_llm["v22_auroc"]),
        100.0 * float(hy_ft["v22_auroc"]),
    ]
    v30_bars = [
        100.0 - float(sp_all["v30_holocadence_oof_fpr_5pct"]),
        100.0 - float(sp_pdf["v30_holocadence_oof_fpr_5pct"]),
        100.0 * float(st_llm["v30_holocadence_auroc"]),
        100.0 * float(hy_ft["v30_holocadence_auroc"]),
    ]
    v23_dots = [
        100.0 - float(sp_all["v23_oof_fpr_5pct"]),
        100.0 - float(sp_pdf["v23_oof_fpr_5pct"]),
        100.0 * v23_stealth_oof_auc,
        100.0 * float(hy_ft["v23_auroc"]),
    ]
    xc = np.arange(len(c_cats))
    bw = 0.33
    b22 = ax_c.bar(xc - bw / 2, v22_bars, width=bw, color=C_INDIGO, alpha=0.84, edgecolor=C_INDIGO, linewidth=0.75, label="v2.2 baseline")
    d23, = ax_c.plot(xc, v23_dots, linestyle="none", marker="^", markersize=4.3, markerfacecolor="#FFFFFF", markeredgecolor="#343A40", markeredgewidth=0.95, label="v2.3 calibrated", zorder=5)
    b30 = ax_c.bar(xc + bw / 2, v30_bars, width=bw, color=C_OCHRE, alpha=0.88, edgecolor=C_OCHRE, linewidth=0.75, label="v3.0 HoloCadence")
    ax_c.set_ylim(28.0, 124.0)
    ax_c.set_yticks([40, 60, 80, 100])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_cats)
    ax_c.set_title("Same-arena showdown (v2.2 / v2.3 / v3.0)", pad=5.0, fontweight="bold")
    ax_c.set_ylabel("Specificity or AUROC (%)")
    ax_c.legend(handles=[b22, d23, b30], loc="upper left", ncol=2, frameon=False, handlelength=1.1, columnspacing=0.7, borderaxespad=0.25)

    # Panel d: 9-Tier Logarithmic Scaling Law (10^3 -> 1.066x10^6)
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
    ax_d.plot(x_line, np.polyval(coef, x_line), color=C_OCHRE, linestyle="--", linewidth=1.15, label=f"Fit N^(−{alp:.2f})")
    ax_d.plot(xd, yd_se, color=C_INDIGO, linestyle="none", marker="D", markersize=4.1, label="Empirical SE(N)")
    ylo_d, yhi_d = float(yd_se.min()), float(yd_se.max())
    sp_d = max(yhi_d - ylo_d, 0.4)
    ax_d.set_ylim(ylo_d - 0.14 * sp_d, yhi_d + 0.30 * sp_d)
    ax_d.set_title(f"Scaling 10³→10⁶ (α={alp:.2f}, R²={r2_s:.2f})", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Corpus scale log₁₀(N) (papers)")
    ax_d.set_ylabel("Clustered precision log₁₀(SE)")
    ax_d.legend(loc="upper right", frameon=False, handlelength=1.3, borderaxespad=0.3)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.512, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_1")


def copy_locked_arch_figure_4() -> None:
    """Verify pure-vector Figure_4 (HoloCadence-1D Architecture Diagram) in figures/."""
    if not (FIG_PDF_DIR / "Figure_4.pdf").exists():
        raise FileNotFoundError("Missing figures/Figure_4.pdf")


def build_figure_2() -> tuple[Path, Path]:
    """Figure 2: 106,571-Paper Econometric Debiasing & Within-Paper 1D Sectional Law."""
    configure_rc()
    deb = json.loads((RES_40 / "data_cleaning_and_debias_100k_audit.json").read_text(encoding="utf-8"))
    p7a = json.loads((RES_40 / "paper7a_100k_v28_summary.json").read_text(encoding="utf-8"))

    eb = deb["econometric_debiasing_b1_to_b4"]
    g_f16 = eb["global_fulltext_raw_vs_journal_genre_fe_vs_reweighted"]["fixed16_iqr_median"]
    zl_f16 = eb["zero_lag_received_date_subcohort_sensitivity"]["overall_fixed16_iqr"]
    sl_f16 = eb["zero_lag_received_date_subcohort_sensitivity"]["slow_review_econ_soc_eco_subcohort"]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.165, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Econometric Debiasing Persistence of 16-Sentence Local Cadence Compression
    a_labels = [
        "Raw Δ (N=76.7k)",
        "433-cell J×G FE",
        "181-stratum EBal",
        "Zero-lag FE (20.4k)",
        "Slow-rev. FE (6.9k)",
    ]
    a_vals = [
        float(g_f16["raw_unadjusted_delta"]),
        float(g_f16["within_journal_x_genre_fe_delta"]),
        float(g_f16["covariate_balanced_reweighted_delta"]),
        float(zl_f16["within_journal_x_genre_fe_delta"]),
        float(sl_f16["within_journal_x_genre_fe_delta"]),
    ]
    ya = np.arange(len(a_labels))
    ax_a.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    cols_a = [C_INDIGO] + [C_OCHRE] * 4
    ax_a.barh(ya, a_vals, height=0.52, color=cols_a, alpha=0.88, edgecolor=cols_a, linewidth=0.75)
    for yi, val in zip(ya, a_vals):
        txt = f"−{abs(val):.2f}"
        ax_a.text(val - 0.035, yi, txt, va="center", ha="right", fontsize=7.1, color="#1F2937")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labels)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-1.26, 0.08)
    ax_a.set_ylim(len(a_labels) - 0.35, -0.65)
    ax_a.set_title("Debiased 16-sent IQR compression", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Post−Pre shift ΔIQR₁₆ (words)")

    # Panel b: Cross-Disciplinary Within-Journal Shift Across All 10 Verified Disciplines
    disc_map = eb["by_10_verified_disciplines_fe_and_reweighted"]
    disc_order = [
        ("PhysEng", "Phys/Eng"),
        ("EarthHydro", "Earth/Hydro"),
        ("HumSocPsych", "Hum/Soc"),
        ("ChemMater", "Chem/Mater"),
        ("EcoEnv", "Eco/Env"),
        ("EconMgmt", "Econ/Mgmt"),
        ("BioMed_Basic", "BioMed-Bas"),
        ("CompAI", "Comp/AI"),
        ("BioMed_Clinical", "BioMed-Clin"),
        ("MathStat", "Math/Stat"),
    ]
    b_labels, b_doc_fe, b_f16_fe = [], [], []
    for dk, dlab in disc_order:
        b_labels.append(dlab)
        b_doc_fe.append(float(disc_map[dk]["whole_doc_iqr"]["within_journal_x_genre_fe_delta"]))
        b_f16_fe.append(float(disc_map[dk]["length_invariant_fixed16_iqr"]["within_journal_x_genre_fe_delta"]))
    yb = np.arange(len(b_labels))
    ax_b.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for yi, v_doc, v_16 in zip(yb, b_doc_fe, b_f16_fe):
        ax_b.plot([v_doc, v_16], [yi, yi], color=C_MUTED, linewidth=0.90, zorder=2)
    h_doc, = ax_b.plot(b_doc_fe, yb, linestyle="none", marker="o", markersize=3.5, color=C_INDIGO, label="Doc IQR FE", zorder=3)
    h_f16, = ax_b.plot(b_f16_fe, yb, linestyle="none", marker="D", markersize=3.4, color=C_OCHRE, label="16-sent FE", zorder=4)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(b_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.58, 0.22)
    ax_b.set_ylim(len(b_labels) - 0.35, -2.15)
    ax_b.set_title("Within-journal FE across 10 fields", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Within-J×G FE ΔIQR (words)")
    ax_b.legend(handles=[h_doc, h_f16], loc="upper left", ncol=2, frameon=False, handlelength=1.1, columnspacing=0.6, borderaxespad=0.2)

    # Panel c: Paired Complete Full-Text IMRaD Sectional 1D Baseline V-Trough
    sec_map = p7a["within_paper_sectional_1d_baseline"]
    fw_info = p7a["within_paper_friedman_and_wilcoxon"]
    roles = ["Abstract", "Introduction", "Methods", "Results", "Discussion", "Conclusion"]
    c_labs = ["Abs", "Intro", "Meth", "Res", "Disc", "Conc"]
    pre_sec = np.asarray([float(sec_map[r]["pre_llm_intrinsic_baseline_prob"]) for r in roles])
    post_sec = np.asarray([float(sec_map[r]["post_llm_prob"]) for r in roles])
    xc = np.arange(len(c_labs))
    ax_c.fill_between(xc, pre_sec, post_sec, color=C_OCHRE, alpha=0.14, linewidth=0)
    ax_c.plot(xc, pre_sec, color=C_INDIGO, linewidth=1.35, marker="D", markersize=3.4, label="Pre-LLM (≤2022)")
    ax_c.plot(xc, post_sec, color=C_OCHRE, linewidth=1.45, marker="o", markersize=3.5, label="Post-LLM (2023+)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labs)
    ax_c.set_ylim(0.25, 0.80)
    ax_c.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    ax_c.set_title("IMRaD sectional 1D V-trough", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Canonical manuscript section")
    ax_c.set_ylabel("1D structural probability")
    ax_c.legend(loc="upper left", frameon=False, handlelength=1.3, borderaxespad=0.25)
    n_imrad = int(fw_info["n_complete_pre_llm_imrad_papers"])
    chi2_v = float(fw_info["friedman_chi2_structural_prob"])
    ax_c.text(0.03, 0.05, f"Paired N={n_imrad:,}; χ²={chi2_v:,.1f}", transform=ax_c.transAxes, fontsize=7.1, color=C_SLATE)

    # Panel d: Normalized Manuscript Positional Trajectory (20 Vigintiles 5%..100%)
    pos_map = p7a["positional_20_vigintile_curves_by_harmonized_genre"]
    pcts = np.arange(5, 105, 5, dtype=float)
    w_pre, w_post = [], []
    curves_pre, curves_post = [], []
    for gk, ginfo in sorted(pos_map.items()):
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

    ax_d.fill_between(pcts, mean_pre - sd_pre, mean_pre + sd_pre, color=C_INDIGO, alpha=0.16, linewidth=0)
    ax_d.fill_between(pcts, mean_post - sd_post, mean_post + sd_post, color=C_OCHRE, alpha=0.16, linewidth=0)
    ax_d.plot(pcts, mean_pre, color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.5, markevery=2, label="Pre-LLM (N=68.5k)")
    ax_d.plot(pcts, mean_post, color=C_OCHRE, linewidth=1.45, marker="o", markersize=2.6, markevery=2, label="Post-LLM (N=25.2k)")
    ax_d.set_xlim(2, 103)
    ax_d.set_xticks([10, 30, 50, 70, 90])
    ax_d.set_xticklabels(["10%", "30%", "50%", "70%", "90%"])
    ax_d.set_ylim(0.26, 0.76)
    ax_d.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    ax_d.set_title("20-vigintile positional trajectory", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Normalized manuscript position")
    ax_d.set_ylabel("1D structural probability")
    ax_d.legend(loc="upper left", frameon=False, handlelength=1.3, borderaxespad=0.25)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_2")


def build_figure_3() -> tuple[Path, Path]:
    """Figure 3: Greater China Census (N=34,903), Lexical-vs-Structural Scissors & Double-Bind."""
    configure_rc()
    c7c = json.loads((RES_40 / "paper7c_100k_v23_census_summary.json").read_text(encoding="utf-8"))
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    arena = json.loads((RES_40 / "holocadence_v30_same_arena_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((RES_10 / "pilot_empirical_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.165, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Wave-1 Online Polishing vs Wave-2 Gen-LLMs across 6 Elite Greater China Blocks
    blk_map = c7c["gc_oa_fulltext_by_6_blocks"]
    era_all = c7c["gc_oa_fulltext_by_era"]
    blk_order = [
        ("ALL", "All GC OA"),
        ("B1_Mainland_DoubleFirstClass", "B1 DFC Univ."),
        ("B2_Mainland_Added6_Special", "B2 Added-6"),
        ("B3_CAS_1stLevelPhD", "B3 CAS Inst."),
        ("B4_CAMS_Biomedical", "B4 CAMS Med"),
        ("B5_HK_Macau_Elite", "B5 HK/Macau"),
        ("B6_Taiwan_Elite_AcademiaSinica", "B6 Taiwan/AS"),
    ]
    a_labs, pre_v23, post_v22, post_v23 = [], [], [], []
    for bk, blab in blk_order:
        a_labs.append(blab)
        if bk == "ALL":
            n0 = era_all["E0_Wave0_2016_2019"]["n"]
            n1 = era_all["E1_Wave1_2020_2022"]["n"]
            pre_w = (n0 * era_all["E0_Wave0_2016_2019"]["v23_oof_flagged_5pct"] + n1 * era_all["E1_Wave1_2020_2022"]["v23_oof_flagged_5pct"]) / (n0 + n1)
            pre_v23.append(float(pre_w))
            post_v22.append(float(era_all["E2_Wave2_2023_2026"]["v22_flagged_5pct"]))
            post_v23.append(float(era_all["E2_Wave2_2023_2026"]["v23_oof_flagged_5pct"]))
        else:
            pre_v23.append(float(blk_map[bk]["Pre2023_OnlineEra"]["v23_oof_flagged_5pct"]))
            post_v22.append(float(blk_map[bk]["Post2023_LLMEra"]["v22_flagged_5pct"]))
            post_v23.append(float(blk_map[bk]["Post2023_LLMEra"]["v23_oof_flagged_5pct"]))
    ya = np.arange(len(a_labs))
    for yi, v0, v2 in zip(ya, pre_v23, post_v23):
        ax_a.plot([v0, v2], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    h_pre, = ax_a.plot(pre_v23, ya, linestyle="none", marker="o", markersize=3.6, color=C_INDIGO, label="2016–22", zorder=3)
    h_v22, = ax_a.plot(post_v22, ya, linestyle="none", marker="^", markersize=3.8, markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markeredgewidth=1.00, label="23+ v2.2", zorder=4)
    h_post, = ax_a.plot(post_v23, ya, linestyle="none", marker="D", markersize=3.6, color=C_OCHRE, label="23+ v2.3", zorder=5)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 96)
    ax_a.set_ylim(len(a_labs) - 0.35, -1.95)
    ax_a.set_title("Greater China 6-block jump (N=34.9k)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Calibrated 5%-tier flag rate (%)")
    ax_a.legend(handles=[h_pre, h_v22, h_post], loc="upper left", ncol=3, frameon=False, handlelength=0.9, columnspacing=0.55, borderaxespad=0.15)

    # Panel b: 2023-2026 Lexical-Evasion vs Deep-Cadence Scissors (E7 N=565,323 & DiD N=278,049)
    e7 = c1m["quasi_causal_7_historical_events"]["E7_2023_Wave2_Generative_LLM_Discontinuity"]
    its7 = e7["within_journal_genre_modality_its"]
    did7 = e7["quasi_causal_did"]
    b_cats = ["2023 Jump\n(ITS β₂)", "23–26 Slope\n(ITS β₃)", "GC−Anglo\n(DiD 1D)", "GC−Anglo\n(DiD ψ₁)"]
    lex_z = [
        float(its7["eap_per_1k"]["level_jump_z"]),
        float(its7["eap_per_1k"]["slope_kink_z"]),
        float(did7["eap_per_1k"]["did_z"]),
        -float(did7["iqr_scale_inv"]["did_z"]),
    ]
    cad_z = [
        float(its7["psi_1"]["level_jump_z"]),
        float(its7["neural_structural_prob"]["slope_kink_z"]),
        float(did7["neural_structural_prob"]["did_z"]),
        float(did7["psi_1"]["did_z"]),
    ]
    xb = np.arange(len(b_cats))
    bw = 0.34
    ax_b.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    b1 = ax_b.bar(xb - bw / 2, lex_z, width=bw, color=C_INDIGO, alpha=0.86, edgecolor=C_INDIGO, linewidth=0.75, label="EAP / IQR")
    b2 = ax_b.bar(xb + bw / 2, cad_z, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="1D cadence / ψ₁")
    ax_b.text(xb[0] - bw / 2, lex_z[0] + 2.0, "+23.3σ", ha="center", va="bottom", fontsize=7.1, color=C_INDIGO)
    ax_b.text(xb[1] - bw / 2, lex_z[1] - 2.2, "−22.7σ", ha="center", va="top", fontsize=7.1, color=C_INDIGO)
    ax_b.text(xb[1] + bw / 2, cad_z[1] + 2.0, "+44.1σ", ha="center", va="bottom", fontsize=7.1, color=C_OCHRE)
    ax_b.text(xb[2] + bw / 2, cad_z[2] + 2.0, "+15.8σ", ha="center", va="bottom", fontsize=7.1, color=C_OCHRE)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_cats)
    ax_b.set_ylim(-35, 65)
    ax_b.set_yticks([-20, 0, 20, 40])
    ax_b.set_title("Lexical evasion vs 1D cadence scissors", pad=5.0, fontweight="bold")
    ax_b.set_ylabel("Quasi-causal z-statistic (σ)")
    ax_b.legend(handles=[b1, b2], loc="upper right", frameon=False, handlelength=1.1, borderaxespad=0.2)

    # Panel c: Discipline Contrast Under Domestic Anti-AI Governance
    gd_map = c7c["gc_oa_fulltext_by_10_verified_disciplines"]
    c_order = [
        ("BioMed_Clinical", "BioMed-Clin"),
        ("MathStat", "Math/Stat"),
        ("ChemMater", "Chem/Mater"),
        ("BioMed_Basic", "BioMed-Bas"),
        ("CompAI", "Comp/AI"),
        ("HumSocPsych", "Hum/Soc"),
        ("EcoEnv", "Eco/Env"),
        ("PhysEng", "Phys/Eng"),
        ("EconMgmt", "Econ/Mgmt"),
        ("EarthHydro", "Earth/Hydro"),
    ]
    c_labs, c_lex, c_1d = [], [], []
    for dk, dlab in c_order:
        w2 = gd_map[dk]["E2_Wave2_2023_2026"]
        c_labs.append(dlab)
        c_lex.append(float(w2["llm_any_marker_pct"]))
        c_1d.append(float(w2["v23_oof_flagged_5pct"]))
    yc = np.arange(len(c_labs))
    for yi, vl, v1 in zip(yc, c_lex, c_1d):
        ax_c.plot([vl, v1], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hl, = ax_c.plot(c_lex, yc, linestyle="none", marker="o", markersize=3.5, color=C_INDIGO, label="Lexical marker", zorder=3)
    h1, = ax_c.plot(c_1d, yc, linestyle="none", marker="D", markersize=3.4, color=C_OCHRE, label="1D v2.3 flag", zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labs)
    ax_c.invert_yaxis()
    ax_c.set_xlim(44, 96)
    ax_c.set_ylim(len(c_labs) - 0.35, -2.15)
    ax_c.set_title("Lexical suppression vs 1D shift (2023+)", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Post-2023 prevalence (%)")
    ax_c.legend(handles=[hl, h1], loc="upper left", ncol=2, frameon=False, handlelength=1.0, columnspacing=0.6, borderaxespad=0.2)

    # Panel d: Regulatory Double-Bind & Retracted Cohort Comparison
    pdf_a = arena["arena_A_pre_llm_oof_specificity"]["arxiv_2col_compiled_pdfs_pre_2021"]
    p_era = pilot["by_era_and_retraction"]
    ret_gc = c7c["gc_retracted_by_era"]
    n_e0_p = p_era["E0_EarlyOnline_2016_2019"]["n"]
    n_e1_p = p_era["E1_MatureOnline_2020_2022"]["n"]
    naive_pre_gc = (
        n_e0_p * p_era["E0_EarlyOnline_2016_2019"]["naive_aigc_screen_flag_share_pct"]
        + n_e1_p * p_era["E1_MatureOnline_2020_2022"]["naive_aigc_screen_flag_share_pct"]
    ) / (n_e0_p + n_e1_p)

    d_cats = ["Pre-21\nPDF", "Pre-23\nHuman", "Retr.\n16–19", "Retr.\n20–22", "Retr.\n23–26"]
    uncal_bars = [
        float(pdf_a["v22_fpr_5pct"]),
        float(naive_pre_gc),
        float(p_era["Retracted_2016_2022_PreLLM"]["naive_aigc_screen_flag_share_pct"]),
        float(p_era["Retracted_2016_2022_PreLLM"]["naive_aigc_screen_flag_share_pct"]),
        float(p_era["Retracted_2023_2026_PostLLM"]["naive_aigc_screen_flag_share_pct"]),
    ]
    cal_bars = [
        float(pdf_a["v23_oof_fpr_5pct"]),
        float(era_all["E0_Wave0_2016_2019"]["v23_oof_flagged_5pct"]),
        float(ret_gc["E0_Wave0_2016_2019"]["v23_oof_flagged_5pct"]),
        float(ret_gc["E1_Wave1_2020_2022"]["v23_oof_flagged_5pct"]),
        float(ret_gc["E2_Wave2_2023_2026"]["v23_oof_flagged_5pct"]),
    ]
    xd = np.arange(len(d_cats))
    b_un = ax_d.bar(xd - bw / 2, uncal_bars, width=bw, color=C_INDIGO, alpha=0.86, edgecolor=C_INDIGO, linewidth=0.75, label="Naive / v2.2 rule")
    b_ca = ax_d.bar(xd + bw / 2, cal_bars, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="Calibrated v2.3")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_cats)
    ax_d.set_ylim(0, 68)
    ax_d.set_yticks([0, 20, 40, 60])
    ax_d.set_title("Double-bind FPR & retracted shift", pad=5.0, fontweight="bold")
    ax_d.set_ylabel("Flagged share at 5% tier (%)")
    ax_d.legend(handles=[b_un, b_ca], loc="upper right", frameon=False, handlelength=1.1, borderaxespad=0.25)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_3")


def compute_empirical_nyquist_curve() -> tuple[list[int], list[float]]:
    """Load audited 18-lab Nyquist sentence-horizon scaling curve."""
    nyq = json.loads((RES_70 / "nyquist_18lab_scaling_summary.json").read_text(encoding="utf-8"))
    return [int(x) for x in nyq["budgets"]], [float(x) for x in nyq["auroc_pct"]]


def build_figure_5() -> tuple[Path, Path]:
    """Figure 5: HoloCadence-1D v3.0 HoloCadence-1D Same-Arena Deep Diagnostics & Nyquist Boundary."""
    configure_rc()
    arena = json.loads((RES_40 / "holocadence_v30_same_arena_summary.json").read_text(encoding="utf-8"))
    ab = json.loads((RES_70 / "holocadence_4task_ablation_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.150, right=0.980, top=0.922, bottom=0.115, wspace=0.44, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Pre-LLM OOF False-Positive Rates across 5 Harmonized Genres & Pre-2021 2-col arXiv PDFs
    sp_a = arena["arena_A_pre_llm_oof_specificity"]
    g_sp = sp_a["by_5_harmonized_genres"]
    pdf_sp = sp_a["arxiv_2col_compiled_pdfs_pre_2021"]
    a_items = [
        ("arXiv PDF", pdf_sp),
        ("Perspective", g_sp["Perspective_Thematic"]),
        ("Brief/Let.", g_sp["BriefLetter_Communication"]),
        ("Clin. Trial", g_sp["ClinicalTrial_MetaAnalysis"]),
        ("Empirical", g_sp["Empirical_Research"]),
        ("Review", g_sp["Review_Survey"]),
    ]
    a_labs = [x[0] for x in a_items]
    v22_f = [float(x[1]["v22_fpr_5pct"]) for x in a_items]
    v23_f = [float(x[1]["v23_oof_fpr_5pct"]) for x in a_items]
    v30_f5 = [float(x[1]["v30_holocadence_oof_fpr_5pct"]) for x in a_items]
    v30_f1 = [float(x[1]["v30_holocadence_oof_fpr_1pct"]) for x in a_items]

    ya = np.arange(len(a_labs))
    bh = 0.34
    ax_a.axvline(5.0, color=C_STEEL, linestyle="--", linewidth=0.95, alpha=0.75)
    h22 = ax_a.barh(ya - bh / 2, v22_f, height=bh, color=C_INDIGO, alpha=0.85, edgecolor=C_INDIGO, linewidth=0.75, label="v2.2 (5%)")
    h30 = ax_a.barh(ya + bh / 2, v30_f5, height=bh, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="v3.0 (5%)")
    h23, = ax_a.plot(v23_f, ya, linestyle="none", marker="^", markersize=4.0, markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markeredgewidth=1.00, label="v2.3 (5%)", zorder=5)
    h31, = ax_a.plot(v30_f1, ya + bh / 2, linestyle="none", marker="D", markersize=2.8, color="#111827", label="v3.0 (1%)", zorder=6)
    ax_a.text(v22_f[0] - 1.5, ya[0] - bh / 2, "54.9%", va="center", ha="right", fontsize=7.1, color="#FFFFFF", fontweight="bold")
    ax_a.text(v30_f5[0] + 6.5, ya[0] + bh / 2, "2.08% (1%: 0.69%)", va="center", ha="left", fontsize=7.1, color=C_OCHRE)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 62)
    ax_a.set_title("Pre-LLM OOF false-positive rate", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Out-of-journal FPR (%)")
    ax_a.legend(handles=[h22, h23, h30, h31], loc="lower right", frameon=False, handlelength=1.1, borderaxespad=0.25)

    # Panel b: Full-Text Zero-Buzzword Human-LLM Hybrid Splicing (N=800 vs 9,211)
    hyb = arena["arena_C_zero_buzzword_fulltext_human_llm_hybrids"]
    h_all = hyb["all_fulltext_hybrids_vs_pre_llm_fulltexts"]
    h_25 = hyb["hard_25pct_single_section_polish_vs_pre_llm_fulltexts"]
    h_50 = hyb["50pct_two_section_splice_vs_pre_llm_fulltexts"]
    b_cats = ["All\nAUC", "25%\nAUC", "50%\nAUC", "All\nTPR", "25%\nTPR", "50%\nTPR"]
    b_v22 = [
        100.0 * float(h_all["v22_auroc"]),
        100.0 * float(h_25["v22_auroc"]),
        100.0 * float(h_50["v22_auroc"]),
        float(h_all["v22_tpr_at_5pct_prellm_fpr"]),
        float(h_25["v22_tpr_at_5pct_prellm_fpr"]),
        float(h_50["v22_tpr_at_5pct_prellm_fpr"]),
    ]
    b_v23 = [
        100.0 * float(h_all["v23_auroc"]),
        100.0 * float(h_25["v23_auroc"]),
        100.0 * float(h_50["v23_auroc"]),
        float(h_all["v23_tpr_at_5pct_prellm_fpr"]),
        float(h_25["v23_tpr_at_5pct_prellm_fpr"]),
        float(h_50["v23_tpr_at_5pct_prellm_fpr"]),
    ]
    b_v30 = [
        100.0 * float(h_all["v30_holocadence_auroc"]),
        100.0 * float(h_25["v30_holocadence_auroc"]),
        100.0 * float(h_50["v30_holocadence_auroc"]),
        float(h_all["v30_holocadence_tpr_at_5pct_prellm_fpr"]),
        float(h_25["v30_holocadence_tpr_at_5pct_prellm_fpr"]),
        float(h_50["v30_holocadence_tpr_at_5pct_prellm_fpr"]),
    ]
    xb = np.arange(len(b_cats))
    bw = 0.34
    hb22 = ax_b.bar(xb - bw / 2, b_v22, width=bw, color=C_INDIGO, alpha=0.85, edgecolor=C_INDIGO, linewidth=0.75, label="v2.2")
    hb30 = ax_b.bar(xb + bw / 2, b_v30, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="v3.0")
    hb23, = ax_b.plot(xb, b_v23, linestyle="none", marker="^", markersize=4.0, markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markeredgewidth=1.00, label="v2.3", zorder=5)
    ax_b.axvline(2.5, color=C_STEEL, linestyle=":", linewidth=0.95, alpha=0.65)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_cats)
    ax_b.set_ylim(0, 118)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_title("Zero-buzzword hybrid splicing (N=800)", pad=5.0, fontweight="bold")
    ax_b.set_ylabel("AUROC or TPR@5% FPR (%)")
    ax_b.legend(handles=[hb22, hb23, hb30], loc="upper right", ncol=3, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.2)

    # Panel c: Wild Stripped AI-Disclosed Papers (N=191) & 5-Family Stealth LLMs (N=5,360, strict OOF)
    v23_val = json.loads((RES_40 / "proshield_v23_100k_validation_summary.json").read_text(encoding="utf-8"))
    v23_stealth_oof_auc = float(v23_val["external_multi_llm_and_zero_buzzword_benchmarks"]["strict_zero_buzzword_stealth_subset"]["v23_oof_roc_auc"])
    v23_stealth_oof_pr = float(v23_val["external_multi_llm_and_zero_buzzword_benchmarks"]["pooled_multi_family_benchmarks"]["v23_oof_pr_auc"])
    v23_wild_oof_flag = float(v23_val["wild_stripped_ai_disclosure_validation"]["affirmative_ai_disclosed_post2023"]["v23_oof_flagged_5pct"])
    wd = arena["arena_D_wild_stripped_ai_disclosure_groundtruth"]["affirmative_ai_disclosed_vs_pre_llm_fulltexts"]
    wd_rates = arena["arena_D_wild_stripped_ai_disclosure_groundtruth"]["mean_flagged_5pct_rates"]
    st = arena["arena_B_zero_buzzword_stealth_5family_llm"]
    c_cats = ["Stealth\nAUROC", "Stealth\nPR-AUC", "Wild AI\nAUROC", "Wild AI\nFlag@5%"]
    c_v22 = [
        100.0 * float(st["v22_auroc"]),
        100.0 * float(st["v22_pr_auc"]),
        100.0 * float(wd["v22_auroc"]),
        float(wd_rates["v22_flagged_pct"]),
    ]
    c_v23 = [
        100.0 * v23_stealth_oof_auc,
        100.0 * v23_stealth_oof_pr,
        100.0 * float(wd["v23_auroc"]),
        v23_wild_oof_flag,
    ]
    c_v30 = [
        100.0 * float(st["v30_holocadence_auroc"]),
        100.0 * float(st["v30_holocadence_pr_auc"]),
        100.0 * float(wd["v30_holocadence_auroc"]),
        float(wd_rates["v30_holocadence_flagged_pct"]),
    ]
    xc = np.arange(len(c_cats))
    hc22 = ax_c.bar(xc - bw / 2, c_v22, width=bw, color=C_INDIGO, alpha=0.85, edgecolor=C_INDIGO, linewidth=0.75, label="v2.2")
    hc30 = ax_c.bar(xc + bw / 2, c_v30, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="v3.0")
    hc23, = ax_c.plot(xc, c_v23, linestyle="none", marker="^", markersize=4.2, markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markeredgewidth=1.00, label="v2.3", zorder=5)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_cats)
    ax_c.set_ylim(0, 122)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_title("Wild disclosed (191) & stealth (5,360)", pad=5.0, fontweight="bold")
    ax_c.set_ylabel("OOF AUROC / PR-AUC / Flag (%)")
    ax_c.legend(handles=[hc22, hc23, hc30], loc="upper left", ncol=3, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.2)

    # Panel d: Nyquist Sentence-Horizon Law for Lexicon-Blind Group Syntactic Fingerprinting
    ws, w_aucs = compute_empirical_nyquist_curve()
    t3_m2 = 100.0 * float(ab["four_task_breakdown"]["T3_AuthorFingerprint"]["auroc_by_model_rung"]["M2_ProseShield_12Scalar"])
    ax_d.axhline(50.0, color=C_STEEL, linestyle=":", linewidth=0.95, alpha=0.85, label="Random (50.0%)")
    ax_d.axhline(t3_m2, color=C_INDIGO, linestyle="--", linewidth=1.00, label=f"W=8 scalar ceil ({t3_m2:.1f}%)")
    ax_d.plot(ws, w_aucs, color=C_OCHRE, linewidth=1.50, marker="D", markersize=3.8, label="18-lab |Σ|=48 profile")
    ax_d.text(9.8, w_aucs[0] + 0.6, f"{w_aucs[0]:.1f}%", fontsize=7.1, ha="left", va="center", color="#1F2937")
    ax_d.text(17.5, w_aucs[2] - 2.2, f"{w_aucs[2]:.1f}%", fontsize=7.1, ha="left", va="center", color="#1F2937")
    ax_d.text(24.0, w_aucs[3] + 3.8, f"{w_aucs[3]:.1f}%", fontsize=7.1, ha="center", va="center", color="#1F2937")
    ax_d.text(50.0, w_aucs[5] + 3.8, f"{w_aucs[5]:.1f}%", fontsize=7.1, ha="right", va="center", color="#1F2937")
    ax_d.set_xlim(4, 54)
    ax_d.set_xticks([8, 16, 24, 36, 50])
    ax_d.set_ylim(45, 118)
    ax_d.set_yticks([50, 65, 80, 95])
    ax_d.set_title("Nyquist horizon for lab fingerprint", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Sentence horizon W (sentences)")
    ax_d.set_ylabel("Lab verification AUROC (%)")
    ax_d.legend(loc="upper left", frameon=False, handlelength=1.25, borderaxespad=0.2)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.515, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_5")


def build_figure_6() -> tuple[Path, Path]:
    """Figure 6: 2-Panel Synthesis Plate — D_eff(t) + Phase-Space Escape (ψ₁, dψ₁/dt) & Macro-Historical Continuum."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))
    mg = c1m["manifold_geometry_1900_2026"]
    lus_map = mg["five_year_lustrum_series_1900_2025"]
    vel_ratio = float(mg["llm_vs_century_median_velocity_ratio"])

    yrs, deffs = [], []
    for k in sorted(lus_map, key=lambda s: int(s)):
        yi = int(k)
        if 1900 <= yi <= 2025:
            yrs.append(yi + 2 if yi < 2025 else 2025)
            deffs.append(float(lus_map[k]["effective_stylistic_dim_Deff"]))
    ya = np.asarray(yrs)
    da = np.asarray(deffs)

    deriv = compute_precision_weighted_derivatives(c1m)
    tx = deriv["t"]
    psi_s = deriv["psi_hat"]
    dpsi_s = deriv["dpsi_dt"]

    fig = plt.figure(figsize=(WIDTH_IN, 142.0 / 25.4))
    ax_a1 = fig.add_axes([0.095, 0.565, 0.445, 0.355])
    ax_a2 = fig.add_axes([0.655, 0.565, 0.325, 0.355])
    ax_b = fig.add_axes([0.035, 0.045, 0.945, 0.415])

    style_ax(ax_a1, show_grid=True)
    style_ax(ax_a2, show_grid=True)
    style_ax(ax_b, show_grid=False)

    # Panel a (left): 1900-2026 Effective Stylistic Dimensionality D_eff(t)
    pre_m = ya <= 2022
    post_join = (~pre_m) | (ya == ya[pre_m][-1])
    ax_a1.plot(ya[pre_m], da[pre_m], color=C_INDIGO, linewidth=1.35, marker="D", markersize=2.7, label="1900–2022 human")
    ax_a1.plot(ya[post_join], da[post_join], color=C_OCHRE, linewidth=1.60, marker="D", markersize=3.6, label="2023–2026 Gen-LLM")
    ax_a1.axvline(2023, color=C_OCHRE, linestyle="--", linewidth=0.85)
    ax_a1.text(1903, da[0] - 0.32, f"1900: {da[0]:.2f}", fontsize=7.1, color=C_INDIGO)
    ax_a1.text(2019, da[-2] + 0.20, f"2020: {da[-2]:.2f}", fontsize=7.1, ha="right", color=C_INDIGO)
    ax_a1.text(2021, 2.32, f"2023–26: {da[-1]:.2f}\n({vel_ratio:.2f}× century vel.)", fontsize=7.1, ha="right", color=C_OCHRE)
    ax_a1.set_xlim(1897, 2029)
    ax_a1.set_ylim(1.90, 6.75)
    ax_a1.set_yticks([2.0, 3.0, 4.0, 5.0, 6.0])
    ax_a1.set_title("Effective stylistic dimensionality D_eff(t)", pad=5.0, fontweight="bold")
    ax_a1.set_xlabel("Publication year (26 five-year lustrums)")
    ax_a1.set_ylabel("Effective dimensionality D_eff")
    ax_a1.legend(loc="upper left", frameon=False, handlelength=1.3, borderaxespad=0.25)

    # Panel a (right): 2D Phase-Space Attractor Escape (ψ₁(t), dψ₁/dt)
    pre_d = tx <= 2022.0
    join_d = (~pre_d) | (tx == 2022.0)
    ax_a2.axhline(0.0, color=C_MUTED, linestyle=":", linewidth=0.55)
    ax_a2.axvline(0.0, color=C_MUTED, linestyle=":", linewidth=0.55)
    # 1900-2022 2.5-SD equilibrium basin ellipse
    cx_h = float(np.mean(psi_s[pre_d]))
    cy_h = float(np.mean(dpsi_s[pre_d]))
    wx_h = 4.6 * float(np.std(psi_s[pre_d], ddof=1))
    wy_h = 4.6 * float(np.std(dpsi_s[pre_d], ddof=1))
    ell = Ellipse((cx_h, cy_h), width=wx_h, height=wy_h, facecolor=C_INDIGO, alpha=0.14, edgecolor=C_INDIGO, linewidth=0.80, linestyle="--")
    ax_a2.add_patch(ell)
    ax_a2.plot(psi_s[pre_d], dpsi_s[pre_d], color=C_INDIGO, linewidth=1.10, marker="o", markersize=2.6, label="1900–22 basin")
    ax_a2.plot(psi_s[join_d], dpsi_s[join_d], color=C_OCHRE, linewidth=1.60, marker="D", markersize=3.8, label="2023–26 escape")
    ax_a2.text(cx_h, -0.0128, "1900–2022 orbit", fontsize=7.1, ha="center", color=C_INDIGO, bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.4})
    ax_a2.text(psi_s[-2], dpsi_s[-2] + 0.0045, "2025–26", fontsize=7.1, ha="center", color=C_OCHRE, fontweight="bold")
    ax_a2.set_xlim(-0.11, 0.13)
    ax_a2.set_ylim(-0.016, 0.064)
    ax_a2.set_xticks([-0.08, 0.00, 0.08])
    ax_a2.set_yticks([-0.01, 0.00, 0.02, 0.04, 0.06])
    ax_a2.set_title("Phase-space escape (ψ₁, dψ₁/dt)", pad=5.0, fontweight="bold")
    ax_a2.set_xlabel("Within-journal state ψ₁ (SD)")
    ax_a2.set_ylabel("Velocity dψ₁/dt (SD/yr)")
    ax_a2.legend(loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.2)

    # Panel b: Macro-Historical Continuum of Recording Media, Scientific Lingua Francas, & 7 Audited Shifts
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    ax_b.set_title("Civilizational recording media, scientific lingua francas & audited 1900–2026 regime shifts", pad=5.0, fontweight="bold")

    def draw_chip(x0: float, y0: float, w: float, h: float, text: str, highlight: bool = False) -> None:
        ec = C_OCHRE if highlight else C_INDIGO
        fc = "#FDF6F0" if highlight else "#F6F8FC"
        tc = "#7C2D12" if highlight else C_INDIGO
        lw = 0.95 if highlight else 0.75
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.25,rounding_size=1.1", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax_b.add_patch(box)
        ax_b.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=7.2, fontweight="bold" if highlight else "normal", color=tc)

    # Track 1: Knowledge Recording Media (7 stages)
    ax_b.text(1.2, 83.0, "Media", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#111827")
    media = ["Murals", "Carving", "Clay Tablets", "Bamboo Slips", "Papermaking", "Print & TeX", "Gen-LLMs"]
    x_start = 10.5
    w_m = 11.4
    gap_m = 1.25
    for idx, m_txt in enumerate(media):
        xi = x_start + idx * (w_m + gap_m)
        draw_chip(xi, 75.0, w_m, 16.0, m_txt, highlight=(idx == 6))
        if idx < len(media) - 1:
            ax_b.plot([xi + w_m + 0.18, xi + w_m + gap_m - 0.18], [83.0, 83.0], color=C_SLATE, linewidth=0.95)

    # Track 2: Scientific Lingua Francas (6 stages)
    ax_b.text(1.2, 55.0, "Lingua", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#111827")
    linguas = ["Greek", "Latin", "Arabic", "French/German", "Global English", "Multilingual\nEra"]
    w_l = 13.45
    gap_l = 1.38
    for idx, l_txt in enumerate(linguas):
        xi = x_start + idx * (w_l + gap_l)
        draw_chip(xi, 47.0, w_l, 16.0, l_txt, highlight=(idx == 5))
        if idx < len(linguas) - 1:
            ax_b.plot([xi + w_l + 0.18, xi + w_l + gap_l - 0.18], [55.0, 55.0], color=C_SLATE, linewidth=0.95)

    # Zoom projection guides from Global English / Multilingual Era -> 1900-2026 Empirical Journal Axis
    ax_b.plot([76.5, 11.5], [46.2, 42.2], color=C_INDIGO, linestyle="--", linewidth=0.95, alpha=0.75)
    ax_b.plot([11.5, 11.5], [42.2, 31.5], color=C_INDIGO, linestyle="--", linewidth=0.95, alpha=0.75)
    ax_b.plot([98.0, 98.0], [46.2, 31.5], color=C_OCHRE, linestyle="--", linewidth=0.95)
    ax_b.text(54.5, 36.2, "Zoom: 126-yr audited scientific corpus (N = 1,065,777; 12,833 journals)", ha="center", va="center", fontsize=7.2, color=C_SLATE)

    # Track 3: 7 Audited 1900-2026 Regime Shifts (E1..E7)
    ax_b.text(1.2, 18.0, "Shifts", ha="left", va="center", fontsize=7.4, fontweight="bold", color="#111827")
    ax_b.plot([12.5, 96.5], [27.5, 27.5], color=C_INDIGO, linewidth=1.05, zorder=2)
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
        ax_b.plot([cx], [27.5], marker="D", markersize=4.2 if hi else 3.4, color=C_OCHRE if hi else C_INDIGO, zorder=4)
        draw_chip(xi, 4.5, w_m, 18.5, f"{e_top}\n{e_bot}", highlight=hi)

    fig.text(0.014, 0.968, "a", fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color="#111827")
    fig.text(0.014, 0.502, "b", fontsize=9.5, fontweight="bold", family="Times New Roman", va="top", ha="left", color="#111827")
    return save_fig_pair(fig, "Figure_6")


def main() -> None:
    f1 = build_figure_1()
    f2 = build_figure_2()
    f3 = build_figure_3()
    copy_locked_arch_figure_4()
    f5 = build_figure_5()
    f6 = build_figure_6()
    print("COMPILED_MAIN_FIGURES:", [str(x[0].name) for x in (f1, f2, f3, f5, f6)] + ["Figure_4.pdf"])


if __name__ == "__main__":
    main()
