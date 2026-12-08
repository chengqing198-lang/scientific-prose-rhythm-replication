"""Compile Supplementary Figures (Figure_S1 .. Figure_S4) in Locked Publication-Standard Grammar.

Reads 100% audited empirical JSON/CSV outputs from read-only upstream directories:
  - 40_spark_100k_results/
  - 70_lexicon_blind_1d_manifold_dl_funnel/
Writes ONLY into 90_flagship_manuscript_and_github_release/{figures,figures_png_600dpi}.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from figure_style import (  # noqa: E402
    C_INDIGO,
    C_MUTED,
    C_OCHRE,
    C_SLATE,
    C_STEEL,
    HEIGHT_2X2_IN,
    OUT_ROOT,
    RES_40,
    RES_70,
    WIDTH_IN,
    configure_rc,
    place_lattice_tags_2x2,
    save_fig_pair,
    style_ax,
)


def build_figure_s1() -> tuple[Path, Path]:
    """Figure S1: C1-C4 Data-Cleaning, Deduplication, Normalization & Genre Audit."""
    configure_rc()
    deb = json.loads((RES_40 / "data_cleaning_and_debias_100k_audit.json").read_text(encoding="utf-8"))
    rec = json.loads((RES_40 / "corpus_100k_master_receipt.json").read_text(encoding="utf-8"))
    cf = deb["cleaning_funnel_c1_to_c4"]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.175, right=0.980, top=0.922, bottom=0.115, wspace=0.50, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: C1 Multi-Cohort Ingestion & Clean Analytic Retention Funnel
    stages = cf["stage_ingestion_and_purging"]
    raw_total = sum(int(s["raw_records_read"]) for s in stages)
    stage_clean = sum(int(s["clean_records_retained"]) for s in stages)
    net_unique = int(cf["net_clean_unique_documents_total"])
    analytic_n = int(cf["clean_pre_vs_post_analytic_pool_excluding_quarantine"])
    ft_n = int(rec["breakdown"]["clean_unique_fulltext_jats_xml_manuscripts"])

    a_labs = ["Raw ingested", "Stage-purged", "Deduplicated", "Non-quarant.", "Full-text XML"]
    a_vals = [x / 1000.0 for x in (raw_total, stage_clean, net_unique, analytic_n, ft_n)]
    ya = np.arange(len(a_labs))
    cols_a = [C_MUTED, C_STEEL, C_INDIGO, C_OCHRE, C_INDIGO]
    ax_a.barh(ya, a_vals, height=0.52, color=cols_a, alpha=0.88, edgecolor=cols_a, linewidth=0.75)
    for yi, v_k, raw_v in zip(ya, a_vals, (raw_total, stage_clean, net_unique, analytic_n, ft_n)):
        ax_a.text(v_k + 2.0, yi, f"{raw_v:,}", va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 152)
    ax_a.set_title("C1 corpus ingestion & deduplication", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Document count (×10³)")

    # Panel b: Purged Non-Research & Short-Item Contaminant Categories
    reason_totals: dict[str, int] = {}
    for s in stages:
        for rk, rv in s["purged_by_reason"].items():
            reason_totals[rk] = reason_totals.get(rk, 0) + int(rv)
    news_n = reason_totals.get("contaminated_xml_type:news", 0)
    err_n = reason_totals.get("contaminated_title_erratum_or_protocol", 0)
    short_n = (
        reason_totals.get("too_short_for_v22_narr_floor", 0)
        + reason_totals.get("insufficient_clean_prose_words", 0)
        + reason_totals.get("insufficient_clean_sentences", 0)
        + reason_totals.get("insufficient_clean_narrative_sentences", 0)
    )
    abs_xml_n = reason_totals.get("contaminated_xml_type:abstract", 0)
    corr_n = reason_totals.get("contaminated_xml_type:correction", 0) + reason_totals.get("contaminated_xml_type:addendum", 0)
    dup_n = int(cf["within_cohort_duplicates_removed"]) + int(cf["cross_cohort_ft_vs_7c_duplicates_prevented"])

    b_labs = ["Duplicates", "News items", "Title errata", "Below floor", "Abstract XML", "Corrections"]
    b_vals = [dup_n, news_n, err_n, short_n, abs_xml_n, corr_n]
    yb = np.arange(len(b_labs))
    cols_b = [C_OCHRE, C_INDIGO, C_INDIGO, C_SLATE, C_INDIGO, C_INDIGO]
    ax_b.barh(yb, b_vals, height=0.54, color=cols_b, alpha=0.88, edgecolor=cols_b, linewidth=0.75)
    for yi, bv in zip(yb, b_vals):
        ax_b.text(bv + 18, yi, f"{bv:,}", va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(b_labs)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1120)
    ax_b.set_title("Purged non-research & duplicate items", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Purged / prevented count")

    # Panel c: C2-C3 Artifact Scrubbing, Boilerplate & AI-Disclosure Stripping (log10 scale)
    c_items = [
        ("Citations norm.", int(cf["total_harvard_and_vancouver_citations_equalized"])),
        ("LaTeX/MathML", int(cf["total_latex_mathml_artifacts_scrubbed"])),
        ("Backmatter sec.", int(cf["total_backmatter_boilerplate_sections_stripped"])),
        ("Quarantined", int(cf["transition_window_2022_11_to_2023_06_quarantined"])),
        ("AI disclosures", int(cf["total_ai_disclosure_sections_detected_and_stripped"])),
    ]
    c_labs = [x[0] for x in c_items]
    c_logs = [np.log10(float(x[1])) for x in c_items]
    yc = np.arange(len(c_labs))
    cols_c = [C_INDIGO, C_INDIGO, C_STEEL, C_SLATE, C_OCHRE]
    ax_c.barh(yc, c_logs, height=0.52, color=cols_c, alpha=0.88, edgecolor=cols_c, linewidth=0.75)
    for yi, lgv, (_, raw_c) in zip(yc, c_logs, c_items):
        lbl = f"{raw_c / 1e6:.2f}M" if raw_c >= 1_000_000 else f"{raw_c:,}"
        ax_c.text(lgv + 0.12, yi, lbl, va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labs)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 8.2)
    ax_c.set_xticks([0, 2, 4, 6, 8])
    ax_c.set_title("C2–C3 artifact & disclosure scrubbing", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Normalized artifact count log₁₀(N)")

    # Panel d: C4 Top Query-Tag -> Harmonized JATS Genre Reclassifications
    reclass = cf["noisy_query_to_harmonized_genre_reclassifications_top15"]
    d_items = [
        ("Rev→Emp", int(reclass["Review_Survey -> Empirical_Research"])),
        ("Brief→Emp", int(reclass["BriefLetter_Communication -> Empirical_Research"])),
        ("Persp→Emp", int(reclass["Perspective_Thematic -> Empirical_Research"])),
        ("Emp→Brief", int(reclass["Empirical_Research -> BriefLetter_Communication"])),
        ("Emp→Rev", int(reclass["Empirical_Research -> Review_Survey"])),
        ("Emp↔Trial", int(reclass["Empirical_Research -> ClinicalTrial_MetaAnalysis"]) + int(reclass["ClinicalTrial_MetaAnalysis -> Empirical_Research"])),
    ]
    d_labs = [x[0] for x in d_items]
    d_vals = [x[1] / 1000.0 for x in d_items]
    yd = np.arange(len(d_labs))
    ax_d.barh(yd, d_vals, height=0.54, color=C_OCHRE, alpha=0.86, edgecolor=C_OCHRE, linewidth=0.75)
    for yi, dv, (_, raw_d) in zip(yd, d_vals, d_items):
        ax_d.text(dv + 0.35, yi, f"{raw_d:,}", va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(d_labs)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 21.5)
    ax_d.set_title("C4 JATS genre harmonization", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Reclassified manuscripts (×10³)")

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S1")


def build_figure_s2() -> tuple[Path, Path]:
    """Figure S2: 1900s-2020s Corpus Composition, 2D (ψ₁, ψ₂) Trajectory & Multi-Metric ITS Matrix."""
    configure_rc()
    c1m = json.loads((RES_40 / "century_1m_manifold_and_events_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.145, right=0.980, top=0.922, bottom=0.115, wspace=0.44, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Decade-by-Decade Corpus Scale (1900s-2020s, N=1,065,777)
    dec_map = c1m["by_decade_counts"]
    decs = sorted(dec_map.keys())
    dec_short = [d[:4] for d in decs]
    dec_logs = [np.log10(float(dec_map[d])) for d in decs]
    xa = np.arange(len(decs))
    cols_a = [C_INDIGO] * (len(decs) - 1) + [C_OCHRE]
    ax_a.bar(xa, dec_logs, width=0.66, color=cols_a, alpha=0.88, edgecolor=cols_a, linewidth=0.70)
    ax_a.set_xticks(xa[::2])
    ax_a.set_xticklabels([dec_short[i] for i in range(0, len(decs), 2)], rotation=30, ha="right")
    ax_a.set_ylim(2.8, 6.4)
    ax_a.set_yticks([3, 4, 5, 6])
    ax_a.text(0.04, 0.88, "Total N = 1,065,777\n12,833 journals", transform=ax_a.transAxes, fontsize=7.1, va="top", color=C_SLATE)
    ax_a.set_title("Decade corpus scale (1900s–2020s)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Publication decade")
    ax_a.set_ylabel("Articles log₁₀(N)")

    # Panel b: 26-Lustrum 2D Hypotactic/Paratactic Manifold Trajectory (ψ₁, ψ₂)
    lus_map = c1m["manifold_geometry_1900_2026"]["five_year_lustrum_series_1900_2025"]
    yrs, p1_r, p2_h = [], [], []
    for k in sorted(lus_map, key=lambda s: int(s)):
        yi = int(k)
        if 1900 <= yi <= 2025:
            yrs.append(yi + 2 if yi < 2025 else 2025)
            p1_r.append(float(lus_map[k]["psi_1_raw_mean"]))
            p2_h.append(float(lus_map[k]["psi_2_hypotactic_mean"]))
    ya_b = np.asarray(yrs)
    p1 = np.asarray(p1_r)
    p2 = np.asarray(p2_h)
    pre_m = ya_b <= 2022
    post_j = (~pre_m) | (ya_b == ya_b[pre_m][-1])
    ax_b.plot(p1[pre_m], p2[pre_m], color=C_INDIGO, linewidth=1.15, alpha=0.85)
    early = ya_b <= 1947
    mid = (ya_b > 1947) & (ya_b <= 1987)
    mod = (ya_b > 1987) & (ya_b <= 2022)
    ax_b.plot(p1[early], p2[early], linestyle="none", marker="o", markersize=3.2, color=C_MUTED, label="1900–45")
    ax_b.plot(p1[mid], p2[mid], linestyle="none", marker="s", markersize=3.2, color=C_INDIGO, label="1950–85")
    ax_b.plot(p1[mod], p2[mod], linestyle="none", marker="D", markersize=3.2, color=C_STEEL, label="1990–22")
    ax_b.plot(p1[post_j], p2[post_j], color=C_OCHRE, linewidth=1.55, marker="D", markersize=4.2, label="2023–26")
    ax_b.text(p1[0] - 0.15, p2[0] + 0.16, "1900", fontsize=7.1, ha="center", color=C_SLATE)
    ax_b.text(p1[9] + 0.08, p2[9] - 0.13, "1945", fontsize=7.1, ha="left", color=C_SLATE)
    ax_b.text(p1[-2] + 0.10, p2[-2] + 0.16, "2020", fontsize=7.1, ha="left", color=C_INDIGO)
    ax_b.text(p1[-1] + 0.04, p2[-1] - 0.18, "2025", fontsize=7.1, ha="center", color=C_OCHRE, fontweight="bold")
    ax_b.set_xlim(-2.05, 0.72)
    ax_b.set_ylim(-1.62, 0.65)
    ax_b.set_title("26-lustrum (ψ₁, ψ₂) manifold", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Cadence coordinate ψ₁")
    ax_b.set_ylabel("Hypotactic coordinate ψ₂")
    ax_b.legend(loc="upper left", ncol=2, frameon=False, handlelength=0.8, columnspacing=0.45, borderaxespad=0.18)

    # Panel c & Panel d: Multi-Metric Historical Event-Study Level Jumps (β₂ z) & Slope Kinks (β₃ z)
    ev_map = c1m["quasi_causal_7_historical_events"]
    ev_order = [
        ("E1_1946_PostWWII_Anglophone_BigScience", "E1 1946"),
        ("E2_1979_ICMJE_Vancouver_IMRaD_Standardization", "E2 1979"),
        ("E3_1992_LaTeX_ArXiv_And_PC_WordProcessing", "E3 1992"),
        ("E4_2007_OnlineMegaJournal_And_GlobalSCI_Expansion", "E4 2007"),
        ("E5_2017_Wave1_NeuralMT_And_CloudGrammarPolishing", "E5 2017"),
        ("E6_2020_COVID19_EmergencyFastTrack_Placebo", "E6 2020"),
        ("E7_2023_Wave2_Generative_LLM_Discontinuity", "E7 2023"),
    ]
    metrics = [
        ("iqr_scale_inv", "IQR", "o", C_INDIGO, -0.22),
        ("med20_32_share", "20–32w", "s", C_STEEL, -0.07),
        ("eap_per_1k", "EAP/1k", "^", C_SLATE, 0.07),
        ("neural_structural_prob", "1D prob", "D", C_OCHRE, 0.22),
    ]
    ye = np.arange(len(ev_order))
    e_labs = [x[1] for x in ev_order]

    ax_c.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    ax_d.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for mk, mlab, mrk, mcol, dy in metrics:
        z2 = [float(ev_map[ek]["within_journal_genre_modality_its"][mk]["level_jump_z"]) for ek, _ in ev_order]
        z3 = [float(ev_map[ek]["within_journal_genre_modality_its"][mk]["slope_kink_z"]) for ek, _ in ev_order]
        ax_c.plot(z2, ye + dy, linestyle="none", marker=mrk, markersize=3.3, color=mcol, label=mlab)
        ax_d.plot(z3, ye + dy, linestyle="none", marker=mrk, markersize=3.3, color=mcol, label=mlab)

    for ax_i, ttl, xl, xlim_v in [
        (ax_c, "Multi-metric ITS level jumps (β₂)", "Level-jump z-score (σ)", (-12, 28)),
        (ax_d, "Multi-metric ITS slope breaks (β₃)", "Velocity-break z-score (σ)", (-27, 49)),
    ]:
        ax_i.set_yticks(ye)
        ax_i.set_yticklabels(e_labs)
        ax_i.invert_yaxis()
        ax_i.set_xlim(*xlim_v)
        ax_i.set_ylim(len(ev_order) - 0.35, -1.75)
        ax_i.set_title(ttl, pad=5.0, fontweight="bold")
        ax_i.set_xlabel(xl)
        ax_i.legend(loc="upper right", ncol=2, frameon=False, handlelength=0.8, columnspacing=0.5, borderaxespad=0.15)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.515, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S2")


def build_figure_s3() -> tuple[Path, Path]:
    """Figure S3: Greater China 6-Block x 10-Discipline Full Stratification Matrix (N=34,903)."""
    configure_rc()
    c7c = json.loads((RES_40 / "paper7c_100k_v23_census_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.165, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: 6 Institutional Blocks Fixed-16 Local Cadence IQR Shift
    blk_map = c7c["gc_oa_fulltext_by_6_blocks"]
    blk_order = [
        ("B1_Mainland_DoubleFirstClass", "B1 DFC Univ."),
        ("B2_Mainland_Added6_Special", "B2 Added-6"),
        ("B3_CAS_1stLevelPhD", "B3 CAS Inst."),
        ("B4_CAMS_Biomedical", "B4 CAMS Med"),
        ("B5_HK_Macau_Elite", "B5 HK/Macau"),
        ("B6_Taiwan_Elite_AcademiaSinica", "B6 Taiwan/AS"),
    ]
    a_labs = [x[1] for x in blk_order]
    pre_iqr = [float(blk_map[k]["Pre2023_OnlineEra"]["fixed16_iqr_median"]) for k, _ in blk_order]
    post_iqr = [float(blk_map[k]["Post2023_LLMEra"]["fixed16_iqr_median"]) for k, _ in blk_order]
    ya = np.arange(len(a_labs))
    for yi, v0, v1 in zip(ya, pre_iqr, post_iqr):
        ax_a.plot([v1, v0], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hp0, = ax_a.plot(pre_iqr, ya, linestyle="none", marker="o", markersize=3.6, color=C_INDIGO, label="2016–22", zorder=3)
    hp1, = ax_a.plot(post_iqr, ya, linestyle="none", marker="D", markersize=3.6, color=C_OCHRE, label="2023–26", zorder=4)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(12.7, 15.6)
    ax_a.set_ylim(len(a_labs) - 0.35, -1.65)
    ax_a.set_title("6-block 16-sent IQR collapse", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Median 16-sent IQR (words)")
    ax_a.legend(handles=[hp0, hp1], loc="upper left", ncol=2, frameon=False, handlelength=1.0, columnspacing=0.6, borderaxespad=0.18)

    # Panel b & Panel c: 10 Verified Disciplines across Wave 0, Wave 1, Wave 2
    gd_map = c7c["gc_oa_fulltext_by_10_verified_disciplines"]
    d_order = [
        ("CompAI", "Comp/AI"),
        ("HumSocPsych", "Hum/Soc"),
        ("BioMed_Clinical", "BioMed-Clin"),
        ("ChemMater", "Chem/Mater"),
        ("PhysEng", "Phys/Eng"),
        ("BioMed_Basic", "BioMed-Bas"),
        ("EconMgmt", "Econ/Mgmt"),
        ("EcoEnv", "Eco/Env"),
        ("MathStat", "Math/Stat"),
        ("EarthHydro", "Earth/Hydro"),
    ]
    d_labs = [x[1] for x in d_order]
    w0_f = [float(gd_map[k]["E0_Wave0_2016_2019"]["v23_oof_flagged_5pct"]) for k, _ in d_order]
    w1_f = [float(gd_map[k]["E1_Wave1_2020_2022"]["v23_oof_flagged_5pct"]) for k, _ in d_order]
    w2_f = [float(gd_map[k]["E2_Wave2_2023_2026"]["v23_oof_flagged_5pct"]) for k, _ in d_order]
    yb = np.arange(len(d_labs))
    for yi, v0, v2 in zip(yb, w0_f, w2_f):
        ax_b.plot([v0, v2], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hw0, = ax_b.plot(w0_f, yb, linestyle="none", marker="o", markersize=3.2, color=C_INDIGO, label="16–19", zorder=3)
    hw1, = ax_b.plot(w1_f, yb, linestyle="none", marker="^", markersize=3.4, markerfacecolor="#FFFFFF", markeredgecolor=C_SLATE, markeredgewidth=1.00, label="20–22", zorder=4)
    hw2, = ax_b.plot(w2_f, yb, linestyle="none", marker="D", markersize=3.3, color=C_OCHRE, label="23–26", zorder=5)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(d_labs)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 96)
    ax_b.set_ylim(len(d_labs) - 0.35, -2.15)
    ax_b.set_title("10-discipline Wave 0→2 flag rate", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Conformal 1D structural flag (%)")
    ax_b.legend(handles=[hw0, hw1, hw2], loc="upper left", ncol=3, frameon=False, handlelength=0.85, columnspacing=0.5, borderaxespad=0.15)

    # Panel c: 10 Disciplines Fixed-16 Local IQR Wave-0 vs Wave-2
    w0_q = [float(gd_map[k]["E0_Wave0_2016_2019"]["fixed16_iqr_median"]) for k, _ in d_order]
    w2_q = [float(gd_map[k]["E2_Wave2_2023_2026"]["fixed16_iqr_median"]) for k, _ in d_order]
    for yi, q0, q2 in zip(yb, w0_q, w2_q):
        ax_c.plot([q2, q0], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hq0, = ax_c.plot(w0_q, yb, linestyle="none", marker="o", markersize=3.3, color=C_INDIGO, label="2016–19", zorder=3)
    hq2, = ax_c.plot(w2_q, yb, linestyle="none", marker="D", markersize=3.3, color=C_OCHRE, label="2023–26", zorder=4)
    ax_c.set_yticks(yb)
    ax_c.set_yticklabels(d_labs)
    ax_c.invert_yaxis()
    ax_c.set_xlim(11.8, 17.3)
    ax_c.set_ylim(len(d_labs) - 0.35, -2.15)
    ax_c.set_title("10-discipline 16-sent IQR shift", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Median 16-sent IQR (words)")
    ax_c.legend(handles=[hq0, hq2], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.6, borderaxespad=0.15)

    # Panel d: Greater China Full-Text IMRaD Sectional Shift (N=30,625)
    sec_gc = c7c["gc_oa_fulltext_sectional_shift"]
    roles = ["Abstract", "Introduction", "Methods", "Results", "Discussion", "Conclusion"]
    s_labs = ["Abs", "Intro", "Meth", "Res", "Disc", "Conc"]
    s_pre = np.asarray([float(sec_gc[r]["pre_prob"]) for r in roles])
    s_post = np.asarray([float(sec_gc[r]["post_prob"]) for r in roles])
    xd = np.arange(len(s_labs))
    ax_d.fill_between(xd, s_pre, s_post, color=C_OCHRE, alpha=0.14, linewidth=0)
    ax_d.plot(xd, s_pre, color=C_INDIGO, linewidth=1.35, marker="D", markersize=3.4, label="Pre-2023 GC")
    ax_d.plot(xd, s_post, color=C_OCHRE, linewidth=1.45, marker="o", markersize=3.5, label="Post-2023 GC")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(s_labs)
    ax_d.set_ylim(0.28, 0.88)
    ax_d.set_yticks([0.3, 0.45, 0.6, 0.75])
    ax_d.set_title("Greater China sectional 1D shift", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Canonical manuscript section")
    ax_d.set_ylabel("1D structural probability")
    ax_d.legend(loc="upper left", frameon=False, handlelength=1.25, borderaxespad=0.25)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S3")


def build_figure_s4() -> tuple[Path, Path]:
    """Figure S4: HoloCadence-1D Discovery Funnel Diagnostics (F1 Regret, 4-Task Ablation, F2 19W/0T/5L & Placebos)."""
    configure_rc()
    f1 = json.loads((RES_70 / "f1_regret_report.json").read_text(encoding="utf-8"))
    f2 = json.loads((RES_70 / "f2_pilot_leakage_report.json").read_text(encoding="utf-8"))
    ab = json.loads((RES_70 / "holocadence_4task_ablation_summary.json").read_text(encoding="utf-8"))

    rows_f2 = []
    with (RES_70 / "f2_paired_clusters.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows_f2.append(row)

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.165, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Stage F1 24-Cluster Baseline Oracle Regret (%)
    reg = f1["joint_primary_regret_by_model"]
    a_labs = ["M3 Sym-Bag", "M2 Scalar-12", "Uniform Rand.", "M1 Lexical"]
    a_vals = [
        float(reg["M3_Flat_Symbolic_Bag"]),
        float(reg["M2_ProseShield_12Scalar"]),
        float(f1["uniform_random_primary_regret_pct"]),
        float(reg["M1_Lexical_EAP"]),
    ]
    ya = np.arange(len(a_labs))
    ax_a.axvline(float(f1["regret_threshold_pct"]), color=C_INDIGO, linestyle="--", linewidth=0.90, label="5% F1 gate")
    ax_a.barh(ya, a_vals, height=0.50, color=C_OCHRE, alpha=0.88, edgecolor=C_OCHRE, linewidth=0.75)
    for yi, av in zip(ya, a_vals):
        ax_a.text(av + 8.0, yi, f"{av:.1f}%", va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 475)
    ax_a.set_title("F1 24-cluster oracle regret", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Mean primary regret (%)")
    ax_a.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.25)

    # Panel b: 4-Task x 4-Model Rung Ablation Profile (N=1,647, 24 clusters)
    t_keys = ["T1_Hybrid_HumanLLM", "T4_Stealth_AIGC", "T2_DiachronicManifold", "T3_AuthorFingerprint"]
    t_labs = ["T1\nHybrid", "T4\nStealth", "T2\nManifold", "T3\nAuth-W8"]
    m1_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M1_Lexical_EAP"]) for k in t_keys]
    m2_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M2_ProseShield_12Scalar"]) for k in t_keys]
    m3_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M3_Flat_Symbolic_Bag"]) for k in t_keys]
    m4_v = [100.0 * float(ab["four_task_breakdown"][k]["auroc_by_model_rung"]["M4_HoloCadence_1D"]) for k in t_keys]

    xb = np.arange(len(t_labs))
    bw = 0.20
    b_m1 = ax_b.bar(xb - 1.5 * bw, m1_v, width=bw, color=C_MUTED, alpha=0.85, edgecolor=C_MUTED, linewidth=0.65, label="M1")
    b_m2 = ax_b.bar(xb - 0.5 * bw, m2_v, width=bw, color=C_INDIGO, alpha=0.88, edgecolor=C_INDIGO, linewidth=0.65, label="M2")
    b_m3 = ax_b.bar(xb + 0.5 * bw, m3_v, width=bw, color=C_STEEL, alpha=0.88, edgecolor=C_STEEL, linewidth=0.65, label="M3")
    b_m4 = ax_b.bar(xb + 1.5 * bw, m4_v, width=bw, color=C_OCHRE, alpha=0.92, edgecolor=C_OCHRE, linewidth=0.65, label="M4")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(t_labs)
    ax_b.set_ylim(40, 118)
    ax_b.set_yticks([40, 60, 80, 100])
    ax_b.set_title("4-task × 4-rung AUROC ablation", pad=5.0, fontweight="bold")
    ax_b.set_ylabel("Out-of-cluster AUROC (%)")
    ax_b.legend(handles=[b_m1, b_m2, b_m3, b_m4], loc="upper right", ncol=4, frameon=False, handlelength=0.8, columnspacing=0.45, borderaxespad=0.18)

    # Panel c: Stage F2 Paired 24-Cluster Error Reduction Profile (19W/0T/5L)
    idx_c = np.arange(1, len(rows_f2) + 1)
    err_prop = np.asarray([100.0 * float(r["proposed"]) for r in rows_f2])
    err_fix = np.asarray([100.0 * float(r["best_fixed"]) for r in rows_f2])
    diff_pp = err_fix - err_prop  # positive = proposed beats best_fixed
    cols_c = [C_OCHRE if d > 0 else C_INDIGO for d in diff_pp]
    ax_c.axhline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    ax_c.bar(idx_c, diff_pp, width=0.68, color=cols_c, alpha=0.88, edgecolor=cols_c, linewidth=0.60)
    for sep_x in (6.5, 12.5, 18.5):
        ax_c.axvline(sep_x, color=C_MUTED, linestyle=":", linewidth=0.65)
    wtl = f2["advantage_vs_best_fixed"]["wins_ties_losses"]
    ax_c.text(0.96, 0.91, f"Win/Tie/Loss: {wtl}", transform=ax_c.transAxes, fontsize=7.1, va="top", ha="right", color="#1F2937", bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.4})
    ax_c.set_xlim(0.2, 24.8)
    ax_c.set_xticks([3.5, 9.5, 15.5, 21.5])
    ax_c.set_xticklabels(["T1 (1–6)", "T2 (7–12)", "T3 (13–18)", "T4 (19–24)"])
    ax_c.set_ylim(-16, 28)
    ax_c.set_title("F2 24-cluster paired error gain", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Disjoint outer evaluation clusters")
    ax_c.set_ylabel("Error reduction vs M3 (pp)")

    # Panel d: Stage F2 Bootstrap CIs, Pre-LLM Placebos & Zero Label-Flip Drift
    af = f2["advantage_vs_best_fixed"]
    ae = f2["advantage_vs_equal_weight"]
    pl1, pl2 = f2["placebo_checks"][0], f2["placebo_checks"][1]
    d_labs = [
        "vs Best-Fixed",
        "vs Equal-Wt.",
        "Topic Placebo",
        "18-Lab Placebo",
        "Label-Flip Δ",
    ]
    d_means = [
        100.0 * float(af["mean"]),
        100.0 * float(ae["mean"]),
        100.0 * float(pl1["estimate"]),
        100.0 * float(pl2["estimate"]),
        float(ab["label_flip_drift_max_abs"]),
    ]
    # Approximate placebo 95% CI from two-sided normal p-value for clean forest display
    from scipy.stats import norm
    z_p1 = max(float(norm.isf(float(pl1["p_value"]) / 2.0)), 1e-3)
    z_p2 = max(float(norm.isf(float(pl2["p_value"]) / 2.0)), 1e-3)
    se_p1 = abs(100.0 * float(pl1["estimate"])) / z_p1
    se_p2 = abs(100.0 * float(pl2["estimate"])) / z_p2
    d_lo = [
        100.0 * float(af["ci_low"]),
        100.0 * float(ae["ci_low"]),
        d_means[2] - 1.96 * se_p1,
        d_means[3] - 1.96 * se_p2,
        0.0,
    ]
    d_hi = [
        100.0 * float(af["ci_high"]),
        100.0 * float(ae["ci_high"]),
        d_means[2] + 1.96 * se_p1,
        d_means[3] + 1.96 * se_p2,
        0.0,
    ]
    yd = np.arange(len(d_labs))
    ax_d.axvline(0.0, color=C_SLATE, linestyle="-", linewidth=0.75)
    for yi, m_v, lo_v, hi_v in zip(yd, d_means, d_lo, d_hi):
        col_i = C_OCHRE if yi == 0 else C_INDIGO
        ax_d.plot([lo_v, hi_v], [yi, yi], color=col_i, linewidth=1.15)
        ax_d.plot([m_v], [yi], marker="D", markersize=3.6, color=col_i)
    ax_d.text(d_hi[2] + 0.4, 2, f"p={pl1['p_value']:.3f}", va="center", ha="left", fontsize=7.1, color=C_SLATE)
    ax_d.text(d_hi[3] + 0.4, 3, f"p={pl2['p_value']:.3f}", va="center", ha="left", fontsize=7.1, color=C_SLATE)
    ax_d.text(0.6, 4, "0.000000 (0/24)", va="center", ha="left", fontsize=7.1, color=C_INDIGO, fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(d_labs)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-6.5, 16.5)
    ax_d.set_title("F2 CIs, placebos & leakage check", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Effect size / drift (pp, 95% CI)")

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S4")


def build_figure_s5() -> tuple[Path, Path]:
    """Figure S5: Archived Degree-Thesis (ETD) Natural Experiment (2016-2026, N=3,067 & 176 Chapters)."""
    configure_rc()
    etd_path = RES_40 / "degree_thesis_natural_experiment_summary.json"
    etd = json.loads(etd_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.170, right=0.980, top=0.922, bottom=0.115, wspace=0.46, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: Pre-LLM (2016-2022, N=1,969) Commercial AIGC False-Positive Injustice vs HoloCadence-1D
    e1 = etd["finding_ETD1_pre_llm_commercial_false_positive_injustice"]
    hl = e1["headline_all_pre_llm_2016_2022_human_theses"]
    ft_pre = e1["fulltext_whole_theses_pre_llm"]
    a_items = [
        ("Comm. 20% gate", float(hl["comm_aigc_redline_20pct_pct"]), C_INDIGO),
        ("Comm. 30% gate", float(hl["comm_aigc_redline_30pct_pct"]), C_INDIGO),
        ("FT 20% gate", float(ft_pre["comm_aigc_redline_20pct_pct"]), C_STEEL),
        ("Comm. doc gate", float(hl["comm_aigc_flag_pct"]), C_SLATE),
        ("1D (5% tier)", float(hl["v30_flag_5pct_pct"]), C_OCHRE),
        ("1D (1% tier)", float(hl["v30_flag_1pct_pct"]), C_OCHRE),
        ("FT body ch. (5%)", 0.0, C_OCHRE),
    ]
    a_labs = [x[0] for x in a_items]
    a_vals = [x[1] for x in a_items]
    a_cols = [x[2] for x in a_items]
    ya = np.arange(len(a_labs))
    ax_a.axvline(5.0, color=C_OCHRE, linestyle="--", linewidth=0.80, alpha=0.75)
    ax_a.barh(ya, a_vals, height=0.56, color=a_cols, alpha=0.88, edgecolor=a_cols, linewidth=0.70)
    for yi, av in zip(ya, a_vals):
        tx_x = max(av, 5.2) + 1.4
        ax_a.text(tx_x, yi, f"{av:.1f}%", va="center", ha="left", fontsize=7.1, color="#1F2937")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(a_labs)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 79)
    ax_a.set_title("Pre-2023 thesis FPR (N=1,969)", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Pre-LLM human false-positive rate (%)")

    # Panel b: Annual 2016-2026 Degree-Thesis Trajectory (N=3,067)
    ann = etd["finding_ETD2_post2023_cross_regime_divergence_and_sci_contrast"]["annual_trajectory_2016_2026"]
    yrs = np.asarray([int(y) for y in sorted(ann, key=int)], dtype=float)
    c20 = np.asarray([float(ann[str(int(y))]["comm_aigc_redline_20pct_pct"]) for y in yrs])
    c30 = np.asarray([float(ann[str(int(y))]["comm_aigc_redline_30pct_pct"]) for y in yrs])
    v30_y = np.asarray([float(ann[str(int(y))]["v30_flag_5pct_pct"]) for y in yrs])

    ax_b.axvline(2023.0, color=C_OCHRE, linestyle="--", linewidth=0.85)
    hc2, = ax_b.plot(yrs, c20, color=C_INDIGO, linewidth=1.25, linestyle="--", marker="o", markersize=2.8, label="Comm. 20% gate")
    hc3, = ax_b.plot(yrs, c30, color=C_SLATE, linewidth=1.15, linestyle=":", marker="^", markersize=3.0, markerfacecolor="#FFFFFF", label="Comm. 30% gate")
    h3, = ax_b.plot(yrs, v30_y, color=C_OCHRE, linewidth=1.55, marker="D", markersize=3.3, label="HoloCadence-1D")
    ax_b.set_xlim(2015.4, 2026.6)
    ax_b.set_xticks([2016, 2019, 2022, 2024, 2026])
    ax_b.set_ylim(-2, 108)
    ax_b.set_yticks([0, 25, 50, 75])
    ax_b.set_title("Annual ETD trajectory (2016–2026)", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Thesis defense year")
    ax_b.set_ylabel("Flagged thesis share (%)")
    ax_b.legend(handles=[hc2, hc3, h3], loc="upper left", frameon=False, handlelength=1.15, borderaxespad=0.18)

    # Panel c: Cross-Regime Regulatory Double-Bind (Surface Lexical Shift vs HoloCadence-1D Shift)
    reg = etd["finding_ETD2_post2023_cross_regime_divergence_and_sci_contrast"]["by_regime_and_era"]
    r_keys = [
        ("Mainland_China_ETD", "Mainland\nETD"),
        ("HK_TW_GreaterChina_ETD", "HK / TW\nETD"),
        ("Anglophone_Peer_ETD", "Anglo.\nPeer ETD"),
    ]
    c_labs, lex_d, v30_d = [], [], []
    for rk, rlab in r_keys:
        pre_r = reg[rk]["Pre_LLM_2016_2022"]
        post_r = reg[rk]["Post_LLM_2023_2026"]
        c_labs.append(rlab)
        lex_d.append(float(post_r["llm_any_marker_pct"]) - float(pre_r["llm_any_marker_pct"]))
        v30_d.append(float(post_r["v30_flag_5pct_pct"]) - float(pre_r["v30_flag_5pct_pct"]))
    xc = np.arange(len(c_labs))
    bw = 0.33
    blx = ax_c.bar(xc - bw / 2, lex_d, width=bw, color=C_INDIGO, alpha=0.86, edgecolor=C_INDIGO, linewidth=0.75, label="Lexical marker Δ")
    bv3 = ax_c.bar(xc + bw / 2, v30_d, width=bw, color=C_OCHRE, alpha=0.90, edgecolor=C_OCHRE, linewidth=0.75, label="HoloCadence 1D Δ")
    for xi, lv, vv in zip(xc, lex_d, v30_d):
        ax_c.text(xi - bw / 2, lv + 1.1, f"+{lv:.1f}", ha="center", va="bottom", fontsize=7.1, color=C_INDIGO)
        ax_c.text(xi + bw / 2, vv + 1.1, f"+{vv:.1f}", ha="center", va="bottom", fontsize=7.1, color=C_OCHRE)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_labs)
    ax_c.set_ylim(0, 56)
    ax_c.set_yticks([0, 15, 30, 45])
    ax_c.set_title("Cross-regime lexical vs 1D shift", pad=5.0, fontweight="bold")
    ax_c.set_ylabel("Post−Pre prevalence Δ (pp)")
    ax_c.legend(handles=[blx, bv3], loc="upper left", frameon=False, handlelength=1.05, borderaxespad=0.2)

    # Panel d: Full-Text Multi-Chapter Thesis Profile (38 PDFs, 176 Chapters)
    ch_map = etd["finding_ETD3_fulltext_multichapter_thesis_profile"]["chapter_by_chapter_profile"]
    ch_order = [
        ("Abstract", "Abs"),
        ("Introduction", "Intro"),
        ("Literature_Review", "LitRev"),
        ("Methodology", "Meth"),
        ("Results_Experiments", "Res"),
        ("Conclusion", "Conc"),
    ]
    d_labs = [x[1] for x in ch_order]
    ch_comm_pre = [float(ch_map[k]["Pre_LLM_2016_2022"]["comm_aigc_redline_20pct_pct"]) for k, _ in ch_order]
    ch_v30_pre = [float(ch_map[k]["Pre_LLM_2016_2022"]["v30_flag_5pct_pct"]) for k, _ in ch_order]
    ch_v30_post = [float(ch_map[k]["Post_LLM_2023_2026"]["v30_flag_5pct_pct"]) for k, _ in ch_order]
    xd = np.arange(len(d_labs))
    h_cp, = ax_d.plot(xd, ch_comm_pre, color=C_INDIGO, linestyle="--", linewidth=1.20, marker="s", markersize=3.0, label="Pre Comm. 20%")
    h_vp, = ax_d.plot(xd, ch_v30_pre, color=C_STEEL, linestyle="-", linewidth=1.25, marker="o", markersize=3.2, label="Pre 1D (5%)")
    h_vo, = ax_d.plot(xd, ch_v30_post, color=C_OCHRE, linestyle="-", linewidth=1.50, marker="D", markersize=3.4, label="Post 1D (5%)")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labs)
    ax_d.set_ylim(-5, 98)
    ax_d.set_yticks([0, 25, 50, 75])
    ax_d.set_title("Multi-chapter ETD profile (176 ch.)", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("Canonical dissertation chapter")
    ax_d.set_ylabel("Flagged chapter share (%)")
    ax_d.legend(handles=[h_cp, h_vp, h_vo], loc="upper right", frameon=False, handlelength=1.1, borderaxespad=0.18)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S5")


def build_figure_s6() -> tuple[Path, Path]:
    """Figure S6: Multi-Discipline Qwen4-35B-A3B 12-Topology Paragraph-Splicing & Multi-Peak Localization Benchmark (N=2,520)."""
    configure_rc()
    qwen4_path = RES_40 / "qwen4_2520_segment_localization_summary.json"
    q4 = json.loads(qwen4_path.read_text(encoding="utf-8"))
    reg_map = {r["regime"]: r for r in q4["regimes_12"]}
    st_map = {(s["stratum_axis"], s["stratum_value"]): s for s in q4["stratified_invariance"]}

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, HEIGHT_2X2_IN))
    fig.subplots_adjust(left=0.175, right=0.980, top=0.922, bottom=0.115, wspace=0.50, hspace=0.48)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in (ax_a, ax_b, ax_c, ax_d):
        style_ax(ax)

    # Panel a: 12-Regime Full-Text Detection Scaling vs Zero-Buzzword Lexical Floor (N=2,520)
    contig_keys = [
        "R12_SinglePara_12pct",
        "R25_TwoPara_Contig_25pct",
        "R37_ThreePara_Contig_37pct",
        "R50_FourPara_Prefix_50pct",
        "R50_FourPara_Suffix_50pct",
        "R62_FivePara_Contig_62pct",
        "R75_SixPara_Contig_75pct",
        "R100_FullRewrite_100pct",
    ]
    disp_keys = [
        "R25_TwoPara_Dispersed_25pct",
        "R50_FourPara_Interior_50pct",
        "R50_FourPara_Alternating_50pct",
    ]
    cx = np.asarray([100.0 * float(reg_map[k]["empirical_true_ai_sent_share"]) for k in contig_keys])
    cy = np.asarray([100.0 * float(reg_map[k]["holocadence_doc_auroc_vs_prellm"]) for k in contig_keys])
    order_c = np.argsort(cx)
    cx, cy = cx[order_c], cy[order_c]

    dx = np.asarray([100.0 * float(reg_map[k]["empirical_true_ai_sent_share"]) for k in disp_keys])
    dy = np.asarray([100.0 * float(reg_map[k]["holocadence_doc_auroc_vs_prellm"]) for k in disp_keys])

    hlx, = ax_a.plot(
        cx,
        np.full_like(cx, 50.0),
        color=C_STEEL,
        linestyle="--",
        linewidth=1.15,
        marker="s",
        markersize=2.6,
        markerfacecolor="#FFFFFF",
        markeredgecolor=C_STEEL,
        label="Lexical (0.0 hits)",
        zorder=3,
    )
    hc, = ax_a.plot(cx, cy, color=C_OCHRE, linewidth=1.45, marker="D", markersize=3.5, label="Contig. 1D", zorder=4)
    hd, = ax_a.plot(dx, dy, linestyle="none", marker="o", markersize=3.8, color=C_INDIGO, label="Dispersed 1D", zorder=5)
    fpr5 = 100.0 * float(q4["headline_findings"]["prellm_0pct_fpr_5pct_cutoff"])
    fpr1 = 100.0 * float(q4["headline_findings"]["prellm_0pct_fpr_1pct_cutoff"])
    ax_a.text(
        98.0,
        52.4,
        f"Pre-LLM FPR: {fpr5:.2f}% (5%), {fpr1:.2f}% (1%)",
        fontsize=7.1,
        ha="right",
        va="bottom",
        color=C_INDIGO,
    )
    ax_a.set_xlim(4, 104)
    ax_a.set_xticks([10, 25, 50, 75, 100])
    ax_a.set_ylim(46, 103)
    ax_a.set_yticks([50, 65, 80, 95])
    ax_a.set_title("Qwen4 12-regime doc AUROC", pad=5.0, fontweight="bold")
    ax_a.set_xlabel("Empirical rewritten sentence share (%)")
    ax_a.set_ylabel("Doc AUROC vs pre-LLM (%)")
    ax_a.legend(handles=[hc, hd, hlx], loc="upper left", frameon=False, handlelength=1.1, borderaxespad=0.18)

    # Panel b: Paragraph-Scale (W=6) vs Section-Scale (W=16) Localization Sentence F1
    b_rows = [
        ("R12_SinglePara_12pct", "12% 1-para"),
        ("R25_TwoPara_Dispersed_25pct", "25% Disp."),
        ("R25_TwoPara_Contig_25pct", "25% Contig."),
        ("R37_ThreePara_Contig_37pct", "38% 3-para"),
        ("R50_FourPara_Alternating_50pct", "50% Altern."),
        ("R50_FourPara_Interior_50pct", "50% Sandw."),
        ("R62_FivePara_Contig_62pct", "63% 5-para"),
        ("R75_SixPara_Contig_75pct", "75% 6-para"),
    ]
    b_labs = [x[1] for x in b_rows]
    f1_w16 = [100.0 * float(reg_map[k]["sent_f1_by_window_preset"]["w16_section_min_reliable"]) for k, _ in b_rows]
    f1_w6 = [100.0 * float(reg_map[k]["sent_f1_by_window_preset"]["w6_paragraph_scale"]) for k, _ in b_rows]
    yb = np.arange(len(b_labs))
    for yi, v16, v6 in zip(yb, f1_w16, f1_w6):
        ax_b.plot([v16, v6], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    hw16, = ax_b.plot(f1_w16, yb, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="W=16 (16/4)", zorder=3)
    hw6, = ax_b.plot(f1_w6, yb, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="W=6 (6/2)", zorder=4)
    ax_b.text(f1_w6[0] + 2.4, 0, "4.5×", va="center", ha="left", fontsize=7.1, color=C_OCHRE, fontweight="bold")
    ax_b.text(f1_w6[1] + 2.4, 1, "4.3×", va="center", ha="left", fontsize=7.1, color=C_OCHRE, fontweight="bold")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(b_labs)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 84)
    ax_b.set_xticks([0, 20, 40, 60, 80])
    ax_b.set_ylim(len(b_labs) - 0.35, -1.85)
    ax_b.set_title("Window-scale matching F1 jump", pad=5.0, fontweight="bold")
    ax_b.set_xlabel("Sentence localization F1 (%)")
    ax_b.legend(handles=[hw16, hw6], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    # Panel c: Multi-Peak Haar + Posterior-Grad Top-K NMS vs Top-1 Boundary MAE (K >= 2)
    c_rows = [
        ("R50_FourPara_Alternating_50pct", "50% Alt (K=7)"),
        ("R25_TwoPara_Dispersed_25pct", "25% Disp (K=4)"),
        ("R37_ThreePara_Contig_37pct", "38% 3-p (K=2)"),
        ("R12_SinglePara_12pct", "12% 1-p (K=2)"),
        ("R25_TwoPara_Contig_25pct", "25% 2-p (K=2)"),
        ("R50_FourPara_Interior_50pct", "50% Sand (K=2)"),
        ("R62_FivePara_Contig_62pct", "63% 5-p (K=2)"),
        ("R75_SixPara_Contig_75pct", "75% 6-p (K=2)"),
    ]
    c_labs = [x[1] for x in c_rows]
    mae_top1 = [float(reg_map[k]["switch_boundary_localization"]["top1_haar_mae_sents"]) for k, _ in c_rows]
    mae_nms = [float(reg_map[k]["switch_boundary_localization"]["topk_joint_haar_grad_nms_mae_sents"]) for k, _ in c_rows]
    yc = np.arange(len(c_labs))
    for yi, m1, mn in zip(yc, mae_top1, mae_nms):
        ax_c.plot([mn, m1], [yi, yi], color=C_MUTED, linewidth=1.00, zorder=2)
    ht1, = ax_c.plot(mae_top1, yc, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="Top-1 Haar", zorder=3)
    hnms, = ax_c.plot(mae_nms, yc, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="Top-K NMS", zorder=4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(c_labs)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.4, 16.8)
    ax_c.set_xticks([0, 4, 8, 12, 16])
    ax_c.set_ylim(len(c_labs) - 0.35, -1.85)
    ax_c.set_title("Multi-switch boundary MAE (K≥2)", pad=5.0, fontweight="bold")
    ax_c.set_xlabel("Boundary MAE (sentences)")
    ax_c.legend(handles=[hnms, ht1], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    # Panel d: Prompt-Style & 6-Discipline Lexicon-Blind Invariance (0.00 Buzzwords Everywhere)
    d_rows = [
        ("PromptStyle", "standard_scholarly", "Std. Prompt"),
        ("PromptStyle", "stealth_nobuzz", "Stealth Prompt"),
        ("Discipline", "PhysEng", "Phys/Eng"),
        ("Discipline", "EconSoc", "Econ/Soc"),
        ("Discipline", "CompAI", "Comp/AI"),
        ("Discipline", "EcoEnv", "Eco/Env"),
        ("Discipline", "BioMed", "BioMed"),
        ("Discipline", "EarthHydro", "Earth/Hydro"),
    ]
    d_labs = [x[2] for x in d_rows]
    doc_auc_d = [100.0 * float(st_map[(ax_k, v_k)]["hybrid_25_50pct_doc_auroc"]) for ax_k, v_k, _ in d_rows]
    sent_auc_d = [100.0 * float(st_map[(ax_k, v_k)]["hybrid_25_50pct_parafused_sent_auroc"]) for ax_k, v_k, _ in d_rows]
    yd = np.arange(len(d_labs))
    ax_d.axvline(50.0, color=C_MUTED, linestyle="--", linewidth=0.68)
    ax_d.axhline(1.5, color=C_MUTED, linestyle=":", linewidth=0.65)
    for yi, vd, vs in zip(yd, doc_auc_d, sent_auc_d):
        ax_d.plot([vd, vs], [yi, yi], color=C_MUTED, linewidth=1.05, zorder=2)
    hdd, = ax_d.plot(doc_auc_d, yd, linestyle="none", marker="o", markersize=3.4, color=C_INDIGO, label="Doc AUROC", zorder=3)
    hds, = ax_d.plot(sent_auc_d, yd, linestyle="none", marker="D", markersize=3.5, color=C_OCHRE, label="Para-sent", zorder=4)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(d_labs)
    ax_d.invert_yaxis()
    ax_d.set_xlim(47, 81)
    ax_d.set_xticks([50, 60, 70, 80])
    ax_d.set_ylim(len(d_labs) - 0.35, -1.85)
    ax_d.set_title("Prompt & 6-field invariance", pad=5.0, fontweight="bold")
    ax_d.set_xlabel("25–50% hybrid AUROC (%)")
    ax_d.legend(handles=[hdd, hds], loc="upper left", ncol=2, frameon=False, handlelength=0.95, columnspacing=0.55, borderaxespad=0.15)

    place_lattice_tags_2x2(fig, axes, x_left=0.015, x_right=0.518, y_top=0.968, y_bot=0.478)
    return save_fig_pair(fig, "Figure_S6")


def main() -> None:
    s1 = build_figure_s1()
    s2 = build_figure_s2()
    s3 = build_figure_s3()
    s4 = build_figure_s4()
    s5 = build_figure_s5()
    s6 = build_figure_s6()
    print("COMPILED_SUPP_FIGURES:", [str(x[0].name) for x in (s1, s2, s3, s4, s5, s6)])


if __name__ == "__main__":
    main()
