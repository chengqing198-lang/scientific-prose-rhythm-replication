"""Attribution, event studies and editorial comparisons."""
from plate_canvas import PageCanvas, TABLES, PANELS
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
M2 = "M2_Dilated_TCN_DeLex"

M4 = "M4_Positional_Transformer_DeLex"

ES = "Full_TCN_BlockAttn_InnerJournalES"

MODELS = ["M5_Lexical_Buzzwords35", "M0b_Scalar20_HistGBDT", M2, M4, ES]

MODEL_LABELS = ["Lexical markers", "Scalar rhythm", "Dilated TCN", "Seq. attention", "Block-attn. TCN"]

SIZES = [("T1", "T1: Tier selectivity", "n = 12,262"),
         ("T2", "T2: Post vs. pre-2023", "n = 24,308"),
         ("T3", "T3: Zero-marker set", "n = 17,685")]

CHANNEL_LABELS = {
    "words_div25": "Sentence length",
    "short_le16": "≤16-word share",
    "relative_step": "Adjacent step",
    "word_chars_div7": "Word length",
    "noun_chain_div5": "Noun-chain depth",
    "nominal_participle_per_word": "Nominalization",
    "clause_per20": "Clause punct.",
    "num_paren_per20": "Parentheticals",
    "acronyms_per20": "Acronym density",
    "subordinate_marker_per20": "Subordination",
    "prep_chain_per20": "Prep. chains",
    "section_position": "Discourse stage",
}

def load_fig1_data():
    raw = pd.read_csv(TABLES / "ig_attribution_128x12.csv")
    raw = raw[(raw.model == M2) & (raw.discipline == "All")]
    field = raw.pivot(index="channel", columns="u_bin", values="mean_abs_ig")
    ch_order = (
        raw[raw.channel != "section_position"]
        .groupby("channel")["mean_abs_ig"].mean()
        .sort_values(ascending=False).head(8).index.tolist()
    )
    mat = field.loc[ch_order].to_numpy(float) * 1e3  # (8, 128)
    total_curve = raw.groupby("u_bin")["mean_abs_ig"].sum().sort_index().to_numpy(float) * 1e3
    ci = pd.read_csv(TABLES / "paper_bootstrap.csv", float_precision="round_trip").set_index(["task", "model"])
    return ch_order, mat, total_curve, ci

def attribution_plate(ch_order, mat, total_curve, ci) -> dict:
    """Variant B (Science Advances / PNAS Geometry): 8-track stacked ridgeline waveforms
    (pure vector joyplot, NO heatmap) + 5-architecture cross-task trajectory slopegraph.
    """
    c = PageCanvas(height_mm=124.0, style="B")
    pal = c.pal
    c.panel_title(5, 11, "a", "Eight-channel attribution waves")
    c.panel_title(238, 11, "b", "Cross-benchmark rank trajectory")

    u = np.linspace(0.0, 1.0, 128)
    ax_w = c.add_ax(88, 30, 134, 244)
    row_step = 1.0
    gmax = float(mat.max())
    ridge_cols = [pal["warm"], pal["primary"], pal["accent"], pal["plum"],
                  pal["ochre"], pal["primary"], pal["accent"], pal["muted"]]
    for idx, ch in enumerate(ch_order):
        base = idx * row_step
        scaled = (mat[idx] / gmax) * 0.78  # exact proportional scaling, max height 0.78 row_step
        col = ridge_cols[idx]
        ax_w.axhline(base, color="#E5E7EB", lw=0.45, zorder=1)
        ax_w.fill_between(u, base, base - scaled, color=col, alpha=0.22, zorder=2 + idx)
        ax_w.plot(u, base - scaled, color=col, lw=1.05, zorder=3 + idx)
    for xb in (0.12, 0.36, 0.72):
        ax_w.axvline(xb, color="#9CA3AF", lw=0.55, ls=":", zorder=0)

    ax_w.set_ylim(len(ch_order) - 0.55, -0.92)
    ax_w.set_xlim(0.0, 1.0)
    ax_w.set_yticks(np.arange(len(ch_order)), [CHANNEL_LABELS[k] for k in ch_order], fontsize=8.6)
    ax_w.tick_params(axis="y", length=0, pad=4)
    ax_w.spines["left"].set_visible(False)
    ax_w.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.50", "0.75", "1.0"])
    ax_w.set_xlabel("Normalized discourse position u")
    c.txt(155, 322, f"Peak |IG| = {gmax:.2f} × 0.001", ha="center", color="#444444")

    # Right: Connected 5-architecture slope trajectory across T1 -> T2 -> T3 with 95% CI bars
    ax_b = c.add_ax(274, 34, 162, 218)
    m_colors = [pal["muted"], pal["accent"], pal["primary"], pal["warm"], pal["plum"]]
    m_shapes = ["o", "s", "D", "^", "p"]
    xs = np.array([0.0, 1.0, 2.0])
    x_jit = [-0.20, -0.10, 0.0, 0.10, 0.20]
    ax_b.axhline(0.50, color="#9CA3AF", lw=0.65, ls="--", zorder=1)
    ax_b.grid(axis="y", color="#E5E7EB", lw=0.45, ls=":")

    for m_i, (m_code, col, mk) in enumerate(zip(MODELS, m_colors, m_shapes)):
        aucs = [float(ci.loc[(tc, m_code), "auc"]) for tc, _, _ in SIZES]
        los = [float(ci.loc[(tc, m_code), "ci_low"]) for tc, _, _ in SIZES]
        his = [float(ci.loc[(tc, m_code), "ci_high"]) for tc, _, _ in SIZES]
        xj = xs + x_jit[m_i]
        ax_b.plot(xj, aucs, color=col, lw=1.35 if m_i == 4 else 1.05,
                  ls="-" if m_i >= 2 else "--", zorder=3 + m_i)
        ax_b.errorbar(
            xj, aucs, yerr=[np.array(aucs) - np.array(los), np.array(his) - np.array(aucs)],
            fmt=mk, ms=4.3 if m_i == 4 else 3.8, color=col, mec="white", mew=0.4,
            elinewidth=1.0, capsize=1.8, zorder=5 + m_i,
        )

    ax_b.set_xlim(-0.34, 2.34)
    ax_b.set_ylim(0.48, 0.815)
    ax_b.set_xticks(xs, ["T1: Tier\n(12,262)", "T2: Period\n(24,308)", "T3: 0-marker\n(17,685)"])
    ax_b.set_yticks([0.50, 0.60, 0.70, 0.80])
    ax_b.set_ylabel("Held-out ROC-AUC (95% CI)")

    leg_xy = [(242, 304), (344, 304), (242, 320), (318, 320), (388, 320)]
    short_m = ["Lexical markers", "Scalar rhythm", "Dilated TCN", "Seq. attn.", "Block-attn."]
    for m_i, ((lx, ly), lbl, col, mk) in enumerate(zip(leg_xy, short_m, m_colors, m_shapes)):
        c.key_item(lx, ly, lbl, col, mk, ms=4.1, line="-" if m_i >= 2 else "--")
        handle = c.fig.artists[-1]
        handle.set_xdata(np.array([lx - 6, lx, lx + 6]) / c.w)
        handle.set_ydata([1 - ly / c.h] * 3)
        handle.set_markevery([1])

    return c

SHIFT = "M1_1DCNN_oof_prob"

REGIMES = ["OpenReview_PublicAudit", "Permissive_Society_OA", "HighVolume_APC"]

REGIME_LABELS = ["Open review", "Permissive society", "High-volume APC"]

DISCIPLINES = [("CompAI", "Comp. & AI"), ("PhysEng", "Phys. & Eng."), ("EconSoc", "Econ. & Soc."),
               ("EcoEnv", "Ecol. & Env."), ("BioMed", "Biomedicine"), ("EarthHydro", "Earth & hydro.")]

def load_fig2_data():
    ev = pd.read_csv(TABLES / "quarterly_event_study_35q.csv")
    disc = pd.read_csv(TABLES / "discipline_onset_and_policy_regimes.csv")
    disc_s = disc[(disc.dimension == "discipline") & (disc.metric == SHIFT)].set_index(["group", "period"])
    gov = pd.read_csv(TABLES / "governance_discipline_fe_robustness.csv")
    gov = gov[(gov.metric == SHIFT) & (gov.status == "ok")].copy()
    gov["spec_short"] = gov.spec.str.split("_").str[0]
    gov = gov.set_index(["spec_short", "regime"])
    power = pd.read_csv(TABLES / "spec3_placebo_window_power.csv")
    placebo = power[(power.sample_version == "verified_xml")
                    & (power.post_pub_year_window == "2023-2024")].set_index("metric")
    return ev, disc_s, gov, placebo

def editorial_plate(ev, disc_s, gov, placebo) -> dict:
    """Variant B (Science Advances / PNAS Geometry): Piecewise step-ribbon event study +
    directional acceleration dumbbells (top) + diverging baseline-anchored lollipop bars (bottom).
    """
    c = PageCanvas(height_mm=144.0, style="B")
    pal = c.pal
    c.panel_title(5, 11, "a", "Quarterly step-ribbon & field acceleration")
    c.txt(5, 27, "36 journal strata · N = 27,966 · 95% CI · ref. 2022Q3", color="#444444")

    for j, (metric, ylab, col) in enumerate([
        (SHIFT, "Δ 1D score", pal["warm"]),
        ("sent_len_iqr", "Δ IQR (words)", pal["primary"]),
    ]):
        row = ev[ev.metric == metric].sort_values("quarter_idx")
        ax = c.add_ax(48, 42 + 80 * j, 186, 58)
        ax.axhline(0, lw=0.65, ls="--", color="#94A3B8")
        ax.axvline(18.5, lw=0.75, ls=":", color="#334155")
        ax.fill_between(row.quarter_idx, row.ci_low, row.ci_high, step="mid", color=col, alpha=0.18)
        ax.step(row.quarter_idx, row.beta, where="mid", color=col, lw=1.35)
        ax.set_xlim(-0.6, 34.6)
        ax.set_ylabel(ylab)
        if j == 0:
            ax.set_xticks([])
        else:
            ax.set_xticks([0, 8, 16, 24, 32], ["2018", "2020", "2022", "2024", "2026"])
            ax.set_xlabel("Publication year")

    # Right: Directional dumbbell (Early -> Late arrow)
    c.key_item(248, 27, "Early (23Q3–24Q2)", pal["primary"], "o")
    c.key_item(352, 27, "Late (24Q3–26Q3)", pal["warm"], "D")
    ax_d = c.add_ax(306, 44, 134, 136)
    ax_d.grid(axis="x", color="#E5E7EB", lw=0.45, ls=":")
    for i, (code, _) in enumerate(DISCIPLINES):
        ve = float(disc_s.loc[(code, "Early_2023Q3_2024Q2"), "shift"])
        vl = float(disc_s.loc[(code, "Late_2024Q3_2026Q3"), "shift"])
        ax_d.annotate("", xy=(vl - 0.008, i), xytext=(ve + 0.008, i),
                      arrowprops=dict(arrowstyle="-|>", color="#94A3B8", lw=1.15, mutation_scale=8))
        ax_d.plot(ve, i, "o", color=pal["primary"], ms=4.2, zorder=4)
        ax_d.plot(vl, i, "D", color=pal["warm"], ms=4.2, zorder=5)
    ax_d.set_ylim(5.5, -0.5)
    ax_d.set_yticks(range(6), [lbl for _, lbl in DISCIPLINES])
    ax_d.tick_params(axis="y", length=0, pad=4)
    ax_d.spines["left"].set_visible(False)
    ax_d.set_xlim(0.05, 0.46)
    ax_d.set_xticks([0.1, 0.25, 0.4])
    ax_d.set_xlabel("Post–pre 1D shift")

    # Bottom: Diverging horizontal lollipop bars + 95% CIs (left) + Submission placebo visual box (right)
    c.panel_title(5, 226, "b", "Governance divergence & submission placebo")
    c.key_item(88, 244, "Journal FE", pal["muted"], "o", hollow=True)
    c.key_item(182, 244, "+ Discipline × Post FE", pal["accent"], "s")

    ax_b = c.add_ax(96, 258, 198, 92)
    ax_b.axvline(0.0, color="#475569", lw=0.8, ls="--")
    for i, reg in enumerate(REGIMES):
        b0, b1 = gov.loc[("Spec8a", reg)], gov.loc[("Spec8b", reg)]
        ax_b.hlines(i - 0.16, 0.0, b0.beta, color=pal["muted"], lw=1.2, alpha=0.6)
        ax_b.errorbar(b0.beta, i - 0.16, xerr=[[b0.beta - b0.ci_low], [b0.ci_high - b0.beta]],
                      fmt="o", ms=3.8, color=pal["muted"], mfc="white", mec=pal["muted"], lw=0.95)
        ax_b.hlines(i + 0.16, 0.0, b1.beta, color=pal["accent"], lw=2.0, alpha=0.85)
        ax_b.errorbar(b1.beta, i + 0.16, xerr=[[b1.beta - b1.ci_low], [b1.ci_high - b1.beta]],
                      fmt="s", ms=4.0, color=pal["accent"], lw=1.15, capsize=1.8)
    ax_b.set_ylim(2.55, -0.55)
    ax_b.set_yticks(range(3), REGIME_LABELS)
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlim(-0.19, 0.19)
    ax_b.set_xticks([-0.15, 0.0, 0.15], ["−0.15", "0", "+0.15"])
    ax_b.set_xlabel("Excess 1D shift vs. strict gatekeeping")

    # Put the share in percentage points and the score on a ×100 scale.
    p_row = placebo.loc["mid_bloat_20_32_share"]
    p_1d = placebo.loc[SHIFT]
    c.txt(376, 244, "2023–24 submission placebo", size=8.8, weight="bold", ha="center")
    c.txt(376, 257, f"n = {int(p_row.n):,}", ha="center")
    ax_p = c.add_ax(348, 268, 92, 82)
    ax_p.axvline(0.0, color="#64748B", lw=0.7, ls="--")
    vals = [(100 * p_row.beta, 100 * p_row.ci_low, 100 * p_row.ci_high, pal["warm"]),
            (100 * p_1d.beta, 100 * p_1d.ci_low, 100 * p_1d.ci_high, pal["primary"])]
    for k_i, (v, lo, hi, col) in enumerate(vals):
        ax_p.errorbar(v, k_i, xerr=[[v - lo], [hi - v]], fmt="D", ms=4.0, color=col, lw=1.15, capsize=2.0)
    ax_p.set_ylim(1.55, -0.55)
    ax_p.set_yticks([0, 1], ["20–32w\n(pp)", "1D score\n(×100)"])
    ax_p.tick_params(axis="y", length=0, pad=3)
    ax_p.spines["left"].set_visible(False)
    ax_p.set_xlim(-1.0, 9.5)
    ax_p.set_xticks([0, 4, 8])
    ax_p.set_xlabel("Estimate (95% CI)")

    return c
