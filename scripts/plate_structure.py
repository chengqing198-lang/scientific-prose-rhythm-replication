"""Editing regimes, boundary effects, recurrence and validation results."""
from plate_canvas import PageCanvas, TABLES, PANELS
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
CHAIN = (
    ("G0_PureHuman_PreLLM", "Pre-2023 human"),
    ("G2_SectionHybrid_25", "25% section hybrid"),
    ("G2_SectionHybrid_50", "50% section hybrid"),
    ("G2_SectionHybrid_75", "75% section hybrid"),
    ("G2_LightPolish_Full", "7B light polish"),
    ("G1_PureLLM_Unedited", "Unedited 7B"),
)

INTERNAL = (
    ("SamePubYear_Placebo_Verified", "Lagged placebo", "v", "accent"),
    ("Wild_Post_Undisclosed", "Post-2023, no disclosure", "s", "accent"),
    ("Wild_Post_SelfDisclosed_AI", "Author-disclosed AI", "^", "accent"),
    ("F1_Frontier_LightPolish_Full", "Frontier light polish", "D", "ochre"),
    ("F2_Frontier_ZeroMarker_Full", "Frontier zero-marker", "P", "ochre"),
)

EXTERNAL_MARKERS = {
    "STEM_Human_4Fields": "o", "STEM_GPT4oMini_Polish": "s", "STEM_Llama3_Polish": "v",
    "STEM_Mixtral_Polish": "<", "STEM_Moonshot_Polish": "d", "Review_Llama31_70B": "^",
    "Review_Qwen25_72B": ">", "Review_Gemini15_Pro": "D", "Review_GPT4o": "p",
    "Review_Claude35_Sonnet": "h",
}

BENCHMARKS = (
    ("D2_LightPolish_Full", "7B light polish"),
    ("D3_Hybrid50", "50% section hybrid"),
    ("D2_Truncated260w", "260-word truncated"),
    ("D2_ExactSentMatched", "Exact K=K match"),
    ("D4_CrossLLM_ZeroShot", "Cross-family 7B"),
    ("D7_Frontier_LightPolish_Full", "Frontier polish"),
    ("D8_Frontier_ZeroMarker_Full", "Frontier zero-marker"),
)

DETECTORS = (
    ("Buzzwords35", "35 lexical markers", "muted", "o"),
    ("Scalar20_HistGBDT", "Scalar rhythm", "accent", "s"),
    ("ProseShield_TCN_BlockAttn_3Comp_DeLex", "Block-attention shield", "plum", "D"),
)

FEATURES = (
    ("compulsive_tail_closure_share", "Paragraph tail closure"),
    ("boundary_k3_impulse_ratio", "Section-boundary impulse"),
    ("title_meta_density_per_100w", "Title meta-framing"),
    ("dag_root_out_strength", "Opening entity outflow"),
    ("dag_sink_in_strength", "Closing entity convergence"),
    ("parallel_branch_len_gini", "Branch-length asymmetry"),
    ("gaussianity_kl_divergence", "Non-Gaussian density KL"),
)

SCALES = (
    ("intra_sentence", "Within sentence"), ("paragraph", "Paragraph"),
    ("section", "Section"), ("document", "Document"),
)

MODELS = (
    ("Base", "Baseline"), ("Base+Boundary8", "+ Boundary"),
    ("Base+Fractal18", "+ Fractal"), ("Base+Fractal18+Boundary8", "+ Both"),
)

XY = ["z_ScaleInv", "z_1D"]

RULE = "#C8D0D7"

SHADE = "#F3F5F7"

def load_fig3():
    continuum = pd.read_csv(TABLES / "unsaturated_continuum_36j.csv")
    papers = pd.read_csv(TABLES / "density_coordinates.csv", float_precision="round_trip")
    external = pd.read_csv(TABLES / "fig3a_external_continuum.csv")
    assert continuum.loc[continuum.metric == "z_1D", "n"].sum() == 32782
    assert len(external) == 10 and external.n_texts.sum() == 36318
    external["label"] = external.display_label.str.removesuffix("²")
    external = external.sort_values("plot_y_z_1D")
    summary = continuum.set_index(["cohort", "metric"])
    means = summary["mean"].unstack()[XY]

    base = pd.read_csv(TABLES / "complete_benchmark_matrix.csv")
    base = base.set_index(["task", "detector"])
    shield = pd.read_csv(TABLES / "counterfactual_and_frontier_comparison.csv")
    shield = shield.loc[shield.design == "source_disjoint"].set_index(["task", "detector"])
    shield = shield.rename(columns={"auc_ci_low": "ci_low", "auc_ci_high": "ci_high"})
    estimates = [
        [(shield if j == 2 else base).loc[(task, detector)]
         for j, (detector, _, _, _) in enumerate(DETECTORS)]
        for task, _ in BENCHMARKS
    ]
    shield = shield.xs(DETECTORS[-1][0], level="detector")
    gap = shield.loc[[task for task, _ in BENCHMARKS[-2:]],
                     "fpr_gap_non_anglo_minus_anglo_at_1pct"].astype(float)
    assert gap.nunique() == 1
    stealth = shield.loc["D5_Attack_LexicalStealth_G3", "auc"]
    cadence = shield.loc["D6_Attack_1DCadence_G4", "auc"]
    exact = shield.loc["D2_ExactSentMatched", "auc"]
    uniform = base.loc[("D2_ExactSentMatched", "ProseShield_Uniform_DeLex"), "auc"]
    notes = (
        f"Frontier polish and zero-marker show a {gap.iloc[0]:.2%} non-Anglophone FPR gap at the 1% threshold.",
        f"Shield AUC is {stealth:.4f} under lexical stealth and {cadence:.4f} under cadence alignment.",
        f"Exact sentence match yields {exact:.3f} AUC with block attention and {uniform:.3f} with uniform refitting.",
    )
    return papers, external, summary, means, estimates, notes

def load_fig4():
    metrics = [key for key, _ in FEATURES]
    panel = pd.read_parquet(PANELS / "topology_metrics_27966.parquet",
                            columns=["paper_id", "era", "journal_code", *metrics])
    assert panel.paper_id.nunique() == len(panel) == 27966
    assert panel.journal_code.nunique() == 36
    pre = panel.loc[panel.era == "Pre_LLM", metrics]
    assert len(pre) == 12262 and pre.notna().all().all()

    coefs = pd.read_csv(TABLES / "28k_topology_econometrics_all_specs.csv")
    coefs = coefs.loc[(coefs.xml_sample == "raw_xml") &
                      (coefs.match_definition == "published_title_year")]
    coefs = coefs.set_index(["spec", "term", "metric"]).sort_index()
    levels = coefs.loc[("Spec1_WithinJournal_FE", "post"), :].loc[metrics]
    slopes = coefs.loc[("Spec2_RDiT_LinearSlopes", "post:q"), :].loc[metrics]
    sd = pre.std()
    for estimates in (levels, slopes):
        assert estimates.n.eq(24308).all() and estimates.journals.eq(36).all()
        bounds = ["beta", "ci_low", "ci_high"]
        estimates[bounds] = estimates[bounds].div(sd, axis="index")

    tiers = pd.read_csv(TABLES / "28k_top_vs_std_pre_llm.csv")
    tier = tiers.loc[(tiers.xml_sample == "raw_xml") &
                     (tiers.metric == "cross_scale_profile_corr")].squeeze()
    assert (f"{tier.beta:+.4f}", f"{tier.q_bh:.4f}", tier.n) == ("+0.0391", "0.0014", 12262)
    profiles = pd.read_csv(TABLES / "multiscale_profiles_28k.csv")
    auc = pd.read_csv(TABLES / "28k_topology_auc_lift.csv")
    auc = auc.loc[auc["sample"] == "Full"].set_index("model").loc[[key for key, _ in MODELS]]
    auc = auc.rename(columns={"auc_ci_low": "ci_low", "auc_ci_high": "ci_high"})
    assert auc.n.eq(24308).all()
    np.testing.assert_allclose(auc.lift_vs_base, auc.auc - auc.auc.iloc[0], atol=1e-12)

    surface = pd.read_csv(TABLES / "wavelet_energy_difference.csv", index_col=0, float_precision="round_trip")
    wavelet = surface.columns.to_numpy(float), surface.index.to_numpy(float), surface.to_numpy()
    return levels, slopes, tier, profiles, auc, wavelet

def h_interval(ax, row, y, color, marker="o", cap=0, hollow=False, field="beta"):
    center = row[field]
    ax.errorbar(center, y, xerr=[[center - row.ci_low], [row.ci_high - center]],
                fmt=marker, color=color, mfc="white" if hollow else color,
                mec=color, mew=0.85, ms=4.6, lw=1.12, capsize=cap, zorder=4)

def forest_axis(ax, labels, rows=None):
    rows = np.arange(len(labels)) if rows is None else np.asarray(rows)
    ax.set_yticks(rows, labels)
    ax.set_ylim(rows[-1] + 0.59, rows[0] - 0.59)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["left"].set_visible(False)

def cohort_marker(ax, x, y, marker, color, hollow=False):
    ax.plot(x, y, marker, ms=5.4, mfc="white" if hollow else color,
            mec=color if hollow else "white", mew=0.65, ls="none", zorder=6)

def external_style(canvas, row):
    review = row.cohort_code.startswith("Review_")
    human = row.cohort_code == "STEM_Human_4Fields"
    color = canvas.pal["muted" if human else "plum" if review else "warm"]
    return EXTERNAL_MARKERS[row.cohort_code], color, human

def draw_internal(canvas, ax, means):
    sequence = means.loc[[key for key, _ in CHAIN]]
    ax.plot(sequence.z_ScaleInv, sequence.z_1D, color=canvas.pal["primary"], lw=1.2, zorder=3)
    for x, y in sequence.to_numpy():
        cohort_marker(ax, x, y, "o", canvas.pal["primary"])
    for key, _, marker, color in INTERNAL:
        cohort_marker(ax, *means.loc[key], marker, canvas.pal[color])

def continuum_axes(ax, xlim, ylim, xticks, yticks, reference_bottom=None):
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks,
           xlabel="Scale-invariant score (SD)", ylabel="1D structural log-odds (SD)")
    ax.vlines(0, ylim[0] if reference_bottom is None else reference_bottom, ylim[1],
              color=RULE, lw=0.6, zorder=0)
    ax.axhline(0, color=RULE, lw=0.6, zorder=0)

def chain_callouts(canvas, ax, means):
    labels = ("Pre-2023 human", "25% hybrid", "50% hybrid",
              "75% hybrid", "Light polish", "Unedited 7B")
    positions = ((-3.0, -2.48), (1.52, -1.78), (3.80, -0.75),
                 (-2.92, 4.20), (6.20, 1.10), (5.22, 5.41))
    for (key, _), label, (tx, ty) in zip(CHAIN, labels, positions):
        x, y = means.loc[key]
        label_artist = ax.text(tx, ty, label, va="center", color=canvas.pal["primary"], zorder=7)
        box = label_artist.get_window_extent(canvas.fig.canvas.get_renderer())
        origin = ax.transData.transform((x, y))
        center = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
        direction = center - origin
        padding = 4 * canvas.fig.dpi / 72
        half_size = np.array([box.width, box.height]) / 2 + padding
        fraction = 1 - 1 / np.max(np.abs(direction) / half_size)
        end = origin + fraction * direction
        start = origin + padding * direction / np.linalg.norm(direction)
        ends = ax.transData.inverted().transform([start, end])
        ax.plot(*ends.T, color=canvas.pal["primary"], lw=0.6, zorder=2.5)

def fig3_benchmark(canvas, estimates, notes):
    style = canvas.style
    canvas.panel_title(10, 408, "b", "Shortcut-free and frontier transfer")
    canvas.txt(440, 408, "7 tasks  ·  36 journals", ha="right")
    labels = [f"{label}  ({int(2 * rows[-1].n_pairs):,})"
              for (_, label), rows in zip(BENCHMARKS, estimates)]
    canvas.txt(13, 433, "Task (texts)", weight="bold")
    if style == "B":
        for j, (_, label, color, marker) in enumerate(DETECTORS):
            x = 137 + 103 * j
            canvas.txt(x + 47, 433, label, weight="bold", ha="center")
            ax = canvas.add_ax(x, 448, 94, 124)
            forest_axis(ax, labels if j == 0 else [""] * len(labels))
            ax.axvline(.50, color=RULE, lw=.7, ls="--")
            for i, rows in enumerate(estimates):
                row = rows[j]
                ax.hlines(i, .50, row.auc, color=canvas.pal[color], lw=1.35, alpha=.45)
                h_interval(ax, row, i, canvas.pal[color], marker, field="auc")
            ax.set(xlim=(.16, 1.025), xticks=[.2, .5, .8, 1])
        canvas.txt(canvas.w / 2, 607, "Held-out journal ROC-AUC (95% cluster CI)",
                   size=10, ha="center")
    else:
        for (_, label, color, marker), x in zip(DETECTORS, [139, 240, 331]):
            canvas.key_item(x, 433, label, canvas.pal[color], marker, hollow=style == "A" and marker == "o")
        ax = canvas.add_ax(137, 448, 302, 124)
        forest_axis(ax, labels)
        ax.axvline(.50, color=RULE, lw=.7, ls="--")
        offsets = np.array([-.23, 0, .23])
        for i, rows in enumerate(estimates):
            if i and style == "A":
                ax.axhline(i - .5, color=SHADE, lw=.65, zorder=0)
            if style == "C" and i >= 5:
                ax.axhspan(i - .5, i + .5, facecolor=SHADE, lw=0, zorder=0)
            if style == "A":
                ax.plot([row.auc for row in rows], i + offsets, color="#AEB8C2", lw=.66, zorder=2)
            for row, (_, _, color, marker), offset in zip(rows, DETECTORS, offsets):
                h_interval(ax, row, i + offset, canvas.pal[color], marker,
                           cap=1.9 if style == "C" else 0, hollow=style == "A" and marker == "o",
                           field="auc")
        ax.set(xlim=(.16, 1.025), xticks=[.2, .4, .5, .6, .8, 1],
               xlabel="Held-out journal ROC-AUC (95% cluster CI)")
    for i, note in enumerate(notes):
        canvas.txt(10, 627 + 14 * i, note, color="#39434D")

def fig4_effects(canvas, levels, slopes):
    style, pal = canvas.style, canvas.pal
    canvas.panel_title(10, 15, "a", "Boundary and entity topology")
    canvas.txt(441, 15, "27,966 papers  ·  36 journals", ha="right", weight="bold")
    canvas.txt(10, 35, "Within-journal comparison  ·  n = 24,308  ·  95% CIs", color="#39434D")
    labels = [label for _, label in FEATURES]
    if style == "B":
        ax = canvas.add_ax(142, 73, 296, 115)
        canvas.key_item(151, 53, "Level shift (SD)", pal["primary"], "o")
        canvas.key_item(266, 53, "RDiT slope break (SD/yr)", pal["ochre"], "D", hollow=True)
        forest_axis(ax, labels)
        ax.axvline(0, color="#84909C", lw=.7, ls="--")
        for i, (key, _) in enumerate(FEATURES):
            h_interval(ax, levels.loc[key], i - .18, pal["primary"])
            h_interval(ax, slopes.loc[key], i + .18, pal["ochre"], "D", hollow=True)
    elif style == "C":
        ax = canvas.add_ax(148, 64, 287, 124)
        positions = np.array([0, 1, 2, 4, 5, 6, 7])
        forest_axis(ax, labels, positions)
        ax.axhspan(-.5, 2.5, facecolor=SHADE, lw=0, zorder=0)
        ax.axhspan(3.5, 7.5, facecolor=SHADE, lw=0, zorder=0)
        ax.axvline(0, color="#84909C", lw=.7, ls="--")
        canvas.txt(10, 53, "Boundary & framing (3)", weight="bold")
        canvas.txt(10, 117, "Entity DAG & density (4)", weight="bold")
        for i, (key, _) in zip(positions, FEATURES):
            h_interval(ax, levels.loc[key], i, pal["primary"] if i < 3 else pal["accent"], cap=1.9)
    else:
        ax = canvas.add_ax(142, 64, 164, 124)
        forest_axis(ax, labels)
        ax.axvline(0, color="#84909C", lw=.7, ls="--")
        for i, (key, _) in enumerate(FEATURES):
            row = levels.loc[key]
            color = pal["warm" if row.beta > 0 else "primary"]
            ax.hlines(i, 0, row.beta, color=color, alpha=.35, lw=3)
            h_interval(ax, row, i, color)
        slope = slopes.loc[FEATURES[0][0]]
        canvas.facet_banner(317, 70, 123, 17, "Tail-closure slope break")
        canvas.txt(325, 100, f"{slope.beta:+.3f} SD/year", size=10, weight="bold")
        canvas.txt(325, 117, f"95% CI [{slope.ci_low:+.3f}, {slope.ci_high:+.3f}]")
        canvas.txt(325, 134, f"RDiT, p = {slope.p:.2g}")
    limit = max(abs(levels.ci_low.min()), levels.ci_high.max(),
                abs(slopes.ci_low.min()), slopes.ci_high.max()) + .015
    ax.set(xlim=(-limit, limit), xticks=[-.2, -.1, 0, .1, .2],
           xlabel="Within-journal shift (pre-2023 SD)" if style != "B"
           else "Pre-2023 SD units (level or annual slope)")

def fig4_profiles(canvas, tier, profiles):
    style, pal = canvas.style, canvas.pal
    canvas.panel_title(10, 238, "b", "Fractal profiles by journal tier")
    canvas.txt(10, 258, f"Pre-2023 three-scale contrast  ·  Δr = {tier.beta:+.4f}, "
               f"q = {tier.q_bh:.4f}  ·  n = {int(tier.n):,}", color="#39434D")
    canvas.key_item(325, 258, "Top tier", pal["warm"], "o", line="-")
    canvas.key_item(385, 258, "Standard", pal["primary"], "s", line="--")

    for j, (scale, label) in enumerate(SCALES):
        if style == "B":
            x, y, w, h = 49 + 217 * (j % 2), 295 + 102 * (j // 2), 159, 60
        else:
            x, y, w, h = 39 + 111 * j, 298, 67, 88
        if style == "C":
            canvas.facet_banner(x - 22, y - 23, w + 32, 16, label)
        else:
            canvas.txt(x + w / 2, y - 14, label, ha="center", weight="bold")
        ax = canvas.add_ax(x, y, w, h)
        values = []
        for group, color, line, marker in [
                ("Standard", pal["primary"], "--", "s"), ("Top", pal["warm"], "-", "o")]:
            selected = profiles.loc[(profiles.group == f"Pre_LLM__{group}") &
                                    (profiles.scale == scale)].sort_values("position")
            assert selected.position.tolist() == list(range(5))
            value = selected["mean"].to_numpy()
            values.append(value)
            pos = np.arange(1, 6)
            if style == "A":
                dense_pos = np.linspace(1, 5, 121)
                ax.plot(dense_pos, PchipInterpolator(pos, value)(dense_pos), line,
                        lw=1.22, color=color, zorder=3)
            elif style == "B":
                ax.plot(pos, value, line, lw=1.22, color=color, zorder=3)
            else:
                ax.step(pos, value, where="mid", ls=line, lw=1.22, color=color, zorder=3)
            ax.plot(pos, value, marker, ms=3.6, color=color, mec="white", mew=.4,
                    ls="none", zorder=4)
        if style == "A":
            smooth = [PchipInterpolator(pos, value)(dense_pos) for value in values]
            ax.fill_between(dense_pos, *smooth, color=pal["warm"], alpha=.14)
        elif style == "B":
            ax.fill_between(pos, *values, color=pal["warm"], alpha=.13)
        ax.set(xlim=(.78, 5.22), xticks=[1, 3, 5] if style == "A" else [1, 2, 3, 4, 5])
        ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
        ax.spines["left"].set_color("#8A959F")
        ax.spines["bottom"].set_color("#8A959F")
    canvas.txt(canvas.w / 2, 492 if style == "B" else 423,
               "Position (1–5)  ·  Within-sentence share; mean z score at larger scales",
               ha="center", color="#39434D")

def fig4_wavelet(canvas, y, wavelet):
    pos, scales, diff = wavelet
    pal = canvas.pal
    canvas.txt(10, y + 22, "Morlet energy, post minus pre", weight="bold")
    ax = canvas.add_ax(45, y + 41, 145, 95)
    limit = np.ceil(np.abs(diff).max() * 10) / 10
    cmap = LinearSegmentedColormap.from_list("energy", [pal["primary"], "#FFFFFF", pal["warm"]])
    if canvas.style == "A":
        field = ax.contourf(pos, scales, diff, cmap=cmap, levels=np.linspace(-limit, limit, 25))
        field.set_rasterized(False)
    else:
        field = ax.pcolormesh(pos, scales, diff, cmap=cmap, vmin=-limit, vmax=limit,
                              shading="nearest", rasterized=False, edgecolors="face", linewidth=.12)
        if canvas.style == "B":
            zero = ax.contour(pos, scales, diff, levels=[0], colors=["#5F6871"],
                              linewidths=.6, alpha=.85)
            zero.set_rasterized(False)
            zero.set_gid("stroke")
    ax.set(yscale="log", xlim=(0, 1), ylim=(scales.min(), scales.max()), xticks=[0, .5, 1],
           xlabel="Discourse position", ylabel="Scale (sentences)")
    ax.set_yticks([2, 8, 48], ["2", "8", "48"])
    ax.minorticks_off()
    bar = canvas.fig.colorbar(field, cax=canvas.add_ax(57, y + 177, 120, 5),
                              orientation="horizontal", ticks=[-limit, 0, limit])
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=3)
    canvas.txt(117, y + 207, "Energy difference (× 0.0001)", ha="center")

def fig4_auc(canvas, y, auc):
    style, pal = canvas.style, canvas.pal
    labels = [label for _, label in MODELS]
    lift = 100 * auc.lift_vs_base
    canvas.txt(221, y + 22, "Journal-held-out ROC-AUC", weight="bold")
    if style == "A":
        ax = canvas.add_ax(256, y + 41, 178, 95)
        x = np.arange(len(auc))
        ax.step(x, auc.auc, where="mid", color=pal["primary"], lw=1.35)
        ax.plot(x, auc.auc, "o", color=pal["primary"], mfc="white", ms=4.5, lw=.9)
        ax.plot(x[-1], auc.auc.iloc[-1], "o", color=pal["warm"], ms=5.2, zorder=5)
        ax.set(xlim=(-.28, 3.28), ylim=(.576, .637), yticks=[.58, .60, .62],
               xticks=x, xticklabels=["Baseline", "+ Boundary", "+ Fractal", "+ Both"])
        ax.set_ylabel("ROC-AUC")
    else:
        plot_width = 79 if style == "B" else 107
        ax = canvas.add_ax(282, y + 41, plot_width, 95)
        forest_axis(ax, labels)
        canvas.txt(440, y + 42, "AUC", ha="right", weight="bold")
        if style == "B":
            canvas.txt(403, y + 42, "Gain", ha="right", weight="bold")
            ax.axvline(0, color=RULE, lw=.7, ls="--")
        for i, (_, row) in enumerate(auc.iterrows()):
            color = pal["warm"] if i == 3 else pal["primary"]
            if style == "B":
                ax.hlines(i, 0, lift.iloc[i], color=color, alpha=.55, lw=1.65)
                ax.plot(lift.iloc[i], i, "o", color=color, ms=4.8)
                ax.text(1.53, i, f"{lift.iloc[i]:+.2f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center")
            else:
                h_interval(ax, row, i, color, cap=1.9, field="auc")
            decimals = 5 if style == "B" else 3
            ax.text((440 - 282) / plot_width, i, f"{row.auc:.{decimals}f}",
                    transform=ax.get_yaxis_transform(), ha="right", va="center")
        if style == "B":
            ax.set(xlim=(-.24, 4.65), xticks=[0, 2, 4], xlabel="Gain (pp)")
        else:
            ax.set(xlim=(.552, .654), xticks=[.56, .60, .64], xlabel="ROC-AUC (95% CI)")
    canvas.txt(221, y + 187, f"Joint lift  {lift.iloc[-1]:+.2f} percentage points",
               size=9.3, weight="bold")

def render_fig4(style, data):
    y = 515 if style == "B" else 449
    canvas = PageCanvas((y + 223) * 25.4 / 72, style)
    levels, slopes, tier, profiles, auc, wavelet = data
    fig4_effects(canvas, levels, slopes)
    fig4_profiles(canvas, tier, profiles)
    canvas.panel_title(10, y, "c", "Wavelet energy and topology lift")
    canvas.txt(440, y, "Pre–post comparison  ·  n = 24,308", ha="right")
    fig4_wavelet(canvas, y, wavelet)
    fig4_auc(canvas, y, auc)
    return canvas
