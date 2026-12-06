"""Review, revision, pretraining and readability panels."""
from plate_canvas import PageCanvas, TABLES, PANELS
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import t
from matplotlib.patches import Rectangle
LEX = "Buzzwords35_Lexical"

SHIELD = "ProseShield_v22_Adaptive_DeLex"

NEUTRAL = "#67717D"

REFERENCE = "#767F88"

BAND = "#F3F5F7"

REVIEW_FAMILIES = (
    ("Claude-3.5-Sonnet-v2", "Claude 3.5 Sonnet"),
    ("GPT-4o", "GPT-4o"),
    ("Gemini-1.5-Pro-002", "Gemini 1.5 Pro"),
    ("Qwen-2.5-72B", "Qwen-2.5-72B"),
    ("Llama-3.1-70B", "Llama-3.1-70B"),
)

STEM_GROUPS = (
    ("moonshot", "biology", "Kimi · biology"),
    ("moonshot", "cs", "Kimi · CS"),
    ("llama3", "biology", "Llama-3 · biology"),
    ("mixtral", "biology", "Mixtral · biology"),
    ("gpt4omini", "biology", "GPT-4o-mini · biology"),
    ("gpt4omini", "cs", "GPT-4o-mini · CS"),
)

FPR_GROUPS = (
    ("TOEFL_real_91", "TOEFL essays"), ("HewlettStudentEssay_real_88", "Hewlett essays"),
    ("CS224N_real_145", "CS224N reports"), ("CollegeEssay_real_70", "US college essays"),
    ("human_biology_arxiv", "Biology"), ("human_cs_arxiv", "Computer science"),
    ("human_phys_arxiv", "Physics"), ("human_econ_arxiv", "Economics"),
)

REVISION_GROUPS = (
    ("ParaRev", "overall", "after_minus_before", "ParaRev authors"),
    ("Beemo", "P1", "human_edits_minus_model_output", "Beemo experts"),
    ("Beemo", "P1", "llama-3.1-70b_edits_minus_model_output", "Llama-3.1-70B"),
    ("Beemo", "P1", "gpt-4o_edits_minus_model_output", "GPT-4o"),
)

COHORTS = (
    ("A1_Pre2022_STEM_arXiv_Human", "Human STEM/arXiv", "primary", "o"),
    ("A2_SlimPajama_Raw_ArXiv", "SlimPajama raw arXiv", "primary", "s"),
    ("A4_SlimPajama_Raw_Web", "SlimPajama raw web", "muted", "o"),
    ("D_FineWebEdu_Score3_Pre2023", "FineWeb-Edu 3 (≤2022)", "muted", "^"),
    ("D_FineWebEdu_Score5_Pre2023", "FineWeb-Edu 5 (≤2022)", "muted", "D"),
    ("D_FineWebEdu_Score4_Post2025", "FineWeb-Edu 4 (2025)", "plum", "v"),
    ("B1_MetaRater_ArXiv", "Meta-rater arXiv", "accent", "P"),
    ("B3_MetaRater_Web", "Meta-rater web", "accent", "X"),
    ("C1_Cosmopedia_Stanford", "Cosmopedia Stanford", "warm", "p"),
    ("C2_Cosmopedia_OpenStax", "Cosmopedia OpenStax", "warm", "h"),
    ("C3_Cosmopedia_WebSamplesV2", "Cosmopedia WebV2", "warm", "d"),
)

EFFECTS = (
    ("sent_len_iqr", "Sentence-length IQR"),
    ("local_alternation", "Local alternation"),
    ("w12_sink_in", "Opening DAG sink"),
    ("para_terminal_disconnected", "Grounded endings"),
    ("z_1D", "1D machine shift"),
)

TIER_METRICS = (
    ("monotone_run3_rate", "Monotone 3-runs", "Monotone 3-runs (%)", 100, "warm", "o"),
    ("mid_bloat_20_32_share", "20–32w share", "20–32w share (%)", 100, "accent", "s"),
    ("local_alternation", "Alternation", "Local alternation", 1, "primary", "^"),
)

def one(frame, **keys):
    for key, value in keys.items():
        frame = frame[frame[key].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {keys}, got {len(frame)}")
    return frame.iloc[0]

def read_csv(folder, name):
    return pd.read_csv(folder / name, float_precision="round_trip")

def load_fig5():
    reviews = read_csv(TABLES, "intellabs_full_5family_reviews.csv")
    fair = read_csv(TABLES, "esl_fairness_and_4disc_stem_polish.csv")
    revisions = read_csv(TABLES, "human_revisions_and_5way_beemo.csv")

    reviewed = []
    for i, (cohort, label) in enumerate((*REVIEW_FAMILIES, ("all_7_files", "Pooled"), ("all_7_files", "Zero-marker pairs"))):
        metric = "zero_cliche_roc_auc" if i == 6 else "roc_auc"
        scope = "family_all_available_venues" if i < 5 else "pooled"
        estimates = []
        for detector in (LEX, SHIELD):
            row = one(reviews, scope=scope, cohort=cohort, detector=detector)
            estimates.append(tuple(row[metric + suffix] for suffix in ("", "_ci_low", "_ci_high")))
        reviewed.append((label, estimates))
    review_count = int(row.n_reviews)

    polished = []
    for model, field, label in STEM_GROUPS:
        positive = f"{model}_{field}"
        negative = f"human_{field}_arxiv"
        estimates = []
        for detector in (LEX, SHIELD):
            row = one(fair, group=f"{positive}_vs_{negative}", analysis="discrimination", metric="roc_auc", detector=detector)
            estimates.append((row.value,))
        polished.append((label, estimates))

    frame = fair[fair.analysis.eq("FPR_nominal_1pct/all")]
    fpr, arxiv_count = [], 0
    for i, (group, label) in enumerate(FPR_GROUPS):
        rows = frame[frame.group.eq(group) & frame.detector.eq(SHIELD)].set_index("metric")
        assert rows.index.is_unique
        count = int(rows.at["fpr", "n"])
        if i >= 4:
            arxiv_count += count
        else:
            label = f"{label} ({count})"
        fpr.append((label, 100 * rows.loc[["fpr", "wilson_low", "wilson_high"], "value"].to_numpy()))
    unrouted = one(frame, group="TOEFL_real_91", metric="fpr", detector="ProseShield_v21_3Comp").value
    commercial = one(fair, analysis="published_external_benchmark", metric="reported_mean_fpr").value

    rev, counts = [], []
    for corpus, stratum, contrast, label in REVISION_GROUPS:
        estimates = []
        for measure in ("sent_len_iqr", "d_maha"):
            subset = revisions[revisions.corpus.eq(corpus) & revisions.stratum.eq(stratum)
                               & revisions.contrast.eq(contrast) & revisions.measure.eq(measure)]
            rows = subset.set_index("metric")
            assert rows.index.is_unique
            estimates.append(rows.loc[["paired_delta", "paired_delta_ci_low", "paired_delta_ci_high"], "value"].to_numpy())
        counts.append(int(rows.at["paired_delta", "n_pairs"]))
        rev.append((label, estimates))
    assert len(set(counts[1:])) == 1
    return reviewed, polished, review_count, fpr, arxiv_count, unrouted, commercial, rev, counts

def row_axis(ax, positions, labels, limits, ticks):
    ax.set_ylim(positions[-1] + 0.59, positions[0] - 0.59)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(limits)
    ax.set_xticks(ticks)

def interval(estimate):
    mid, lo, hi = estimate
    return [[max(0, mid - lo)], [max(0, hi - mid)]]

def dot(ax, x, y, color, marker="o", hollow=False, size=4.2):
    ax.plot(x, y, marker=marker, ls="none", ms=size, mec=color, color=color,
            mfc="white" if hollow else color, mew=0.9, zorder=5)

def whisker(ax, estimate, y, color, cap=1.8, marker="o", hollow=False, size=3.5):
    ax.errorbar(estimate[0], y, xerr=interval(estimate), fmt=marker,
                ms=size, mfc="white" if hollow else color, mec=color, mew=0.8,
                color=color, lw=1.0, capsize=cap, capthick=0.85, zorder=4)

def reference(ax, x=0):
    ax.axvline(x, color=REFERENCE, ls="--", lw=0.75, zorder=1)

def transfer(c, reviewed, polished, count):
    style = c.style
    c.panel_title(7, 15, "a", "Cross-genre model transfer")
    c.key_item(13, 36, "35-marker lexical", NEUTRAL, hollow=True)
    c.key_item(119, 36, "Length-adaptive shield", c.pal["primary"], "D" if style == "B" else "o")
    if style == "C":
        c.txt(445, 36, "95% bootstrap intervals", ha="right", color=NEUTRAL)
    facets = [(8, 101, 118, f"Peer reviews ({count:,})", reviewed),
              (230, 330, 112, "STEM arXiv polishing", polished)]
    for left, x, width, title, rows in facets:
        if style == "C":
            c.facet_banner(left, 50, 212, 16, title)
        else:
            c.txt(left, 57, title, weight="bold", size=9)
        ax = c.add_ax(x, 75, width, 128)
        positions = list(range(len(rows)))
        row_axis(ax, positions, [label for label, _ in rows], (.465, 1.035), [.5, .75, 1])
        ax.set_xticklabels(["0.50", "0.75", "1.00"])
        ax.set_xlabel("ROC-AUC", labelpad=3)
        reference(ax, .50)
        if style == "C" and left == 8:
            ax.axhspan(4.5, 6.59, color=BAND, lw=0, zorder=0)
        for y, (_, (lex, shield)) in zip(positions, rows):
            if style == "A":
                ax.hlines(y, lex[0], shield[0], lw=1.25, color="#AAB5C0", zorder=2)
                dot(ax, lex[0], y, NEUTRAL, hollow=True)
                dot(ax, shield[0], y, c.pal["primary"])
            elif style == "B":
                for estimate, yy, color, marker, hollow in (
                    (lex, y - .17, NEUTRAL, "o", True),
                    (shield, y + .17, c.pal["primary"], "D", False),
                ):
                    ax.hlines(yy, .50, estimate[0], color=color, lw=1.05, alpha=.82, zorder=2)
                    dot(ax, estimate[0], yy, color, marker, hollow, size=3.7)
            else:
                whisker(ax, lex, y - .17, NEUTRAL, hollow=True)
                whisker(ax, shield, y + .17, c.pal["primary"])

def specificity(c, rows, arxiv_count, unrouted, commercial):
    c.panel_title(7, 253, "b", "Human-writing specificity")
    banner = "Length-adaptive shield · 95% Wilson CI"
    if c.style == "C":
        c.facet_banner(8, 267, 211, 16, banner)
    else:
        c.txt(8, 275, banner, color=NEUTRAL)
    positions = [0, 1, 2, 3, 4.35, 5.35, 6.35, 7.35]
    labels = [label if i < 4 else f"arXiv · {label}" for i, (label, _) in enumerate(rows)]
    ax = c.add_ax(110, 296, 108, 130)
    row_axis(ax, positions, labels, (-.4, 8.35), [0, 2, 4, 6, 8])
    ax.set_xlabel("False-positive rate (%)", labelpad=4)
    if c.style == "C":
        ax.axhspan(3.72, 7.94, color=BAND, lw=0, zorder=0)
    reference(ax, 1)
    for y, (_, estimate) in zip(positions, rows):
        if c.style == "B":
            ax.barh(y, estimate[0], height=.51, color=c.pal["primary"], alpha=.71, zorder=2)
            whisker(ax, estimate, y, "#203749", cap=2, marker="none")
        else:
            whisker(ax, estimate, y, c.pal["primary"], cap=0 if c.style == "A" else 1.8)
    c.txt(8, 468, f"arXiv (n = {arxiv_count:,}) · Dashed line: nominal 1%")
    c.txt(8, 483, f"TOEFL routed {rows[0][1][0]:.1f}% · Unrouted {unrouted:.1%}")
    c.txt(8, 498, f"Published commercial detector mean {commercial:.1%}")

def revision_plane(c, rows):
    ax = c.add_ax(276, 298, 162, 127)
    ax.set(xlim=(-1.76, 1.14), ylim=(-.69, 1.77), xticks=[-1.5, -1, -.5, 0, .5, 1],
           yticks=[-.5, 0, .5, 1, 1.5])
    ax.set_xlabel("Δ sentence-length IQR (words)", labelpad=4)
    ax.set_ylabel("Δ Mahalanobis distance", labelpad=3)
    reference(ax)
    ax.axhline(0, color=REFERENCE, ls="--", lw=.75, zorder=1)
    for i, ((label, (x, y)), role, mark) in enumerate(zip(rows, ("primary", "accent", "ochre", "warm"), ("o", "s", "D", "^"))):
        color = c.pal[role]
        ax.annotate("", xy=(x[0], y[0]), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=1.25, color=color, mutation_scale=8, shrinkA=0, shrinkB=0),
                    zorder=3)
        ax.errorbar(x[0], y[0], xerr=interval(x), yerr=interval(y), fmt=mark, ms=3.6,
                    color=color, lw=.95, capsize=1.8, zorder=4)
        c.key_item(238 + (i % 2) * 103, 470 + 14 * (i // 2), label, color, mark)

def revision_facets(c, rows):
    labels = [label for label, _ in rows]
    positions = [0, 1.28, 2.28, 3.28]
    for j, (x, width, text, banner, limits, ticks) in enumerate((
        (306, 61, "Δ IQR (words)", "Δ Sentence-length\nIQR (words)", (-1.75, 1.13), [-1.5, 0, 1]),
        (379, 60, "Δ Mahalanobis dist.", "Δ Mahalanobis\ndistance", (-.69, 1.82), [-.5, 0, 1.5]),
    )):
        if c.style == "C":
            c.facet_banner(x - 5, 265, width + 10, 28, banner, size=8.5)
        else:
            c.txt(x + width / 2, 275, text, ha="center", weight="bold")
        ax = c.add_ax(x, 296, width, 130)
        row_axis(ax, positions, labels if j == 0 else [""] * len(labels), limits, ticks)
        ax.set_xticklabels([f"{tick:g}".replace("-", "−") for tick in ticks])
        if c.style == "C":
            ax.axhspan(.66, 3.88, color=BAND, lw=0, zorder=0)
        reference(ax)
        for yy, (_, estimates) in zip(positions, rows):
            estimate = estimates[j]
            color = c.pal["primary" if j == 0 else "accent"]
            if c.style == "B":
                ax.hlines(yy, 0, estimate[0], color=color, lw=2.8, alpha=.66, zorder=2)
            whisker(ax, estimate, yy, color)

def render_fig5(style, data):
    reviews, stem, review_n, fpr, arxiv_n, unrouted, commercial, revisions, counts = data
    c = PageCanvas(185, style)
    transfer(c, reviews, stem, review_n)
    specificity(c, fpr, arxiv_n, unrouted, commercial)
    c.panel_title(229, 253, "c", "Human and model revisions")
    if style == "A":
        c.txt(231, 275, "Mean paired shifts · marginal 95% CIs", color=NEUTRAL)
        revision_plane(c, revisions)
    else:
        revision_facets(c, revisions)
        c.txt(231, 468, "Mean paired change · 95% bootstrap CI")
        c.txt(231, 483, f"ParaRev authors (n = {counts[0]:,})")
    c.txt(231, 498, f"Beemo P1 · shared drafts (n = {counts[1]:,})")
    if style == "A":
        c.txt(231, 513, f"ParaRev authors (n = {counts[0]:,})")
    return c

def pilot_effects(df, table):
    """Use P2's HC3 fit and the original within-metric complete-case scaling."""
    subset = df[df.cohort.isin([COHORTS[i][0] for i in (0, 2, 3, 8, 9, 10)])].copy()
    subset["synthetic"] = subset.cohort.str.startswith("C")
    results = []
    contrast = "H2_Cosmopedia_All3_vs_Human_STEM_and_Web"
    for key, label in EFFECTS:
        row = one(table, contrast=contrast, outcome=key)
        model = subset[[key, "synthetic", "n_sent", "flesch_kincaid_grade"]].dropna()
        sd = model[key].std(ddof=1)
        sign = -1 if key == "para_terminal_disconnected" else 1
        raw = sign * row.raw_diff / sd
        adjusted = sign * row.ols_fk_len_beta / sd
        half_width = 1.96 * row.ols_fk_len_se / sd

        # Check the sample and HC3 values against the document-level source.
        # The unadjusted interval in C is a Welch interval scaled by the same SD.
        treat, control = [model.loc[model.synthetic.eq(value), key] for value in (True, False)]
        assert (len(treat), len(control)) == (row.n_treat, row.n_control)
        np.testing.assert_allclose(treat.mean() - control.mean(), row.raw_diff, atol=1e-12)
        x = np.column_stack((np.ones(len(model)), model.synthetic, np.log(model.n_sent), model.flesch_kincaid_grade))
        inv = np.linalg.pinv(x.T @ x)
        beta = inv @ x.T @ model[key].to_numpy()
        residual = model[key] - x @ beta
        leverages = np.sum((x @ inv) * x, axis=1)
        weighted = x * np.asarray(residual / (1 - leverages))[:, None]
        se = np.sqrt((inv @ (weighted.T @ weighted) @ inv)[1, 1])
        np.testing.assert_allclose([beta[1], se], [row.ols_fk_len_beta, row.ols_fk_len_se], atol=1e-9)

        a, b = treat.var(ddof=1) / len(treat), control.var(ddof=1) / len(control)
        dof = (a + b)**2 / (a**2 / (len(treat) - 1) + b**2 / (len(control) - 1))
        raw_half = t.ppf(.975, dof) * np.sqrt(a + b) / sd
        results.append((label, (raw, raw - raw_half, raw + raw_half),
                        (adjusted, adjusted - half_width, adjusted + half_width)))
    return results

def load_pilot():
    df = pd.read_parquet(PANELS / "pretraining_collapse_12177.parquet")
    assert len(df) == 12177
    df["grounded_endings_pct"] = 100 * (1 - df.para_terminal_disconnected)
    table = read_csv(TABLES, "pretraining_confounder_contrasts.csv")
    web = df[df.cohort.eq("B3_MetaRater_Web")]
    tiers = [web[web.judge_score.between(1, 3)], web[web.judge_score.eq(4)], web[web.judge_score.eq(5)]]
    counts = [len(tier) for tier in tiers]
    assert counts == [169, 565, 729]
    metrics = []
    for column, _, _, scale, _, _ in TIER_METRICS:
        series = [tier[column].dropna() * scale for tier in tiers]
        mean = np.array([s.mean() for s in series])
        radius = np.array([t.ppf(.975, len(s) - 1) * s.sem() for s in series])
        metrics.append((mean, radius, 100 * (mean / mean[0] - 1)))
    cohorts = {name: cohort for name, cohort in df.groupby("cohort")}
    return df, cohorts, pilot_effects(df, table), counts, metrics

def effect_panel(c, effects):
    style = c.style
    c.panel_title(7, 268, "b", "Controlled synthetic collapse")
    c.txt(8, 286, "Cosmopedia vs. human STEM/web", color=NEUTRAL)
    if style == "C":
        ax = c.add_ax(106, 311, 328, 119)
    else:
        ax = c.add_ax(103, 311, 115, 119)
    positions = list(range(len(effects)))
    row_axis(ax, positions, [row[0] for row in effects], (-1.31, 1.36), [-1, 0, 1])
    ax.set_xlabel("Effect (combined-sample SD)", labelpad=4)
    reference(ax)
    color = c.pal["warm"]
    for y, (_, raw, adjusted) in zip(positions, effects):
        if style == "A":
            ax.hlines(y, raw[0], adjusted[0], color="#AAB5C0", lw=1.25, zorder=2)
            dot(ax, raw[0], y, NEUTRAL, hollow=True)
            whisker(ax, adjusted, y, color, cap=2.4, size=2.7)
        elif style == "B":
            ax.hlines(y + .16, 0, adjusted[0], color=color, lw=2.2, alpha=.72, zorder=2)
            dot(ax, raw[0], y - .16, NEUTRAL, hollow=True)
            whisker(ax, adjusted, y + .16, color, cap=2.4, size=2.7)
        else:
            if y % 2 == 0:
                ax.axhspan(y - .5, y + .5, color=BAND, lw=0, zorder=0)
            whisker(ax, raw, y - .17, NEUTRAL, cap=1.9, hollow=True, size=3.0)
            whisker(ax, adjusted, y + .17, color, cap=1.9, size=3.0)
    if style == "C":
        c.key_item(13, 476, "Unadjusted (SD) · 95% Welch CI", NEUTRAL, hollow=True)
        c.key_item(213, 476, "FK + length adj. (SD) · 95% HC3 CI", color)
    else:
        c.key_item(13, 476, "Unadjusted (SD)", NEUTRAL, hollow=True)
        c.key_item(13, 491, "FK + length adj. (SD) · 95% HC3 CI", color)

def relative_tiers(c, counts, metrics):
    c.panel_title(231, 268, "c", "Readability-rater gradient")
    c.txt(233, 286, "Meta-rater web", color=NEUTRAL)
    width = 96 if c.style == "A" else 168
    ax = c.add_ax(277, 311, width, 119)
    ax.set_ylabel("Change vs. score 1–3 (%)", labelpad=5)
    ax.set_yticks([0, 40, 80, 120])
    ax.set_ylim(-10, 153)
    ax.axhline(0, color=REFERENCE, lw=.7, ls="--", zorder=1)
    positions = np.arange(3)
    if c.style == "A":
        ax.set(xlim=(-.34, 2.15), xticks=positions)
        ax.set_xticklabels([f"{label}\n({count})" for label, count in zip(("1–3", "4", "5"), counts)])
        ax.set_xlabel("Readability score", labelpad=4)
        for (_, label, _, _, role, marker), (_, _, change) in zip(TIER_METRICS, metrics):
            color = c.pal[role]
            ax.plot(positions, change, color=color, marker=marker, ms=4.2, lw=1.22, zorder=4)
            ax.annotate(f"{label}\n{change[-1]:+.1f}%", (2, change[-1]), xytext=(10, 0),
                        textcoords="offset points", va="center", color=color,
                        annotation_clip=False, linespacing=1.25)
    else:
        ax.set(xlim=(-.52, 2.65), xticks=positions)
        ax.set_xticklabels([f"{label}\n({count})" for label, count in zip(("Score 1–3", "Score 4", "Score 5"), counts)])
        for i, ((_, label, _, _, role, _), (_, _, change)) in enumerate(zip(TIER_METRICS, metrics)):
            color = c.pal[role]
            centers = positions + (i - 1) * .31
            ax.bar(centers, change, width=.19, color=color, zorder=3)
            ax.annotate(f"{change[-1]:+.1f}%", (centers[-1], change[-1]), xytext=((0, 6, 2)[i], 4),
                        textcoords="offset points", ha="center", color=color)
            c.key_item(238, 468 + 14 * i, label, color, marker="s")
