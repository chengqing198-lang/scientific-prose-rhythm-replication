"""Reconstruct printed external validation tables from the released CSVs."""
import pandas as pd

SOURCES = ('macro_selection_and_lexical_clock.csv', 'intellabs_full_5family_reviews.csv', 'adversarial_and_boundary_localization.csv', 'esl_fairness_and_4disc_stem_polish.csv', 'human_revisions_and_5way_beemo.csv', 'nyquist_upsampling_ablation.csv', 'pretraining_collapse_panel.csv', 'pretraining_confounder_contrasts.csv')


def external_tables(paths):
    macro, reviews, boundaries, fairness, revisions, grid, p1, p2 = [pd.read_csv(p) for p in paths]
    adaptive = "ProseShield_v22_Adaptive_DeLex"
    stack = "ProseShield_v21_3Comp"
    scalar = "Scalar20_DeLex"
    models = {adaptive: "Length-routed", stack: "Uniform stack", scalar: "Scalar rhythm",
              "Buzzwords35_Lexical": "Lexical", "ProseShield_v21_WildTCN": "Discrete convolution"}
    tables = []

    def emit(title, headers, rows, widths, note, right):
        tables.append(dict(title=f"**{title}**", headers=headers, rows=rows, widths=widths,
                           note=note, right_from=right, font_pt=8.0))

    def count(value):
        return f"{int(value):,}"

    def prob(value):
        return f"{value:.4f}"

    def pv(value):
        return f"{value:.1e}" if value < .001 else prob(value)

    def metric(frame, key):
        return frame.loc[frame.metric.eq(key), "value"].item()

    rows = []
    macro_metrics = {
        "published_unadjusted_estimate": ("Publication difference (pp)", 100, "+.2f"),
        "published_unadjusted_ci_low": ("Publication, lower 95% limit (pp)", 100, "+.2f"),
        "published_unadjusted_ci_high": ("Publication, upper 95% limit (pp)", 100, "+.2f"),
        "writing_complexity_with_noise_unadjusted_ci_low": ("Complexity, lower 95% limit", 1, "+.2f"),
        "writing_complexity_with_noise_unadjusted_ci_high": ("Complexity, upper 95% limit", 1, "+.2f"),
        "published_unadjusted_hc1_se": ("Publication, HC1 SE (pp)", 100, ".2f"),
        "writing_complexity_with_noise_unadjusted_estimate": ("Complexity difference", 1, "+.2f"),
        "writing_complexity_with_noise_unadjusted_hc1_se": ("Complexity, HC1 SE", 1, ".3f"),
        "excess_change": ("Change in excess vocabulary", 1, "+.4f"),
        "clock_r2": ("Lexical clock R²", 1, ".4g"),
    }
    for r in macro.itertuples():
        if r.metric in macro_metrics:
            name, scale, precision = macro_metrics[r.metric]
            cohort = {"overall":"arXiv papers", "arxiv":"arXiv months", "pubmed":"PubMed months"}[r.cohort]
            rows.append([cohort, name, count(r.n), format(r.value * scale, precision)])
    emit("Table S16. Publication selection and monthly lexical change.", ["Sample", "Measure", "N", "Estimate"],
         rows, [43, 64, 24, 28.2], "Paper contrasts compare the source-defined model indicator groups without adjustment. Monthly fits use archive-specific vocabulary indices. The arXiv clock was unidentified.", 2)

    keep = ((reviews.scope.eq("pooled") & reviews.cohort.eq("all_7_files")) |
            (reviews.scope.eq("family_all_available_venues") & reviews.detector.eq(adaptive)) |
            (reviews.scope.eq("paragraph_count_sensitivity") & reviews.cohort.eq("ICLR2024_gpt_4o") & reviews.detector.eq(adaptive)))
    rows = []
    for r in reviews[keep].itertuples():
        group = {"all_7_files":"All families", "ICLR2024_gpt_4o":"GPT-4o sensitivity"}.get(r.cohort, r.cohort)
        rows.append([group, models[r.detector], count(r.n_pairs), f"{r.roc_auc:.4f} [{r.roc_auc_ci_low:.4f}, {r.roc_auc_ci_high:.4f}]",
                     prob(r.zero_cliche_roc_auc), prob(r.pr_auc)])
    pooled = reviews[reviews.scope.eq("pooled") & reviews.cohort.eq("all_7_files") & reviews.detector.eq(adaptive)].iloc[0]
    review_note = (f"The pooled analysis covers {count(pooled.n_reviews)} reviews, including {count(pooled.n_strict_zero_pairs)} "
                   f"pairs in which neither review contains a marker. For the routed score, the marker-free 95% interval is "
                   f"[{pooled.zero_cliche_roc_auc_ci_low:.4f}, {pooled.zero_cliche_roc_auc_ci_high:.4f}]. Sensitivity is "
                   f"{100*pooled.tpr_at_1pct_fpr:.1f}% at 1% empirical FPR and {100*pooled.tpr_at_5pct_fpr:.1f}% at 5%. "
                   "Intervals resample whole papers. The GPT-4o sensitivity row counts eligible sentences by paragraph.")
    emit("Table S17. Discrimination in matched conference peer reviews.",
         ["Review cohort", "Score", "Pairs", "ROC-AUC [95% CI]", "Marker-free AUC", "PR-AUC"], rows,
         [34, 31, 16, 39, 21, 18.2], review_note, 2)

    rows = []
    cond_names = {"gpt4_none":"GPT-4 original", "gpt4_synonym":"GPT-4 synonym", "gpt4_paraphrase":"GPT-4 paraphrase",
                  "chatgpt_paraphrase":"ChatGPT paraphrase"}
    for r in boundaries[boundaries.corpus.eq("RAID_arXiv") & boundaries.metric.eq("roc_auc") &
                        boundaries.condition.isin(cond_names) & boundaries.method.isin([scalar, stack, adaptive])].itertuples():
        rows.append(["RAID arXiv", cond_names[r.condition], models[r.method], "AUC", count(r.n), prob(r.value)])
    targets = {"all_regimes/first_switch":"First switch", "all_regimes/at_least_one_nearest":"Nearest switch",
               "all/single_switch":"Single switch", "all/multi_switch_nearest":"Multiple, nearest",
               "all_regimes/multi_switch_nearest":"Multiple, nearest", "all/at_least_one_nearest":"Nearest switch"}
    methods = {"cusum":"CUSUM", "block":"Block", "hybrid":"Combined", "Uniform_continuous_exact":"Uniform random"}
    sel = boundaries[(boundaries.corpus.isin(["Scientific_section_hybrids","AITDNA_boundary"]) |
                      (boundaries.corpus.eq("AITDNA_span") & boundaries.condition.eq("all/at_least_one_nearest"))) &
                     boundaries.condition.isin(targets) & boundaries.method.isin(methods)]
    for r in sel[sel.metric.isin(["mae","paired_perm_p_mae_vs_uniform"])].itertuples():
        corpus = {"Scientific_section_hybrids":"Section hybrids","AITDNA_boundary":"AITDNA boundary", "AITDNA_span":"AITDNA span"}[r.corpus]
        is_p = r.metric != "mae"
        rows.append([corpus, targets[r.condition], methods[r.method], "Paired p" if is_p else "MAE",
                     count(r.n), pv(r.value) if is_p else prob(r.value)])
    for r in boundaries[boundaries.corpus.eq("AITDNA_document") & boundaries.condition.eq("doc_label") &
                        boundaries.metric.eq("roc_auc") & boundaries.method.eq(adaptive)].itertuples():
        rows.append(["AITDNA document", "Document label", models[r.method], "AUC", count(r.n), prob(r.value)])
    metrics = {"mean_grid_flat_curvature_fraction":"Flat fraction", "stack_3comp_auc":"Stack AUC",
               "v22_auc":"Routed AUC", "max_abs_score_difference_ge72":"Max. abs. difference"}
    keep = grid.fold.eq("pooled") & ((grid.cap.eq("6") & grid.subset.eq("all_capped")) |
                                     grid.subset.isin(["all_native","native_ge72"])) & grid.metric.isin(metrics)
    for r in grid[keep].itertuples():
        source = {"7B":"Paired edits", "Wild":"Published papers"}[r.source]
        group = {"all_capped":f"Cap {r.cap}", "all_native":"Native length", "native_ge72":"Native ≥72"}[r.subset]
        rows.append([source, group, "Length ablation", metrics[r.metric], count(r.n), prob(r.value)])
    emit("Table S18. Perturbations, boundary errors and sentence resolution.",
         ["Corpus", "Condition", "Method", "Measure", "N", "Estimate"], rows, [30,32,32,27,17,21.2],
         "MAE is absolute position error on a unit interval. Paired permutation tests compare MAE with the exact continuous-uniform expectation. Flat fraction measures grid curvature below tolerance. Ablations pool held-out folds.", 4)

    rows = []
    for (group, analysis, detector), g in fairness.groupby(["group","analysis","detector"], sort=False):
        n = count(g.n.unique().item())
        if analysis in ["FPR_nominal_1pct/all","FPR_nominal_5pct/all"] and (detector == adaptive or (detector == stack and group == "TOEFL_real_91")):
            cohort = group.split("_real_")[0] if "_real_" in group else group.split("_")[1]
            level = analysis.split("_")[-1].split("/")[0].replace("pct","%")
            label = f"FPR at {level} (%)"
            value = f"{100*metric(g,'fpr'):.1f} [{100*metric(g,'wilson_low'):.1f}, {100*metric(g,'wilson_high'):.1f}]"
            rows.append([cohort, models[detector], label, n, count(metric(g,"n_flagged")), value])
        elif analysis == "published_external_benchmark":
            rows.append([group.split("_")[0], "Commercial mean", "Reported FPR (%)", n, "—", f"{100*metric(g,'reported_mean_fpr'):.1f}"])
        elif analysis == "discrimination" and detector == adaptive and g.corpus.iloc[0] == "STEM":
            model, field = group.split("_vs_")[0].split("_")
            name = {"gpt4omini":"GPT-4o-mini","llama3":"Llama-3","mixtral":"Mixtral","moonshot":"Moonshot"}[model]
            rows.append([f"{name}, {field}", models[detector], "Polishing AUC", n, "—", prob(metric(g,'roc_auc'))])
    emit("Table S19. Specificity in human writing and transfer to STEM polishing.",
         ["Cohort", "Score", "Measure", "N", "Flagged", "Estimate [95% CI]"], rows, [33,30,30,17,18,31.2],
         "FPR denotes false-positive rate. Intervals are Wilson limits. The commercial mean uses detector-specific operating points. Each polishing comparison includes equally sized human and edited cohorts. CS denotes computer science.", 3)

    rows = []
    outcomes = {"short_le16_share":("Short sentences (pp)",100,2), "mid_bloat_20_32_share":("Medium sentences (pp)",100,2),
                "sent_len_iqr":("IQR (words)",1,2), "buzz_per_1k":("Markers per 1,000",1,2),
                "d_maha":("Mahalanobis distance",1,2), "v22_prob":("Routed probability",1,4)}
    keep = revisions.contrast.str.contains("minus") & revisions.measure.isin(outcomes) & (
            revisions.stratum.eq("overall") | (revisions.corpus.eq("Beemo") & (revisions.stratum.eq("P1") | revisions.measure.eq("v22_prob"))))
    editors = {"human_edits":"Expert", "gpt-4o_edits":"GPT-4o","llama-3.1-70b_edits":"Llama-3.1-70B"}
    for (corpus, stratum, contrast, measure), g in revisions[keep].groupby(["corpus","stratum","contrast","measure"],sort=False):
        group = f"{corpus} {stratum}, {editors[contrast.split('_minus_')[0]]}" if corpus == "Beemo" else corpus.replace("_"," ")
        label, scale, digits = outcomes[measure]
        delta, lo, hi = [scale * metric(g,k) for k in ["paired_delta","paired_delta_ci_low","paired_delta_ci_high"]]
        rows.append([group, label, count(g.n_pairs.unique().item()), f"{delta:+.{digits}f}",
                     f"[{lo:+.{digits}f}, {hi:+.{digits}f}]", pv(metric(g,"paired_perm_p"))])
    emit("Table S20. Paired changes after human revision and model post-editing.",
         ["Revision cohort", "Outcome", "Pairs", "Change", "95% CI", "Paired p"], rows, [34,39,16,20,30,20.2],
         "Human revision contrasts use the earlier text as the reference. All three Beemo contrasts use the same original model drafts. Short sentences contain at most 16 words. Medium sentences contain 20–32 words. Changes in sentence shares use percentage points.", 2)
    s21_specs = [
        ("H1_Cosmopedia_Academic_vs_STEM_Human", "Cosmopedia acad. vs. STEM", [
            ("sent_len_iqr", "IQR (words)", 1.0, 2),
            ("local_alternation", "Local alternation", 1.0, 4),
            ("v22_prob", "Routed probability", 1.0, 4),
            ("z_1D", "1D score (SD)", 1.0, 2),
            ("w12_sink_in", "Opening DAG sink", 1.0, 4),
            ("para_terminal_disconnected", "Disconnected end (%)", 100.0, 1),
        ]),
        ("H2_Cosmopedia_All3_vs_Human_STEM_and_Web", "Cosmopedia all vs. STEM/web", [
            ("sent_len_iqr", "IQR (words)", 1.0, 2),
            ("local_alternation", "Local alternation", 1.0, 4),
            ("monotone_run3_rate", "Monotone 3-runs (%)", 100.0, 2),
            ("z_1D", "1D score (SD)", 1.0, 2),
            ("w12_sink_in", "Opening DAG sink", 1.0, 4),
            ("para_terminal_disconnected", "Disconnected end (%)", 100.0, 1),
        ]),
        ("H3_Cosmopedia_WebSamplesV2_vs_FineWebEdu_Pre2023", "Cosmopedia WebV2 vs. FineWeb ≤2022", [
            ("sent_len_iqr", "IQR (words)", 1.0, 2),
            ("monotone_run3_rate", "Monotone 3-runs (%)", 100.0, 2),
            ("v22_prob", "Routed probability", 1.0, 4),
            ("para_terminal_disconnected", "Disconnected end (%)", 100.0, 1),
        ]),
        ("H4_MetaRater_Web_Score5_vs_Score1to3_InternalJudgeBias", "Meta-rater web (5 vs. 1–3)", [
            ("sent_len_iqr", "IQR (words)", 1.0, 2),
            ("local_alternation", "Local alternation", 1.0, 4),
            ("mid_bloat_20_32_share", "Medium 20–32w (%)", 100.0, 1),
            ("monotone_run3_rate", "Monotone 3-runs (%)", 100.0, 2),
            ("buzz_per_1k", "Markers per 1,000", 1.0, 3),
        ]),
        ("H5_MetaRater_ArXiv_Score5_vs_Score4_InternalJudgeBias", "Meta-rater arXiv (5 vs. 4)", [
            ("w12_sink_in", "Opening DAG sink", 1.0, 4),
            ("buzz_per_1k", "Markers per 1,000", 1.0, 3),
        ]),
        ("H6_FineWebEdu_2025_vs_Pre2023_TierControlled", "FineWeb-Edu (2025 vs. ≤2022)", [
            ("sent_len_iqr", "IQR (words)", 1.0, 2),
            ("local_alternation", "Local alternation", 1.0, 4),
            ("z_1D", "1D score (SD)", 1.0, 2),
            ("buzz_per_1k", "Markers per 1,000", 1.0, 3),
        ]),
        ("H7_FineWebEdu_Score5_vs_Score3_Pre2023_HumanQualityCheck", "FineWeb-Edu ≤2022 (5 vs. 3)", [
            ("w12_sink_in", "Opening DAG sink", 1.0, 4),
            ("para_terminal_disconnected", "Disconnected end (%)", 100.0, 1),
        ]),
    ]
    def pv21(val):
        if val == 0.0 or val < 1e-300:
            return "<1e-300"
        return f"{val:.1e}" if val < 0.001 else f"{val:.4f}"

    p2_idx = p2.set_index(["contrast", "outcome"])
    rows = []
    for c_key, c_lbl, m_list in s21_specs:
        for m_key, m_lbl, scale, dig in m_list:
            r = p2_idx.loc[(c_key, m_key)]
            rows.append([
                c_lbl,
                m_lbl,
                f"{int(r.n_treat):,} / {int(r.n_control):,}",
                f"{scale * r.mean_treat:.{dig}f}",
                f"{scale * r.mean_control:.{dig}f}",
                f"{scale * r.raw_diff:+.{dig}f}",
                f"{scale * r.ols_fk_len_beta:+.{dig}f} ({scale * r.ols_fk_len_se:.{dig}f}), p={pv21(float(r.ols_fk_len_p))}",
            ])
    p1_all = p1[p1.stratum.eq("all_eligible_ge5")].set_index("cohort")
    c_st, c_os, c_wv = [p1_all.loc[k] for k in ("C1_Cosmopedia_Stanford", "C2_Cosmopedia_OpenStax", "C3_Cosmopedia_WebSamplesV2")]
    h4_iqr = p2_idx.loc[("H4_MetaRater_Web_Score5_vs_Score1to3_InternalJudgeBias", "sent_len_iqr")]
    s21_note = (
        f"The audit covers 12,177 eligible documents (≥5 narrative sentences). Adjusted estimates use HC3 robust OLS "
        f"controlling for log sentence count and Flesch–Kincaid grade (plus classifier-tier fixed effects in the FineWeb-Edu "
        f"2025 vs. ≤2022 contrast). Adding mean sentence length in Meta-rater web yields conditional IQR change "
        f"{h4_iqr.ols_full_hc3_beta:+.2f} words (p = {h4_iqr.ols_full_hc3_p:.4f}). Cohort means for Cosmopedia Stanford "
        f"(n = {int(c_st.n_docs)}), OpenStax (n = {int(c_os.n_docs)}) and WebSamplesV2 (n = {int(c_wv.n_docs)}) are "
        f"{c_st.sent_len_iqr_mean:.2f}, {c_os.sent_len_iqr_mean:.2f} and {c_wv.sent_len_iqr_mean:.2f} words for IQR and "
        f"{100*c_st.para_terminal_disconnected_mean:.1f}%, {100*c_os.para_terminal_disconnected_mean:.1f}% and "
        f"{100*c_wv.para_terminal_disconnected_mean:.1f}% for disconnected paragraph endings."
    )
    tables.append(dict(
        title="**Table S21. Observational rhythm and entity-closure contrasts across pretraining and readability-filtered corpora.**",
        headers=["Contrast", "Outcome", "n (T / C)", "Treated", "Reference", "Raw diff.", "Adj. beta (SE), p"],
        rows=rows,
        widths=[33.0, 27.2, 18.0, 14.0, 16.5, 15.0, 35.5],
        note=s21_note,
        right_from=2,
        font_pt=7.2,
    ))
    return tables


