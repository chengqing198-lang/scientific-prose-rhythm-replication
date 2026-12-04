"""Reconstruct printed external validation tables from the released CSVs."""
import pandas as pd

SOURCES = ('macro_selection_and_lexical_clock.csv', 'intellabs_full_5family_reviews.csv', 'adversarial_and_boundary_localization.csv', 'esl_fairness_and_4disc_stem_polish.csv', 'human_revisions_and_5way_beemo.csv', 'nyquist_upsampling_ablation.csv')


def external_tables(paths):
    macro, reviews, boundaries, fairness, revisions, grid = [pd.read_csv(p) for p in paths]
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
    return tables
