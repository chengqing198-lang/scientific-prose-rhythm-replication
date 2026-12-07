# Scientific prose rhythm replication

[![Software archive concept DOI](https://img.shields.io/badge/Software_archive-10.5281%2Fzenodo.24833680-1682D4)](https://doi.org/10.5281/zenodo.24833680)
[![License](https://img.shields.io/badge/license-MIT%20%7C%20CC%20BY%204.0-386951)](LICENSE)

Chenchen Wang · Working paper v2.6 · Software release v1.4.0 · December 2026  
[ORCID](https://orcid.org/0009-0005-4884-3861) · [Preprint concept DOI](https://doi.org/10.5281/zenodo.24832556) · [Current preprint (v2.6)](https://doi.org/10.5281/zenodo.24917410) · [Prior preprint (v2.5)](https://doi.org/10.5281/zenodo.24898842)

This repository accompanies *How LLM writing differs from human writing: One-dimensional structural detection and the post-generative-AI shift in scientific prose*. The study traces sentence rhythm and paragraph structure across 27,966 articles in 36 journal strata. The release contains the article-level statistical and topological panels (27,966 open-access articles), 4,600 open-weight counterfactual records, 1,150 length-matched controls, 216 full-length frontier counterfactual records, 12,177 pretraining and readability-filtered corpus records, out-of-fold predictions across all validation designs, published tables, full-precision statistical summaries, vector figures, trained weights and manuscript inference tools.

Permanent software and data archive, all versions. [Zenodo concept DOI](https://doi.org/10.5281/zenodo.24833680)

## Reproduce the figures

Figure 1 shows the dual-scale architecture and length-adaptive router. Figures 1–6 and S1–S7 are available as vector PDFs in `figures/`. The root `SHA256SUMS.txt` records the SHA-256 of every other repository file.

To reproduce Figures 1–6 and S7 with NumPy, pandas, SciPy, PyArrow and Matplotlib installed, run `python scripts/render_figures.py --output rebuilt_figures`. Arial reproduces the publication typography. The renderer reads the released panels and replication tables. Three additional plotting tables contain the task bootstrap limits, five-position profiles, and standardized coordinates of the human and edited texts used for the density contours. A fourth records the post-minus-pre wavelet surface by scale and position. The source tables retain the original numerical precision.

## Run the replication checks

From the repository root, use Python 3.10 or later in an activated virtual environment. CPU PyTorch is sufficient.

```sh
python -m pip install -r requirements.txt
python scripts/verify_replication_and_suite.py
```

The verifier matches the 11 rows of Table 1 to model outputs by task, detector and validation design. It checks sample sizes, ROC-AUCs and available subgroup gaps. For the 45 regression cells in Table 2 it checks the coefficient, standard error and p-value against the corresponding model output at publication precision. It also reconstructs every printed cell in Tables S16–S21, reads all eleven Parquet panels and scans a manuscript on CPU with all three architecture choices. Successful verification ends with `ALL_REPLICATION_CHECKS_PASS`.

## Scan a manuscript

```sh
python -m prose_shield.cli_scan manuscript.md --discipline EcoEnv --artifact prose_shield_production_artifact.pt --architecture dual_scale --json-out shield.json
python -m prose_shield.cli_scan manuscript.md --discipline EcoEnv --artifact prose_shield_production_artifact.pt --architecture v2_2 --json-out routed.json
python -m prose_shield.cli_scan manuscript.md --discipline EcoEnv --artifact prose_shield_production_artifact.pt --architecture v2 --json-out baseline.json
python -m human_cadence.cli_diagnose manuscript.md --discipline EcoEnv --calibration domain_6_calibration.json --json-out cadence.json
```

Keep both checkpoints and the calibration JSON together in the repository root. Pass the smaller production checkpoint to each scanner invocation. The scanner locates its companion weights automatically. Supported disciplines are `BioMed`, `CompAI`, `EarthHydro`, `EcoEnv`, `EconSoc` and `PhysEng`. The shared reader accepts Markdown, plain text, LaTeX, Word (.docx) and journal article XML.

**Prose Shield.** A dilated one-dimensional temporal convolutional network reads 12 structural channels. The dual-scale model pools sentence features into 16 blocks and compares blocks with attention. Its report includes a published-cohort score, a uniformly sampled sequence score and a three-component paired-edit score. The architecture option chooses the backbone for integrated-gradient sentence and section attributions. The default architecture is `dual_scale`. Keep `prose_shield_v22_router.json` beside the weights to report `adaptive_v22_prob`, `adaptive_1pct_flag`, `adaptive_5pct_flag` and `change_point_localization` with any architecture. The `v2_2` option requires the router and uses the discrete backbone for attribution. Localization reports CUSUM, block and combined positions as fractions of the valid sentence sequence. Below four sentences, locations are null and flags use the lowest calibration bin. At 72 or more sentences the routed probability exactly equals the full stack. Consult the subgroup and external validation tables when interpreting scores or calibrated thresholds for a new population.

**Human Cadence.** The linter compares prose with the discipline's pre-2023 flagship reference distribution. Its JSON report identifies sentence and paragraph features and supplies paragraph-level editing targets.

## Repository layout

| Location | Contents |
|---|---|
| `prose_shield/` and `human_cadence/` | Feature extraction, models, attribution, reference corridors and command-line readers |
| `prose_shield_production_artifact.pt` | Baseline scan and endpoint weights |
| `prose_shield_v21_tcn_block_attn.pt` | Dual-scale networks, scalar component and ensemble weights |
| `prose_shield_v22_router.json` | Fitted length-routing coefficients and human reference cutoffs |
| `domain_6_calibration.json` | Six discipline profiles and calibrated thresholds |
| `data/panels_and_oof/` | Parquet panels (27,966 published, 4,600 open-weight, 1,150 controls, 216 frontier, 12,177 pretraining/readability) and out-of-fold predictions, Beemo five-arm editing metrics and document-level boundary estimates |
| `data/replication_tables/` | Full-precision source summaries for the crosswalk below |
| `data/replication_tables/published/` | CSVs in printed row order and publication precision, including panel continuations |
| `data/replication_tables/external_benchmarks/` | Five independent benchmark summaries |
| `figures/` | Vector PDFs for Figures 1–6 and S1–S7 |
| `scripts/` | Numerical and CPU verification |

## Table crosswalk

The printed tables are named `table_1.csv`, `table_2.csv` and `table_s1.csv` through `table_s21.csv` under `published/`. The first panel uses the base filename. Subsequent panels use suffixes such as `_b` and `_c`. Each source below is a CSV in `data/replication_tables/`. The table number follows the preprint.

| Table | Quantity | Statistical source files (stems) |
|---|---|---|
| 1 | Held-out discrimination, paired edits and subgroup gaps | `model_benchmark_auc`, `wild_t1_t2_t3_comparison`, `complete_benchmark_matrix`, `counterfactual_and_frontier_comparison` |
| 2 | Within-journal changes, slope breaks, submission-date placebo and interactions | `did_rdit_and_placebo`, `spec3_placebo_window_power`, `governance_discipline_fe_robustness`, `28k_topology_econometrics_all_specs` |
| S1 | Journal sampling by cohort | `sampling_by_journal_cohort` |
| S2 | Flagship and standard-tier differences | `pre_llm_6domains_top_vs_std` |
| S3 | Discipline-specific reference ranges | `6domain_human_top_norms` |
| S4 | Temporal and editorial model estimates | `did_rdit_and_placebo`, `spec3_placebo_window_power`, `governance_discipline_fe_robustness` |
| S5 | Quarterly event study | `quarterly_event_study_35q` |
| S6 | Pooled classification across validation designs | `model_benchmark_auc`, `wild_t1_t2_t3_comparison` |
| S7 | Structural and lexical endpoint projections | `wild_post_mixture_projection` |
| S8 | Effect sizes and survival of editing effects | `polishing_feature_survival` |
| S9 | Mask-based detection and subgroup error | `adversarial_red_blue_matrix` |
| S10 | Distance from discipline reference profiles | `constructive_alignment_quality` |
| S11 | Pre-period topology, temporal models and AUC lift | `28k_top_vs_std_pre_llm`, `28k_topology_econometrics_all_specs`, `28k_topology_auc_lift` |
| S12 | Score distributions and length controls | `unsaturated_continuum_36j`, `length_shortcut_ablation` |
| S13 | Full-length and length-matched paired benchmarks | `complete_benchmark_matrix`, `counterfactual_and_frontier_comparison` |
| S14 | Policy contrasts, mechanisms, placebo power and year contributions | `governance_discipline_fe_robustness`, `open_review_mechanism_decomposition`, `spec3_placebo_window_power`. The four published year-contribution rows are in `published/table_s14_d.csv`. |
| S15 | Block-attention ablations and transfer within discipline | `wild_t1_t2_t3_comparison`, `ablation_study`, `discipline_breakdown` |
| S16 | Publication selection and lexical clocks | `macro_selection_and_lexical_clock`, `monthly_clock_series` (underlying series) |
| S17 | Peer reviews across five model families | `intellabs_full_5family_reviews` |
| S18 | Perturbation, boundary localization and sentence resolution | `adversarial_and_boundary_localization`, `nyquist_upsampling_ablation` |
| S19 | Specificity in human essays and STEM polishing | `esl_fairness_and_4disc_stem_polish` |
| S20 | Human revision and recursive model editing | `human_revisions_and_5way_beemo` |
| S21 | Pretraining and readability-filtered corpus contrasts | `pretraining_collapse_panel`, `pretraining_confounder_contrasts`, `pretraining_judge_and_web_drift` |
| S22 | Out-of-domain knowledge crawls and ACL 2024 RAID paraphrase & homoglyph robustness | `external_benchmarks/table_S22_benchmark_summary.json`, `scripts/run_vertical_knowledge_probe.py` |

The 128-position, 12-channel attribution summary is `ig_attribution_128x12.csv`. Additional onset and policy results are in `discipline_onset_and_policy_regimes.csv`. For Table 2, the 20–32-word share is reported in percentage points. The submission placebo uses the verified receipt-date sample of 6,214 articles.

## External validation

| CSV in `external_benchmarks/` | Comparison |
|---|---|
| `table_g1.csv` | Macro-level prose measures and excess vocabulary |
| `table_g2.csv` | Human reviews and peer reviews from five model families |
| `table_g3.csv` | Boundary localization and adversarial editing |
| `table_g4.csv` | False positives in human student writing, including TOEFL essays, and STEM polishing benchmarks |
| `table_g5.csv` | Human revision trajectories and the Beemo comparisons |

## Citation and licensing

Cite Chenchen Wang (2026), *Scientific prose rhythm replication*, v1.4.0, for the software. Use the repository's “Cite this repository” action or `CITATION.cff`. Cite the accompanying preprint for the study and published estimates.

The MIT license covers the software and distributed model weights. The replication tables, paper and figures are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit Chenchen Wang, identify the work and version, link to the license and indicate any changes when reusing these materials.
