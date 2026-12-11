# Data from: One hundred twenty-six years of scientific prose reveal a post-2022 LLM structural phase transition beneath lexical evasion and institutional screening

---

## Metadata & Principal Contacts

| Field | Value |
|---|---|
| **Dataset Title** | Data from: One hundred twenty-six years of scientific prose reveal a post-2022 LLM structural phase transition beneath lexical evasion and institutional screening |
| **Related Manuscript** | Wang, C., & Liu, H. (2026). *One hundred twenty-six years of scientific prose reveal a post-2022 LLM structural phase transition beneath lexical evasion and institutional screening* (*Science* submission, Manuscript ID: `aeo8793`). |
| **Author 1 (Co-First & Contact)** | **Chenchen Wang** — Center for Integrative Conservation, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Mengla, Yunnan 666303, China; University of Chinese Academy of Sciences, Beijing 100049, China · ORCID: `https://orcid.org/0009-0005-4884-3861` · Email: `wangchengzhi22@mails.ucas.ac.cn` |
| **Author 2 (Co-First)** | **Hengyuan Liu** — University of Chinese Academy of Sciences, Beijing 100049, China; Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences, Mengla, Yunnan 666303, China · ORCID: `https://orcid.org/0009-0007-8258-6779` · Email: `liuhengyuan22@mails.ucas.ac.cn` |
| **Temporal Coverage** | `1900`–`2026` (`126` publication years for journal/preprint corpora; `2016`–`2026` defense years for archived master's and PhD dissertations) |
| **Geographic Coverage** | Global (`143` countries and territories across `12,833` scholarly journals; sub-regional dissertation natural experiment across Mainland China, Hong Kong, Macau, Taiwan, and Anglophone peer universities) |
| **Data License (Dryad)** | Creative Commons Zero v1.0 Universal (`CC0 1.0` Public Domain Dedication) |
| **Code & Software License** | `MIT License` |

### Ethics, Privacy & Copyright Compliance

No human-subjects data or private student records exist in this archive. Subscription journal articles and university dissertations enter only as content-erased syntactic summary metrics and fixed-effect cell aggregates. Full text cannot be reconstructed from any summary file. Every full-text benchmark passage in `benchmarks/holocadence_qwen4_segloc_2520/` comes from open-access `Europe PMC` articles (`2005–2020`) or pre-2020 `arXiv` preprints.

---

## Overview of the Dataset

This deposit archives the summary tables, fixed-effect outputs, benchmark texts, and Python scripts behind all figures (`Figures 1–2`, `Figures S1–S8`) and supplementary tables (`Tables S1–S14`).

Five cohorts make up the study. Our century panel spans `1900–2026` (`N = 1,065,777` papers across `12,833` journals and `29,444` fixed-effect cells) and records demeaned 1D manifold coordinates (`ψ₁`, `ψ₂`), annual velocities (`dψ₁/dt`), effective dimensionality (`D_eff`), and interrupted time-series (`ITS`) tests across seven publishing shocks (`1946` to `2023`). A four-stage debiased full-text corpus (`N = 106,571` papers, including `20,374` exact `received-date` XML records and `8,945` pre-2022 `IMRaD` papers) tracks `20`-bin positional rhythm curves across sections. For Greater China, we pair `34,903` elite-institution journal papers (`2,202` retracted controls) with `3,067` archived `2016–2026` master's and PhD theses (`176` chapters from `38` full-text PDFs) to compare Mainland China screening gates against Hong Kong and Taiwan cohorts. Five-fold out-of-journal validation (`N = 23,987` documents, `24` outer clusters, and `18` pre-LLM labs) tests zero-buzzword stealth detection and the Nyquist horizon (`W = 8` to `50` sentences). Finally, `HoloCadence-Qwen4-SegLoc-2520` supplies `2,520` spliced full texts built from `210` pre-LLM base papers and `1,680` `Qwen4-35B-A3B` paragraph rewrites across `12` topologies.

---

## File Structure & Complete File Inventory

### Top-Level Archive Packages

| Archive File | Size & SHA-256 Digest | Scope |
|---|---|---|
| `scientific-prose-rhythm-replication-v2.2.0.zip` | See `RELEASE_METADATA_flagship_v2_2_0.json` & `SHA256SUMS.txt` | Primary replication archive (`79` files): all `21` `data_summaries/` JSON/CSV files, `10` pure-vector ISO A4 plates (`Figures 1–2`, `Figures S1–S8`), `43`-page compiled pure-vector preprint (`14` main + `29` SI pages), `2,520`-manuscript `Qwen4-35B-A3B` benchmark corpus, ETD audit scripts, and standalone 10-figure reproduction scripts. |
| `paper-ai-detector-v2.2.0.zip` | `7,178,593` B · `26b729e92ee4ef58f0b80337d9cc129cb7907f0bbd29f92eea6e1462201e00ae` | Companion standalone offline CPU `HoloCadence-1D` software package (`66` files, `MIT` license; also archived at `https://doi.org/10.5281/zenodo.24833680` and `https://github.com/chengqing198-lang/paper-ai-detector`). |

### 1. `data_summaries/` — Empirical Aggregates, Econometric Outputs & Validation Summaries (`20` files)

| File Path | Format | Description |
|---|---|---|
| `data_summaries/century_1m_bow_perplexity_vs_manifold_summary.json` | JSON (`UTF-8`) | Full `1,065,752`-paper (`1900–2026`) synchronized two-tier `AIGC` word-bag, word/subword perplexity (`-log₂ PPL_w`, `-H_4`), `1900s–2010s` twelve-decade pre-LLM human false-positive rates (`N = 593,991`), and `2024–2026` washing reversal ITS regressions (`Figures 1b–d`, `Figures S7–S8`, `Note S2.2`). |
| `data_summaries/annual_1900_2026_bow_ppl_manifold.csv` | CSV (`UTF-8`) | Annual `1900–2026` (`127` rows) within-journal fixed-effect demeaned trajectories and standard errors for `ψ₁`, two-tier `AIGC` word-bags, RLHF buzzwords, and word/subword perplexity. |
| `data_summaries/events_E1_E7_rate_of_change_comparison.csv` | CSV (`UTF-8`) | Quasi-causal interrupted time-series (`ITS`) break estimates (`β₂`, `β₃`, journal-clustered SEs, `z`, `p`) across `E1–E7` (`1946–2023`) and the `2024–2026` lexical/perplexity washing reversal. |
| `data_summaries/pre_llm_12_decades_commercial_fpr.csv` | CSV (`UTF-8`) | Twelve pre-LLM human decades (`1900s–2010s`, `N = 593,991`) + `2020–2022` false-positive rate audit comparing commercial `20%` word-bag/hybrid gates (`17.12%` / `51.19%`) against conformal `HoloCadence-1D` (`4.79%`). |
| `data_summaries/century_1m_bow_perplexity_vs_manifold_summary.json` | JSON (`UTF-8`) | Full `1,065,752`-paper (`1900–2026`) synchronized two-tier `AIGC` word-bag, word/subword perplexity (`-log₂ PPL_w`, `-H_4`), `1900s–2010s` twelve-decade pre-LLM human false-positive rates (`N = 593,991`), and `2024–2026` washing reversal ITS regressions (`Figures 1b–d`, `Figures S7–S8`, `Note S2.2`). |
| `data_summaries/annual_1900_2026_bow_ppl_manifold.csv` | CSV (`UTF-8`) | Annual `1900–2026` (`127` rows) within-journal fixed-effect demeaned trajectories and standard errors for `ψ₁`, two-tier `AIGC` word-bags, RLHF buzzwords, and word/subword perplexity. |
| `data_summaries/events_E1_E7_rate_of_change_comparison.csv` | CSV (`UTF-8`) | Quasi-causal interrupted time-series (`ITS`) break estimates (`β₂`, `β₃`, journal-clustered SEs, `z`, `p`) across `E1–E7` (`1946–2023`) and the `2024–2026` lexical/perplexity washing reversal. |
| `data_summaries/pre_llm_12_decades_commercial_fpr.csv` | CSV (`UTF-8`) | Twelve pre-LLM human decades (`1900s–2010s`, `N = 593,991`) + `2020–2022` false-positive rate audit comparing commercial `20%` word-bag/hybrid gates (`17.12%` / `51.19%`) against conformal `HoloCadence-1D` (`4.79%`). |
| `data_summaries/century_1m_bow_perplexity_vs_manifold_summary.json` | JSON (`UTF-8`) | Full `1,065,752`-paper (`1900–2026`) synchronized two-tier `AIGC` word-bag, word/subword perplexity (`-log₂ PPL_w`, `-H_4`), `1900s–2010s` twelve-decade pre-LLM human false-positive rates (`N = 593,991`), and `2024–2026` washing reversal ITS regressions (`Figures 1b–d`, `Figures S7–S8`, `Note S2.2`). |
| `data_summaries/annual_1900_2026_bow_ppl_manifold.csv` | CSV (`UTF-8`) | Annual `1900–2026` (`127` rows) within-journal fixed-effect demeaned trajectories and standard errors for `ψ₁`, two-tier `AIGC` word-bags, RLHF buzzwords, and word/subword perplexity. |
| `data_summaries/events_E1_E7_rate_of_change_comparison.csv` | CSV (`UTF-8`) | Quasi-causal interrupted time-series (`ITS`) break estimates (`β₂`, `β₃`, journal-clustered SEs, `z`, `p`) across `E1–E7` (`1946–2023`) and the `2024–2026` lexical/perplexity washing reversal. |
| `data_summaries/pre_llm_12_decades_commercial_fpr.csv` | CSV (`UTF-8`) | Twelve pre-LLM human decades (`1900s–2010s`, `N = 593,991`) + `2020–2022` false-positive rate audit comparing commercial `20%` word-bag/hybrid gates (`17.12%` / `51.19%`) against conformal `HoloCadence-1D` (`4.79%`). |
| `data_summaries/century_1m_manifold_and_events_summary.json` | JSON (`UTF-8`) | Annual (`1900–2026`) and 26-lustrum syntactic manifold coordinates (`ψ₁`, `ψ₂`), effective dimensionality `D_eff(t)`, precision-weighted velocities `dψ₁/dt`, subsampling standard-error scaling (`1k` to `1.066M` across `29,444` `journal × genre × modality` FE cells), and `ITS` level (`β₂`) and slope-kink (`β₃`) estimates across `7` historical events (`N = 1,065,777` valid papers). |
| `data_summaries/corpus_100k_master_receipt.json` | JSON (`UTF-8`) | Master provenance, deduplication, quarantine (`2022-11` to `2023-03` transition window), C1–C3 boilerplate sanitization counts, and global `16`-sentence `IQR` shift receipt for the `106,571`-document multi-genre panel. |
| `data_summaries/data_cleaning_and_debias_100k_audit.json` | JSON (`UTF-8`) | Stage-by-stage `C1–C4` ingestion and contamination-purging audit log (`erratum`, `correction`, `news`, `obituary`, `retraction`, `book-review`, and short-fragment exclusions) across the `106,571`-document panel and external benchmark cohorts. |
| `data_summaries/paper7a_100k_v28_summary.json` | JSON (`UTF-8`) | Four-stage econometric debiasing outputs (`433` `journal × genre` FE cells, exact submission/received-date zero-lag subset `N = 20,374`, `10`-discipline and `5`-genre breakdowns), Friedman/Wilcoxon sectional tests, and `20`-vigintile intra-paper positional `IMRaD` curves (`N = 8,945` pre-LLM vs. post-2023 papers). |
| `data_summaries/paper7c_100k_v23_census_summary.json` | JSON (`UTF-8`) | Greater China elite institution–advantageous discipline census (`N = 34,903` unique papers across `6` institutional blocks and `10` verified disciplines, including `2,202` retracted controls): pre- vs. post-2023 surface RLHF lexical marker rates, EAP connector rates, and `HoloCadence-1D` structural shift estimates. |
| `data_summaries/pilot_empirical_summary.json` | JSON (`UTF-8`) | Stratified pre-2023 (`2016–2019` and `2020–2022`) vs. post-2023 journal baseline and retraction-control (`paper-mill` formulaic EAP template vs. neural cadence) audit metrics, including pre-LLM commercial screening false-positive rates on Greater China journals. |
| `data_summaries/degree_thesis_natural_experiment_summary.json` | JSON (`UTF-8`) | Archived master's and doctoral dissertation natural experiment (`2016–2026`, `N = 3,067` theses across Mainland China, Hong Kong/Taiwan, and Anglophone peer universities; plus `176` canonical chapters from `38` full-text PDFs): pre-2023 commercial `20%`/`30%` gate false positives (`62.67%` / `55.92%`) vs. `HoloCadence-1D` (`5.03%` / `0.96%`; `0.00%` on `56` pre-2023 body chapters), annual `2016–2026` trajectories, cross-regime `DiD` tests, and abstract short-sentence fragmentation (`micro_staccato_burst`). |
| `data_summaries/global_country_sample_distribution.json` | JSON (`UTF-8`) | Geocoded country/territory document counts (`ISO-3166-1 alpha-3` codes across `143` countries/territories) combining the global multi-field panel, Greater China elite census, and archived ETD cohorts (drives `Figure S1`). |
| `data_summaries/holocadence_v30_same_arena_summary.json` | JSON (`UTF-8`) | Five-fold journal-hash-disjoint out-of-journal benchmark (`N = 23,987`): Arena A pre-LLM specificity (`5` genres + `144` pre-2021 compiled 2-column `arXiv` PDFs), Arena B zero-buzzword 5-family stealth LLMs (`N = 5,360`), Arena C section-spliced full-text hybrids (`N = 800`), and Arena D wild affirmative AI-disclosed papers with disclosure statements stripped (`N = 191`). |
| `data_summaries/proshield_v23_100k_validation_summary.json` | JSON (`UTF-8`) | Genre- and discipline-residualized 100k out-of-journal specificity, surface lexical marker baseline rates on stripped wild AI-disclosed papers, and cross-family benchmark reference tables. |
| `data_summaries/holocadence_4task_ablation_summary.json` | JSON (`UTF-8`) | Disjoint-cluster (`24` outer clusters, `N = 1,647` documents) 4-task × 4-architecture rung ablation (`M1` lexical/EAP, `M2` 12-scalar cadence, `M3` flat `|Σ|=48` symbol bag, `M4` full `HoloCadence-1D` TCN + `rFFT` + `Haar` wavelet) and label-flip `0.0`-drift leakage verification. |
| `data_summaries/nyquist_18lab_scaling_summary.json` | JSON (`UTF-8`) | Empirical Nyquist sentence-horizon curve (`W ∈ {8, 12, 16, 24, 36, 50}` sentences) for content-lexicon-blind research-group syntactic verification (`z_author`) across `18` pre-LLM laboratories (`36` longitudinal profiles). |
| `data_summaries/qwen4_2520_segment_localization_summary.json` | JSON (`UTF-8`) | Master JSON summary of the `210`-paper × `12`-topology `Qwen4-35B-A3B` fact-anchored paragraph-splicing benchmark (`N = 2,520` full texts, `1,680` rewritten paragraphs across `75` journals). |
| `data_summaries/f1_regret_report.json` | JSON (`UTF-8`) | Pre-registration oracle-regret evaluation across `24` independent outer clusters comparing `HoloCadence-1D` against fixed scalar and lexical baselines. |
| `data_summaries/f2_pilot_leakage_report.json` | JSON (`UTF-8`) | Zero-leakage label-flip invariance receipt (`0` drifted outer units) and cluster-bootstrap confidence intervals. |
| `data_summaries/f2_paired_clusters.csv` | CSV (`UTF-8`) | Paired outer-cluster performance table (`24` rows × `4` columns: `unit_id`, `proposed`, `best_fixed`, `equal_weight`). |

### 2. `benchmarks/holocadence_qwen4_segloc_2520/` — Open Full-Text 12-Topology Splicing Benchmark (`15` files)

| File Path | Format | Description |
|---|---|---|
| `benchmarks/holocadence_qwen4_segloc_2520/README.md` | Markdown | Benchmark protocol, prompt specifications (`standard_scholarly` vs. `stealth_nobuzz`), and reproduction guide. |
| `benchmarks/holocadence_qwen4_segloc_2520/SHA256SUMS.txt` | Text | Per-file SHA-256 checksums for all benchmark data and result tables. |
| `benchmarks/holocadence_qwen4_segloc_2520/evaluate_holocadence_segment_localization.py` | Python | Standalone deterministic evaluator reproducing all document-level, paragraph-level, window-preset, and switch-boundary tables (`table1`–`table5.csv`). |
| `benchmarks/holocadence_qwen4_segloc_2520/data/pre_llm_210_base_manuscripts.json` | JSON (`UTF-8`) | `210` stratified pre-LLM (`2005–2020`) open-access base manuscripts (`180` Europe PMC JATS + `30` pre-2020 `arXiv` preprints across `6` disciplines × `5` genres and `75` journals), each with `8` contiguous body paragraphs (`mean = 42.4` sentences/paper, `5.3` sentences/paragraph). |
| `benchmarks/holocadence_qwen4_segloc_2520/data/qwen4_rewritten_paragraphs_1680.jsonl` | JSON Lines | `1,680` deterministic (`do_sample = False`) `1:1` fact-, number-, unit-, and citation-anchored paragraph rewrites generated by `Qwen/Qwen4-35B-A3B`. |
| `benchmarks/holocadence_qwen4_segloc_2520/data/holocadence_qwen4_210_paired_manuscripts.jsonl` | JSON Lines | `210` aligned human-vs.-`Qwen4` paired 8-paragraph records with prompt assignment (`standard_scholarly` vs. `stealth_nobuzz`) and journal/genre metadata. |
| `benchmarks/holocadence_qwen4_segloc_2520/data/holocadence_qwen4_2520_assembled_regimes.jsonl.gz` | Gzipped JSONL | All `2,520` (`210 × 12` regimes) assembled full-text test manuscripts with exact ground-truth binary paragraph masks (`true_ai_para_mask`), sentence masks (`true_ai_sent_mask`), and `Human ↔ LLM` switch indices (`true_switch_after_sents`). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/HOLOCADENCE_SEGMENT_BENCH_RECEIPT.json` | JSON (`UTF-8`) | Run verification receipt with headline specificity, `0.00` Tier-1 buzzword rate, and localization summary metrics. |
| `benchmarks/holocadence_qwen4_segloc_2520/results/per_document_localization_scores.csv` | CSV (`UTF-8`) | Document-level and within-document evaluation table (`2,520` rows × `37` columns; full column dictionary below). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/table1_12regime_length_ratio_localization_summary.csv` | CSV (`UTF-8`) | Aggregate performance across all `12` splicing topologies (`12` rows × `22` columns). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/table2_window_preset_resolution_ablation.csv` | CSV (`UTF-8`) | Sliding-window resolution ablation comparing `W = 6` mirror-reflected (`paragraph_adaptive`), `W = 10` (`fine`), `W = 16` (`min_reliable`), and `W = 24` (`section`) across hybrid regimes (`9` columns). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/table3_haar_wavelet_switch_boundary_accuracy.csv` | CSV (`UTF-8`) | Boundary localization `MAE`, median error, and hit rates within `±2`, `±4`, and `±6` sentences comparing `Top-1 Haar`, `Top-1 CUSUM`, `Top-K Haar NMS`, and `Top-K Joint Haar + Posterior-Gradient NMS` (`10` columns). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/table4_discipline_genre_stealth_stratified_localization.csv` | CSV (`UTF-8`) | Stratified specificity and localization invariance by prompt style (`standard_scholarly` vs. `stealth_nobuzz`), `6` disciplines, and `5` genres (`13` columns). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/table5_native_nonhuman_para_and_multipeak_ablation.csv` | CSV (`UTF-8`) | Component ablation isolating mirror-reflected `W = 6` windows, stride-1 Gaussian kernel smoothing, and paragraph-posterior fusion (`11` columns). |
| `benchmarks/holocadence_qwen4_segloc_2520/results/BENCHMARK_INTERPRETATION_REPORT.md` | Markdown | Narrative technical summary of the `2,520`-manuscript localization findings. |

### 3. `scripts/`, `tools/`, `docs/` & `figures/` — Analysis Code & Rendered Vector Figures

| File Path | Format | Description |
|---|---|---|
| `scripts/build_all_figures.py` | Python | Master script regenerating all `8` publication vector PDFs and `600 DPI` PNGs (`Figure_1`, `Figure_2`, `Figure_S1`–`Figure_S8`) from `data_summaries/`. |
| `scripts/figure_style.py` | Python | Shared `159.20 mm` ISO A4 typographic and colorblind-safe palette settings (`pdf.fonttype = 42` TrueType embedding). |
| `scripts/make_main_figures.py` | Python | Compiles `Figure_1.{pdf,png}` and `Figure_2.{pdf,png}`. |
| `scripts/make_supp_figures.py` | Python | Compiles `Figure_S1.{pdf,png}` through `Figure_S6.{pdf,png}`. |
| `tools/etd_cadence_core.py` | Python | Dissertation chapter parser (`Abstract`, `Introduction`, `Literature_Review`, `Methodology`, `Results_Experiments`, `Conclusion`), commercial `20%`/`30%` lexical-perplexity gate simulator, and 1D cadence feature extractor. |
| `tools/scan_campus_thesis_archive.py` | Python | Batch offline dissertation archive scanner producing multi-chapter and cross-regime `DiD` summaries. |
| `docs/DEGREE_THESIS_ACQUISITION_CHANNELS_PLAYBOOK.md` | Markdown | Public repository URLs, sampling rules, and metadata provenance for the `3,067`-dissertation natural experiment. |
| `figures/Figure_1.{pdf,png}`, `figures/Figure_2.{pdf,png}`, `figures/Figure_S1..S6.{pdf,png}` | PDF / PNG | Pre-compiled vector PDFs and `600 DPI` PNG reference outputs (`20` files). |
| `SHA256SUMS.txt` | Text | Cryptographic SHA-256 checksum manifest covering all archive files. |

---

## Variable Dictionary, Units & Missing-Data Conventions

### Missing / Structurally Undefined Data Codes

Empty cells (`""`, read as `NA` or `NaN` in `R` and `pandas`) in CSV tables and `null` fields in JSON files mark quantities that do not exist mathematically rather than lost observations. Within-document `AUROC` is `""` / `null` on `R00` (`0%` AI sentences) and `R100` (`100%` AI sentences) because ROC ranking requires two classes inside one paper. Boundary errors (`MAE`, median error, hit rates) are likewise `""` / `null` when true switch count `K = 0` (`R00` and `R100`). Author-group syntactic vectors (`syntactic_fingerprint_z_author`) are set to `null` below `24` narrative sentences under the Nyquist floor.

### Column Dictionary for `per_document_localization_scores.csv` (`2,520` rows × `37` columns)

| Column Name | Type & Unit | Definition |
|---|---|---|
| `doc_id` | String | Unique assembled manuscript identifier (`<base_id>__<regime>`). |
| `discipline` | Categorical code | Macro-discipline code (`BioMed`, `CompAI`, `EarthHydro`, `EcoEnv`, `EconSoc`, `PhysEng`). |
| `declared_genre` | Categorical code | Harmonized manuscript genre (`Empirical_Research`, `Review_Survey`, `ClinicalTrial_MetaAnalysis`, `BriefLetter_Communication`, `Perspective_Thematic`). |
| `source_corpus` | Categorical code | Upstream open-access source (`EuropePMC_JATS` or `arXiv_Pre2020`). |
| `year` | Integer (`year`) | Original pre-LLM publication year (`2005`–`2020`). |
| `rewrite_prompt_style` | Categorical code | Rewriting prompt condition (`standard_scholarly` = unconstrained scholarly polish; `stealth_nobuzz` = explicit ban on RLHF cliché vocabulary). |
| `regime` | Categorical code | One of the `12` paragraph-splicing topology codes (`R00`..`R100`; see Codebook below). |
| `nominal_ratio` | Float (`[0, 1]`) | Target fraction of rewritten paragraphs (`0.0`, `0.125`, `0.25`, `0.375`, `0.50`, `0.625`, `0.75`, `1.0`). |
| `length_group` | Categorical code | Manuscript sentence-count stratum (`short_lt35`, `medium_35_48`, `long_gt48`). |
| `topology` | Categorical code | Spatial arrangement of rewritten paragraphs (`none`, `contiguous_1`..`contiguous_6`, `prefix_half`, `suffix_half`, `interior_sandwich`, `dispersed_2`, `alternating_4`, `full_rewrite`). |
| `n_rewritten_paras` | Integer (`paragraphs`) | Number of `Qwen4-35B-A3B` rewritten paragraphs out of `8` (`0` to `8`). |
| `n_sentences` | Integer (`sentences`) | Total sanitized narrative sentences in the assembled manuscript. |
| `true_ai_sent_share` | Float (`[0, 1]`) | Ground-truth fraction of sentences belonging to rewritten paragraphs. |
| `pred_ai_sent_share_5pct` | Float (`[0, 1]`) | Fraction of sentences flagged above the `5%` conformal window threshold (`paragraph_adaptive`). |
| `abs_share_err_5pct` | Float (`[0, 1]`) | Absolute calibration error `|pred_ai_sent_share_5pct - true_ai_sent_share|`. |
| `holocadence_doc_prob` | Float (`[0, 1]`) | Whole-document `HoloCadence-1D` structural non-human probability (`100%` invariant to `window_mode`). |
| `holocadence_hybrid_prob` | Float (`[0, 1]`) | Whole-document `HoloCadence-1D` hybrid-splicing class posterior. |
| `holocadence_haar_flux` | Float (dimensionless) | Multi-scale TCN `Haar` wavelet (`s = 2, 4`) + half-split representation flux scalar. |
| `holocadence_flag_5pct` | Binary (`0` or `1`) | `1` if `holocadence_doc_prob` exceeds the genre-specific `5%` split-conformal cutoff, else `0`. |
| `holocadence_flag_1pct` | Binary (`0` or `1`) | `1` if `holocadence_doc_prob` exceeds the genre-specific `1%` split-conformal cutoff, else `0`. |
| `holocadence_hybrid_alert` | Binary (`0` or `1`) | `1` if localized wavelet hybrid-splice alert is triggered, else `0`. |
| `holocadence_within_sent_auroc_mean` | Float (`[0, 1]` or `""`) | Within-document sentence `AUROC` using mean covering-window score (`W = 16` default). |
| `holocadence_within_sent_auroc_peak` | Float (`[0, 1]` or `""`) | Within-document sentence `AUROC` using peak covering-window score (`W = 16` default). |
| `holocadence_within_para_auroc` | Float (`[0, 1]` or `""`) | Within-document paragraph `AUROC` under coarse `W = 16` windowing. |
| `holocadence_native_parafused_sent_auroc` | Float (`[0, 1]` or `""`) | Within-document sentence `AUROC` using mirror-reflected `W = 6` + paragraph-posterior fusion (`para_fused_nonhuman_prob`). |
| `holocadence_native_nonhum_para_auroc` | Float (`[0, 1]` or `""`) | Within-document paragraph `AUROC` using mirror-reflected paragraph-block posteriors `1 - P(Human)`. |
| `holocadence_sent_prec_5pct` | Float (`[0, 1]` or `""`) | Sentence-level positive predictive value (precision) at the `5%` window cutoff (`W = 6`). |
| `holocadence_sent_rec_5pct` | Float (`[0, 1]` or `""`) | Sentence-level sensitivity (recall) at the `5%` window cutoff (`W = 6`). |
| `holocadence_sent_f1_5pct` | Float (`[0, 1]` or `""`) | Sentence-level harmonic `F1` score at the `5%` window cutoff (`W = 6`). |
| `holocadence_sent_iou_5pct` | Float (`[0, 1]` or `""`) | Sentence-level Jaccard Intersection-over-Union (`IoU`) at the `5%` cutoff (`W = 6`). |
| `holocadence_sent_f1_1pct` | Float (`[0, 1]` or `""`) | Sentence-level `F1` score at the strict `1%` conformal cutoff (`W = 6`). |
| `holocadence_para_prec_5pct` | Float (`[0, 1]` or `""`) | Paragraph-level precision at the `5%` block cutoff. |
| `holocadence_para_rec_5pct` | Float (`[0, 1]` or `""`) | Paragraph-level recall at the `5%` block cutoff. |
| `holocadence_para_f1_5pct` | Float (`[0, 1]` or `""`) | Paragraph-level `F1` score at the `5%` block cutoff. |
| `holocadence_para_iou_5pct` | Float (`[0, 1]` or `""`) | Paragraph-level `IoU` at the `5%` block cutoff. |
| `lexical_quadrant` | Categorical code | `2 × 2` Structure-vs.-Lexicon diagnostic quadrant (`HUMAN_CONSISTENT_BOTH`, `FORMULAIC_PHRASEBANK_HUMAN_PATTERN`, `STEALTH_LEXICON_SCRUBBED_AI_PATTERN`, `OVERT_UNSCRUBBED_AI_PATTERN`). |
| `tier1_rlhf_hits` | Integer (`occurrences`) | Total count of Tier-1 post-2023 RLHF marker words in the manuscript. |

*(Summary tables `table1`–`table5.csv` aggregate the columns above by `regime`, `window_mode`, `switch_localizer`, or `stratum_axis`/`stratum_value`. In `table3`, `boundary_mae_sents` and `boundary_median_err_sents` have unit `sentences`, `boundary_norm_mae` is normalized to `[0, 1]`, and `hit_within_{2,4,6}sents_rate` are proportions `[0, 1]`.)*

### Primary JSON Summary Variables & Units (`data_summaries/*.json`)

| Variable Key | Unit | Definition |
|---|---|---|
| `psi_1` (`ψ₁`), `psi_2` (`ψ₂`) | `SD` (`1900–2022` baseline) | Within-`journal × genre × modality` demeaned principal 1D syntactic-prosodic manifold coordinates. Higher `ψ₁` reflects `20–32`-word medium-sentence concentration and compressed local sentence-length `IQR`. |
| `dpsi_dt` (`dψ₁/dt`) | `SD yr⁻¹` | Precision-weighted first-order annual velocity of `ψ₁`. |
| `slope_kink_beta3_per_yr` (`β₃`) | `SD yr⁻¹` or `prob yr⁻¹` | Interrupted time-series (`ITS`) post-shock slope break within fixed-effect cells (`slope_kink_se` gives journal-clustered `SE`). |
| `D_eff` | Dimensionless | Participation-ratio effective stylistic dimensionality $(\sum_k \lambda_k)^2 / \sum_k \lambda_k^2$. |
| `fixed16_iqr`, `sent_len_iqr` | `words` | Interquartile range (`Q75 − Q25`) of sentence word counts across `16`-sentence windows or whole sections. |
| `mid_bloat_20_32_share` | Proportion `[0, 1]` | Share of narrative sentences containing `20` to `32` words (`_pct` variants are `[0, 100]`). |
| `micro_staccato_burst` | Proportion `[0, 1]` | Share of adjacent sentence pairs where both sentences have `≤ 12` words (defensive sentence chopping). |
| `llm_excess_buzz_per_1k`, `eap_connector_per_1k` | `hits per 1,000 words` | Surface density of post-2023 RLHF marker words or standard `EAP` academic transition connectors. |
| `comm_aigc_redline_20pct_pct`, `comm_aigc_redline_30pct_pct` | `%` (`[0, 100]`) | Share of theses, chapters, or papers flagged by commercial lexical/perplexity screening at `20%` or `30%` document redlines. |
| `v30_flag_5pct_pct`, `v30_flag_1pct_pct` | `%` (`[0, 100]`) | Share of theses, chapters, or papers flagged by `HoloCadence-1D` at `5%` or `1%` split-conformal cutoffs. |

---

## Abbreviations & Categorical Codebook

| Category | Code / Acronym | Meaning |
|---|---|---|
| **Splicing Regimes (`12`)** | `R00_PureHuman_0pct` | `0/8` rewritten paragraphs (`0%` AI, `K = 0` switches; unmodified pre-LLM human baseline) |
| | `R12_SinglePara_12pct` | `1/8` rewritten (`12.5%`, single interior paragraph `{4}`, `K = 2` switches) |
| | `R25_TwoPara_Contig_25pct` | `2/8` rewritten (`25.0%`, contiguous paragraphs `{4, 5}`, `K = 2` switches) |
| | `R25_TwoPara_Dispersed_25pct` | `2/8` rewritten (`25.0%`, non-adjacent islands `{2, 6}`, `K = 4` switches) |
| | `R37_ThreePara_Contig_37pct` | `3/8` rewritten (`37.5%`, contiguous paragraphs `{3, 4, 5}`, `K = 2` switches) |
| | `R50_FourPara_Prefix_50pct` | `4/8` rewritten (`50.0%`, opening half `{1, 2, 3, 4}`, `K = 1` switch) |
| | `R50_FourPara_Suffix_50pct` | `4/8` rewritten (`50.0%`, closing half `{5, 6, 7, 8}`, `K = 1` switch) |
| | `R50_FourPara_Interior_50pct` | `4/8` rewritten (`50.0%`, interior sandwich `{3, 4, 5, 6}`, `K = 2` switches) |
| | `R50_FourPara_Alternating_50pct` | `4/8` rewritten (`50.0%`, alternating paragraphs `{2, 4, 6, 8}`, `K = 7` switches) |
| | `R62_FivePara_Contig_62pct` | `5/8` rewritten (`62.5%`, contiguous paragraphs `{2..6}`, `K = 2` switches) |
| | `R75_SixPara_Contig_75pct` | `6/8` rewritten (`75.0%`, contiguous paragraphs `{2..7}`, `K = 2` switches) |
| | `R100_FullRewrite_100pct` | `8/8` rewritten (`100.0%`, full paragraph-by-paragraph fact-anchored polish, `K = 0` switches) |
| **Disciplines (`6` / `10`)** | `BioMed` (`BioMed_Basic`, `BioMed_Clinical`) | Biomedical, life, and clinical sciences |
| | `CompAI` | Computer science, artificial intelligence, and information engineering |
| | `EarthHydro` | Earth, atmospheric, marine, and hydrological sciences |
| | `EcoEnv` | Ecology, biodiversity, forestry, and environmental sciences |
| | `EconSoc` (`EconMgmt`, `HumSocPsych`) | Economics, management, psychology, humanities, and social sciences |
| | `PhysEng` (`PhysEng`, `ChemMater`, `MathStat`) | Physics, engineering, chemistry, materials science, mathematics, and statistics |
| **Dissertation Regimes** | `Mainland_China_ETD` | Mainland China university theses subject to post-2023 mandatory commercial AIGC screening redlines |
| | `HK_TW_GreaterChina_ETD` | Hong Kong and Taiwan university theses under disclosure governance without mandatory lexical AIGC cutoffs |
| | `Anglophone_Peer_ETD` | Baseline theses from Anglophone peer research universities (US, UK, Canada, Australia) |
| **Greater China Blocks** | `DFC_A_Tier`, `CAS`, `CAMS_PUMC`, `Emerging_Research_Univ`, `HK_MO_TW` | Mainland "Double First-Class" A-rated departments (`147` universities), Chinese Academy of Sciences, Chinese Academy of Medical Sciences / PUMC, `6` emerging research universities, and Hong Kong / Macau / Taiwan elite institutions |
| **Historical `ITS` Shocks** | `E1_1946` .. `E7_2023` | `1946` Post-WWII Big Science; `1979` ICMJE `IMRaD`; `1992` `LaTeX`/`arXiv`; `2007` OA Mega-Journals; `2017` Wave-1 Neural MT (`Google NMT`/`DeepL`/`Grammarly`); `2020` COVID-19 Fast-Track Placebo; `2023` Wave-2 Generative LLMs |
| **Methods & Statistics** | `HoloCadence-1D`, `|Σ|=48`, `1D-TCN`, `rFFT`, `Haar`, `Top-K NMS`, `IG` | Content-lexicon-blind 48-symbol syntactic-prosodic alphabet, dilated 1D temporal convolution, real fast Fourier transform, dyadic Haar wavelet, greedy non-maximum suppression (`Δk ≥ 4` sents), and 32-step Midpoint Integrated Gradients |
| | `[CIT]`, `IMRaD`, `ETD`, `EAP`, `RLHF` | Equalized single citation token; Introduction–Methods–Results–and–Discussion; Electronic Theses & Dissertations; English for Academic Purposes; Reinforcement Learning from Human Feedback |
| | `ITS`, `DiD`, `FE`, `OOF`, `AUROC`, `PR-AUC`, `FPR`, `TPR`, `MAE`, `IoU`, `IQR` | Interrupted time series; Difference-in-differences; Fixed effects; Out-of-fold; Area under ROC / PR curve; False/True positive rate; Mean absolute error; Intersection-over-Union; Interquartile range |

---

## Software Requirements & Reproduction Instructions

All figure scripts, benchmark evaluators, and the `HoloCadence-1D` runtime run **100% offline on standard CPUs** (tested on Windows 10/11, Ubuntu 22.04/24.04, and macOS 14+ with Python `3.10`–`3.12`; no GPU or internet connection is required).

| Component | Required Python Packages |
|---|---|
| **Figure & Table Reproduction (`scripts/`)** | `python >= 3.10`, `numpy >= 1.24.0`, `scipy >= 1.11.0`, `pandas >= 2.0.0`, `matplotlib >= 3.8.0`, `scikit-learn >= 1.3.0`, `geopandas >= 0.14.0`, `pyproj >= 3.6.0`, `shapely >= 2.0.0` |
| **Standalone `HoloCadence-1D` Engine (`paper-ai-detector`)** | `python >= 3.10`, `torch >= 2.0.0` (CPU build), `numpy >= 1.24.0`, `PyMuPDF >= 1.23.0`, `python-docx >= 1.0.0`, `lxml >= 4.9.0` (zero `scikit-learn` or `pickle` runtime dependency) |

```bash
# 1. Verify SHA-256 checksums across all extracted files
sha256sum -c SHA256SUMS.txt

# 2. Regenerate main figures (Figure_1, Figure_2) and supplementary figures (Figure_S1..Figure_S6)
python -B scripts/build_all_figures.py

# 3. Reproduce Qwen4-35B-A3B 12-regime localization & multi-peak Haar boundary tables (N = 2,520)
python -B benchmarks/holocadence_qwen4_segloc_2520/evaluate_holocadence_segment_localization.py
```

### Related Repositories & Persistent Identifiers

| Resource | Persistent URL / DOI |
|---|---|
| **Preprint & Data Supplement (Zenodo Concept DOI)** | `https://doi.org/10.5281/zenodo.24832556` |
| **Replication Suite & Software Archive (Zenodo Concept DOI)** | `https://doi.org/10.5281/zenodo.24833680` |
| **Replication GitHub Repository** | `https://github.com/chengqing198-lang/scientific-prose-rhythm-replication` |
| **Standalone Offline CPU Detector (`paper-ai-detector v2.2.0`)** | `https://github.com/chengqing198-lang/paper-ai-detector` |
