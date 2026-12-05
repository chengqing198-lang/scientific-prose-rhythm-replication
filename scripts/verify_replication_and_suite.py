"""Check published estimates against the released statistical outputs, then exercise CPU inference."""
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from external_tables import SOURCES, external_tables

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "replication_tables"
PAIRED_TASKS = (
    "D1_PureLLM", "D2_LightPolish_Full", "D3_Hybrid50", "D2_ExactSentMatched",
    "D4_CrossLLM_ZeroShot", "D5_Attack_LexicalStealth_G3",
    "D7_Frontier_LightPolish_Full", "D8_Frontier_ZeroMarker_Full",
)
METRICS = (
    "M1_1DCNN_oof_prob", "sent_len_iqr", "mid_bloat_20_32_share",
    "nominalization_participle_rate", "mean_max_noun_chain", "ai_excess_buzz_per_1k",
    "compulsive_tail_closure_share", "dag_sink_in_strength", "boundary_k3_impulse_ratio",
)
SPECS = (
    ("Spec1_WithinJournal_FE", "post"), ("Spec2_RDiT_LinearSlopes", "post:q"),
    ("Spec3_SameJournal_SamePubYear_Placebo", "authored_post"),
    ("Spec4_DDD_StandardTier", "post:standard"),
    ("Spec8b_JournalFE_plus_DisciplineXPost", "post:open_review_audit"),
)


@lru_cache(maxsize=None)
def rows(table):
    with (DATA / (table + ".csv")).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def select(table, **keys):
    matches = [r for r in rows(table) if all(r[k] == v for k, v in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"{table} {keys} matched {len(matches)} rows")
    return matches[0]


def check_number(value, printed, context, multiplier=1):
    target = Decimal(printed.replace(",", ""))
    observed = Decimal(value) * multiplier
    if not observed.is_finite() or observed.quantize(Decimal(1).scaleb(target.as_tuple().exponent)) != target:
        raise ValueError(f"{context}: expected {printed}, observed {observed}")


def check_discrimination():
    published = rows("published/table_1")
    for row, task in zip(published, ("T1", "T2", "T3", *PAIRED_TASKS), strict=True):
        label, n, lexical, scalar, shield, gap = row.values()
        if task.startswith("T"):
            filters = dict(task=task, protocol="LeaveJournalOut_6Fold", discipline="All")
            lex = select("model_benchmark_auc", model="M5_Lexical_Buzzwords35", **filters)
            gbdt = select("model_benchmark_auc", model="M0b_Scalar20_HistGBDT", **filters)
            net = select("wild_t1_t2_t3_comparison", task=task, discipline="All",
                         detector="Full_TCN_BlockAttn_InnerJournalES")
            if gap != "n/a":
                raise ValueError(f"Unexpected subgroup contrast for {label}")
        else:
            lex = select("complete_benchmark_matrix", task=task, detector="Buzzwords35")
            gbdt = select("complete_benchmark_matrix", task=task, detector="Scalar20_HistGBDT")
            net = select("counterfactual_and_frontier_comparison", task=task,
                         detector="ProseShield_TCN_BlockAttn_3Comp_DeLex")
            check_number(net["fpr_gap_non_anglo_minus_anglo_at_1pct"], gap, task)
        check_number(net["n"], n, task)
        for source, expected in zip((lex, gbdt, net), (lexical, scalar, shield), strict=True):
            check_number(source["auc"], expected, task)
    print("Table 1 passed: 11 samples, 33 ROC-AUC estimates and 8 subgroup gaps.")


def estimate(metric, column, topology):
    spec, term = SPECS[column]
    keys = dict(metric=metric, spec=spec, term=term)
    if topology:
        if column == 4:
            keys["spec"] = "Spec8b_Policy_Regime_DisciplineXPost"
        return select("28k_topology_econometrics_all_specs", xml_sample="verified_xml",
                      match_definition="published_title_year", **keys)
    if column == 2:
        return select("spec3_placebo_window_power", sample_version="verified_xml",
                      post_pub_year_window="2023-2024", **keys)
    if column == 4:
        return select("governance_discipline_fe_robustness", **keys)
    return select("did_rdit_and_placebo", **keys)


def check_regressions():
    for index, (row, metric) in enumerate(zip(rows("published/table_2"), METRICS, strict=True)):
        for column, cell in enumerate(list(row.values())[1:]):
            match = re.fullmatch(r"([+\-\d.]+) \(([\d.]+)\), p=([\deE.\-+]+)", cell)
            if not match:
                raise ValueError(f"Invalid regression cell for {metric}: {cell}")
            source = estimate(metric, column, index >= 6)
            scale = 100 if metric == "mid_bloat_20_32_share" else 1
            for field, target in zip(("beta", "se", "p"), match.groups(), strict=True):
                check_number(source[field], target, f"{metric} / {SPECS[column][0]} / {field}",
                             1 if field == "p" else scale)
            if int(source["n"]) != (6214 if column == 2 else 24308):
                raise ValueError(f"Unexpected sample size for {metric}, column {column + 1}")
    print("Table 2 passed: 45 coefficients, 45 standard errors and 45 p-values.")


def check_external_tables():
    tables = external_tables([DATA / name for name in SOURCES])
    for n, table in enumerate(tables, 16):
        with (DATA / "published" / f"table_s{n}.csv").open(encoding="utf-8", newline="") as f:
            observed = list(csv.reader(f))
        if observed != [table["headers"], *table["rows"]]:
            raise ValueError(f"Table S{n} differs from its full-precision sources")
        print(f"Table S{n} passed: {len(table['rows'])} rows.")


def check_suite():
    state = torch.load(ROOT / "prose_shield_v21_tcn_block_attn.pt", map_location="cpu", weights_only=True)
    for key in ("wild_seq_es", "uniform_deconf_seq", "stack_3comp"):
        if not state[key]:
            raise ValueError(f"Empty component: {key}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    def cli(module, args):
        result = subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)],
                                cwd=ROOT, env=env, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)

    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.md"
        sample.write_text("# Introduction\nWe tracked canopy cover across three plots. "
                          "Each plot lay beside a stream.\n\n# Methods\nTwo observers tagged every stem. "
                          "They returned after the rains and measured the same trees.\n\n"
                          "# Results\nThe youngest plot gained the most cover. "
                          "The difference persisted through autumn.\n", encoding="utf-8")
        args = [sample, "--discipline", "EcoEnv"]
        for architecture, backbone in (("v2_2", "TCN_BlockAttn"), ("dual_scale", "TCN_BlockAttn"), ("v2", "ProseShieldHardenedNet")):
            report = cli("prose_shield.cli_scan", [*args, "--artifact", ROOT / "prose_shield_production_artifact.pt",
                                                  "--architecture", architecture])
            if report["primary_backbone"] != backbone or not report["section_anomaly"] or not report["top_windows"]:
                raise ValueError(f"Incomplete {architecture} report")
            for key in ("proshield_prob", "dual_scale_wild_prob", "dual_scale_deconf_seq_prob", "dual_scale_stack_prob"):
                if not 0 <= report[key] <= 1:
                    raise ValueError(f"Invalid {architecture} probability for {key}")
            if not 0 <= report["adaptive_v22_prob"] <= 1:
                raise ValueError("Invalid routed probability")
            if any(type(report[k]) is not bool for k in ("adaptive_1pct_flag", "adaptive_5pct_flag")):
                raise ValueError("Invalid specificity flags")
            locations = report["change_point_localization"]
            if set(locations) != {"cusum", "block", "hybrid"} or not all(0 < v < 1 for v in locations.values()):
                raise ValueError("Incomplete localization")
            for window in report["top_windows"]:
                if len(window["attribution"]) != 12 or not all(map(math.isfinite, window["attribution"])):
                    raise ValueError(f"Invalid {architecture} attributions")
        if not cli("human_cadence.cli_diagnose", [*args, "--calibration", ROOT / "domain_6_calibration.json"]):
            raise ValueError("Empty cadence report")
    print("CPU manuscript scans passed for all three architectures and the cadence linter.")


def check_panels_and_oof():
    import pandas as pd
    panels = ROOT / "data" / "panels_and_oof"
    expected_rows = {
        "beemo_5way_quintuplets_metrics.parquet": 13930,
        "boundary_localization_by_document.parquet": 2449,
        "paper_analysis_panel_27966.parquet": 27966,
        "topology_metrics_27966.parquet": 27966,
        "open_weight_counterfactual_4600.parquet": 4600,
        "length_matched_controls_1150.parquet": 1150,
        "unified_corpus_and_frontier_33932.parquet": 33932,
        "pretraining_collapse_12177.parquet": 12177,
    }
    if len(list(panels.glob("*.parquet"))) != 11:
        raise ValueError("Expected eleven Parquet panels")
    for fname, n_exp in expected_rows.items():
        df = pd.read_parquet(panels / fname)
        if len(df) != n_exp:
            raise ValueError(f"{fname}: expected {n_exp} rows, observed {len(df)}")
        if fname == "unified_corpus_and_frontier_33932.parquet" and int((df["source"] == "Frontier").sum()) != 216:
            raise ValueError("Expected 216 frontier counterfactual rows")
    for oof_name in (
        "published_baseline_and_placebo_oof.parquet",
        "published_dual_scale_oof.parquet",
        "paired_counterfactual_oof.parquet",
    ):
        df_oof = pd.read_parquet(panels / oof_name)
        if len(df_oof) == 0:
            raise ValueError(f"Empty OOF table: {oof_name}")
    print("Article-level panels, counterfactual records and OOF prediction tables passed.")


if __name__ == "__main__":
    check_discrimination()
    check_regressions()
    check_external_tables()
    check_panels_and_oof()
    check_suite()
    print("ALL_REPLICATION_CHECKS_PASS")
