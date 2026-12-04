"""Empirical reference distributions in the extractor's native units."""
import json
from pathlib import Path

import numpy as np

FEATURES = ("short_sent_le16_share", "sent_len_iqr", "intro_funnel_slope",
            "mean_max_noun_chain", "local_alternation_index", "main_tables_count")


CORRIDOR_METRICS = (*FEATURES, "abs_s1_words", "abs_s1_max_noun_chain", "intro_s1_words",
                    "opening_overload_index", "nominalization_participle_rate", "share_noun_chain_gt3",
                    "ai_excess_buzz_per_1k", "mid_bloat_20_32_share", "share_intro", "share_methods",
                    "share_results", "share_discussion_conclusion", "si_intensity_per_1k_words")


def profile(frame, source):
    values = frame[list(FEATURES)].to_numpy(float)
    med = np.nan_to_num(np.nanmedian(values, axis=0))
    x = np.where(np.isfinite(values), values, med)
    center = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 1e-4)
    z = (x-center)/sd
    precision = np.linalg.inv(z.T @ z / len(z) + .1*np.eye(len(sd)))
    corridors = {}
    for metric in CORRIDOR_METRICS:
        observed = frame[metric].dropna().to_numpy(float)
        if observed.size:
            corridors[metric] = np.quantile(observed, [.25,.75]).tolist()
    return dict(source=source, n=len(x), center=center.tolist(), scale=sd.tolist(),
                precision=precision.tolist(), corridors=corridors)


def distance(metrics, ref):
    x = np.array([metrics[k] for k in FEATURES])
    z = np.nan_to_num((x-ref["center"])/ref["scale"])
    return float(np.sqrt(z @ ref["precision"] @ z))


def load_profile(discipline, path=None):
    here = Path(__file__).resolve().parent
    if path is None:
        path = next((p for p in (Path.cwd()/"domain_6_calibration.json",
                    here.parent/"domain_6_calibration.json", here.parent/"results/domain_6_calibration.json")
                    if p.is_file()), here/"pilot_defaults.json")
    return json.loads(Path(path).read_text(encoding="utf8"))["domains"][discipline]
