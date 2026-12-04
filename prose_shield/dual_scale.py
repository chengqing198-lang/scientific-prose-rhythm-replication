"""Checkpoint conventions shared by the production fit and CPU scanner."""
import numpy as np
import torch

from .tcn_block_attention import chunk_weights


ARTIFACT_NAME = "prose_shield_v21_tcn_block_attn.pt"


def sequence_inputs(x, mask, component):
    values = (x - component["mean"]) / component["scale"]
    weights = torch.from_numpy(chunk_weights(mask.numpy()))
    return values.masked_fill(~mask[:, None], 0), mask, weights


def thresholds(probabilities):
    values = np.asarray(probabilities, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Calibration requires finite reference probabilities")
    high, low = np.quantile(values, [.99, .95], method="higher")
    return dict(threshold_1pct=float(high), threshold_5pct=float(low), calibration_n=len(values))


def scalar_logits(forest, features):
    """Evaluate a numeric histogram forest, including learned missing-value branches."""
    rows = np.asarray(features, dtype=np.float64)
    # Each column traverses one tree. Leaf children point back to the leaf.
    trees = np.arange(len(forest["feature"]))
    nodes = np.zeros((len(rows), len(trees)), dtype=np.int64)
    columns = {key: forest[key].numpy() for key in ("feature", "threshold", "left", "right", "missing_left", "value")}
    for _ in range(forest["max_depth"]):
        value = rows[np.arange(len(rows))[:, None], columns["feature"][trees, nodes]]
        go_left = np.where(np.isnan(value), columns["missing_left"][trees, nodes],
                           value <= columns["threshold"][trees, nodes])
        nodes = np.where(go_left, columns["left"][trees, nodes], columns["right"][trees, nodes])
    return torch.from_numpy(columns["value"][trees, nodes].sum(1) + forest["baseline"])


def stack_logit(stack, sequence, matched, scalar):
    logits = torch.stack((sequence.double(), matched.double(), scalar.double()), dim=1)
    z = (logits - stack["mean"]) / stack["scale"]
    beta = stack["coefficients"]
    return z @ beta[1:] + beta[0]


def stack_probability(stack, sequence, matched, scalar):
    return stack_logit(stack, sequence, matched, scalar).sigmoid()
