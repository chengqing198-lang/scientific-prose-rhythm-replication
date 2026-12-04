"""Residual dual-scale structural sequence classifier."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pool(x, mask):
    valid = mask[:, None]
    return torch.cat(((x * valid).sum(-1) / valid.sum(-1).clamp_min(1),
                      x.masked_fill(~valid, torch.finfo(x.dtype).min).amax(-1)), dim=1)


class MaskedBatchNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.register_buffer("running_mean", torch.zeros(width))
        self.register_buffer("running_var", torch.ones(width))

    def forward(self, x, mask):
        v = mask[:, None]
        values = x.float()
        if self.training:
            count = v.sum().clamp_min(1)
            mean = (values*v).sum((0, 2))/count
            var = ((values - mean[None, :, None]).square()*v).sum((0, 2))/count
            with torch.no_grad():
                self.running_mean.lerp_(mean.detach(), .1)
                self.running_var.lerp_(var.detach(), .1)
        else:
            mean, var = self.running_mean, self.running_var
        scale = self.weight * torch.rsqrt(var + 1e-5)
        return (((values - mean[None, :, None])*scale[None, :, None] + self.bias[None, :, None])*v).to(x.dtype)


class TCNBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.conv = nn.Conv1d(48, 48, 3, dilation=d, padding=d)
        self.norm = MaskedBatchNorm(48)
        self.dropout = nn.Dropout(.2)

    def forward(self, x, mask):
        return x + self.dropout(F.gelu(self.norm(self.conv(x), mask)))


FULL = "Full_TCN_BlockAttn_28ep"
ES = "Full_TCN_BlockAttn_InnerJournalES"
ABL1 = "Abl1_TCN_ChunkPool_NoAttn"
ABL2 = "Abl2_RawBlock_Attn_NoTCN"
ABL3 = "Abl3_TCN_BlockAttn_NoDelta"


def chunk_weights(mask, out=None):
    """Normalized overlap of sentence cells and equal-length bins on [0, N)."""
    mask = np.asarray(mask)
    n = mask.sum(1)
    steps = np.arange(mask.shape[1])
    if np.any(n == 0) or not np.array_equal(mask, steps[None, :] < n[:, None]):
        raise ValueError("Expected nonempty contiguous valid prefixes")
    if out is None:
        out = np.empty((len(n), 16, mask.shape[1]), np.float32)
    for length in np.unique(n):
        edges = np.arange(17)[:, None] * length / 16
        overlap = np.minimum(edges[1:], steps + 1) - np.maximum(edges[:-1], steps)
        out[n == length] = np.maximum(overlap, 0) * (16 / length)
    return out


def block_summary(tokens):
    return torch.cat((tokens.mean(1), tokens.amax(1)), dim=-1)


class TCN_BlockAttn(nn.Module):
    def __init__(self, variant=FULL):
        super().__init__()
        if variant not in (FULL, ES, ABL1, ABL2, ABL3, "Full_TCN_BlockAttn_DeLex"):
            raise ValueError(variant)
        self.fine = variant != ABL2
        self.delta = variant not in (ABL1, ABL3)
        self.attention = variant != ABL1
        if self.fine:
            self.projection = nn.Conv1d(12, 48, 1)
            self.blocks = nn.ModuleList(TCNBlock(d) for d in (1, 2, 4, 8, 16))
            self.beta_block = nn.Parameter(torch.full((96,), .25))
        self.chunk = nn.Sequential(nn.Linear(96 if self.fine else 24, 48), nn.LayerNorm(48), nn.GELU())
        if self.delta:
            self.cont = nn.Sequential(nn.Linear(97, 48), nn.LayerNorm(48), nn.GELU())
            self.gate_logit = nn.Parameter(torch.tensor(math.log(.2 / .8)))
            self.cont_proj = nn.Sequential(nn.LayerNorm(242), nn.Dropout(.25), nn.Linear(242, 32), nn.GELU())
            self.alpha_cont = nn.Parameter(torch.full((32,), .15))
        if self.attention:
            angles = torch.arange(16)[:, None] * torch.exp(-math.log(10000) * torch.arange(0, 48, 2) / 48)
            self.register_buffer("position", torch.stack((angles.sin(), angles.cos()), -1).flatten(1))
            layer = nn.TransformerEncoderLayer(48, 4, 96, .25, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.gamma = nn.Parameter(torch.full((48,), .15))
        dim = 96 * int(self.fine) + 96 + 32 * int(self.delta)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.25), nn.Linear(dim, 1))

    def sentence_states(self, x, mask):
        valid = mask[:, None]
        h = x.masked_fill(~valid, 0)
        if self.fine:
            h = self.projection(h) * valid
            for block in self.blocks:
                h = block(h, mask) * valid
        return h

    def block_representations(self, h, weights):
        """Pool sentence states into the 16 embeddings used to measure continuity."""
        states = h.transpose(1, 2)
        mean = torch.bmm(weights, states)
        variance = torch.bmm(weights, states.square()) - mean.square()
        dispersion = (variance.clamp_min(0) + 1e-6).sqrt()
        return self.chunk(torch.cat((mean, dispersion), -1))

    def forward(self, x, mask, weights):
        h = self.sentence_states(x, mask)
        summaries = [pool(h, mask)] if self.fine else []
        c = self.block_representations(h, weights)
        if self.delta:
            d1 = c.diff(dim=1)
            d2 = d1.diff(dim=1)
            cosine = F.cosine_similarity(c[:, 1:], c[:, :-1], dim=-1).unsqueeze(-1)
            continuity = torch.cat((block_summary(d1.abs()), block_summary(d2.abs()),
                                    block_summary(cosine), c[:, 0] - c[:, -1]), -1)
            transitions = F.pad(torch.cat((d1, cosine), -1), (0, 0, 1, 0))
            c = c + self.gate_logit.sigmoid() * self.cont(torch.cat((c, transitions), -1))
        if self.attention:
            c = c + self.gamma * self.encoder(c + self.position)
        blocks = block_summary(c)
        summaries.append(self.beta_block * blocks if self.fine else blocks)
        if self.delta:
            summaries.append(self.alpha_cont * self.cont_proj(continuity))
        return self.head(torch.cat(summaries, -1)).flatten()


@torch.no_grad()
def block_continuity_diagnostics(model, x, mask, weights):
    """Measure the 15 transitions before the continuity gate and positional attention."""
    if x.shape[0] != 1:
        raise ValueError("Continuity diagnostics take one document at a time")
    blocks = model.block_representations(model.sentence_states(x, mask), weights)
    blocks = blocks[0].float()
    cosine = F.cosine_similarity(blocks[1:], blocks[:-1], dim=-1).clamp(-1, 1)
    return {
        "delta_l1_15": blocks.diff(dim=0).abs().sum(-1).tolist(),
        "cosine_adj_15": cosine.tolist(),
        "min_cosine_transition_block": cosine.argmin().item() + 1,
    }
