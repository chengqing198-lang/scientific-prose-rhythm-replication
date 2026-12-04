import torch
from torch import nn


class ProseShieldHardenedNet(nn.Module):
    def __init__(self, hardened=True):
        super().__init__()
        self.hardened = hardened
        self.branches = nn.ModuleList(nn.Conv1d(12, 4, k, padding=k//2) for k in (3,5,9,17,33))
        width = 20
        if hardened:
            self.blocks = nn.ModuleList(nn.Conv1d(width,width,3,padding=d,dilation=d) for d in (1,2,4,8))
            self.spectral = nn.Conv1d(12,8,3,padding=1)
            self.register_buffer("upper", torch.triu_indices(12,12))
            width += 230
        self.head = nn.Sequential(nn.Linear(width,32), nn.GELU(), nn.Linear(32,1))

    def forward(self, x, mask):
        valid = mask[:,None].to(x.dtype)
        n = valid.sum(-1, keepdim=True).clamp_min(1)
        x = x*valid
        h = torch.cat([layer(x).relu() for layer in self.branches], 1)*valid
        if self.hardened:
            for layer in self.blocks:
                h = (h + layer(h).relu())*valid
        features = [(h.sum(-1,keepdim=True)/n).squeeze(-1)]
        if self.hardened:
            centered = (x-x.sum(-1,keepdim=True)/n)*valid
            z = centered / ((centered.square().sum(-1,keepdim=True)/n)+1e-5).sqrt()
            cov = z @ z.transpose(1,2) / n
            lag = z[:,:,1:] @ z[:,:,:-1].transpose(1,2) / (n-1).clamp_min(1)
            power = torch.fft.rfft(centered.float()).abs().square()/n
            features += [cov[:,self.upper[0],self.upper[1]], lag.flatten(1),
                         self.spectral(power.log1p()).relu().mean(-1)]
        return self.head(torch.cat(features,1)).flatten()
