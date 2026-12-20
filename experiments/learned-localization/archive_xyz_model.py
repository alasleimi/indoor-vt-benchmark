"""Direct Cartesian localization. Model inputs are only the VT sets and query ranges."""

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)

    def forward(self, query, context, valid):
        # valid marks keys. An empty AP contributes exactly zero.
        b, n, w = query.shape
        q = self.q(query).view(b, n, self.heads, -1).transpose(1, 2)
        k, v = self.kv(context).view(b, -1, 2, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        present = valid.any(-1, keepdim=True)
        allowed = valid | ~present
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed[:, None, None, :])
        return self.out(x.transpose(1, 2).reshape(b, n, w)) * present.unsqueeze(-1)


def feedforward(w):
    return nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))


class Block(nn.Module):
    def __init__(self, w, heads):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(w) for _ in range(4))
        self.vself, self.pself, self.vp, self.pv = [Attention(w, heads) for _ in range(4)]
        self.vff, self.pff = feedforward(w), feedforward(w)

    def forward(self, v, p, vm, pm):
        b, a, n, w = v.shape
        # Every VT is in the same frame. Only peaks of the same AP can correspond.
        u = self.norms[0](v.flatten(1, 2))
        v = v + self.vself(u, u, vm.flatten(1)).reshape_as(v)
        z = self.norms[1](p)
        p = p + self.pself(z, z, pm)
        u = self.norms[2](v.flatten(0, 1))
        z = self.norms[3](p)
        v = v + self.vp(u, z, pm).view(b, a, n, w)
        p = p + self.pv(z, u, vm.flatten(0, 1))
        return v + self.vff(v), p + self.pff(p)


class DirectXYZ(nn.Module):
    def __init__(self, width=64, heads=4, depth=3, *, directions=True):
        super().__init__()
        self.directions = directions
        self.vt = nn.Sequential(
            nn.Linear(6 if directions else 3, width), nn.GELU(), nn.Linear(width, width)
        )
        self.peak = nn.Sequential(nn.Linear(1, width), nn.GELU(), nn.Linear(width, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.vote = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1, bias=False))
        self.head = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, 3))

    def forward(self, xyz, vm, ranges, pm):
        # xyz [batch, AP, VT, 3], ranges [batch, AP, peak]. No start position.
        xyz = xyz.masked_fill(~vm.unsqueeze(-1), 0)
        v = self.vt(torch.cat([xyz, F.normalize(xyz, dim=-1)], -1) if self.directions else xyz)
        p = self.peak(ranges.masked_fill(~pm, 0).flatten(0, 1).unsqueeze(-1))
        pm = pm.flatten(0, 1)
        for block in self.blocks:
            v, p = block(v, p, vm, pm)
        # Pool both streams. No token indices or AP-specific learned embeddings.
        tokens = torch.cat([v.flatten(1, 2), p.reshape(len(v), -1, p.shape[-1])], 1)
        valid = torch.cat([vm.flatten(1), pm.reshape(len(v), -1)], dim=1)
        weights = self.vote(tokens).squeeze(-1).masked_fill(~valid, -torch.inf).softmax(-1)
        return self.head((tokens * weights.unsqueeze(-1)).sum(1))
