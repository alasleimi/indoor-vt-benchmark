"""Controlled changes to the archive bearing updater, with variable set sizes."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from bearing_training import BearingCorrection
from network import mlp
from train_recurrent_archive import expand


@dataclass(frozen=True)
class Config:
    width: int = 24
    heads: int = 4
    depth: int = 1
    steps: int = 5
    solver: str = "radial"
    signed: bool = False
    null: bool = False
    angular: bool = False
    lr: float = 0.0002
    warmup: int = 0


ARMS = {
    "control": Config(),
    "width48": Config(width=48),
    "width64": Config(width=64),
    "gauss-newton": Config(solver="gn"),
    "two-heads": Config(heads=2),
    "width96": Config(width=96),
    "signed-null": Config(signed=True, null=True),
    "angular": Config(angular=True),
    "depth2": Config(depth=2),
    "depth3": Config(depth=3),
    "ten-steps": Config(steps=10),
    "depth2-three-steps": Config(depth=2, steps=3),
    "lr-3e-4": Config(lr=0.0003),
    "lr-1e-3": Config(lr=0.001),
    "lr-1e-3-warmup": Config(lr=0.001, warmup=288),
    "signed-only": Config(signed=True),
    "null-only": Config(null=True),
    "weighted-radial": Config(solver="weighted-radial"),
}
SCALE = 3.8375434172819975


TRANSFER_SOLVERS = {
    "transfer-weighted-radial",
    "transfer-sparse-radial",
    "transfer-entmax15-radial",
}


def masked_sparsemax(logits, valid):
    """Project each row of valid logits onto the simplex, with zero padding."""
    masked = logits.masked_fill(~valid, -torch.inf)
    largest = masked.amax(1, keepdim=True)
    centered = masked - torch.where(valid.any(1, keepdim=True), largest, 0.0)
    ranked = centered.sort(dim=1, descending=True).values
    ranks = torch.arange(1, ranked.shape[1] + 1, device=logits.device, dtype=logits.dtype)
    excess = ranked.masked_fill(ranked.isneginf(), 0.0).cumsum(1) - 1.0
    support = (ranked > excess / ranks).sum(1, keepdim=True).clamp_min(1)
    threshold = excess.gather(1, support - 1) / support
    return (centered - threshold).clamp_min(0.0)


class MaskedEntmax15(torch.autograd.Function):
    """Exact 1.5-entmax over valid columns of each row (Peters et al., 2019)."""

    @staticmethod
    def forward(ctx, logits, valid):
        masked = logits.masked_fill(~valid, -torch.inf)
        maximum = torch.where(valid.any(1, keepdim=True), masked.amax(1, keepdim=True), 0.0)
        # After centering and halving, scores at or below -1 have zero weight.
        scores = ((masked - maximum) * 0.5).clamp_min(-1.0)
        ranked = scores.sort(dim=1, descending=True).values
        k = torch.arange(1, ranked.shape[1] + 1, device=logits.device, dtype=logits.dtype)
        mean = ranked.cumsum(1) / k
        variance = (ranked.square().cumsum(1) / k - mean.square()).clamp_min(0.0)
        thresholds = mean - (k.reciprocal() - variance).clamp_min(0.0).sqrt()
        size = ((ranked > -1.0) & (ranked > thresholds)).sum(1, keepdim=True).clamp_min(1)
        threshold = thresholds.gather(1, size - 1)
        root = (scores - threshold).clamp_min(0.0).masked_fill(~valid, 0.0)
        ctx.save_for_backward(root)
        return root.square()

    @staticmethod
    def backward(ctx, grad):
        (root,) = ctx.saved_tensors
        mass = root.sum(1, keepdim=True)
        mean_grad = (grad * root).sum(1, keepdim=True) / torch.where(mass > 0, mass, 1.0)
        return root * (grad - mean_grad), None


class Updater(BearingCorrection):
    def __init__(self, cfg):
        super().__init__(cfg.width, cfg.depth, SCALE)
        self.cfg = cfg
        h, w = cfg.heads, cfg.width
        assert w % h == 0 and cfg.depth >= 1
        if h != 4:
            for layer in self.encoder.blocks:
                layer["selfatt"] = nn.MultiheadAttention(w, h, batch_first=True)
                layer["mix"] = nn.Linear(w + 2 * h, w)
        if cfg.signed or h != 4:
            self.encoder.relative = mlp(5 + int(cfg.signed), w // 2, 2 * h)
        if cfg.angular:
            self.encoder.bearing_slopes = nn.ParameterList(
                nn.Parameter(torch.zeros(h)) for _ in self.encoder.blocks
            )
        if cfg.null:
            # The null entry has its own key and value in each head, with zero
            # measured residual. It is not a synthetic zero-range observation.
            self.null_key = nn.Parameter(torch.zeros(cfg.depth, h, w // h))
            self.null_value = nn.Parameter(torch.zeros(cfg.depth, h, w // h))
        if h != 4 or cfg.solver in {"weighted-radial", "gn"}:
            outputs = 2 if cfg.solver in {"weighted-radial", "gn"} else 1
            self.radial = nn.Sequential(
                nn.LayerNorm(w + 2 * h), nn.Linear(w + 2 * h, w), nn.SiLU(), nn.Linear(w, outputs)
            )
            nn.init.zeros_(self.radial[-1].weight)
            nn.init.zeros_(self.radial[-1].bias)
        if cfg.solver in TRANSFER_SOLVERS:
            # Separate parameters keep the inherited AdamW moments of the residual head intact.
            self.confidence = nn.Linear(w, 1)
            nn.init.zeros_(self.confidence.weight)
            nn.init.zeros_(self.confidence.bias)
        if cfg.solver in {"gn", "gn-uniform"}:
            # Dimensionless damping of the weighted mean uu^T; isotropic geometry
            # has diagonal 1/3. Optimize it jointly with the network.
            self.raw_damping = nn.Parameter(torch.tensor(math.log(math.expm1(1 / 3))))

    def relative(self, a, b):
        if not self.cfg.signed:
            return self.encoder.relative_features(a, b, None)
        e = b[:, None, :] - a[:, :, None]
        d = e.abs()
        s = self.encoder.scale
        features = torch.cat(
            (
                torch.log1p(d[..., None] / self.encoder.scales),
                d[..., None] / s,
                ((a[:, :, None] + b[:, None, :]) / (2 * s))[..., None],
                torch.asinh(e / s)[..., None],
            ),
            dim=-1,
        )
        return self.encoder.relative(features)

    def cross(self, layer, x, y, mask, rel, gap, block, with_null):
        h = self.cfg.heads

        def heads(z):
            return z.reshape(z.shape[0], z.shape[1], h, -1).transpose(1, 2)

        q, k, v = heads(layer["q"](x)), heads(layer["k"](y)), heads(layer["value"](y))
        scale = math.sqrt(q.shape[-1])
        logits = (q @ k.transpose(-1, -2)) / scale + rel[..., :h].permute(0, 3, 1, 2)
        logits = logits.masked_fill(~mask[:, None, None, :], -1e4)
        if with_null:
            null_logit = (q * self.null_key[block][None, :, None, :]).sum(-1, keepdim=True) / scale
            p = torch.cat((logits, null_logit), -1).softmax(-1)
            observer = getattr(self, "null_observer", None)
            if observer is not None:
                observer(p[..., -1])
            real = p[..., :-1]
            value = real @ v + p[..., -1:] * self.null_value[block][None, :, None, :]
        else:
            real = logits.softmax(-1)
            value = real @ v
        signed = (real * gap[:, None]).sum(-1).transpose(1, 2)
        absolute = (real * gap.abs()[:, None]).sum(-1).transpose(1, 2)
        stats = torch.cat((signed, absolute), -1)
        return layer["mix"](torch.cat((value.transpose(1, 2).reshape_as(x), stats), -1)), stats

    def query_once(self, a, ma):
        layer = self.encoder.blocks[0]
        q = self.encoder.tokens(a, ma)
        norm = layer["norm"](q)
        q = q + layer["selfatt"](norm, norm, norm, key_padding_mask=~ma, need_weights=False)[0]
        return q, layer["cross_norm"](q)

    def move(self, x, fixed, cache):
        a, ma, points, mb, keep = fixed
        vectors = (x[:, None, None] - points).flatten(0, 1)
        r = vectors.norm(dim=-1)
        u = vectors / r.clamp_min(1e-8)[:, :, None]
        z = r / self.encoder.scale
        phi = torch.stack((torch.ones_like(z), z, z.sin(), z.cos()), -1) * mb[:, :, None]
        moment = (phi.transpose(1, 2) @ u) / mb.sum(1)[:, None, None].clamp_min(1)
        vt = self.encoder.tokens(r, mb) + self.encoder.direction(u @ moment.transpose(1, 2))
        rel = self.relative(a, r)
        gap = r[:, :, None] - a[:, None, :]
        angle = u @ u.transpose(1, 2) if self.cfg.angular else None
        q, nq = cache
        for i, layer in enumerate(self.encoder.blocks):
            if i:
                norm = layer["norm"](q)
                q = (
                    q
                    + layer["selfatt"](norm, norm, norm, key_padding_mask=~ma, need_weights=False)[
                        0
                    ]
                )
                nq = layer["cross_norm"](q)
            vt = vt + self.encoder.source_attention(layer, i, layer["norm"](vt), mb, angle)
            nv = layer["cross_norm"](vt)
            dy, stats = self.cross(layer, nv, nq, ma, rel.transpose(1, 2), gap, i, self.cfg.null)
            if i + 1 < self.cfg.depth:
                dx, _ = self.cross(layer, nq, nv, mb, rel, -gap.transpose(1, 2), i, False)
                q = q + dx
                q = q + layer["ff"](q)
            vt = vt + dy
            vt = vt + layer["ff"](vt)
        head_input = torch.cat((vt, stats), -1)
        if self.cfg.solver in TRANSFER_SOLVERS:
            features = self.radial[0](head_input)
            features = self.radial[2](self.radial[1](features))
            out = self.radial[3](features)
            logits = self.confidence(features).reshape(len(x), -1)
            valid = keep.reshape(len(x), -1)
            if self.cfg.solver == "transfer-sparse-radial":
                w = masked_sparsemax(logits, valid)
            elif self.cfg.solver == "transfer-entmax15-radial":
                w = MaskedEntmax15.apply(logits, valid)
            else:
                weight = valid * logits.sigmoid()
                w = weight / weight.sum(1, keepdim=True).clamp_min(1e-8)
        else:
            out = self.radial(head_input)
            weight = (
                keep.to(r)
                if self.cfg.solver in {"radial", "gn-uniform"}
                else keep * out[:, :, 1].sigmoid()
            )
            weight = weight.reshape(len(x), -1)
            w = weight / weight.sum(1, keepdim=True).clamp_min(1e-8)
        jac = u.reshape(len(x), -1, 3)
        e = (self.encoder.scale * out[:, :, 0]).reshape(len(x), -1)
        jt = jac.transpose(1, 2) * w[:, None]
        rhs = jt @ e[:, :, None]
        return self.solve_displacement(rhs, jt, jac)

    def solve_displacement(self, rhs, jt, jac):
        if self.cfg.solver in {"gn", "gn-uniform"}:
            h = jt @ jac + F.softplus(self.raw_damping) * torch.eye(
                3, device=rhs.device, dtype=rhs.dtype
            )
            rhs = torch.linalg.solve_ex(h, rhs)[0]
        return rhs[:, :, 0]

    def trace(self, batch, steps=None, rotation=None):
        x, y, fixed = expand(batch, rotation)
        cache = self.query_once(*fixed[:2])
        positions = [x]
        errors = [(x - y).norm(dim=1)]
        for _ in range(steps or self.cfg.steps):
            x = x + self.move(x, fixed, cache)
            errors.append((x - y).norm(dim=1))
            positions.append(x)
        e = torch.stack(errors).reshape(len(errors), 2, 2, -1)
        return e, e[1:] + (e[1:] - e[:-1]).relu(), positions

    def ordinary_step_error(self, batch, rotation=None):
        x, y, (a, ma, v, mb, keep) = expand(batch, rotation)
        n = len(batch[0])
        ids = torch.cat(
            (torch.arange(n, device=x.device), torch.arange(2 * n, 3 * n, device=x.device))
        )
        apids = (2 * ids[:, None] + torch.arange(2, device=x.device)).flatten()
        fixed = (a[apids], ma[apids], v[ids], mb[apids], keep[apids])
        dx = self.move(x[ids], fixed, self.query_once(*fixed[:2]))
        return (x[ids] + dx - y[ids]).norm(dim=-1)
