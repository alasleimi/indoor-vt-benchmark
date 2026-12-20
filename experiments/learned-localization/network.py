"""Range-set network with learned attention geometry and no prescribed range score."""

import torch
from torch import nn
from torch.nn import functional as F
import math
from matcher import transport, edge_objective


def mlp(n, w, out):
    return nn.Sequential(nn.Linear(n, w), nn.SiLU(), nn.Linear(w, out))


def avg(x, m):
    return (x * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)


class WindowComparison(nn.Module):
    """Learn a symmetric comparison of the six neighboring peaks used by the token encoder."""

    def __init__(self, width, gap_scale):
        super().__init__()
        self.register_buffer("offsets", torch.tensor([-3, -2, -1, 1, 2, 3]))
        self.log_gap_scale = nn.Parameter(torch.tensor(math.log(float(gap_scale))))
        self.compare = mlp(18, width // 2, 8)
        nn.init.zeros_(self.compare[-1].weight)
        nn.init.zeros_(self.compare[-1].bias)

    def neighborhoods(self, ranges, mask):
        order = ranges.masked_fill(~mask, float("inf")).argsort(dim=1, stable=True)
        sorted_ranges = ranges.gather(1, order)
        rank = torch.arange(ranges.shape[1], device=ranges.device)
        neighbor = rank[:, None] + self.offsets
        count = mask.sum(1)[:, None, None]
        valid = (rank[None, :, None] < count) & (neighbor >= 0) & (neighbor < count)
        other = sorted_ranges[:, neighbor.clamp(0, ranges.shape[1] - 1)]
        spacing = torch.log1p((other - sorted_ranges[:, :, None]).abs() / self.log_gap_scale.exp())
        inverse = order.argsort(1)[:, :, None].expand_as(spacing)
        return (spacing * valid).gather(1, inverse), valid.gather(1, inverse)

    def forward(self, a, b, ma, mb):
        left, lv = self.neighborhoods(a, ma)
        right, rv = self.neighborhoods(b, mb)
        left, right = left[:, :, None], right[:, None, :]
        lv, rv = lv[:, :, None], rv[:, None, :]
        both = lv & rv
        comparison = torch.cat(
            (
                (left - right).abs() * both,
                (left + right) * 0.5,
                lv.to(left.dtype) + rv.to(right.dtype),
            ),
            -1,
        )
        return self.compare(comparison)


class StageNet(nn.Module):
    def __init__(self, mode, width, depth, scale, activation="SiLU"):
        ap_attention = mode == "map-ap-attention"
        if ap_attention:
            mode = "map"
        separate_pools = mode == "map-multi-pool"
        if separate_pools:
            mode = "map"
        map_temperature = mode in ("map-temperature-matches", "map-scalar-temperature-matches")
        scalar_temperature = mode == "map-scalar-temperature-matches"
        pair_readout = {
            "map-transport-readout": "transport",
            "map-uniform-readout": "uniform",
            "map-temperature-matches": "transport",
            "map-scalar-temperature-matches": "transport",
        }.get(mode)
        if pair_readout:
            mode = "map"
        paired_windows = mode == "recon-window"
        if paired_windows:
            mode = "recon"
        distance_gated = mode == "recon-distance-gate"
        if distance_gated:
            mode = "recon"
        context_only = mode == "recon-context-only"
        if context_only:
            mode = "recon"
        local_edge = mode == "recon-peak-context-edge"
        contextual_edge = mode == "recon-contextual-edge" or local_edge
        if contextual_edge:
            mode = "recon"
        angular = mode == "lea-angular"
        if angular:
            mode = "lea"
        displacement_message = mode == "lea-match-displacement"
        if displacement_message:
            mode = "lea"
        super().__init__()
        self.mode = mode
        self.w = width
        self.scale = scale
        self.register_buffer("scales", torch.tensor([0.01, 0.1, 1.0]))
        self.token = mlp(9, width, width)
        self.direction = mlp(4, width, width) if mode == "lea" else None
        self.relative = mlp(9 if mode == "recon" else 5, width // 2, 8)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                nn.ModuleDict(
                    dict(
                        norm=nn.LayerNorm(width),
                        selfatt=nn.MultiheadAttention(width, 4, batch_first=True),
                        cross_norm=nn.LayerNorm(width),
                        q=nn.Linear(width, width),
                        k=nn.Linear(width, width),
                        value=nn.Linear(width, width),
                        mix=nn.Linear(width + 8, width),
                        ff=nn.Sequential(
                            nn.LayerNorm(width),
                            nn.Linear(width, 2 * width),
                            nn.SiLU(),
                            nn.Linear(2 * width, width),
                        ),
                    )
                )
            )
        self.proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.edge = mlp(8, width // 2, 1)
        self.bin = nn.Parameter(torch.zeros(()))
        if context_only:
            self.edge = None
        if mode == "map":
            self.pool = mlp(width + 8, width, width)
            self.pool_weight = nn.Linear(width, 1)
            self.fuse = mlp(4 * width + 2, width, width)
            self.head = mlp(2 * width, width, 1)
        if activation == "GELU":
            for module in self.modules():
                for name, child in module.named_children():
                    if isinstance(child, nn.SiLU):
                        setattr(module, name, nn.GELU())
        elif activation != "SiLU":
            raise ValueError(activation)
        self.window_context = None
        if paired_windows:
            self.enable_window_context(scale)
        if distance_gated:
            self.enable_distance_gate(1.0)
        if angular:
            self.enable_bearing_attention()
        if displacement_message:
            self.enable_displacement_message()
        if separate_pools:
            self.enable_separate_pools()
        if pair_readout:
            self.enable_pair_readout(pair_readout)
        if map_temperature:
            self.enable_map_temperature(scalar_temperature)
        if contextual_edge:
            self.enable_edge_context()
        if local_edge:
            self.enable_peak_edge_context()
        self.ap_attention = None
        if ap_attention:
            self.ap_norm = nn.LayerNorm(width)
            self.ap_attention = nn.MultiheadAttention(width, 4, batch_first=True)
            nn.init.zeros_(self.ap_attention.out_proj.weight)
            nn.init.zeros_(self.ap_attention.out_proj.bias)

    def enable_window_context(self, gap_scale):
        if self.mode != "recon" or self.window_context is not None or gap_scale <= 0:
            raise ValueError(
                "Paired peak windows require a reconstruction matcher and a positive spacing"
            )
        self.window_context = WindowComparison(self.w, gap_scale).to(self.bin)

    def enable_distance_gate(self, reference_m):
        if self.mode != "recon" or reference_m <= 0 or hasattr(self, "receiver_distance_reference"):
            raise ValueError(
                "A positive receiver separation is required for distance-gated attention"
            )
        self.register_buffer("receiver_distance_reference", self.bin.new_tensor(reference_m))
        for layer in self.blocks:
            gate = nn.Linear(1, self.w, bias=False).to(self.bin)
            nn.init.zeros_(gate.weight)
            layer["distance_gate"] = gate

    def enable_edge_context(self):
        if self.mode != "recon" or self.edge is None or hasattr(self, "edge_context"):
            raise ValueError(
                "Edge context requires a reconstruction matcher with a direct edge head"
            )
        self.edge_context = nn.Linear(self.w, self.edge[0].out_features, bias=False).to(self.bin)
        nn.init.zeros_(self.edge_context.weight)

    def enable_peak_edge_context(self):
        if not hasattr(self, "edge_context") or hasattr(self, "peak_edge_context"):
            raise ValueError("Peak-specific range curves require an existing fingerprint context")
        self.peak_edge_context = nn.Linear(self.w, self.edge[0].out_features, bias=False).to(
            self.bin
        )
        nn.init.zeros_(self.peak_edge_context.weight)

    def edge_logit(self, relative, x, y, ma, mb):
        if not hasattr(self, "edge_context"):
            return self.edge(relative).squeeze(-1)
        x = F.layer_norm(x, (self.w,))
        y = F.layer_norm(y, (self.w,))
        left = avg(x, ma)
        right = avg(y, mb)
        shift = self.edge_context((left + right) * 0.5)
        hidden = self.edge[0](relative) + shift[:, None, None, :]
        if hasattr(self, "peak_edge_context"):
            a = self.peak_edge_context(x - left[:, None])
            b = self.peak_edge_context(y - right[:, None])
            hidden = hidden + 0.5 * (a[:, :, None] + b[:, None, :])
        return self.edge[2](self.edge[1](hidden)).squeeze(-1)

    def query_scale(self, layer, sep):
        # A separation shared by all peaks changes the bilinear query/key comparison.
        # At the training median, this is exactly ordinary dot-product attention.
        relative = (sep / self.receiver_distance_reference).log()[:, None]
        channels = 1 + layer["distance_gate"](relative).tanh()
        return channels.reshape(len(sep), 4, 1, self.w // 4)

    def enable_bearing_attention(self):
        if self.mode != "lea" or hasattr(self, "bearing_slopes"):
            raise ValueError("Pairwise VT angles require a SMART-LEA matcher")
        self.bearing_slopes = nn.ParameterList(
            nn.Parameter(self.bin.new_zeros(4)) for layer in self.blocks
        )

    def enable_displacement_message(self):
        if self.mode != "lea" or len(self.blocks) < 2 or hasattr(self, "displacement_message"):
            raise ValueError("A cross-VT displacement message requires two SMART-LEA blocks")
        self.displacement_message = nn.Linear(1, self.w, bias=False).to(self.bin)
        nn.init.zeros_(self.displacement_message.weight)

    @staticmethod
    def matched_motion(logp, gap, ma, mb, u):
        mass = logp[:, :-1, :-1].exp() * ma[:, :, None] * mb[:, None, :]
        signed_per_vt = (mass * gap).sum(1)
        return (signed_per_vt[:, :, None] * u).sum(1) / mass.sum((1, 2)).clamp_min(1e-8)[:, None]

    def enable_separate_pools(self):
        if self.mode != "map" or self.pool_weight.out_features != 1:
            raise ValueError("Multiple pooling heads require the single-pool MAP encoder")
        previous = self.pool_weight
        self.pool_weight = nn.Linear(self.w, 4).to(self.bin)
        with torch.no_grad():
            self.pool_weight.weight.copy_(previous.weight.expand_as(self.pool_weight.weight))
            self.pool_weight.bias.copy_(previous.bias.expand_as(self.pool_weight.bias))

    def combine_peak_tokens(self, v, mask):
        logits = self.pool_weight(v)
        heads = logits.shape[-1]
        if heads == 1:
            weights = logits.squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
            weighted = (v * weights[:, :, None]).sum(1)
        else:
            weights = logits.masked_fill(~mask[:, :, None], -1e4).softmax(1)
            split = v.reshape(*v.shape[:2], heads, self.w // heads)
            weighted = (split * weights[:, :, :, None]).sum(1).reshape(len(v), self.w)
        return torch.cat((avg(v, mask), weighted), -1)

    def enable_pair_readout(self, weighting):
        if (
            self.mode != "map"
            or weighting not in ("transport", "uniform")
            or hasattr(self, "pair_readout")
        ):
            raise ValueError("Pair evidence requires a MAP distance model")
        self.pair_weighting = weighting
        self.pair_readout = nn.Linear(12, self.w, bias=False).to(self.bin)
        nn.init.zeros_(self.pair_readout.weight)

    def enable_map_temperature(self, scalar=False):
        if self.mode != "map" or hasattr(self, "map_temperature"):
            raise ValueError("The pair-dependent temperature is for the MAP matcher")
        self.map_temperature = nn.Linear(1 if scalar else self.w, 1, bias=not scalar).to(self.bin)
        nn.init.zeros_(self.map_temperature.weight)
        if self.map_temperature.bias is not None:
            nn.init.zeros_(self.map_temperature.bias)

    def inverse_temperature(self, embedding):
        if self.map_temperature.in_features == 1:
            return (F.softplus(self.map_temperature.weight.flatten()) / math.log(2)).expand(
                len(embedding)
            )
        return F.softplus(
            self.map_temperature(F.layer_norm(embedding, (self.w,))).squeeze(1)
        ) / math.log(2)

    def correspondence(self, x, y, relative, ma, mb, embedding=None):
        logits = (self.proj(x) @ self.proj(y).transpose(1, 2)) / math.sqrt(self.w)
        if self.edge is not None:
            logits = logits + self.edge_logit(relative, x, y, ma, mb)
        if hasattr(self, "map_temperature"):
            inv = self.inverse_temperature(embedding)
            logits = self.bin + (logits - self.bin) * inv[:, None, None]
        return transport(logits, ma, mb, self.bin)

    def pair_features(self, relative, gap, ma, mb, logp, weighting):
        valid = ma[:, :, None] & mb[:, None, :]
        mass = logp[:, :-1, :-1].exp() * valid
        total = mass.sum((1, 2))
        weight = mass if weighting == "transport" else valid.to(gap)
        weight = weight / weight.sum((1, 2), keepdim=True).clamp_min(1e-8)
        delta = gap.abs() / self.scale
        mean = (weight[:, :, :, None] * relative).sum((1, 2))
        # Both controls receive identical coverage information. Only the averaging weights differ.
        return torch.cat(
            (
                mean,
                torch.stack(
                    (
                        (weight * delta).sum((1, 2)),
                        (weight * delta.square()).sum((1, 2)),
                        total / ma.sum(1).clamp_min(1),
                        total / mb.sum(1).clamp_min(1),
                    ),
                    dim=1,
                ),
            ),
            dim=1,
        )

    def source_attention(self, layer, index, token, mask, bearing_cosines):
        if bearing_cosines is None:
            return layer["selfatt"](
                token, token, token, key_padding_mask=~mask, need_weights=False
            )[0]
        bias = self.bearing_slopes[index][None, :, None, None] * bearing_cosines[:, None]
        bias = bias.masked_fill(~mask[:, None, None, :], float("-inf")).flatten(0, 1)
        return layer["selfatt"](token, token, token, attn_mask=bias, need_weights=False)[0]

    def tokens(self, r, m):
        # Local geometry of each range set; reconstruct input order after sorting.
        idx = r.masked_fill(~m, float("inf")).argsort(dim=1, stable=True)
        s = r.gather(1, idx)
        rank = torch.arange(s.shape[1], device=s.device)[None].expand_as(s)
        last = (m.sum(1, keepdim=True) - 1).clamp_min(0)
        features = [
            s / self.scale,
            rank / last.clamp_min(1),
            m.sum(1, keepdim=True).log1p().expand_as(s),
        ]
        for offset in (-3, -2, -1, 1, 2, 3):
            loc = (rank + offset).clamp_min(0).minimum(last)
            features.append(torch.asinh((s.gather(1, loc) - s) / self.scale))
        out = self.token(torch.stack(features, -1))
        return out.gather(1, idx.argsort(1)[:, :, None].expand_as(out)) * m[:, :, None]

    def relative_features(self, a, b, sep):
        dif = (a[:, :, None] - b[:, None, :]).abs()
        scale = self.scales.to(dif)
        vals = [
            torch.log1p(dif[..., None] / scale),
            dif[..., None] / self.scale,
            ((a[:, :, None] + b[:, None, :]) / (2 * self.scale))[..., None],
        ]
        if self.mode == "recon":
            sep = sep[:, None, None].expand_as(dif)
            vals.extend(
                [
                    torch.log1p(sep[..., None] / scale),
                    torch.asinh((dif - sep) / self.scale)[..., None],
                ]
            )
        return self.relative(torch.cat(vals, -1))

    def attend(self, layer, x, y, y_mask, relative, gap, query_scale=None):
        def split(z):
            return z.reshape(z.shape[0], z.shape[1], 4, -1).transpose(1, 2)

        q, k = split(layer["q"](x)), split(layer["k"](y))
        if query_scale is not None:
            q = q * query_scale
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.w // 4) + relative[..., :4].permute(
            0, 3, 1, 2
        )
        weights = logits.masked_fill(~y_mask[:, None, None, :], -1e4).softmax(-1)
        v = (weights @ split(layer["value"](y))).transpose(1, 2).reshape_as(x)
        signed = (weights * gap[:, None]).sum(-1).transpose(1, 2)
        absolute = (weights * gap[:, None].abs()).sum(-1).transpose(1, 2)
        stats = torch.cat((signed, absolute), -1)
        return layer["mix"](torch.cat([v, stats], -1)), stats

    def forward(
        self,
        a,
        b,
        ma,
        mb,
        sep=None,
        u=None,
        *,
        return_matches=False,
        return_vt_tokens=False,
        return_match_context=False,
        return_pair_features=False,
        return_match_inputs=False,
        return_stage_matches=False,
    ):
        x = self.tokens(a, ma)
        y = self.tokens(b, mb)
        if self.mode == "lea":
            # Describe each VT bearing relative to four range-conditioned vector moments.
            # These features are invariant to a simultaneous rotation of all bearings.
            scaled = b / self.scale
            phi = (
                torch.stack((torch.ones_like(b), scaled, scaled.sin(), scaled.cos()), -1)
                * mb[:, :, None]
            )
            moment = (phi.transpose(1, 2) @ u) / mb.sum(1)[:, None, None].clamp_min(1)
            y = y + self.direction(u @ moment.transpose(1, 2))
        rel = self.relative_features(a, b, sep)
        if self.window_context is not None:
            rel = rel + self.window_context(a, b, ma, mb)
        gap = a[:, :, None] - b[:, None, :]
        bearing_cosines = u @ u.transpose(1, 2) if hasattr(self, "bearing_slopes") else None
        for index, layer in enumerate(self.blocks):
            nx = layer["norm"](x)
            ny = layer["norm"](y)
            x = x + layer["selfatt"](nx, nx, nx, key_padding_mask=~ma, need_weights=False)[0]
            y = y + self.source_attention(layer, index, ny, mb, bearing_cosines)
            nx = layer["cross_norm"](x)
            ny = layer["cross_norm"](y)
            query_scale = self.query_scale(layer, sep) if "distance_gate" in layer else None
            dx, sx = self.attend(layer, nx, ny, mb, rel, gap, query_scale)
            dy, sy = self.attend(
                layer, ny, nx, ma, rel.transpose(1, 2), -gap.transpose(1, 2), query_scale
            )
            x = x + dx
            y = y + dy
            x = x + layer["ff"](x)
            y = y + layer["ff"](y)
            if index == 0 and (return_stage_matches or hasattr(self, "displacement_message")):
                if self.mode != "lea" or len(self.blocks) < 2:
                    raise ValueError("Intermediate correspondences require two SMART-LEA blocks")
                intermediate = self.correspondence(x, y, rel, ma, mb)
                if hasattr(self, "displacement_message"):
                    motion = self.matched_motion(intermediate, gap, ma, mb, u)
                    radial = (u * motion[:, None, :]).sum(2, keepdim=True)
                    y = y + self.displacement_message(radial) * mb[:, :, None]
        if return_vt_tokens:
            if self.mode != "lea":
                raise ValueError("VT tokens require ranges and bearings")
            return torch.cat((y, sy), -1)
        if self.mode == "map":

            def pooled(z, s, m):
                v = self.pool(torch.cat([z, s], -1))
                return self.combine_peak_tokens(v, m)

            embedding = self.fuse(
                torch.cat(
                    [
                        pooled(x, sx, ma),
                        pooled(y, sy, mb),
                        ma.sum(1, keepdim=True).log1p(),
                        mb.sum(1, keepdim=True).log1p(),
                    ],
                    -1,
                )
            )
            if return_match_inputs:
                return embedding, x, y, rel
            if not (return_matches or return_pair_features or hasattr(self, "pair_readout")):
                return embedding
        matches = self.correspondence(x, y, rel, ma, mb, embedding if self.mode == "map" else None)
        if return_stage_matches:
            return intermediate, matches
        if return_pair_features:
            if self.mode != "map":
                raise ValueError("The pair readout is specific to MAP")
            return (
                embedding,
                self.pair_features(rel, gap, ma, mb, matches, "transport"),
                self.pair_features(rel, gap, ma, mb, matches, "uniform"),
            )
        if hasattr(self, "pair_readout"):
            evidence = self.pair_features(rel, gap, ma, mb, matches, self.pair_weighting)
            embedding = embedding + self.pair_readout(evidence)
            return (embedding, matches) if return_matches else embedding
        if return_match_context:
            if self.mode != "lea":
                raise ValueError("SMART-LEA match context needs source directions")
            return matches, avg(torch.cat((y, sy), -1), mb)
        return (embedding, matches) if self.mode == "map" else matches

    def distance_features(self, z):
        if self.ap_attention is not None:
            shape = z.shape
            items = z.reshape(-1, 2, self.w)
            normalized = self.ap_norm(items)
            delta, _ = self.ap_attention(normalized, normalized, normalized, need_weights=False)
            z = (items + delta).reshape(shape)
        one, two = z.unbind(-2)
        return torch.cat([(one + two) * 0.5, (one - two).abs()], -1)

    def distance(self, z):
        return F.softplus(self.head(self.distance_features(z)).squeeze(-1))

    def episode(self, d):
        n, k, ap, peaks = d["b"].shape
        a = d["a"][:, None].expand(-1, k, -1, -1).reshape(n * k * ap, -1)
        ma = d["ma"][:, None].expand(-1, k, -1, -1).reshape_as(a)
        z = self(a, d["b"].reshape(n * k * ap, peaks), ma, d["mb"].reshape(n * k * ap, peaks))
        return self.distance(z.reshape(n, k, ap, -1))


def loss(model, d):
    if model.mode == "map":
        pred = model.episode(d)
        truth = (d["ref_xyz"] - d["xyz"][:, None]).norm(dim=-1)
        reg = F.smooth_l1_loss(pred.clamp_min(1e-6).log(), truth.clamp_min(1e-6).log())
        # Differentiable inverse-cube interpolation uses the same fixed seven neighbors as deployment.
        val, idx = pred.topk(7, largest=False)
        coord = d["ref_xyz"].gather(1, idx[:, :, None].expand(-1, -1, 3))
        w = (-3 * val.clamp_min(1e-6).log()).softmax(1)
        loc = ((w[:, :, None] * coord).sum(1) - d["xyz"]).norm(dim=-1)
        return reg + loc.mean() / model.scale
    logp = model(d["a"], d["b"], d["ma"], d["mb"], d.get("sep"), d.get("u"))
    return edge_objective(logp, d["ma"], d["mb"], d["ya"], d["yb"])
