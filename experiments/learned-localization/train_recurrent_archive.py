"""Recurrent conservative localization on archived R1/R2/L only."""

from functools import lru_cache
import hashlib

import numpy as np
import torch

from archive_paths import HERE
from bearing_training import BearingCorrection
from direct_position_training import StoredExamples
from rank_training import writept as writept, writejson as writejson
from recurrent_archive_data import (
    ROOT as ROOT,
    DATA,
    CELLS as CELLS,
    LEVELS,
    Writer as Writer,
    block_path as block_path,
    sources_path,
)


ORIGINAL = HERE / "archive-tuned" / "lea-bearing-continued.pt"
ORIGINAL_SHA = "9745be3bfa1b67cf724b79812cae28f6cd2acba8021cd57dbfa71a20f2432b73"
PROTOCOL = dict(
    rooms=["rectangle_test_00", "rectangle_test_01", "L_test_00"],
    sigmas=list(LEVELS),
    obstacles=[0, 1, 3, 5],
    maps=["empty-survey true VTs", "empty-survey MPUrge-star + shared image likelihood"],
    starts=["MPUrge-MAP", "truth"],
    rollout=5,
    penalty=1.0,
    rotation="uniform SO(3) per episode",
    init_sha256=ORIGINAL_SHA,
    learning_rates=[0.0002, 0.0001, 0.00005, 0.000025],
    passes_per_fresh_block=4,
    plateau_patience=8,
    final_patience=12,
    material_gain_m=0.0002,
    selection="mean of e_next + max(0,e_next - e_previous) over maps, starts, steps and archive cells",
    train_seed=20261209,
    validation_seed=120900000,
)


class Episodes:
    def __init__(self):
        self.store = StoredExamples(DATA)
        with np.load(DATA / "truth.npz") as f:
            self.truth = {k: f[k] for k in f.files}

    @lru_cache(maxsize=36)
    def maps(self, room, sigma, train):
        with np.load(sources_path(room, sigma, train)) as f:
            return [[self.truth[f"{room}{ap}"] for ap in "AB"], [f[ap] for ap in "AB"]]

    def pack(self, row, device):
        train = int(row["split"]) == 0
        maps = self.maps(int(row["room"]), float(row["sigma"]), train)
        sources = np.zeros((2, 2, max(len(m) for pair in maps for m in pair), 3), dtype=np.float32)
        mask = np.zeros(sources.shape[:-1], dtype=bool)
        n = len(row["initial"])
        width = max(row["rangesA"].shape[1], row["rangesB"].shape[1])
        a = np.zeros((n, 2, width), dtype=np.float32)
        ma = np.zeros_like(a, dtype=bool)
        for j, ap in enumerate("AB"):
            for i, pair in enumerate(maps):
                points = pair[j]
                sources[i, j, : len(points)] = points
                mask[i, j, : len(points)] = True
            q = row["ranges" + ap]
            a[:, j, : q.shape[1]] = q
            ma[:, j, :] = np.arange(width)[None, :] < row["count" + ap][:, None]
        initial = row["initial"].astype(np.float32)
        truth = (row["initial"] + row["target"]).astype(np.float32)
        vals = [a, ma, sources, mask, initial, truth]
        return tuple(torch.from_numpy(val).to(device) for val in vals)


def expand(batch, rotation=None):
    a, ma, points, mb, initial, truth = batch
    if rotation is not None:
        points, initial, truth = points @ rotation, initial @ rotation, truth @ rotation
    n = len(a)
    # Ordering of the four paired cases: truth-map/MAP start, truth-map/true
    # start, reconstructed-map/MAP start, reconstructed-map/true start.
    points = points.repeat_interleave(2 * n, dim=0)
    mb = mb.repeat_interleave(2 * n, dim=0)
    x = torch.cat((initial, truth, initial, truth))
    y = truth.repeat(4, 1)
    a, ma = a.repeat(4, 1, 1).flatten(0, 1), ma.repeat(4, 1, 1).flatten(0, 1)
    active = ma.any(1) & mb.flatten(0, 1).any(1)
    # Keep masked attention numerically defined when an AP has an empty query.
    ma = ma.clone()
    ma[:, 0] |= ~active
    keep = mb.flatten(0, 1) & active[:, None]
    safe = mb.flatten(0, 1).clone()
    safe[:, 0] |= ~active
    return x, y, (a, ma, points, safe, keep)


def encode_query(encoder, a, ma):
    # This checkpoint has one attention block. Its measured-peak self attention
    # depends on the ranges alone and is shared by every step in the rollout.
    assert len(encoder.blocks) == 1 and encoder.window_context is None
    layer = encoder.blocks[0]
    q = encoder.tokens(a, ma)
    norm = layer["norm"](q)
    q = q + layer["selfatt"](norm, norm, norm, key_padding_mask=~ma, need_weights=False)[0]
    return layer["cross_norm"](q)


def correction(model, x, fixed, query_encoding=None):
    a, ma, points, safe, keep = fixed
    vectors = (x[:, None, None] - points).flatten(0, 1)
    r = vectors.norm(dim=-1)
    u = vectors / r.clamp_min(1e-8)[:, :, None]
    if query_encoding is None:
        tokens = model.encoder(a, r, ma, safe, u=u, return_vt_tokens=True)
    else:
        enc = model.encoder
        layer = enc.blocks[0]
        scaled = r / enc.scale
        phi = (
            torch.stack((torch.ones_like(r), scaled, scaled.sin(), scaled.cos()), -1)
            * safe[:, :, None]
        )
        moment = phi.transpose(1, 2) @ u / safe.sum(1)[:, None, None].clamp_min(1)
        vt = enc.tokens(r, safe) + enc.direction(u @ moment.transpose(1, 2))
        vt = vt + enc.source_attention(layer, 0, layer["norm"](vt), safe, None)
        rel = enc.relative_features(a, r, None).transpose(1, 2)
        gap = r[:, :, None] - a[:, None, :]
        dy, stats = enc.attend(layer, layer["cross_norm"](vt), query_encoding, ma, rel, gap)
        vt = vt + dy
        tokens = torch.cat((vt + layer["ff"](vt), stats), -1)
    radial = model.radial(tokens) * keep[:, :, None]
    summed = (radial * u).sum(1).reshape(len(x), 2, 3).sum(1)
    count = keep.sum(1).reshape(len(x), 2).sum(1, keepdim=True)
    return model.encoder.scale * summed / count.clamp_min(1)


def rollout(model, batch, rotation=None, *, reuse_query=True):
    x, truth, fixed = expand(batch, rotation)
    q = encode_query(model.encoder, *fixed[:2]) if reuse_query else None
    errors = [(x - truth).norm(dim=1)]
    for _ in range(PROTOCOL["rollout"]):
        x = x + correction(model, x, fixed, q)
        errors.append((x - truth).norm(dim=1))
    errors = torch.stack(errors).reshape(6, 2, 2, -1)
    losses = errors[1:] + (errors[1:] - errors[:-1]).relu()
    return errors, losses


def create_model(device):
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError("Archived initialization changed")
    ck = torch.load(ORIGINAL, map_location="cpu", weights_only=False)
    spec = ck["spec"]
    model = BearingCorrection(*spec[1:])
    model.load_state_dict(ck["model"])
    return spec, model.to(device)
