"""Transport helpers used by the shared attention encoder."""

import torch


def transport(scores, ma, mb, bin_score, iterations=8):
    n, m = ma.sum(1), mb.sum(1)
    bs, na, nb = scores.shape
    bins = bin_score.expand(bs, na + 1, nb + 1)
    z = torch.cat((torch.cat((scores, bins[:, :-1, -1:]), 2), bins[:, -1:]), 1)
    ar = torch.cat((ma, torch.ones_like(ma[:, :1])), 1)
    br = torch.cat((mb, torch.ones_like(mb[:, :1])), 1)
    z = z.masked_fill(~(ar[:, :, None] & br[:, None, :]), -1e4)
    lr = torch.cat((torch.zeros_like(ma, dtype=scores.dtype), m.log()[:, None]), 1)
    lc = torch.cat((torch.zeros_like(mb, dtype=scores.dtype), n.log()[:, None]), 1)
    v = torch.zeros_like(lc)
    for _ in range(iterations):
        u = (lr - torch.logsumexp(z + v[:, None, :], 2)).masked_fill(~ar, 0.0)
        v = (lc - torch.logsumexp(z + u[:, :, None], 1)).masked_fill(~br, 0.0)
    return z + u[:, :, None] + v[:, None, :]


def edge_objective(c, ma, mb, ya, yb):
    same = (
        (ya[:, :, None] == yb[:, None, :]) & (ya[:, :, None] >= 0) & ma[:, :, None] & mb[:, None, :]
    )
    positive = (c[:, :-1, :-1] * same).sum((1, 2))
    ua = ma & ~same.any(2)
    ub = mb & ~same.any(1)
    return (
        -(2 * positive + (c[:, :-1, -1] * ua).sum(1) + (c[:, -1, :-1] * ub).sum(1))
        / (ma.sum(1) + mb.sum(1))
    ).mean()


def margin(c):
    return c[:, :-1, :-1] - 0.5 * (c[:, :-1, -1:] + c[:, -1:, :-1])
