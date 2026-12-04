"""Invertible joint information scaling; no change to the scientific objective.

Add the Gauss-Newton curvature of currently paired image separations to the
complete-data range information. Unlike independent source scaling, this
whitens directions coupling the two images. Keep the transform fixed during
each numerical solve. Missing curvature affects speed, never J or its gradient.
"""

import numpy as np
from scipy.optimize import minimize
from shared_image_range_constraint import coupling


def information_transform(
    parameters,
    xyz,
    mass,
    sigma,
    pseudocount,
    separation,
    image_scale,
    image_weight,
    *,
    blockwise=False,
    pair_mass=None,
):
    aps = tuple(sorted(parameters))
    sizes = [len(parameters[ap]) for ap in aps]
    n = sum(sizes)
    par = np.concatenate([parameters[ap] for ap in aps])
    information = np.zeros((3 * n, 3 * n))
    offset = 0
    for ap in aps:
        delta = parameters[ap][None, :, :3] - xyz[:, None, :]
        distance = np.linalg.norm(delta, axis=2)
        unit = np.divide(
            delta, distance[:, :, None], out=np.zeros_like(delta), where=distance[:, :, None] > 0
        )
        blocks = np.einsum("ik,ika,ikb->kab", mass[ap], unit, unit) / sigma[ap] ** 2
        for k, block in enumerate(blocks):
            index = 3 * (offset + k)
            information[index : index + 3, index : index + 3] = block
        offset += len(blocks)
    if pair_mass is None:
        _, _, _, pairs = coupling(
            parameters[aps[0]][:, :3],
            parameters[aps[1]][:, :3],
            separation,
            image_scale,
            image_weight,
        )
        weighted_pairs = [(a, b, 1.0) for a, b in pairs]
    else:
        assert not blockwise, "Fractional image pairings do not form disjoint blocks"
        pair_mass = np.asarray(pair_mass)
        assert pair_mass.shape == tuple(sizes)
        weighted_pairs = [(a, b, pair_mass[a, b]) for a, b in np.argwhere(pair_mass > 0)]
    for a, b, pair_weight in weighted_pairs:
        delta = parameters[aps[0]][a, :3] - parameters[aps[1]][b, :3]
        distance = np.linalg.norm(delta)
        if distance == 0:
            continue
        block = (
            2
            * image_weight
            * pair_weight
            / image_scale**2
            * np.outer(delta / distance, delta / distance)
        )
        ia = 3 * a
        ib = 3 * (sizes[0] + b)
        information[ia : ia + 3, ia : ia + 3] += block
        information[ib : ib + 3, ib : ib + 3] += block
        information[ia : ia + 3, ib : ib + 3] -= block
        information[ib : ib + 3, ia : ia + 3] -= block
    if blockwise:
        inverse = paired_inverse_sqrt(information, sizes[0], pairs)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(information)
        floor = np.finfo(float).eps * max(1.0, float(eigenvalues.max(initial=0.0)))
        inverse = (eigenvectors / np.sqrt(np.maximum(eigenvalues, floor))[None, :]) @ eigenvectors.T
    transform = np.zeros((4 * n, 4 * n))
    coords = (4 * np.arange(n)[:, None] + np.arange(3)[None, :]).ravel()
    transform[np.ix_(coords, coords)] = inverse
    pi = np.exp(-np.logaddexp(0.0, -par[:, 3]))
    transform[4 * np.arange(n) + 3, 4 * np.arange(n) + 3] = 1 / np.sqrt(
        np.maximum((len(xyz) + 2 * pseudocount) * pi * (1 - pi), np.finfo(float).eps)
    )
    return transform, information


def paired_inverse_sqrt(information, first_size, pairs):
    """Same inverse square root using exact disjoint source-pair blocks.

    Partial one-to-one pairing means every coordinate belongs to one3x3 or
    one6x6 block. This is an algebraic factorization, not discarded curvature.
    The eigenvalue floor still uses the GLOBAL largest eigenvalue, exactly as
    in the dense implementation. The dense route remains the default pending
    calibration parity and speed checks.
    """
    n = information.shape[0] // 3
    paired = [(int(a), first_size + int(b)) for a, b in pairs]
    occupied = {k for pair in paired for k in pair}
    assert len(occupied) == 2 * len(paired), "Source pairs must be disjoint"
    groups = [np.asarray([3 * k + j for k in pair for j in range(3)]) for pair in paired]
    groups += [np.arange(3 * k, 3 * k + 3) for k in range(n) if k not in occupied]
    decompositions = []
    maximum = 0.0
    for size in (3, 6):
        selected = [index for index in groups if len(index) == size]
        if not selected:
            continue
        matrices = np.asarray([information[np.ix_(index, index)] for index in selected])
        values, vectors = np.linalg.eigh(matrices)
        maximum = max(maximum, float(values.max(initial=0.0)))
        decompositions.append((selected, values, vectors))
    floor = np.finfo(float).eps * max(1.0, maximum)
    inverse = np.zeros_like(information)
    for indices, values, vectors in decompositions:
        scaled = vectors / np.sqrt(np.maximum(values, floor))[:, None, :]
        blocks = scaled @ vectors.transpose(0, 2, 1)
        for index, block in zip(indices, blocks):
            inverse[np.ix_(index, index)] = block
    return inverse


def minimize_joint_scaled(function, start, transform, sigma, bound, maxiter):
    origin = np.asarray(start).ravel().copy()

    def transformed(z):
        value, gradient = function(origin + transform @ z)
        return value, transform.T @ np.asarray(gradient).ravel()

    bounds = [(None, None)] * len(origin)
    if bound is not None:
        for j in range(3, len(origin), 4):
            bounds[j] = (
                (-bound - origin[j]) / transform[j, j],
                (bound - origin[j]) / transform[j, j],
            )
    result = minimize(
        transformed,
        np.zeros(len(origin)),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=maxiter, maxcor=100, ftol=1e-11, gtol=1e-7, maxls=40),
    )
    result.x = origin + transform @ result.x
    result.fun, result.jac = function(result.x)
    result.scaled_jac = result.jac * np.tile([sigma, sigma, sigma, 1.0], len(origin) // 4)
    return result
