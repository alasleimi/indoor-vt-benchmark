"""Invertible numerical scaling for the unchanged source-set likelihood.

Complete-data Gaussian information supplies position scales; Bernoulli
information supplies logit scales. The matrix is fixed during each solve.
It adds no statistical term or empirical hyperparameter to the objective.
"""

import numpy as np
from scipy.optimize import minimize


def geometry_transform(parameters, xyz, mass, sigma, pseudocount):
    delta = parameters[None, :, :3] - xyz[:, None, :]
    distance = np.linalg.norm(delta, axis=2)
    unit = np.divide(
        delta, distance[:, :, None], out=np.zeros_like(delta), where=distance[:, :, None] > 0
    )
    information = np.einsum("ik,ika,ikb->kab", mass, unit, unit)
    values, vectors = np.linalg.eigh(information)
    # A numerical-rank floor makes the change of coordinates invertible. It
    # is not a ridge penalty in J and does not constrain source positions.
    floor = np.finfo(float).eps * np.maximum(values.max(1), 1.0)
    inverse = 1.0 / np.sqrt(np.maximum(values, floor[:, None]))
    transform = np.zeros((len(parameters), 4, 4))
    transform[:, :3, :3] = sigma * np.einsum("kab,kb,kcb->kac", vectors, inverse, vectors)
    probability = np.exp(-np.logaddexp(0.0, -parameters[:, 3]))
    curvature = (len(xyz) + 2 * pseudocount) * probability * (1 - probability)
    transform[:, 3, 3] = 1.0 / np.sqrt(np.maximum(curvature, np.finfo(float).eps))
    return transform


def minimize_preconditioned(function, start, transform, sigma, bound, maxiter, maxcor=100):
    origin = np.asarray(start).reshape(-1, 4).copy()

    def transformed(flat):
        point = origin + np.einsum("kab,kb->ka", transform, flat.reshape(-1, 4))
        value, gradient = function(point.ravel())
        derivative = np.einsum("kab,ka->kb", transform, np.asarray(gradient).reshape(-1, 4))
        return value, derivative.ravel()

    bounds = None
    if bound is not None:
        bounds = []
        for point, matrix in zip(origin, transform):
            bounds += [(None, None)] * 3 + [
                ((-bound - point[3]) / matrix[3, 3], (bound - point[3]) / matrix[3, 3])
            ]
    result = minimize(
        transformed,
        np.zeros(origin.size),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=maxiter, maxcor=maxcor, ftol=1e-11, gtol=1e-7, maxls=40),
    )
    result.x = (origin + np.einsum("kab,kb->ka", transform, result.x.reshape(-1, 4))).ravel()
    result.fun, result.jac = function(result.x)
    # Keep the original solver's units for its convergence audit.
    result.scaled_jac = result.jac * np.tile([sigma, sigma, sigma, 1.0], len(origin))
    return result
