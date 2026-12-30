"""Pure reductions, independent of image decoding and model runtimes."""

import numpy as np


def diversity(features):
    """Four seeds × twenty raw DINOv2 CLS vectors."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 3 or x.shape[:2] != (4, 20) or not np.isfinite(x).all():
        raise ValueError("Expected four complete sets of 20 DINO features")
    if not x.shape[2] or (np.linalg.norm(x, axis=2) <= 1e-12).any():
        raise ValueError("Zero DINO view")
    means = x.mean(axis=1)
    norms = np.linalg.norm(means, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("Zero DINO mean")
    z = means / norms
    # The reference cosine scorer normalizes its input even after pooling.
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    distances = 1 - z @ z.T
    return float(distances[np.triu_indices(4, 1)].mean())


def panorama_is(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.shape != (4, 20, 1000)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=-1), 1, atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected 4 × 20 normalized Inception probability vectors")
    q = p.mean(axis=1)
    marginal = q.mean(axis=0)
    log_q = np.log(q, out=np.zeros_like(q), where=q > 0)
    log_mean = np.log(marginal, out=np.zeros_like(marginal), where=marginal > 0)
    score = float(np.exp((q * (log_q - log_mean)).sum(axis=1).mean()))
    if not 1 - 1e-12 <= score <= 4 + 1e-12:
        raise ValueError("Panorama IS outside the four-seed range")
    return score


def frechet(generated, reference):
    """Pool every view as an observation. Compute the PSD square roots in FP64."""

    def center(features):
        a = np.asarray(features, dtype=np.float64)
        if a.ndim != 3 or a.shape[1] != 8 or not len(a) or not np.isfinite(a).all():
            raise ValueError("Expected eight finite FID features per panorama")
        a = a.reshape(-1, a.shape[-1])
        if np.any(np.linalg.norm(a, axis=1) == 0):
            raise ValueError("Zero FID feature")
        mean = a.mean(axis=0)
        return mean, (a - mean) / np.sqrt(len(a) - 1)

    mu, x = center(generated)
    nu, y = center(reference)
    if x.shape != y.shape:
        raise ValueError("FID requires matching sets")
    if len(x) <= x.shape[1]:
        # Sample-space factorization avoids large singular matrices in smoke runs.
        cross = np.linalg.svd(x @ y.T, compute_uv=False).sum()
    else:
        eig, vec = np.linalg.eigh(x.T @ x)
        root = (vec * np.sqrt(eig.clip(min=0))) @ vec.T
        product = root @ (y.T @ y) @ root
        cross = np.sqrt(np.linalg.eigvalsh((product + product.T) / 2).clip(min=0)).sum()
    trace = np.sum(x * x) + np.sum(y * y)
    distance = np.sum((mu - nu) ** 2) + (trace - 2 * cross)
    if distance < -1e-6 * max(1.0, trace):
        raise ValueError("Negative FID outside numerical tolerance")
    return float(max(0.0, distance))
