"""Core primitives for Fisher-scaled differentially private SGD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Metric:
    """Symmetric positive-definite gradient geometry."""

    sqrt: np.ndarray
    inv_sqrt: np.ndarray
    eigenvalues: np.ndarray

    @property
    def dim(self) -> int:
        return self.sqrt.shape[0]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    z = X @ w
    # Stable binary cross-entropy for labels in {0, 1}.
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def per_example_gradients(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return per-example gradients of binary logistic loss, shape (n, d)."""
    p = sigmoid(X @ w)
    coeff = (p - y).astype(np.float64)
    return coeff[:, None] * X


def metric_sqrt_eigh(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    evals, evecs = np.linalg.eigh((M + M.T) / 2.0)
    evals = np.maximum(evals, 1e-12)
    sqrt_evals = np.sqrt(evals)
    inv_sqrt_evals = 1.0 / sqrt_evals
    sqrt = (evecs * sqrt_evals) @ evecs.T
    inv_sqrt = (evecs * inv_sqrt_evals) @ evecs.T
    return sqrt, inv_sqrt, evals


def make_metric(public_grads: np.ndarray, beta: float = 0.2, eps: float = 1e-8) -> Metric:
    """Build the public-gradient covariance metric.

    ``beta`` mixes the empirical covariance toward an isotropic metric, which
    keeps a privacy-safe noise floor in directions unobserved publicly.
    The metric is normalized to have trace ``d`` so ``beta=1`` recovers the
    standard isotropic DP-SGD geometry.
    """
    d = public_grads.shape[1]
    if public_grads.shape[0] < 2:
        M = np.eye(d)
    else:
        centered = public_grads - public_grads.mean(axis=0, keepdims=True)
        S = (centered.T @ centered) / max(public_grads.shape[0] - 1, 1)
        tr = float(np.trace(S))
        if not np.isfinite(tr) or tr <= eps:
            S_norm = np.eye(d)
        else:
            S_norm = (d / tr) * S
        beta = float(np.clip(beta, 0.0, 1.0))
        M = (1.0 - beta) * S_norm + beta * np.eye(d)
        M = (M + M.T) / 2.0 + eps * np.eye(d)
    sqrt, inv_sqrt, evals = metric_sqrt_eigh(M)
    return Metric(sqrt=sqrt, inv_sqrt=inv_sqrt, eigenvalues=evals)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def multiclass_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    d = X.shape[1]
    W = w.reshape(d, n_classes)
    logits = X @ W
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    return float(-np.mean(logp[np.arange(len(y)), y]))


def multiclass_accuracy(w: np.ndarray, X: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    d = X.shape[1]
    W = w.reshape(d, n_classes)
    return float(np.mean(np.argmax(X @ W, axis=1) == y))


def multiclass_per_example_gradients(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, n_classes: int
) -> np.ndarray:
    """Flattened per-example softmax-cross-entropy gradients, shape (n, d*k)."""
    d = X.shape[1]
    W = w.reshape(d, n_classes)
    P = softmax(X @ W)
    Y = np.zeros_like(P)
    Y[np.arange(len(y)), y] = 1.0
    coeff = P - Y  # (n, k)
    # G[n, i, j] = coeff[n, j] * X[n, i]; reshape to (n, d*k) matching w.flatten().
    G = coeff[:, None, :] * X[:, :, None]
    return G.reshape(len(y), d * n_classes)


def fsdp_step(
    grads: np.ndarray,
    metric: Metric,
    clip_norm: float,
    noise_multiplier: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, float]]:
    """Clip per-example gradients and add Fisher-scaled Gaussian noise.

    Returns the noisy *average* clipped gradient. ``metric = I`` reduces
    exactly to standard DP-SGD.
    """
    H = grads @ metric.inv_sqrt
    h_norms = np.linalg.norm(H, axis=1)
    scales = np.minimum(1.0, clip_norm / np.maximum(h_norms, 1e-12))
    H_clip = H * scales[:, None]
    G_clip = H_clip @ metric.sqrt
    clipped_sum = G_clip.sum(axis=0)

    z = rng.standard_normal(metric.dim)
    noise = (noise_multiplier * 2.0 * clip_norm) * (metric.sqrt @ z)
    avg_grad = (clipped_sum + noise) / len(grads)

    return avg_grad, {
        "mean_h_norm": float(np.mean(h_norms)),
        "max_h_norm": float(np.max(h_norms)),
        "clip_fraction": float(np.mean(h_norms > clip_norm)),
        "noise_norm": float(np.linalg.norm(noise)),
    }


def compute_epsilon(
    noise_multiplier: float,
    steps: int,
    delta: float = 1e-5,
    max_alpha: float = 200.0,
) -> float:
    """Conservative (epsilon, delta) for full-batch Gaussian composition.

    Each step is a Gaussian mechanism with noise multiplier ``sigma``; its
    alpha-RDP cost is ``alpha / (2 sigma^2)``. Composition is exact for
    full-batch updates because no subsampling amplification is assumed.
    """
    if noise_multiplier <= 0:
        return float("inf")
    alphas = np.concatenate(
        [
            np.linspace(1.01, 2.0, 80),
            np.linspace(2.05, 10.0, 120),
            np.linspace(11.0, max_alpha, 120),
        ]
    )
    rdp = steps * alphas / (2.0 * noise_multiplier**2)
    eps_candidates = rdp + np.log(1.0 / delta) / (alphas - 1.0)
    return float(np.min(eps_candidates))
