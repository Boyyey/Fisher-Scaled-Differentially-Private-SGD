"""Training loop for logistic regression under optional Fisher-scaled DP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dp import (
    Metric,
    compute_epsilon,
    fsdp_step,
    logistic_loss,
    make_metric,
    metric_sqrt_eigh,
    multiclass_accuracy,
    multiclass_loss,
    multiclass_per_example_gradients,
    per_example_gradients,
)


@dataclass
class TrainResult:
    w: np.ndarray
    history: list[dict[str, float]]
    epsilon: float | None
    metric_eigenvalues: np.ndarray


def _add_intercept(X: np.ndarray) -> np.ndarray:
    return np.column_stack([X, np.ones(X.shape[0])])


def _binary_accuracy(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((X @ w > 0).astype(np.int64) == y))


def make_metric_from_cov(cov: np.ndarray, beta: float) -> Metric:
    d = cov.shape[0]
    tr = float(np.trace(cov))
    if not np.isfinite(tr) or tr <= 1e-12:
        S_norm = np.eye(d)
    else:
        S_norm = (d / tr) * cov
    beta = float(np.clip(beta, 0.0, 1.0))
    M = (1.0 - beta) * S_norm + beta * np.eye(d)
    M = (M + M.T) / 2.0 + 1e-8 * np.eye(d)
    sqrt, inv_sqrt, evals = metric_sqrt_eigh(M)
    return Metric(sqrt=sqrt, inv_sqrt=inv_sqrt, eigenvalues=evals)


def _maybe_swap(metric: Metric, inverse: bool) -> Metric:
    if not inverse:
        return metric
    return Metric(
        sqrt=metric.inv_sqrt,
        inv_sqrt=metric.sqrt,
        eigenvalues=1.0 / np.maximum(metric.eigenvalues, 1e-12),
    )


def _grads_for_task(
    w: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    task: str,
    n_classes: int | None,
) -> np.ndarray:
    if task == "multiclass":
        return multiclass_per_example_gradients(w, X, y, int(n_classes))
    return per_example_gradients(w, X, y)


def _loss_for_task(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, task: str, n_classes: int | None
) -> float:
    if task == "multiclass":
        return multiclass_loss(w, X, y, int(n_classes))
    return logistic_loss(w, X, y)


def _acc_for_task(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, task: str, n_classes: int | None
) -> float:
    if task == "multiclass":
        return multiclass_accuracy(w, X, y, int(n_classes))
    return _binary_accuracy(w, X, y)


def train_logistic(
    X_priv: np.ndarray,
    y_priv: np.ndarray,
    X_pub: np.ndarray,
    y_pub: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    method: str = "fsdp",
    task: str = "binary",
    n_classes: int | None = None,
    steps: int = 200,
    lr: float = 0.5,
    clip_norm: float = 1.0,
    noise_multiplier: float = 20.0,
    beta: float = 0.2,
    metric_every: int = 10,
    metric_ema: float = 0.7,
    metric_inverse: bool = False,
    warm_start_steps: int = 0,
    delta: float = 1e-5,
    seed: int = 0,
) -> TrainResult:
    """Train logistic regression.

    ``method='gd'`` is the non-private full-batch baseline.
    ``method='dp'`` is isotropic DP-SGD (metric fixed to identity).
    ``method='fsdp'`` is Fisher-scaled DP-SGD with a public covariance metric.
    """
    if method not in {"gd", "dp", "fsdp"}:
        raise ValueError(f"unknown method: {method}")
    if task == "multiclass" and n_classes is None:
        n_classes = int(max(y_priv.max(), y_pub.max(), y_test.max())) + 1

    rng = np.random.default_rng(seed)
    Xp = _add_intercept(X_priv)
    Xpub = _add_intercept(X_pub)
    Xt = _add_intercept(X_test)
    d_in = Xp.shape[1]
    param_dim = d_in * int(n_classes) if task == "multiclass" else d_in
    w = np.zeros(param_dim, dtype=np.float64)

    metric = Metric(sqrt=np.eye(param_dim), inv_sqrt=np.eye(param_dim), eigenvalues=np.ones(param_dim))
    cov_ema: np.ndarray | None = None
    history: list[dict[str, float]] = []
    eval_every = max(1, steps // 20)

    if method != "gd" and warm_start_steps > 0:
        for _ in range(warm_start_steps):
            G_pub = _grads_for_task(w, Xpub, y_pub, task, n_classes)
            w = w - lr * G_pub.mean(axis=0)

    for t in range(steps):
        if method == "gd":
            G = _grads_for_task(w, Xp, y_priv, task, n_classes)
            grad = G.mean(axis=0)
            stats: dict[str, float] = {}
        else:
            if method == "fsdp" and (t % metric_every == 0 or t == 0):
                G_pub = _grads_for_task(w, Xpub, y_pub, task, n_classes)
                centered = G_pub - G_pub.mean(axis=0, keepdims=True)
                S = (centered.T @ centered) / max(G_pub.shape[0] - 1, 1)
                cov_ema = S if cov_ema is None else metric_ema * cov_ema + (1 - metric_ema) * S
                metric = _maybe_swap(make_metric_from_cov(cov_ema, beta=beta), metric_inverse)
            G = _grads_for_task(w, Xp, y_priv, task, n_classes)
            grad, stats = fsdp_step(
                G,
                metric,
                clip_norm=clip_norm,
                noise_multiplier=noise_multiplier,
                rng=rng,
            )
        w = w - lr * grad

        if t % eval_every == 0 or t == steps - 1:
            history.append(
                {
                    "step": float(t),
                    "train_loss": _loss_for_task(w, Xp, y_priv, task, n_classes),
                    "test_loss": _loss_for_task(w, Xt, y_test, task, n_classes),
                    "test_acc": _acc_for_task(w, Xt, y_test, task, n_classes),
                    "metric_cond": float(metric.eigenvalues.max() / max(metric.eigenvalues.min(), 1e-12)),
                    **stats,
                }
            )

    epsilon = None if method == "gd" else compute_epsilon(noise_multiplier, steps, delta)
    return TrainResult(w=w, history=history, epsilon=epsilon, metric_eigenvalues=metric.eigenvalues)
