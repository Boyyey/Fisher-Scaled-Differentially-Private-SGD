"""Dataset loading and splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class BinaryDigits:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray


def load_digits_binary(seed: int = 0) -> BinaryDigits:
    """Load sklearn digits as a binary even/odd task with standardized features."""
    data = load_digits()
    X = data.data.astype(np.float64)
    y = (data.target % 2).astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    return BinaryDigits(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_mean=scaler.mean_,
        feature_std=scaler.scale_,
    )


def load_digits_multiclass(seed: int = 0) -> BinaryDigits:
    """Load sklearn digits as the original 10-class task."""
    data = load_digits()
    X = data.data.astype(np.float64)
    y = data.target.astype(np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    return BinaryDigits(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        feature_mean=scaler.mean_,
        feature_std=scaler.scale_,
    )


def split_public_private(
    data: BinaryDigits,
    public_frac: float = 0.2,
    seed: int = 0,
    public_class_bias: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split train data into public calibration and private training sets.

    If ``public_class_bias`` is provided, the public split is sampled with a
    class-conditional weight to simulate calibration drift.
    """
    X, y = data.X_train, data.y_train
    if public_class_bias is None:
        X_pub, X_priv, y_pub, y_priv = train_test_split(
            X,
            y,
            test_size=1.0 - public_frac,
            random_state=seed,
            stratify=y,
        )
        return X_pub, y_pub, X_priv, y_priv

    rng = np.random.default_rng(seed)
    weights = np.where(y == 1, public_class_bias, 1.0 - public_class_bias)
    weights = weights / weights.sum()
    idx = rng.choice(len(y), size=int(round(public_frac * len(y))), replace=False, p=weights)
    mask = np.zeros(len(y), dtype=bool)
    mask[idx] = True
    return X[mask], y[mask], X[~mask], y[~mask]
