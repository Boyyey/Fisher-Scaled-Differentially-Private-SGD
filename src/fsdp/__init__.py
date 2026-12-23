"""Fisher-scaled differentially private empirical risk minimization."""

from .dp import (
    compute_epsilon,
    fsdp_step,
    make_metric,
    multiclass_accuracy,
    multiclass_loss,
    multiclass_per_example_gradients,
)
from .data import load_digits_binary, load_digits_multiclass, split_public_private
from .train import train_logistic

__all__ = [
    "compute_epsilon",
    "fsdp_step",
    "make_metric",
    "load_digits_binary",
    "load_digits_multiclass",
    "split_public_private",
    "train_logistic",
    "multiclass_accuracy",
    "multiclass_loss",
    "multiclass_per_example_gradients",
]
