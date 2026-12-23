"""Command-line interface for FS-DP experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import load_digits_binary, load_digits_multiclass, split_public_private
from .train import train_logistic


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="fsdp")
    sub = p.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one configuration")
    train.add_argument("--method", choices=["gd", "dp", "fsdp"], default="fsdp")
    train.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    train.add_argument("--steps", type=int, default=200)
    train.add_argument("--lr", type=float, default=0.5)
    train.add_argument("--clip-norm", type=float, default=1.0)
    train.add_argument("--noise-multiplier", type=float, default=20.0)
    train.add_argument("--beta", type=float, default=0.2)
    train.add_argument("--warm-start-steps", type=int, default=0)
    train.add_argument("--public-frac", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--out", type=Path, default=None)

    bench = sub.add_parser("benchmark", help="run the benchmark grid")
    bench.add_argument("--steps", type=int, default=200)
    bench.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    bench.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    return p.parse_args()


def _final_metrics(result) -> dict[str, float]:
    last = result.history[-1]
    return {
        "test_acc": last["test_acc"],
        "test_loss": last["test_loss"],
        "train_loss": last["train_loss"],
        "epsilon": result.epsilon if result.epsilon is not None else float("nan"),
    }


def cmd_train(args: argparse.Namespace) -> None:
    loader = load_digits_multiclass if args.task == "multiclass" else load_digits_binary
    data = loader(seed=args.seed)
    X_pub, y_pub, X_priv, y_priv = split_public_private(data, args.public_frac, args.seed)
    n_classes = (
        int(max(y_priv.max(), y_pub.max(), data.y_test.max())) + 1
        if args.task == "multiclass"
        else None
    )
    result = train_logistic(
        X_priv,
        y_priv,
        X_pub,
        y_pub,
        data.X_test,
        data.y_test,
        method=args.method,
        task=args.task,
        n_classes=n_classes,
        steps=args.steps,
        lr=args.lr,
        clip_norm=args.clip_norm,
        noise_multiplier=args.noise_multiplier,
        beta=args.beta,
        warm_start_steps=args.warm_start_steps,
        seed=args.seed,
    )
    payload = {
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "final": _final_metrics(result),
        "history": result.history,
        "metric_eigenvalues": result.metric_eigenvalues.tolist(),
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


def cmd_benchmark(args: argparse.Namespace) -> None:
    from experiments.run_benchmarks import run_benchmark

    payload = run_benchmark(steps=args.steps, seeds=args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"wrote": str(args.out), "rows": len(payload["rows"])}, indent=2))


def main() -> None:
    args = _parse_args()
    if args.command == "train":
        cmd_train(args)
    elif args.command == "benchmark":
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
