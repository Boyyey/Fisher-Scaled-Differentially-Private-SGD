"""Benchmark grid for FS-DP versus isotropic DP-SGD and non-private GD."""

from __future__ import annotations

import itertools
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fsdp.data import load_digits_binary, split_public_private  # noqa: E402
from fsdp.train import train_logistic  # noqa: E402


def _run_one(cfg: dict, seed: int) -> dict:
    data = load_digits_binary(seed=seed)
    X_pub, y_pub, X_priv, y_priv = split_public_private(data, cfg.get("public_frac", 0.2), seed)
    result = train_logistic(
        X_priv,
        y_priv,
        X_pub,
        y_pub,
        data.X_test,
        data.y_test,
        method=cfg["method"],
        steps=cfg.get("steps", 160),
        lr=cfg.get("lr", 0.5),
        clip_norm=cfg.get("clip_norm", 1.0),
        noise_multiplier=cfg.get("noise_multiplier", 25.0),
        beta=cfg.get("beta", 0.2),
        metric_every=cfg.get("metric_every", 10),
        metric_inverse=cfg.get("metric_inverse", False),
        seed=seed,
    )
    last = result.history[-1]
    return {
        **cfg,
        "seed": seed,
        "test_acc": last["test_acc"],
        "test_loss": last["test_loss"],
        "train_loss": last["train_loss"],
        "epsilon": result.epsilon if result.epsilon is not None else float("nan"),
        "metric_cond": last.get("metric_cond", float("nan")),
    }


def run_benchmark(steps: int = 160, seeds: list[int] | None = None) -> dict:
    seeds = seeds or [0, 1, 2]
    configs: list[dict] = [
        {"name": "gd", "method": "gd", "steps": steps},
    ]
    for clip in [0.5, 1.0, 2.0]:
        configs.append(
            {
                "name": f"dp_C{clip}",
                "method": "dp",
                "clip_norm": clip,
                "noise_multiplier": 25.0,
                "steps": steps,
            }
        )
    for clip, beta in itertools.product([0.5, 1.0, 2.0], [0.1, 0.3, 0.5]):
        configs.append(
            {
                "name": f"fsdp_C{clip}_b{beta}",
                "method": "fsdp",
                "clip_norm": clip,
                "beta": beta,
                "noise_multiplier": 25.0,
                "steps": steps,
            }
        )
    for beta in [0.1, 0.3, 0.5]:
        configs.append(
            {
                "name": f"fsdp_inv_C1_b{beta}",
                "method": "fsdp",
                "clip_norm": 1.0,
                "beta": beta,
                "metric_inverse": True,
                "noise_multiplier": 25.0,
                "steps": steps,
            }
        )

    rows = [_run_one(cfg, seed) for cfg, seed in itertools.product(configs, seeds)]

    summary = []
    for name in sorted({r["name"] for r in rows}):
        group = [r for r in rows if r["name"] == name]
        summary.append(
            {
                "name": name,
                "test_acc_mean": float(np.mean([r["test_acc"] for r in group])),
                "test_acc_std": float(np.std([r["test_acc"] for r in group])),
                "test_loss_mean": float(np.mean([r["test_loss"] for r in group])),
                "epsilon": float(group[0]["epsilon"]),
                "n_seeds": len(group),
            }
        )
    summary.sort(key=lambda r: r["test_acc_mean"], reverse=True)
    return {"steps": steps, "seeds": seeds, "rows": rows, "summary": summary}


if __name__ == "__main__":
    payload = run_benchmark()
    out = Path("results/benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(__import__("json").dumps(payload, indent=2))
    print(f"wrote {out}")
