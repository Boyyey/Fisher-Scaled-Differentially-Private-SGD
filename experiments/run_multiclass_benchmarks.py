"""Multiclass digits benchmark for FS-DP with public warm-start."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fsdp.data import load_digits_multiclass, split_public_private  # noqa: E402
from fsdp.train import train_logistic  # noqa: E402

N_CLASSES = 10


def _run(cfg: dict, seed: int) -> dict:
    data = load_digits_multiclass(seed=seed)
    X_pub, y_pub, X_priv, y_priv = split_public_private(data, 0.2, seed)
    if cfg.get("public_only"):
        # Non-private model trained only on public data (privacy cost: none).
        Xp_in, yp_in = X_pub, y_pub
    else:
        Xp_in, yp_in = X_priv, y_priv
    result = train_logistic(
        Xp_in,
        yp_in,
        X_pub,
        y_pub,
        data.X_test,
        data.y_test,
        method=cfg["method"],
        task="multiclass",
        n_classes=N_CLASSES,
        steps=cfg.get("steps", 80),
        lr=cfg.get("lr", 0.5),
        clip_norm=cfg.get("clip_norm", 1.0),
        noise_multiplier=cfg.get("noise_multiplier", 25.0),
        beta=cfg.get("beta", 0.5),
        warm_start_steps=cfg.get("warm_start_steps", 0),
        metric_every=cfg.get("metric_every", 10),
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


def run_benchmark(seeds: list[int] | None = None) -> dict:
    seeds = seeds or [0, 1]
    steps = 80
    warm = 80
    configs = [
        {"name": "gd_private", "method": "gd", "steps": 120},
        {"name": "public_only", "method": "gd", "public_only": True, "steps": 120},
        {"name": "dp_cold_C1", "method": "dp", "clip_norm": 1.0, "steps": steps},
        {"name": "dp_warm_C1", "method": "dp", "clip_norm": 1.0, "steps": steps, "warm_start_steps": warm},
        {"name": "fsdp_cold_b0.9_C1", "method": "fsdp", "clip_norm": 1.0, "beta": 0.9, "steps": steps},
        {"name": "fsdp_warm_b0.5_C1", "method": "fsdp", "clip_norm": 1.0, "beta": 0.5, "steps": steps, "warm_start_steps": warm},
        {"name": "fsdp_warm_b0.7_C1", "method": "fsdp", "clip_norm": 1.0, "beta": 0.7, "steps": steps, "warm_start_steps": warm},
        {"name": "fsdp_warm_b0.9_C1", "method": "fsdp", "clip_norm": 1.0, "beta": 0.9, "steps": steps, "warm_start_steps": warm},
        {"name": "fsdp_warm_b0.7_C0.5", "method": "fsdp", "clip_norm": 0.5, "beta": 0.7, "steps": steps, "warm_start_steps": warm},
        {"name": "fsdp_warm_b0.7_C2", "method": "fsdp", "clip_norm": 2.0, "beta": 0.7, "steps": steps, "warm_start_steps": warm},
    ]

    rows = [_run(cfg, seed) for cfg, seed in itertools.product(configs, seeds)]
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
    return {"task": "multiclass_digits", "seeds": seeds, "rows": rows, "summary": summary}


if __name__ == "__main__":
    payload = run_benchmark()
    out = Path("results/multiclass_benchmark.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
