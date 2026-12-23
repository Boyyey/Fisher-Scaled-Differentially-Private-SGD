"""Plot FS-DP versus DP-SGD across privacy budgets."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, dict[str, float]]:
    rows = json.loads(path.read_text())
    out = {}
    for name in sorted({r["name"] for r in rows}):
        g = [r for r in rows if r["name"] == name]
        out[name] = {
            "acc": float(np.mean([r["test_acc"] for r in g])),
            "acc_std": float(np.std([r["test_acc"] for r in g])),
            "loss": float(np.mean([r["test_loss"] for r in g])),
            "eps": float(g[0]["epsilon"]),
        }
    return out


def main() -> None:
    moderate = _load(ROOT / "results/moderate_privacy_5seed.json")
    high = _load(ROOT / "results/high_privacy_5seed.json")

    labels = ["DP-SGD\n(warm)", "FS-DP\n(warm, C=0.5, β=0.7)"]
    keys = ["dp_warm_C1", "fsdp_warm_b0.7_C0.5"]
    eps_labels = ["ε ≈ 1.78", "ε ≈ 0.87"]
    accs = [[moderate[k]["acc"] for k in keys], [high[k]["acc"] for k in keys]]
    stds = [[moderate[k]["acc_std"] for k in keys], [high[k]["acc_std"] for k in keys]]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.bar(x - width / 2, accs[0], width, yerr=stds[0], label=eps_labels[0], capsize=3)
    ax.bar(x + width / 2, accs[1], width, yerr=stds[1], label=eps_labels[1], capsize=3)
    ax.set_ylabel("Test accuracy")
    ax.set_title("10-class digits: DP-SGD vs FS-DP (public warm start, 5 seeds)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.78, 0.96)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = ROOT / "figures" / "fsdp_privacy_tradeoff.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
