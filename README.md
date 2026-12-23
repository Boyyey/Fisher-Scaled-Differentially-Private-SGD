# FS-DP: Fisher-Scaled Differentially Private SGD

FS-DP is a differentially private empirical-risk-minimization prototype that
combines three public-data calibrations with a private DP-SGD loop:

1. **Public warm start** — a non-private model is pretrained on public data
   before any private gradient is touched.
2. **Fisher-scaled geometry** — per-example private gradients are clipped in a
   metric induced by the public gradient covariance, and Gaussian noise is added
   with the matching covariance.
3. **Conservative accounting** — every private step is a full-batch Gaussian
   mechanism; privacy is computed by exact RDP composition (no subsampling
   amplification assumed).

`metric = I` recovers standard DP-SGD, so all comparisons are apples-to-apples
at the same nominal privacy budget.

## Install

```bash
pip install -e .
```

## Train one model

```bash
# Non-private upper bound (10-class digits)
python -m fsdp train --task multiclass --method gd --steps 120

# Isotropic DP-SGD with public warm start
python -m fsdp train --task multiclass --method dp --steps 80 \
  --warm-start-steps 80 --clip-norm 1 --noise-multiplier 50

# FS-DP
python -m fsdp train --task multiclass --method fsdp --steps 80 \
  --warm-start-steps 80 --clip-norm 0.5 --beta 0.7 --noise-multiplier 50
```

## Benchmarks

```bash
python experiments/run_multiclass_benchmarks.py   # -> results/multiclass_benchmark.json
python experiments/run_benchmarks.py              # binary-task sanity grid
python -m pytest -q
```

## Layout

- `src/fsdp/dp.py` — metric construction, clipping/noise mechanism, RDP accountant
- `src/fsdp/train.py` — model-agnostic training loop (binary + multiclass logistic regression)
- `src/fsdp/data.py` — digits loaders and public/private splits
- `src/fsdp/cli.py` — command-line interface
- `experiments/` — benchmark grids
- `paper/PAPER.md` — research paper with method, experiments, and limitations
