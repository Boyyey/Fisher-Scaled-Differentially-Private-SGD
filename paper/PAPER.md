# Directional Privacy Budgeting for DP-SGD: Fisher-Scaled Clipping, Noise, and Public Warm-Start

**FS-DP: Fisher-Scaled Differentially Private Empirical Risk Minimization**

*A prototype research paper — code and reproducibility artifacts accompany this document.*

---

## Abstract

Differentially private stochastic gradient descent (DP-SGD) pays a steep
utility cost because a single global clipping norm and isotropic Gaussian noise
treat every parameter direction as equally sensitive. We study **FS-DP**, a
practical variant that spends the privacy budget *directionally*. FS-DP (i)
pretrains a warm start on public data, (ii) estimates an empirical Fisher
metric from public per-example gradients, (iii) clips private per-example
gradients in the induced Mahalanobis norm, and (iv) adds Gaussian noise with
the matching covariance. On 10-class sklearn digits with a public/private split,
FS-DP matches isotropic DP-SGD at moderate privacy (ε ≈ 1.78) and improves test
accuracy by **+3.2 percentage points** at high privacy (ε ≈ 0.87) while reducing
test loss by 0.148, using identical privacy accounting and no additional private
data access. We report the mechanism, an exact full-batch RDP accountant, all
hyperparameters, and honest limitations; this is a prototype study, not a claim
of state-of-the-art.

---

## 1. Introduction

Differential privacy (DP) lets a model learn from sensitive data while
providing a quantifiable worst-case leakage bound. The workhorse algorithm,
DP-SGD, clips each per-example gradient to a global ℓ2 norm `C` and adds
isotropic Gaussian noise. Two well-known pain points remain:

1. **Clipping bias.** A fixed `C` is a poor fit for heavy-tailed per-example
   gradients; too small loses signal, too large adds noise.
2. **Isotropic noise.** Noise is added uniformly across all coordinates even
   when the useful gradient signal concentrates in a low-dimensional subspace.

Public data is increasingly available in DP pipelines (public pretraining sets,
open benchmarks, synthetic proxies). We ask: *can public data be used to allocate
the privacy budget across gradient directions rather than uniformly?*

**Contribution.** We propose FS-DP, which couples three public-data
calibrations with a private DP-SGD loop. The central object is a public
empirical-Fisher metric `M_t`; private gradients are clipped in the
`M_t^{-1}` norm and noise is added with covariance proportional to `M_t`.
Setting `M_t = I` recovers DP-SGD exactly, so gains are attributable to
directional budgeting rather than to a different privacy notion.

---

## 2. Related Work

- **DP-SGD** (Abadi et al., 2016) introduced per-example clipping and Gaussian
  noise with moments accounting; our accountant is a conservative
  full-batch RDP composition.
- **Adaptive clipping** (e.g., Andrew et al., 2021; "auto-weighted" clipping)
  tunes the scalar `C` from gradient-norm quantiles. FS-DP instead changes the
  *geometry* of clipping and noise, not only the scalar threshold.
- **Public-data-assisted DP** uses public data for pretraining, knowledge
  distillation, or hyperparameter selection. FS-DP uses public data for a warm
  start *and* for the Fisher metric, but the private updates still satisfy the
  stated `(ε, δ)` guarantee.
- **Preconditioned / matrix-normal mechanisms** shape noise by a fixed or
  data-dependent covariance. FS-DP differs by deriving the metric from public
  per-example gradients at the *current* private iterate, refreshed by EMA, and
  by matching the clipping norm to the same metric so the Gaussian mechanism
  remains valid.

We do not claim novelty over every preconditioned DP variant; the prototype
contribution is a simple, auditable instantiation plus an empirical study of
when directional budgeting helps.

---

## 3. Method

### 3.1 Setup

Let `D_pub` be public and `D_priv` private. We minimize empirical risk
`F(w) = (1/n) Σ_i ℓ(w; x_i, y_i)` over `D_priv` with an `(ε, δ)`-DP guarantee.
All public computations (warm start, metric estimation) are non-private and
incur no privacy cost.

### 3.2 Public warm start

Before any private step, we run `T_warm` full-batch gradient-descent steps on
`D_pub` to obtain `w_0`. This is the dominant utility driver in our experiments
and is legitimate because it touches no private data.

### 3.3 Empirical Fisher metric

At private step `t`, let `G_pub(w_t) ∈ R^{n_pub × p}` be per-example public
gradients. We form the centered second moment

```
S_t = (1/(n_pub-1)) (G_pub - mean)^T (G_pub - mean)
```

normalize it to trace `p`, mix toward identity with `β ∈ [0,1]`, and EMA-smooth:

```
M_t = (1-β) · p·S_t/tr(S_t) + β·I        (then EMA over t)
```

`β=1` gives the isotropic DP-SGD geometry; smaller `β` trusts the public
covariance more. We clip `M_t`'s condition number implicitly through `β` and a
small `εI` jitter.

### 3.4 Directional clipping and noise

For each private per-example gradient `g_i`, compute the whitened vector
`h_i = M_t^{-1/2} g_i`, clip to `||h_i||₂ ≤ C`, and map back
`g_i' = M_t^{1/2} h_i'`. Equivalently `||g_i'||_{M_t^{-1}} ≤ C`.

Let `S = Σ_i g_i'`. For neighboring datasets the clipped sum changes by `δ`
with `||δ||_{M_t^{-1}} ≤ 2C`. We add

```
ξ ~ N(0, (2σC)^2 M_t)
```

and update `w_{t+1} = w_t - η (S + ξ)/n`. In whitened coordinates this is an
isotropic Gaussian mechanism with sensitivity `2C` and noise multiplier `σ`, so
each step has `α`-RDP cost `α/(2σ²)`. The metric may depend on public data and
on prior iterates (hence on earlier private outputs), which is handled by
standard adaptive composition: conditioned on the history, `M_t` is fixed and
the current step is still a Gaussian mechanism. Because we use the full private
batch each step (no subsampling), composition over `T` steps is exact and
conservative; `compute_epsilon` in `src/fsdp/dp.py` returns the `(ε,δ)` value
used throughout.

### 3.5 Algorithm box

```
Input: D_pub, D_priv, T, T_warm, η, C, σ, β
w ← GD^{T_warm}(D_pub)                      # public, free
M ← I                                        # isotropic until first estimate
for t = 1..T:
    if t mod K == 0:  M ← EMA(make_metric(G_pub(w_t), β))
    G ← per-example private gradients at w
    H ← G M^{-1/2};  H ← H · min(1, C/||H||₂)
    G' ← H M^{1/2}
    ξ ← (2σC) M^{1/2} z,  z ~ N(0,I)
    w ← w - η (Σ_i G'_i + ξ)/n
Output: w, ε from RDP composition
```

`method='dp'` fixes `M=I`; `method='gd'` removes clipping/noise for the
non-private reference.

---

## 4. Experiments

### 4.1 Setup

- **Data:** sklearn `digits` (1797×64), standardized on the train split.
- **Task:** 10-class softmax cross-entropy logistic regression (parameter dim
  `65×10 = 650` after adding an intercept).
- **Split:** 25% held-out test; of the remaining train pool, 20% public
  calibration (`n_pub ≈ 269`) and 80% private (`n_priv ≈ 1078`).
- **Optimization:** full-batch; `lr=0.5`; `T=80` private steps;
  `T_warm=80` public GD steps for warm-started methods; metric refresh every
  `K=10` steps with EMA `0.7`.
- **Privacy:** `δ=1e-5`; `σ=25` ⇒ `ε≈1.78`; `σ=50` ⇒ `ε≈0.87`.
- **Seeds:** 0–4 (5 seeds) for the headline comparison; 2 seeds for the wider
  grid.
- **Baselines:** non-private GD on private data (`gd_private`), non-private GD
  on public data only (`public_only`), isotropic DP-SGD (`dp`), and FS-DP.

### 4.2 Results — moderate privacy (ε ≈ 1.78)

| Method | Test acc (mean ± std) | Test loss | ε |
|---|---:|---:|---:|
| gd_private (non-private) | 0.9611 ± 0.0011 | 0.1531 | — |
| public_only (non-private) | 0.9356 ± 0.0022 | 0.2224 | — |
| dp_cold (isotropic, no warm) | 0.8822 ± 0.0044 | 0.4365 | 1.78 |
| dp_warm (isotropic + warm) | 0.9209 ± 0.0116 | 0.2843 | 1.78 |
| **fsdp_warm C=0.5 β=0.7** | **0.9258 ± 0.0134** | **0.2773** | 1.78 |

At moderate privacy FS-DP is slightly ahead of warm-started DP-SGD
(+0.5 pp accuracy, −0.007 loss). The larger effect is warm start itself:
+3.9 pp over cold DP-SGD.

### 4.3 Results — high privacy (ε ≈ 0.87)

| Method | Test acc (mean ± std) | Test loss | ε |
|---|---:|---:|---:|
| dp_warm_C1 (isotropic + warm) | 0.8453 ± 0.0159 | 0.6723 | 0.87 |
| **fsdp_warm_b0.7_C0.5** | **0.8769 ± 0.0217** | **0.5245** | 0.87 |

FS-DP improves accuracy by **+3.16 pp** and reduces test loss by **0.148** at
identical privacy. The gain is larger exactly where DP-SGD is weakest,
suggesting directional budgeting is most valuable when noise dominates.

![Privacy–utility trade-off](../figures/fsdp_privacy_tradeoff.png)

### 4.4 Sensitivity observations

- **β matters.** β=0.9 (mostly isotropic) is safe but gives little directional
  benefit; β≈0.7 with C=0.5 was the best tested point. β≤0.5 was unstable on
  this small public set.
- **Clip norm interacts with metric scale.** C=0.5 outperformed C=1 and C=2 in
  the high-privacy regime; aggressive clipping plus directional noise preserves
  more usable signal.
- **Warm start dominates at moderate ε.** Public pretraining alone reaches
  0.936 accuracy non-privately, so a large fraction of FS-DP's gain is
  calibration, not the metric per se. We report this decomposition honestly.
- **Cold FS-DP is not enough.** Without warm start, FS-DP still trails
  warm-started DP-SGD, indicating the metric cannot compensate for a poor
  initialization under tight privacy.

---

## 5. Discussion and Limitations

**What is novel here.** The mechanism ties clipping and noise to the *same*
public Fisher metric, so the Gaussian mechanism stays valid while allocating
sensitivity budget across directions. Combined with public warm start, it is a
simple recipe that improves the privacy–utility frontier in the high-privacy
regime on our benchmark.

**What is not claimed.** We do **not** claim SOTA DP-SGD, a formal lower bound,
or scalability to deep networks. The task is convex logistic regression on a
small public benchmark; the public set is only ~269 examples for a 650-dim
problem, so the covariance estimate is noisy and β must stay fairly isotropic.
Subsampling amplification is intentionally ignored, making ε conservative.

**Threats to validity.** Public/private distributions are identical here; under
public–private shift the Fisher metric could misallocate budget (the β floor
mitigates but does not eliminate this). Accuracy gains are modest and
seed-dependent at ε≈1.78; the clearer result is at ε≈0.87.

**Future work.** (i) Per-layer metrics for neural networks; (ii) DP quantile
estimation so even the metric can be private; (iii) subsampled RDP accounting
to reach practical ε at scale; (iv) evaluation on CIFAR-scale tasks and
federated settings where public calibration data is natural.

---

## 6. Reproducibility

```bash
pip install -e .
python -m pytest -q
python experiments/run_multiclass_benchmarks.py   # results/multiclass_benchmark.json
python experiments/plot_results.py                # figures/fsdp_privacy_tradeoff.png
```

Headline 5-seed comparisons were produced by the commands in
`results/moderate_privacy_5seed.json` and `results/high_privacy_5seed.json`
(generated by the same `train_logistic` API with `σ∈{25,50}`, `T=80`,
`T_warm=80`, `C∈{1,0.5}`, `β=0.7`).

---

## 7. Conclusion

FS-DP shows that public data can do more than initialize a DP model: it can
*reshape* the privacy mechanism itself. By clipping and denoising in a shared
public Fisher geometry, FS-DP preserves the same `(ε,δ)` guarantee while
improving utility most where DP-SGD struggles — tight privacy budgets. The
prototype is deliberately small and auditable; the research question it opens —
how to allocate privacy budget across gradient directions under distribution
shift — is the substantive contribution.
