# D'Agnese Chart Operator (DAO)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24406366.svg)](https://doi.org/10.5281/zenodo.24406366)
[![CI](https://github.com/GiovanniDAgnese-paper/DIF-FNO/actions/workflows/ci.yml/badge.svg)](https://github.com/GiovanniDAgnese-paper/DIF-FNO/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-306%20passing-brightgreen.svg)](tests/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Certified](https://img.shields.io/badge/det%20J%20%E2%89%A5%20%CF%B5%C2%B2%20%3E%200-for%20every%20%CE%B8-brightgreen.svg)](docs/THEORY.md)

**DIF-FNO** is Giovanni D'Agnese's research software for Fourier neural
operators on irregular domains. The current method, the **D'Agnese Chart
Operator (DAO)**, evaluates an FNO on a certified, adaptively learned chart of
the reference square. The [archived software (v1.2.0)](https://doi.org/10.5281/zenodo.24406366)
is distinct from the historical barrier-only approach (§8).

Deforming the grid of a neural operator is an old idea with a fatal flaw: a
learned deformation has no reason to be a diffeomorphism, and a folded grid
silently destroys the representation — usually while the training loss looks
fine. Previous work *penalises* folding. This repository removes it.

| object | what it is | guarantee |
|---|---|---|
| **D'Agnese chart** (`DagneseTriangularChart`) | a constructive diffeomorphism of the reference square, `Φ(ξ) = (g(ξ₁), h(ξ₁,ξ₂))`, built from strictly positive increments | injective, `det J > 0` **as a product of positive factors**, closed-form inverse at arbitrary points, `det J ≥ ε²` for every parameter value |
| **D'Agnese Chart Operator** (`"chart"`) | an FNO evaluated on the chart, `u = P⁻¹ F_θ(Φ, P a)` | **recovers the FNO baseline at initialisation** (measured difference ≈ 3e-8 in float32) |
| **D'Agnese Equidistribution Loss** (`DagneseEquidistributionLoss`) | normalised variance of the monitor mass per cell | zero **iff** the mesh equidistributes; scale free; `max_C M_C/M̄ ≤ 1 + √(N_c L)` |

No penalty, no constraint projection, no trust region: the failure mode is
outside the model class.

```python
import torch
from dagnese_fno import DagneseChartOperator

coords = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 64),
                                    torch.linspace(-1, 1, 64), indexing="ij"), -1)
a = torch.rand(1, 64, 64)

model = DagneseChartOperator()                 # at init, matches its FNO backbone up to round-off
u, aux = model(coords, a)                      # u: (1,64,64); aux carries the chart
aux["phi"].shape, aux["det"].min()             # (1,64,64,2), 1.0
aux["det_lb"]                                  # certified lower bound, > 0 for all θ
```

Train it:

```bash
python scripts/train.py --domain star --model chart --lambda-eq 10 --epochs 60
```

---

## 1. Why the chart, in one figure

```
   a(ξ) ──pullback──► ã(ξ) = a(Φ(ξ))
                          │
   Φ certified            ▼
   (det J > 0)      FNO backbone  ──►  ũ(ξ)
                          │
                    pushforward P⁻¹ (closed-form inverse)
                          ▼
                     u(x) = ũ(Φ⁻¹(x))
```

* **Baseline** (`fno`): the backbone sees `(ξ₁, ξ₂, a)`.
* **DAO** (`chart`): the backbone sees `(ξ₁, ξ₂, a∘Φ)` and the output is
  transported back. At `t = 0`, `Φ = Id` and the two are the *same function*.
* **DAO + equidistribution** (`chart-eq`): the chart additionally minimises the
  D'Agnese Equidistribution Loss, i.e. it concentrates cells where the field has
  a layer.

The chart adds **1 602 parameters** on top of 334 737 (+0.5%) and costs ×2.8
wall clock at 64² on CPU (47 → 131 ms per training step, batch 10, two threads,
`python scripts/bench_timing.py`): two bilinear samplings and the knot
construction. We report the cost everywhere.

---

## 2. What is proved, and what is measured

| statement | status | where |
|---|---|---|
| the chart is injective (globally, not just locally) | **theorem** | P5.i |
| `det J > 0` on every cell, computed as a product (no cancellation) | **theorem** | P5.ii |
| closed-form inverse, on a grid and at arbitrary points | **theorem** | P5.iii |
| `det J ≥ (2ε/(KΔξ))² = ε²` for every θ, N and deformation size | **theorem** | P5.iv |
| the chart is the identity at initialisation | **theorem** | P5.v |
| composition preserves injectivity and orientation, not the single-layer fixed-knot form | **theorem** | P5.vi |
| pullback/pushforward round trip is `O(h²)` | **theorem** | P6 |
| the equidistribution loss vanishes iff equidistributed, is scale free, bounds the worst cell | **theorem** | P7.i–iii |
| equidistribution minimises an upper bound on the representation error, in 2-D at fixed cell shape (statement corrected after 1.2.0) | **theorem** | P7.iv |
| the operator matches the baseline at initialisation up to round-off | **measured** (≈ 3e-8) | §4 |
| equidistribution improves the *representation* of feature-dominated fields | **measured** (2–4×) | §3 |
| no statistically significant pooled L2 difference vs. FNO was detected | **measured**: ΔL2 = −0.0004, 95 % CI [−0.018, +0.017] over 18 paired runs | §4 |
| the chart cannot fold, for any parameters | **theorem + measured**: 0.00 % folded cells, worst observed `min det J ≈ 0.321`, certificate `≥ 0.204` on 36 chart runs (54 runs including FNO) | §4, P5 |
| the certificate is tight | **no** — it is a worst case over θ | P5 scope note |

Full proofs: [`docs/THEORY.md`](docs/THEORY.md) (Part II). Manuscript:
[`paper/`](paper/).

---

## 3. Deterministic verification (no training, no seeds)

```bash
python scripts/run_chart_study.py            # ~40 s, writes results/study/ + figures/study/
```

**P5 — the guarantee cannot be lost.** Chart parameters scaled from 0 (identity)
to 10³ (area compressed by six orders of magnitude), three random inits each,
`N = 32`:

| parameter scale | min det J | folded cells | certified bound | parameter-free floor |
|---|---|---|---|---|
| 0 (identity) | 1.000 | 0.00 % | 1.000 | 1e-6 |
| 0.1 | 0.886 | 0.00 % | 0.880 | 1e-6 |
| 1 | 1.41e-6 | 0.00 % | 1.22e-6 | 1e-6 |
| 3 | 9.98e-7 | 0.00 % | 9.98e-7 | 1e-6 |
| 10 | 9.97e-7 | 0.00 % | 9.97e-7 | 1e-6 |
| 30 | 9.97e-7 | 0.00 % | 9.97e-7 | 1e-6 |
| 10² | 9.99e-7 | 0.00 % | 9.99e-7 | 1e-6 |
| 10³ | 9.99e-7 | 0.00 % | 9.99e-7 | 1e-6 |

**P6 — the round trip is second order.** Smooth field, one random chart
(scale 0.4): max error 5.60e-2 → 1.43e-2 → 3.46e-3 → 9.04e-4 for
`N = 32, 64, 128, 256`; observed order **1.97 (rms) / 1.99 (max)**; the exact
inverse holds to 1e-6 at every resolution.

**P7 — the loss learns the mesh.** A one-layer chart trained by Adam on the
equidistribution loss alone, from the identity, 600 steps, `N = 64`, on fields it
never sees:

| field | loss (init → final) | cell-mass ratio | representation error, uniform | chart | gain |
|---|---|---|---|---|---|
| boundary layer | 0.43 → 9.0e-4 | 1.30 | 4.06e-2 | 9.9e-3 | **4.1×** |
| ridge | 0.18 → 1.2e-3 | 1.49 | 1.34e-2 | 6.7e-3 | **2.0×** |
| smooth | 0.029 → 2.2e-3 | 1.81 | 1.71e-3 | 3.2e-3 | 0.54× |

The last row is a **negative result** and it is in the paper on purpose:
equidistribution minimises the worst *mass*, and that controls only an upper bound
on the representation error (P7.iv). For a smooth field the bound is far from the
error, so minimising it need not reduce the error.
That is why the loss is an auxiliary term with a weight, and why the identity is
in the class.

![learned chart](figures/study/fig_chart.png)

---

## 4. PDE benchmark: the chart is **neutral**, and that is the point

Protocol: Darcy flow on six geometries (star, L-shape, annulus, NACA0012, a
cracked plate and a doubly perforated plate), `N = 64`, 100 samples, 80/20 split,
40 epochs, Adam(1e-3), batch 10, three seeds, identical backbone
(`width=24`, `modes=(12,12)`, 2 layers, 334 737 parameters). Paired difference
against the FNO at the *same seed*; negative = better.

```bash
python scripts/generate_data.py --domains star lshape annulus naca0012 slit double_hole --n 64 --samples 100
python scripts/run_benchmark.py --domains star lshape annulus naca0012 slit double_hole \
       --variants fno chart-eq chart-fixed --seeds 0 1 2 \
       --epochs 40 --eval-every 5 --out results/v2
python scripts/make_paper_table.py      # tables + figure
python scripts/report_stats.py          # every statistic quoted here
```

| Domain | fno L2 | chart-fixed L2 | chart-eq L2 | Δchart-fixed L2 | Δchart-eq L2 |
|---|---|---|---|---|---|
| star | 0.2723 | 0.2812 | 0.2815 | +0.0088 ± 0.0755 | +0.0092 ± 0.0763 |
| lshape | 0.0962 | 0.0907 | 0.0995 | -0.0054 ± 0.0148 | +0.0033 ± 0.0133 |
| annulus | 0.1447 | 0.1390 | 0.1391 | -0.0057 ± 0.0211 | -0.0056 ± 0.0219 |
| naca0012 | 0.0906 | 0.0805 | 0.0860 | -0.0100 ± 0.0125 | -0.0045 ± 0.0078 |
| slit | 0.1041 | 0.0958 | 0.0952 | -0.0083 ± 0.0081 | -0.0089 ± 0.0051 |
| double_hole | 0.1118 | 0.1039 | 0.1162 | -0.0079 ± 0.0115 | +0.0044 ± 0.0147 |

*Ablation, identical architecture and budget:* `chart-eq` minus `chart-fixed` = **+0.0044 ± 0.0073** over n = 18 (t = +2.55, p = 0.0206, 6/18 runs negative).

**What it shows: no significant difference.** Pooled over the eighteen paired
runs, the chart operator with the equidistribution loss moves the relative L2
error by `-0.0004` (95 % CI `[-0.018, +0.017]`, t = -0.04, p = 0.97), with 10 of
18 runs improving and 3 of 6 geometry means negative. The chart *alone* is
`-0.0047` (p = 0.57, 12/18, 5/6 geometries) — a hint, not a result. On H1 the
equidistributing chart is `+0.0199` (n.s.).

**What it buys.** The chart is injective by construction. The 36 chart runs
(out of 54 total runs, including 18 FNO baselines) had 0.00 % folded cells,
a worst observed minimum `det J ≈ 0.321`, a certified bound of at least `0.204`
and an inverse-consistency error of at most `3.6e-7`. In the separate v1
benchmark, the **unpenalised** `dif-nobar` ablation folded 12–22 % of cells
across the three tested domains. The softplus-barrier variant recorded no
folding in those experiments but had no structural certificate (§8).

**How the equidistribution term behaved here.** The learned chart barely moves
on the canonical data (`min det J = 0.95` on the star, `0.32` on the L-shape,
`0.45` on the airfoil) because the gradient monitor is dominated by the mask
boundary and the canonical Darcy solutions have no layers to resolve. The
deterministic representation study (section 3) is where the term earns its
place: 2-4x on feature-dominated fields, and a negative row (0.54x) on a smooth
one. Within the same architecture, the paired L2 comparison of `chart-eq`
against `chart-fixed` was worse on average (see the ablation above).

**The one caveat that matters.** The star is underpowered: its paired CI is
`[-0.22, +0.24]` because the FNO itself varies by 0.22-0.31 across seeds on a
domain with 654 active cells. Three seeds cannot resolve anything there, and the
pooled test is dominated by it. Every other geometry has a CI narrower than
0.05.

---

## 5. What the numbers do *not* say

* Nothing here *bounds* the PDE error. The comparison against FNO did not
  detect a statistically significant accuracy difference; it does not establish
  equivalence. The guarantee is about folding, not about prediction error.
* `ε²` is a worst case over the whole parameter space: a trained chart has
  `min det J = 0.32–0.95`. `geometry/certify.py` certifies the actual parameters
  instead: exactly on one grid, and with one bound for all grids above a given size.
* Equidistribution is not universally beneficial: representation improves for
  the tested layer and ridge but worsens for the tested smooth field (§3).
  This is not a demonstrated PDE accuracy gain (§4).
* The chart costs ×2.8 wall clock at 64² on CPU.
* The benchmark is *not* comparable with the published v1 table: the data
  pipeline was rewritten (see §8), so `results/repro` and `results/v2` must not
  be mixed.

---

## 5b. When do adaptive meshes help? (unreleased, 2.0.0.dev0)

The null result of §4 raises a question that the Darcy benchmark cannot answer. The
companion manuscript [`paper/adaptive-chart-operator.pdf`](paper/adaptive-chart-operator.pdf)
studies it with theorems ([`docs/THEORY.md`](docs/THEORY.md) Part III) and a crossed
experiment: 75 runs, five paired seeds, mesh × decoder at equal parameters.

| relative L2, mean of 5 seeds | uniform mesh | per-sample mesh | paired difference, 95 % CI |
|---|---|---|---|
| Burgers ν = 0.003, linear decoder | 0.0556 | **0.0355** | −0.0201 [−0.0208, −0.0195] |
| Burgers ν = 0.003, nonlinear decoder | 0.0365 | 0.0355 | −0.0011 [−0.0143, +0.0122] |
| Burgers ν = 0.1, nonlinear decoder | **0.0042** | 0.0055 | +0.0013 [+0.0011, +0.0015] |
| one random domain per sample, linear | **0.0452** | 0.0533 | +0.0082 [+0.0007, +0.0156] |
| one random domain per sample, nonlinear | **0.0438** | 0.0536 | +0.0098 [+0.0045, +0.0151] |

* The per-sample mesh helps on sharp moving layers with a linear decoder. It is worse on
  smooth solutions and on random domains, the problem built to favour it.
* On the sharp problem a uniform mesh with twice the nodes (0.0303) and a
  re-implementation of Geo-FNO (0.0260) are both more accurate, at a longer training time.
* A single mesh shared by all inputs changes nothing (+0.0001 [−0.0004, +0.0005]).
* What holds regardless: the mesh is computed in closed form and cannot fold, and
  `geometry/certify.py` certifies a learned chart on all grids above a given size.

### The preregistered follow-up (2.0.0)

The study above was extended with a **preregistered follow-up** (`docs/FOLLOWUP_PREREG.md`,
frozen before its runs): a two-dimensional replication of the crossed protocol, a doubled
training budget on the sharp problem, a random-domain diagnostic, and a parameter-matched
DeepONet baseline. Relative L2 test error, five paired seeds, 95% $t$ intervals; negative
differences favour the first arm named. Full tables in
[`results/adaptivity/FOLLOWUP.md`](results/adaptivity/FOLLOWUP.md).

| contrast | difference | 95% CI |
|---|---|---|
| 2-D, mesh effect, linear decoder | −0.0168 | [−0.0197, −0.0140] |
| 2-D, mesh effect, nonlinear decoder | −0.0128 | [−0.0193, −0.0064] |
| 2-D, per-sample against Geo-FNO | −0.0060 | [−0.0095, −0.0024] |
| 2-D, primary interaction | +0.0040 | [−0.0025, +0.0105] |
| Burgers 80 ep, mesh effect, linear | −0.0224 | [−0.0233, −0.0214] |
| Burgers 80 ep, mesh effect, nonlinear | +0.0047 | [+0.0041, +0.0053] |
| random domains, diagnostic decision | **predictor** | oracle chart worse than predicted |

* In two dimensions the mesh effect is **not** confined to linear decoders, which is where
  the one-dimensional study found it; the primary interaction does not separate from zero.
* Doubling the budget strengthens the linear mesh effect but flips the nonlinear one to
  harmful; the interaction change between budgets is not established.
* On random domains the preregistered diagnostic decides the **predictor** is the
  bottleneck: the same model on an oracle chart is worse, so the loss is in optimisation or
  generalisation, not in the chart.
* The DeepONet baseline failed to train on all five seeds (0.566 mean, above the 0.2
  threshold) even at five times the epochs; its contrasts are reported and support no
  comparison. Geo-FNO remains the only external baseline that trained.

Every run is in [`results/adaptivity/`](results/adaptivity/README.md), with the selection
rule, the caveats and the order in which things were decided.

```python
import torch
from dagnese_fno.geometry import equidistributing_chart

x = torch.linspace(-1, 1, 65, dtype=torch.float64)
X, Y = torch.meshgrid(x, x, indexing="ij")
chart = equidistributing_chart(1 + 20 * torch.exp(-200 * (X - 0.3) ** 2)[None])
```

---

## 6. Install

```bash
git clone https://github.com/GiovanniDAgnese-paper/DIF-FNO.git && cd DIF-FNO
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

CPU-only PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## 7. Thirty-second tour

```python
import torch
from dagnese_fno import (DagneseTriangularChart, DagneseEquidistributionLoss,
                         pullback, pushforward, DagneseChartOperator)

t = torch.linspace(-1, 1, 64)
coords = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1)

# 1. the chart itself: injective, det J > 0, exactly invertible
chart = DagneseTriangularChart(hidden=32, n_fourier=3)      # == identity at init
phi, det = chart(coords)
chart.inverse_consistency_error(coords)                     # ~1e-7
chart.certified_det_lower_bound(coords)                     # positive for every weight
chart.inverse_at(phi.reshape(-1, 2)[None])                  # exact, arbitrary points

# 2. transport
f = torch.sin(3 * coords[..., 0])[None]
back = pushforward(pullback(f, phi[None], det[None]), chart.inverse(coords[None]))
(back - f).abs().max()                                      # O(h^2)

# 3. the equidistribution loss: zero iff the mesh equidistributes
loss = DagneseEquidistributionLoss()
monitor = loss.monitor(f, spacing=2 / 63)
loss(monitor, det)                                          # scale free, >= 0

# 4. the operator (exactly the FNO at initialisation)
model = DagneseChartOperator(width=24, modes1=12, modes2=12)
u, aux = model(coords, torch.rand(1, 64, 64))
aux["det_lb"]                                               # certified, > 0
```

End-to-end example: [`examples/quickstart.py`](examples/quickstart.py).

---

## 8. v1 line (kept as an ablation)

The repository grew out of **DIF-FNO** (v1.x): an FNO on a *penalised*
deformation, with the D'Agnese Topological Barrier Loss and a
Lipschitz-certified variant. It is still here — it is the ablation that shows why
a penalty is not a guarantee.

| configuration | folding | min det J | certified bound |
|---|---|---|---|
| `dif-nobar` (no barrier) | **12–22 %** | −19 … −34 | 0 (none) |
| `dif-barrier` | 0.00 % | +0.50 … +0.65 | **0** (none) |
| `dif-certified` (Lipschitz cap) | 0.00 % | +1.06 | 0.42 … 0.52 |
| `chart-fixed` / `chart-eq` (v2) | **0.00 % (structural)** | > 0 | **ε² > 0 for every θ** |

```python
from dagnese_fno import DIFFNO2d, DAgneseBarrierLoss    # the v1 objects
model = DIFFNO2d()
u, xi = model(coords[None], a)
DAgneseBarrierLoss(tau=0.05)(jacobian_det(xi, spacing=2 / 63))
```

The v1 numbers are in [`results/repro/`](results/repro) and were produced with
the original data pipeline; see [`CHANGELOG.md`](CHANGELOG.md) for the four
numerical conventions that changed in 1.1.0 (most importantly: `det J` is a
derivative, so a raw forward difference returns `h² det J` — at `n = 64` the
identity reports `1.0e-3` instead of `1`).

## 9. Repository map

```
src/dagnese_fno/
├── geometry/
│   ├── monotone.py         DagneseTriangularChart  (P5) + exact inverse, inverse_at
│   ├── closed_form.py      equidistributing charts without training (T3-T5)
│   ├── certify.py          det J on one grid, exactly, and on all grids (T6)
│   ├── transport.py        pullback / pushforward / sample_field (P6)
│   └── jacobian.py         spacing-aware Jacobian calculus, v1 certificate (P3, P4)
├── losses/
│   ├── equidistribution.py DagneseEquidistributionLoss (P7)
│   ├── barrier.py          D'Agnese softplus barrier (P2, v1)
│   └── combined.py         MSE + alpha*H1 + lambda*barrier + lambda_eq
├── models/
│   ├── chart_operator.py   DagneseChartOperator  (the operator)
│   ├── adaptive.py         AdaptiveChartOperator (predict, re-mesh, predict)
│   ├── geofno.py           GeoFNO2d, compact baseline
│   ├── spectral.py         SpectralConv2d, TruncatedSpectralConv2d
│   ├── fno.py              FNO2d backbone
│   ├── diffeo.py           v1 deformation (zero-init, Lipschitz cap)
│   └── dif_fno.py          v1 DIFFNO2d
├── data/                   Darcy, Burgers (Cole-Hopf), screened Poisson on random domains
├── analysis/adaptivity.py  adaptivity index, representation floors (T1, T2)
├── evaluation/             paired inference: t/Wilcoxon, CIs, sign test
├── utils/provenance.py     git commit, dataset SHA-256 (every run JSON records it)
├── training/trainer.py     the loop and every reported metric
├── metrics/errors.py       relative L2 / H1 / Hinf, masked
└── cli/                    dif-fno-train, dif-fno-generate-data
scripts/   generate_data.py · train.py · run_benchmark.py · run_chart_study.py
           · make_paper_table.py · report_stats.py · bench_timing.py · make_figures.py
           · run_adaptivity{,_theory}.py · analyse_adaptivity.py · report_kappa.py · ...
tests/     306 tests: every proposition, the solver, the models, end-to-end
docs/      THEORY.md (P1–P8, T1–T6) · DESIGN_NOTES.md (decisions, costs, open questions)
           · REVIEW.md (the adversarial self-review: every defect found and fixed)
           · ANNOUNCEMENT.md (ready-to-publish abstract, thread, venue notes)
paper/     dagnese-chart-operator.tex · adaptive-chart-operator.{tex,pdf} · tables/
results/   study/ (deterministic) · v2/ (paired benchmark) · adaptivity/ (75 paired runs + preregistered follow-up)
           · repro/ (v1, historical)
figures/   study/ · paper/ · repro/
```

## 10. Citation

Cite the archived **DIF-FNO 1.2.0 software** using
[`CITATION.cff`](CITATION.cff) or the entry below. The
[Zenodo record](https://doi.org/10.5281/zenodo.24406366) contains the archived ZIP for
[commit `4e9159d`](https://github.com/GiovanniDAgnese-paper/DIF-FNO/tree/4e9159d68d248dac0de6de6f16f6f7620f173e5a).
Zenodo labels this deposit `v9` in its record history; the software version is `1.2.0`.

The DOI [10.5281/zenodo.22814077](https://doi.org/10.5281/zenodo.22814077)
identifies the earlier DIF-FNO preprint. For archive and versioning details, see
[`docs/ZENODO.md`](docs/ZENODO.md). See also the
[public metadata audit](docs/PUBLIC_RECORDS.md).

```bibtex
@software{dagnese_chart_operator_2026,
  author    = {D'Agnese, Giovanni},
  title     = {The D'Agnese Chart Operator: Certified, Exactly Invertible,
               Adaptively Learned Charts for Neural Operators},
  version   = {1.2.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24406366},
  url       = {https://doi.org/10.5281/zenodo.24406366}
}
```

## 11. License

MIT — see [`LICENSE`](LICENSE).
