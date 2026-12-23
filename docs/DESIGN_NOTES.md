# Design notes: from DIF-FNO to the D'Agnese Chart Operator

This note records *why* the v2 object exists, what it buys, what it costs, and
what it does not buy.  It is deliberately blunt: the v1 line was published with
an over-claimed table, and the v2 line is built so that the same mistake cannot
be repeated silently.

---

## 1. The defect of v1, stated precisely

DIF-FNO v1 learns $\phi_\psi(\xi)=\xi+s\,r_\psi(\xi,z)$ and penalises
$\det J_\phi\le0$ with a softplus barrier.

Three separate problems, in increasing order of severity:

1. **A penalty is not a constraint.** For any finite $\lambda$, a large enough
   data gradient folds the grid.  Measured on v1: `dif-nobar` folds
   $12$–$22\%$ of the cells; `dif-barrier` folds $0.00\%$ — the barrier works,
   but by making folding unattractive, not impossible.
2. **The certified variant shrinks the class.** The only v1 *theorem*
   ($\det J\ge(1-\kappa L)^2$) requires $\mathrm{Lip}(r)\le L$ with
   $\kappa L<1$. With pointwise conditioning the measured
   $\kappa=\sqrt{1+\max\|\nabla a\|^2}\approx 4\cdot10^{1}$ (THEORY P3), so
   $L<2.5\cdot10^{-2}$: the map is confined to an infinitesimal neighbourhood of
   the identity.  The v1 certified runs deform the grid by $0.28$–$0.49$ only
   because they use *global* conditioning, and even then the certificate
   $(1-L)^2\in[0.42,0.52]$ is obtained by capping the residual's Lipschitz
   constant, which also caps the deformation.
3. **The chart had no job.** Nothing in v1 said *where* the grid should deform.
   The learned deformation was whatever the data term happened to prefer, and
   the v4 configuration settled on a displacement of $0.03$ — 1.5 % of the
   domain.  A vacuous deformation with a valid certificate is still vacuous.

v2 addresses (1) by construction, (2) by a parametrisation whose certificate
does not involve a Lipschitz constant, and (3) by a loss with a classical
meaning.

---

## 2. What is genuinely new in v2

| # | object | novel? | why |
|---|---|---|---|
| 1 | triangular chart from positive increments | **partly** | triangular/coupling maps are standard in flows (Real NVP, autoregressive flows).  New here: the *mesh* interpretation, the explicit floor $\varepsilon^2$, exact identity at initialisation, and the fact that the two diagonal entries are the quantities the discretisation needs. |
| 2 | operator evaluated on the chart | **no** | that is Geo-FNO's idea (a learned deformation to a computational space).  The difference is certification and the objective. |
| 3 | D'Agnese Equidistribution Loss | **partly** | the *criterion* is classical (de Boor; Huang–Russell).  New: the exact functional (normalised variance of monitor mass), its characterisation and its use as a differentiable objective for a *neural* mesh, with a demonstration that gradient descent recovers the classical mesh. |
| 4 | the combination | **yes** | a certified chart + an equidistribution objective + an operator that is exactly the baseline at $t=0$. |

We should not claim 1 or 3 as new mathematics.  The contribution is the
*construction* (a class in which the guarantee is free) and the *empirical
programme* (what it costs, what it buys, when it does nothing).

---

## 3. Design decisions and their evidence

### 3.1 Positive increments, not a softplus or a tanh

* Softplus: $\mathrm{softplus}(-100)=0$ in float32 → folded cell.
* Pure softmax: underflows at logit span $\gtrsim90$ → measured $24$–$99\%$ folded
  cells at parameter scale $10^2$.
* Mixture $(1-\varepsilon)\mathrm{softmax}+\varepsilon/K$ with $\varepsilon=10^{-3}$:
  zero folded cells in every adversarial row, and exact identity at
  initialisation preserved.
* $\varepsilon=10^{-6}$ is *mathematically* fine and *numerically* dead: the
  cumulative sum absorbs the increment ($O(\varepsilon_{32})$ absolute error per
  term) and the knots come back with a repeated value — a folded cell created by
  arithmetic.

### 3.2 $\det J$ as a product, never $ad-bc$

A strongly stretched cell has $|ad|$ and $|bc|$ differing by up to $10^6$; the
difference loses every digit and can come out negative for a provably
orientation-preserving map.  Symmetrising the determinant (the "obvious fix")
is worse: it returned negative values on oscillating meshes in our first
implementation.  The product form is part of the definition, not an
implementation detail.

### 3.3 The chart is the identity at initialisation

This is what makes the ablation honest: at $t=0$ the operator *is* the FNO
($3\cdot10^{-8}$ from interpolation round-off).  Any difference after training is
attributable to the chart, not to extra capacity or a different init.

### 3.4 Equidistribution as an auxiliary loss, weighted

P7 gives the chart a target, but the target is a *bound* on a representation
error, not the PDE error, and §P7's table shows it can be counterproductive when
the monitor is already uniform ($0.54\times$).  Therefore:

* $\lambda_{\mathrm{eq}}$ is a hyperparameter and its default in the benchmark
  variants is explicit (`0` for `chart-fixed`, `10` for `chart-eq`);
* the identity is always in the class, so a chart that does not help can be
  switched off by the data term;
* the reported `eq_residual_pct` diagnoses whether the term is active at all.

### 3.5 What we chose *not* to do

* No per-sample chart in the main table.  It costs an encoder, doubles the
  inference graph and its benefit is unproven; it exists (`chart-cond`) and is
  reported separately.
* No multi-layer chart in the main table, for the same reason (`chart-deep`).
* No claim of a lower PDE error.  The v1 line already learned that a valid chart
  is not automatically a more accurate one; the v2 benchmark measures it again
  rather than assuming it.

---

## 4. Cost

At $N=64$, batch $10$, two CPU threads (median of a steady-state training step,
`scripts/bench_timing.py`): FNO $47$ ms/step, DAO $131$ ms/step
($\times2.8$), DAO with a per-sample chart $143$ ms/step ($\times3.0$).
Parameters:
$334\,737$ (FNO), $336\,339$ ($+1\,602$, one-layer chart), $341\,275$ (global
conditioning).  The overhead is two bilinear samplings and the knot
construction; it is the price of a chart that cannot fold.

Training time per run at $N=64$, 40 epochs, 100 samples: FNO $\approx39$ s,
DAO $\approx68$ s on two threads.

---

## 5. Open questions (honest list)

The first version of this list had five items. Status now:

1. **When does adaptivity pay?** *Partly answered.* In representation error the leading
   constants of uniform, shared and per-sample meshes are explicit (`docs/THEORY.md`,
   T1), and a shared mesh gains nothing for a translation-invariant family: on held-out
   Burgers solutions it is worse than the uniform grid at every sample size tested
   (`results/adaptivity/theory.json`, `shared`). In the error of a trained operator the
   answer also depends on the decoder. Over five paired seeds the per-sample mesh lowers
   the error by 36 % on sharp Burgers solutions with a linear decoder; with a nonlinear one
   no effect is detected, and on smooth solutions it is 31 % worse. *Still open:* a
   sufficient condition. Our two conditions are only necessary, and they give no warning on
   the random domains, where the mesh hurts.
2. **Per-sample charts.** *Benchmark built* (`data/screened.py`: one random domain per
   sample; `data/burgers.py`: one layer position per sample). The answer on random domains
   is negative: 18 % worse with the linear decoder and 22 % with the nonlinear one. The
   training error is slightly lower, so the loss is in generalisation; its cause is not
   isolated.
3. **A certificate at the trained parameters.** *Implemented* (`geometry/certify.py`): the
   exact infimum on one grid, and one lower bound for all grids `N >= n_min`. The second is
   looser than the exact value and applies to `tanh` charts only. On three charts trained by
   the equidistribution loss it certifies 86-96 % of the exact value for every `N >= 64`
   (`theory.json`, `trained_certificates`), against `1e-6` for the parameter-free floor. The
   weights of the v2 benchmark models are not stored, so those charts are not certified.
4. **Composition.** *Open.* Composed charts are certified, but we still have no case where
   several learned layers are better than one.
5. **Non-triangular coupling.** *Implemented* as the symmetric chart, a row-first map
   composed with a column-first map, equidistributing and exactly invertible. It is still a
   composition of two triangular maps, not a general two-dimensional coupling.

---

## 6. What the benchmark actually says, and what it cost to learn it

Three versions of the same benchmark have existed on this branch, and the honest
record matters more than the final number.

1. **Four geometries, twelve paired runs.** Pooled difference for the
   equidistributing chart: `-0.0110` (p = 0.027). But the runs are *nested* in
   geometries: four independent units, four of four negative, sign test
   p = 0.0625. Undefensible at a conference, and extra seeds do not fix it (seeds
   are not independent units either).
2. **Six geometries, eighteen runs, on the branch's own data module.** Two more
   domains (a crack, a plate with two holes) gave 6/6 negative means
   (p = 0.0156) and a pooled `-0.0182` (p = 4e-4), with the ablation
   `eq - chart` at `-0.0073` over 17 of 18 runs.
3. **The same six geometries on `main`'s data package, after the merge.** The
   effect disappears: `-0.0004`, 95 % CI `[-0.018, +0.017]`, 10/18 improving,
   3/6 geometry means negative.

Version 3 is what this repository reports, because `main`'s data package is the
canonical one: it ships SHA-256 sidecars, a bitwise-reproducible generator and
its own tests, and the regenerated datasets match those hashes exactly. The
numbers in version 2 came from masks with different geometry and a coefficient
spectrum with heavier tails (`|k|^{-1.5}` rather than `(k^2+l^2)^{-2}`), i.e. from
data whose solutions *have layers*. Version 2 was not wrong about its own data;
it was wrong to call that data "the benchmark".

**Why the effect vanishes in version 3 — and why that is a result.** The learned
chart barely moves on the canonical data (`min det J` = 0.95 on the star, 0.32 on
the L-shape, 0.45 on the airfoil), against 0.04 on the layer-dominated data of
version 2. The gradient monitor of a log-normal coefficient is dominated by the
jump at the mask boundary, and a smooth Darcy solution has no layer for a mesh to
resolve. This is the negative row of P7 (smooth field: 0.54x, i.e. *worse*)
reappearing in the PDE benchmark: equidistribution is not a universal improver,
and the theory never said it was.

**What survives, and is worth publishing.** The guarantee: 0.00 % folded cells,
worst observed `min det J ≈ 0.321`, a positive certified bound (`>= 0.204`)
and inverse-consistency error `<= 3.6e-7` on the 36 chart runs (54 runs total),
with +0.5 % parameters and ×2.8 wall clock in the CPU timing study. The v1
`dif-nobar` ablation, not the barrier variant, folded 12–22 % of cells across
three domains. The canonical comparison did not detect a significant accuracy
difference against FNO; it does not prove equivalence.
