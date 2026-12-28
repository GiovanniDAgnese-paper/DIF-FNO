# Announcement pack

Use these summaries for the canonical release. The numerical sources are
[`results/v2/STATS.md`](../results/v2/STATS.md),
[`results/study/STUDY.md`](../results/study/STUDY.md) and the separate historical
[v1 benchmark](../results/repro/table.md).

## One line

> Giovanni D'Agnese's DIF-FNO 1.2.0 implements a Fourier neural operator with a
> chart that cannot fold by construction; the paired Darcy benchmark did not
> detect a statistically significant accuracy difference against FNO.

## One line, DIF-FNO 2.0.0

> DIF-FNO 2.0.0 answers when an adaptive mesh helps a neural operator: exact
> leading constants, a closed-form chart that cannot fold and is certified at
> the trained parameters, and a preregistered crossed experiment (75 runs plus
> a 2-D replication, a doubled-budget check, a random-domain diagnostic and a
> DeepONet baseline) that finds the mesh helps only for sharp features with a
> linear decoder, and is harmful on smooth solutions and random domains.

## Short abstract

The **D'Agnese Chart Operator** evaluates a Fourier neural operator on an
adaptively learned triangular chart of the reference square. The chart is
piecewise bilinear, globally injective, and has a positive Jacobian determinant
on cell interiors and a closed-form inverse. At initialisation the operator
recovers its FNO backbone up to floating-point round-off. The optional
**D'Agnese Equidistribution Loss** penalises uneven monitor mass across cells;
it minimises an upper bound on representation error when equidistribution is
attained, not the PDE prediction error.

On six Darcy geometries and three seeds per configuration, `chart-eq` versus
FNO had a mean paired difference in relative L2 of **−0.0004**, with a 95 %
confidence interval **[−0.0179, +0.0172]**. This is not evidence of superiority
or equivalence. All **36 chart runs** (54 runs including the FNO baselines)
reported zero folded cells. In a separate deterministic representation study,
the adaptive mesh helped on a boundary layer and a ridge, but worsened the
error on the tested smooth field.

**Software, manuscript sources and reproduction materials:**
[10.5281/zenodo.24406366](https://doi.org/10.5281/zenodo.24406366).

## Short abstract, DIF-FNO 2.0.0

The 2.0.0 release extends the operator with a **chart that needs no optimisation**:
a parameter-free, closed-form Knothe--Rosenblatt map built from the operator's own
first prediction, whose determinant Jacobian is certified at the trained parameters
for every grid above a given size, in exact rational arithmetic. The theory gives
exact finite-$N$ leading constants for uniform, shared and per-sample meshes, and a
separation between per-sample meshes and any fixed linear space.

The **crossed experiment** varies mesh and decoder independently at equal parameters.
A per-sample mesh lowers the relative $L^2$ error by 36 % on sharp Burgers solutions
with a linear decoder, but is worse on smooth solutions (+31 %) and on a problem with
one random domain per sample (+18 % and +22 %); a shared mesh changes nothing. The
study is extended by a **preregistered follow-up**: a two-dimensional replication where
the mesh effect is no longer confined to linear decoders (the primary interaction stays
mixed), a doubled-budget check that flips the nonlinear mesh effect to harmful, a
random-domain diagnostic that decides the loss comes from the predictor rather than the
chart, and a parameter-matched DeepONet baseline that failed to train. Geo-FNO, re-implemented
and tuned only by learning rate, is more accurate than the per-sample mesh on the sharp
problem. Every contrast, its interval and the decision rule were fixed before the runs.

**Sources and reproduction:** the repository itself; the archived 1.2.0 software is
[10.5281/zenodo.24406366](https://doi.org/10.5281/zenodo.24406366).

## When discussing the old barrier

In the historical benchmark, the variant **without** the barrier (`dif-nobar`)
folded about 12–22 % of cells across three geometries. The softplus-barrier
variant had no observed folding in that test but was **not** structurally
certified. Do not attribute the current chart's proof to the old loss, or use
those historical runs as if they shared the current data pipeline.

## Reproduce or extend

```bash
make stats paper-tables   # reconstruct statistics, tables and figure from archived runs
make study                # deterministic verification, no PDE training
make timing               # measured ≈2.8× training-step wall time at 64² on CPU
python -m pytest          # test suite
```

See [`paper/README.md`](../paper/README.md) for manuscript build instructions.
The software DOI is not a DOI for a peer-reviewed article.
