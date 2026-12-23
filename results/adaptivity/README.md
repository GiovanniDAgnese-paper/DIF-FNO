# Adaptivity study: status and provenance

* `theory.json`: `scripts/run_adaptivity_theory.py`, no training.
* `lr/`: learning-rate selection, `scripts/run_adaptivity.py --suite lr`. Seed 100 only,
  selected on that seed's test functions. Seed 100 is **not** used in the reported
  comparison (seeds 0-4), so these numbers are for selection, not evidence.

## Interim observation (one seed, first 8 sweep runs)

Recorded before the multi-seed suite was run, so that it cannot be reframed afterwards.
Burgers, nu = 0.003, relative L2 on the test functions:

* linear decoder: the per-sample mesh is better than the uniform one (0.0517 / 0.0610, lr 2e-3);
* nonlinear decoder: the uniform mesh is better than the per-sample one (0.0348 / 0.0429, lr 4e-3);
* Geo-FNO is better than all of them so far (0.0300, lr 2e-3).

The two rows use different learning rates. If the pattern holds over seeds, a per-sample
mesh is a remedy for the linear decoder and not an advantage in itself.

## Selection rule, fixed with 8 of the 20 sweep runs finished

* Each arm gets the learning rate with the lowest mean relative L2 on seed 100, among the
  rates of the sweep; an arm whose best rate is at an end of the sweep is reported as such.
* An arm that was not swept (`shared`, `symmetric`, `one`) takes the rate of the swept arm
  with the same decoder and the closest mesh; this is stated with the results.
* The primary comparison crosses mesh (uniform, per-sample) with decoder (linear, nonlinear)
  on Burgers, nu = 0.003, seeds 0-4, paired by seed. Everything else is secondary.

Amendment after 20 of 20 runs: all five arms were best at the highest rate, 8e-3, so the
optimum was not bracketed. The sweep was extended to 1.6e-2 and 3.2e-2 for every arm, before
any run of the reported comparison. The selection rule is unchanged.

Result of the extended sweep (30 runs): every arm is bracketed. Selected rates: 8e-3 for
`uniform`, `uniform+` and `geofno`; 1.6e-2 for `sample` and `sample+`. At 3.2e-2 `uniform`
and `sample+` fail to train (relative L2 about 0.35), so the rate of `sample+` is one
factor of two below failure; failed runs of the comparison are reported, not repeated.

## Interim note on the multi-seed runs (12 of 75 finished)

`uniform+` is not reliable: seed 1 gives 0.0314 and seed 0 gives 0.0578, the level of the
linear decoder. The interim observation above rested on one seed on which it trained well.
No run is repeated or removed, and the arm is reported with all its seeds.

## Primary comparison (complete: 25 runs, seeds 0-4, Burgers nu = 0.003)

Analysed with the script committed before the runs finished (`bd18185`).

* Linear decoder: the per-sample mesh lowers the error by 0.0201 [0.0195, 0.0208], 36 %.
* Nonlinear decoder: no mesh effect detected, -0.0011 [-0.0143, +0.0122]. The mean hides two
  outcomes: the uniform mesh is better on four seeds (by 0.003 to 0.005) and on seed 0 it
  stays at the level of the linear decoder (0.0578 against 0.0378).
* Interaction (primary): +0.0191 [+0.0054, +0.0327], p = 0.018.
* Geo-FNO is better than every arm, 0.0260 against 0.0355 for the per-sample mesh, with 21 %
  more parameters and 2.6 times the training time of the linear-decoder arms.

This replaces the one-seed observation at the top of this file: "the uniform mesh is better
than the per-sample one" with a nonlinear decoder is not supported as a statement about means.

## Random domains, note at 35 of 75 runs

* **The Geo-FNO rows of the geometry problem are not a fair test of Geo-FNO** and support no
  claim against it. The re-implementation reads the whole square, not points inside the
  domain as the published method does; part of its random training points lie outside the
  domain, where the target is zero; its rate was tuned on Burgers only; and its training
  error is still falling at the last epoch.
* On the two seeds finished so far the per-sample mesh is *worse* than the uniform grid
  (0.059 / 0.050 and 0.048 / 0.039). This is the problem that was built because a per-sample
  mesh was expected to have something to adapt to.
