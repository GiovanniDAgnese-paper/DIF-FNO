# Adaptivity study: status and provenance

* `theory.json`: `scripts/run_adaptivity_theory.py`, no training.
* `lr/`: learning-rate selection, `scripts/run_adaptivity.py --suite lr`. Seed 100 only,
  selected on that seed's test functions. Seed 100 is **not** used in the reported
  comparison (seeds 0-4), so these numbers are for selection, not evidence.

## Interim observation (one seed, sweep incomplete)

Recorded before the multi-seed suite was run, so that it cannot be reframed afterwards.
Burgers, nu = 0.003, relative L2 on the test functions:

* linear decoder: the per-sample mesh is better than the uniform one (0.0517 / 0.0610, lr 2e-3);
* nonlinear decoder: the uniform mesh is better than the per-sample one (0.0348 / 0.0429, lr 4e-3);
* Geo-FNO is better than all of them so far (0.0300, lr 2e-3).

The two rows use different learning rates. If the pattern holds over seeds, a per-sample
mesh is a remedy for the linear decoder and not an advantage in itself.
