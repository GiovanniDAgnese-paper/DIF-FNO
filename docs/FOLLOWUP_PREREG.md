# Preregistration: the follow-up study (Phase 2)

This document fixes the contrasts, arms, seeds, budgets, metrics and decision
rules of the follow-up experiments **before any outcome-bearing run is
launched**.  It is committed to Git together with the analysis script
(`scripts/analyse_followup.py`), the runner extensions
(`scripts/run_adaptivity.py`), the data module (`layer2d.py`), the baseline
(`deeponet.py`) and the diagnostic (`scripts/diagnose_random_domain.py`).  The
history shows the plan entering the repository before the first result exists.

* Version 1 (this file at commit time): the protocol.  §7 lists the compute
  calibration runs that were used only to size the plan, before any contrast
  run; their outputs are stored under `results/adaptivity/exploratory/` with a
  `calibration` note and are not part of any contrast.
* Version 2 (committed before the first contrast run): only the measured
  compute numbers and, if calibration forced one, a sizing change recorded in
  §7.  No arm, seed, contrast, metric or decision rule changes after the first
  outcome-bearing run.

The unit of replication is the **seed**: a seed draws its own data, its own
initialisation and its own data order, and all arms of a seed share them, so
every comparison is paired by seed.  With five seeds the interval for every
contrast is the two-sided 95% Student-t interval over the five paired
differences (`dagnese_fno.evaluation.statistics.paired_test`); no
multiple-comparison correction is applied, and the text reports intervals, not
significance verdicts.  The 100 test functions of a seed are averaged before
any comparison: they are not independent replications.

**Failure handling.**  A run whose test error is not finite or exceeds 0.2 is
reported, never repeated and never removed.  No seed is dropped.  If an arm
fails on some seeds the contrast is computed on all five pairs regardless, and
the failures are stated next to it.  A contrast whose arms do not have all five
seeds is not computed: the analysis script raises.

**No cherry-picking.**  Every arm of every suite below appears in the tables,
including arms where the mesh loses.  Numbers quoted in the paper are generated
by the analysis scripts from the run JSONs; the paper text may add interpretation,
not numbers.

## A1. The 2-D travelling shock (`problem = "layer"`)

The central question of the paper in two dimensions: does the per-sample mesh
help when the sharp feature moves and rotates **per input**?

**Data** (`dagnese_fno.data.layer2d`, closed form).  On $[-1,1]^2$,

$$u_t + u\,(n\cdot\nabla u) = \nu\,(n\cdot\nabla)^2u,\qquad
u(x,0) = b - \tanh\!\big((x\cdot n - c)/(2\nu)\big),\qquad
u(x,t) = u_0(x - b\,t\,n),$$

with $n=(\cos\theta,\sin\theta)$.  Per sample: $\theta\sim U[0,\pi)$,
$c\sim U[-0.6,0.6]$, $b\sim U[0.2,0.6]$, $\nu\sim \log U[0.004,0.02]$; shock
strength 1.  The direction, position, speed and width of the layer all vary per
sample, and the layer moves with $t$.  Grids: evaluation and prediction on
$128\times128$; stage grid $(32,32)$; FNO padding $(6,6)$ (non-periodic square);
modes $(10,10)$; **width 16**; 4 layers per stage; two-stage arms have the same
backbones as in the 1-D study, so within every 2-D comparison all arms are
parameter-identical: 414,274 parameters for every two-stage arm, 547,283 for
Geo-FNO (+32%; the 1-D study carried +21%, the same kind of surplus, and the
exact counts are in every run JSON).  Inputs: two channels, $u_0$ and a constant
query-time channel; the operator answers **one time level per pass**, for
$t\in\{1/2, 1\}$ (two levels, chosen by the calibration rule of §7, not by any
outcome); the chart is built from the first prediction at that time, so the mesh
can move between the time levels of one input.

**Arms** (five paired seeds, 0–4, 40 epochs, AdamW + OneCycle, batch 20,
500 train / 100 test functions, exactly the protocol of the 1-D study):
`uniform`, `uniform+`, `shared`, `shared+`, `sample`, `sample+`, `geofno`.
`shared` is the optimal shared mesh of T1 computed from the training targets of
its seed (all $2\times500$ time slices).  35 runs in total.

**Metric.**  Per sample, the mean of the three per-time relative $L^2$ errors
(each normalised by the norm of its own target); `test_by_time` keeps the
per-time means (exploratory).

**Learning rates.**  No new sweep: the 2-D arms reuse the rates selected on
Burgers (8e-3 for the uniform/shared/linear arms, 1.6e-2 for the per-sample
arms), exactly as the geometry problem already did; `geofno` takes 8e-3.  This
is a risk (the 2-D loss surface is not the 1-D one) and is stated with the
results; a rate is changed after seeing outcomes only if the training itself
fails, and then the change is recorded here and the affected arm is rerun on
**all** seeds, with the original JSONs kept.

**Fixed contrasts** (all differences are error(first) − error(second), so
negative favours the first):

1. mesh effect, linear decoder: `sample` − `uniform`;
2. mesh effect, nonlinear decoder: `sample+` − `uniform+`;
3. shared against uniform: `shared` − `uniform`;
4. shared+ against uniform+: `shared+` − `uniform+`;
5. decoder effect, uniform mesh: `uniform+` − `uniform`;
6. decoder effect, per-sample mesh: `sample+` − `sample`;
7. interaction (primary): $(\text{sample+} - \text{uniform+}) -
   (\text{sample} - \text{uniform})$, paired;
8. per-sample against Geo-FNO: `sample+` − `geofno`;
9. uniform+ against Geo-FNO: `uniform+` − `geofno`.

Exploratory: per-time errors, per-$\nu$ strata, `det_min`/`det_max` of the
trained charts (reported as safety evidence), folded fraction of Geo-FNO.

## A2. Twice the training budget (settling the seed-0 caveat)

Burgers, $\nu=0.003$, seeds 0–4, the **same rates** as the stored 40-epoch runs
(OneCycle stretches automatically): 80 epochs for all four arms of the 2×2 cross
— `uniform`, `uniform+`, `sample`, `sample+` — 20 runs, written to
`results/adaptivity/budget/`.  Nothing else changes: same data, initialisation,
data order, selection rule and architecture as the stored runs.

**Fixed contrasts:** mesh effect per decoder at 80 epochs; interaction at 80
epochs; each arm's 80 against its own stored 40 (paired per seed); the change of
the interaction, 80 against 40 (paired per seed).  If the 80-epoch comparison
remains mixed (the nonlinear mesh effect straddling zero, or the seed-0 failure
reappearing), the paper says exactly that.

## A3. The random-domain diagnostic (one question)

On the geometry benchmark the per-sample mesh was worse than the uniform grid
(+18% linear, +22% nonlinear).  One question: is the loss caused by the **chart**
(the mesh built from the first prediction misses the boundary) or by the
**predictor** (optimisation or generalisation with a per-sample mesh present)?

Protocol: retrain the five `sample` (linear) runs with `--save-weights`
(weights are not committed; they are reproduced from the seed), then
`scripts/diagnose_random_domain.py` measures, on all 100 test samples of every
seed:

* `err_pred` — the trained model with its own chart;
* `err_oracle` — the same trained model, with the chart its own pipeline builds
  from the **true target** instead of `v0` (same monitor, $\beta$, cap,
  smoothing);
* `floor_pred`, `floor_oracle` — the interpolation error of the target on the
  predicted and the oracle chart (representation only, no network);
* `enrich` — predicted-chart nodes within 0.15 of the boundary, relative to the
  uniform grid's nodes (1 = no enrichment);
* `det_min` — smallest `det J` of the predicted charts.

**Decision rule, fixed now:** the chart is the bottleneck iff
`err_oracle − err_pred ≤ 0` **and** `|err_oracle − err_pred| ≥
(floor_pred − floor_oracle)/2`; otherwise the failure is optimisation or
generalisation.  The rule and all five means are reported whichever way it goes.

## A4. A parameter-matched DeepONet baseline (if compute allows)

A re-implementation of Lu et al.'s branch–trunk DeepONet on the sharp Burgers
problem: branch MLP on the 512 sensors of $u_0$, trunk MLP on $(t,x)$, inner
product with $p=128$ basis functions, one learnable bias; GELU; 620,241
parameters against 620,778 for the two-stage arms (within 0.1%; exact counts in
the JSONs).  It is trained **exactly like Geo-FNO** (random 1024 query points
per batch, per-point relative error) and evaluated on the full $16\times512$
grid like every other arm; the trunk spans a fixed 128-dimensional space, so
T2's floor applies to it.

Rates: the standard six-rate sweep on seed 100 (`--suite deeponet_lr`,
selection rule unchanged), then five paired seeds at 40 epochs.

**Fixed contrasts:** `deeponet` − `uniform+`, `deeponet` − `sample+`,
`deeponet` − `uniform`.

This baseline is run **only if the total compute of A1–A3 has left enough of
the sandbox budget**; if it has not, the paper says so and Geo-FNO stays the
only external baseline.

## Presentation rules that bind the paper

* The main comparison tables contain only fair comparisons.  The Geo-FNO rows
  of the geometry (random-domain) problem move to a footnote/appendix marked
  "not a fair test", as the results README already explains.
* The 2-D section states that its contrasts were preregistered in this
  document, that the diagnostic and the budget check were fixed in advance, and
  what remains exploratory.
* The statistics paragraph keeps to the facts: paired t intervals over five
  seeds; no seed dropped; failed runs reported; exploratory numbers labelled.

## 7. Compute calibration (before launch; no outcomes)

Timing runs, used only to size the suites (stored under
`results/adaptivity/exploratory/` with a `calibration` note, two epochs each on
one CPU thread of this sandbox, seed 0, and excluded from every contrast):

| arm | s / epoch | extrapolated 40-epoch run |
|---|---|---|
| `layer`, `sample` (linear) | 9.1 | ~6.1 min |
| `layer`, `uniform+` (nonlinear) | 23.9 | ~16.0 min |
| `layer`, `geofno` | 15.5 | ~10.3 min |
| `burgers`, `deeponet` (3 epochs) | 1.7 | ~1.2 min + evaluation |

**Rule applied.**  The preregistered threshold (any 40-epoch `layer` run over
20 minutes) was met by the nonlinear arms at three time levels (~24 min), so the
number of time levels drops from three to two: $t\in\{1/2, 1\}$, and nothing
else changed.  Consequence: the $u_t$-related reading of the results (how the
error grows with the query time) is restricted to two levels, and the layer
displacement between the levels is $b\,t\in[0.1,0.6]$.

**Compute plan this fixes:** layer suite 35 runs ≈ 6.4 h; budget suite 20 runs ≈
3.7 h; DeepONet sweep + five seeds ≈ 0.4 h; diagnostic retrains (5 × `sample`,
`--save-weights`) ≈ 0.5 h; about 11 h of serial CPU time, run sequentially
because the sandbox has one core.

Version 2 (this version) is the frozen protocol.  No arm, seed, contrast, metric
or decision rule changed between version 1 and version 2; the only edit is the
measured compute table above and the two time levels it forced.
