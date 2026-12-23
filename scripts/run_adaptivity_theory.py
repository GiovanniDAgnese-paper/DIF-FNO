#!/usr/bin/env python
"""Everything the adaptivity study can say *before* training a network.

Deterministic given the data seeds; no optimisation of an operator is involved.

``predictions``   indices (T1), floors (T2) and mesh representation errors on the
                  test functions of the benchmark; the shared mesh is computed
                  from the training functions, as in the experiment.
``shared``        the apparent gain of a shared mesh against the number of
                  functions it was fitted to (T1, corollary for stationary laws).
``refinement``    representation error against the number of nodes.
``separation``    the travelling-layer theorem, measured floors next to bounds.
``certificates``  parameter-free floor, version 1.2 bound, exact infimum and the
                  all-resolution certificate (T6) of charts of growing strength.
``closed_form``   the chart version 1.2 trains by gradient descent, against the
                  closed form (T3), on the three fields of the P7 study.

Usage: ``python scripts/run_adaptivity_theory.py``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_adaptivity as bench  # noqa: E402
import run_chart_study as v12  # noqa: E402
from dagnese_fno.analysis import (  # noqa: E402
    adaptivity_index,
    best_approximation_floor,
    optimal_linear_floor,
    oracle_chart,
    relative_errors,
    round_trip,
    shared_oracle_chart,
)
from dagnese_fno.geometry import (  # noqa: E402
    DagneseTriangularChart,
    equidistributing_chart,
    grid_certificate,
    resolution_certificate,
)
from dagnese_fno.geometry.closed_form import TriangularMap, identity_map, sample_bilinear  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASES = [("burgers", 0.1), ("burgers", 0.01), ("burgers", 0.003), ("burgers", 0.001),
         ("geometry", 0.1), ("geometry", 0.02)]
BETA, CAP = 0.8, 30.0


def predictions(seeds: tuple[int, ...] = (0, 1, 2)) -> list[dict]:
    rows = []
    for problem, param in CASES:
        spec, acc = bench.PROBLEMS[problem], []
        for seed in seeds:
            fields, u = bench.load(problem, param, seed)
            tr, te = u[:bench.N_TRAIN].double(), u[bench.N_TRAIN:].double()
            fac = ((fields[bench.N_TRAIN:, 0] > 0).double() if spec["masked"] else None)
            one = 1.0 if fac is None else fac
            grid, mode, b = spec["grid"], spec["chart_mode"], len(te)
            sh = shared_oracle_chart(tr, grid, mode, BETA, CAP)
            sh = TriangularMap(sh.g[:1].expand(b, -1), sh.h[:1].expand(b, -1, -1))

            def err(chart, te=te, one=one):
                return float(relative_errors(one * round_trip(te, chart), te).mean())

            r = {
                "uniform": err(identity_map(b, grid, te)),
                "floor": float(best_approximation_floor(te, grid, fac).mean()),
                "shared": err(sh),
                "sample_oracle": err(oracle_chart(te, grid, mode, BETA, CAP)),
                "sample": err(oracle_chart(te, grid, mode, BETA, CAP, smooth=1, source=grid)),
            }
            if mode == "full":
                r["symmetric"] = err(oracle_chart(te, grid, mode, BETA, CAP, smooth=1,
                                                  symmetric=True, source=grid))
            else:
                r["linear_floor"] = float(optimal_linear_floor(te, grid[1]).mean())
                ix = adaptivity_index(torch.cat([tr, te]), 2.0 / (te.shape[-1] - 1))
                r["index_shared"], r["index_sample"] = ix.gain_shared, ix.gain_sample
            acc.append(r)
        rows.append({"problem": problem, "param": param, "grid": list(spec["grid"]),
                     **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}})
        print(rows[-1], flush=True)
    return rows


def shared_overfit(nu: float = 0.003, sizes=(50, 100, 200, 400, 600)) -> list[dict]:
    """In-sample index of the shared mesh, and its representation error on fresh functions."""
    u = bench.load("burgers", nu, 0)[1].double()
    test = bench.load("burgers", nu, 1)[1][bench.N_TRAIN:].double()
    grid, b = bench.PROBLEMS["burgers"]["grid"], len(test)
    uni = float(relative_errors(round_trip(test, identity_map(b, grid, test)), test).mean())
    rows = []
    for s in sizes:
        c = shared_oracle_chart(u[:s], grid, "slice", BETA, CAP)
        ci = TriangularMap(c.g[:1].expand(b, -1), c.h[:1].expand(b, -1, -1))
        k = min(s, 100)
        own = u[:k]
        cs = TriangularMap(c.g[:1].expand(k, -1), c.h[:1].expand(k, -1, -1))
        ref = float(relative_errors(round_trip(own, identity_map(k, grid, own)), own).mean())
        rows.append({
            "functions": s, "index_shared": adaptivity_index(u[:s], 2 / 511).gain_shared,
            "index_sample": adaptivity_index(u[:s], 2 / 511).gain_sample,
            "gain_in_sample": ref / float(relative_errors(round_trip(own, cs), own).mean()),
            "gain_held_out": uni / float(relative_errors(round_trip(test, ci), test).mean())})
    return rows


def refinement(nu: float = 0.003, sizes=(16, 32, 64, 128, 256)) -> list[dict]:
    u = bench.load("burgers", nu, 0)[1].double()
    tr, te = u[:bench.N_TRAIN], u[bench.N_TRAIN:]
    b, nt = len(te), te.shape[1]
    rows = []
    for n in sizes:
        g = (nt, n)
        c = shared_oracle_chart(tr, g, "slice", BETA, CAP)
        c = TriangularMap(c.g[:1].expand(b, -1), c.h[:1].expand(b, -1, -1))
        rows.append({
            "n": n,
            "uniform": float(relative_errors(round_trip(te, identity_map(b, g, te)), te).mean()),
            "linear_floor": float(optimal_linear_floor(te, n).mean()),
            "shared": float(relative_errors(round_trip(te, c), te).mean()),
            "sample": float(relative_errors(
                round_trip(te, oracle_chart(te, g, "slice", BETA, CAP)), te).mean())})
    return rows


def separation(sizes=(8, 16, 32, 64, 128)) -> list[dict]:
    """``tanh(x/nu) - x tanh(1/nu)`` at a uniformly random position, ``nu = 1/(10 n)`` and 1e-4."""
    rows = []
    p = 2**19
    x = -1 + 2 * torch.arange(p, dtype=torch.float64) / p
    for n in sizes:
        for nu in (1 / (10 * n), 1e-4):
            prof = torch.tanh(x / nu) - x * math.tanh(1 / nu)
            power = 2 * (torch.fft.rfft(prof).abs() / p) ** 2
            eig = torch.repeat_interleave(power[1:], 2).sort(descending=True)[0]
            q = np.linspace(0, 1, n // 2 + 1)
            half = -nu * np.log1p(-q * -math.expm1(-1 / nu))
            half[-1] = 1.0
            mesh = np.concatenate([-half[:0:-1], half])

            def f(z, v=nu):
                return np.tanh(z / v) - z * math.tanh(1 / v)

            z, w = np.polynomial.legendre.leggauss(48)
            a, c = mesh[:-1, None], mesh[1:, None]
            s = 0.5 * (a + c) + 0.5 * (c - a) * z
            e = f(a) + (f(c) - f(a)) * (s - a) / (c - a) - f(s)
            rows.append({
                "n": n, "nu": nu, "linear_rms": float(eig[n:].sum().sqrt()),
                "linear_bound": math.sqrt(1 / (8 * n)),
                "adaptive_l2": float(np.sqrt(((e**2) @ w * 0.5 * (c - a)[:, 0]).sum())),
                "adaptive_sup": float(np.abs(e).max()), "adaptive_sup_bound": 16 / n**2})
    return rows


def certificates(strengths=(0.0, 0.3, 1.0, 3.0), seeds=(0, 1, 2), n_cells: int = 256) -> list[dict]:
    rows = []
    for s in strengths:
        for seed in seeds:
            torch.manual_seed(seed)
            c = DagneseTriangularChart(identity_init=False)
            with torch.no_grad():
                for p in c.nets[0][-1].parameters():
                    p.mul_(3 * s)
            t0 = time.time()
            exact = {n: float(grid_certificate(c, v12.grid(n))) for n in (64, 256)}
            t1 = time.time()
            res = resolution_certificate(c, n_min=64, n_cells=n_cells)
            t2 = time.time()
            c = c.double()
            dbl = [float(grid_certificate(c, v12.grid(n, dtype=torch.float64)))
                   for n in (64, 97, 128, 256)]
            old = float(c.certified_det_lower_bound(v12.grid(64, dtype=torch.float64)))
            rows.append({"strength": s, "seed": seed, "parameter_free": c.min_increment**2,
                         "v12_bound": old, "exact_64": exact[64], "exact_256": exact[256],
                         "all_resolutions": res.det_lower_bound, "infimum_seen": min(dbl),
                         "sound": res.det_lower_bound <= min(dbl) + 1e-12,
                         "seconds_exact": (t1 - t0) / 2, "seconds_interval": t2 - t1})
    return rows


def trained_certificates(n: int = 64, steps: int = 600, cells=(128, 256, 512)) -> list[dict]:
    """T6 at trained parameters: charts fitted by gradient descent, not randomised ones."""
    rows = []
    for kind in ("boundary_layer", "ridge", "smooth"):
        chart = v12.fits_equidistributed_chart(kind, n=n, steps=steps)["chart"].double()
        d = torch.float64
        exact = {m: float(grid_certificate(chart, v12.grid(m, dtype=d)))
                 for m in (n, n + 1, 97, 2 * n, 4 * n)}
        row = {"field": kind, "n_min": n, "steps": steps, "exact_inf": exact,
               "parameter_free": chart.min_increment**2,
               "v12_bound": float(chart.certified_det_lower_bound(v12.grid(n, dtype=d)))}
        for c in cells:
            t0 = time.time()
            row[f"all_resolutions_{c}"] = resolution_certificate(chart, n, c).det_lower_bound
            row[f"seconds_{c}"] = time.time() - t0
        row["sound"] = all(row[f"all_resolutions_{c}"] <= min(exact.values()) + 1e-12
                           for c in cells)
        rows.append(row)
        print(row, flush=True)
    return rows


def closed_form(n: int = 64, fine: int = 192, steps: int = 600) -> list[dict]:
    """T3 against the trained chart: same monitor, same class, same resolution.

    ``v12.monitor_of`` uses undivided differences, so it depends on the grid it is
    evaluated on.  Both charts must therefore be built from, and scored with, the
    monitor the trained chart was fitted to (``fit["monitor"]``), not one recomputed
    on the fine grid.  ``rms_curvature`` uses another monitor and is not a like-for-like
    comparison.
    """
    rows = []
    for kind in ("boundary_layer", "ridge", "smooth"):
        t0 = time.time()
        fit = v12.fits_equidistributed_chart(kind, n=n, fine=fine, steps=steps)
        t_fit = time.time() - t0
        f = v12.field_with_feature(fine, kind).double()[None]
        mon = fit["monitor"].double()[None]
        t0 = time.time()
        for _ in range(20):
            chart = equidistributing_chart(mon / mon.mean(), (n, n))
        t_cf = (time.time() - t0) / 20
        trained = fit["chart"]
        with torch.no_grad():
            coords = v12.grid(n)
            g, h = trained._knots(coords, None, 0)
        tm = TriangularMap(2 * g.reshape(1, n).double() - 1, 2 * h.reshape(1, n, n).double() - 1)

        def rms(c, f=f):
            return float((round_trip(f, c) - f).pow(2).mean().sqrt())

        def loss(c, mon=mon):
            mass = sample_bilinear(mon, *c.nodes()) * c.nodal_det()
            return float((mass / mass.mean() - 1).pow(2).mean())

        ident = identity_map(1, (n, n), f)
        rows.append({"field": kind, "steps": steps,
                     "loss_identity": loss(ident), "loss_trained": loss(tm),
                     "loss_closed": loss(chart),
                     "rms_uniform": rms(ident), "rms_trained": rms(tm), "rms_closed": rms(chart),
                     "rms_curvature": rms(oracle_chart(f, (n, n), "full", BETA, CAP)),
                     "seconds_trained": t_fit, "seconds_closed": t_cf})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "adaptivity" / "theory.json")
    args = ap.parse_args()
    parts = {"predictions": predictions, "shared": shared_overfit, "refinement": refinement,
             "separation": separation, "certificates": certificates,
             "trained_certificates": trained_certificates, "closed_form": closed_form}
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name, fn in parts.items():
        if args.only is None or name in args.only:
            t0 = time.time()
            out[name] = fn()
            print(f"{name}: {time.time() - t0:.0f}s", flush=True)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
