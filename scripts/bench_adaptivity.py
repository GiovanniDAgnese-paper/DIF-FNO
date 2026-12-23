#!/usr/bin/env python3
"""Wall-clock cost of the pieces of the adaptivity study, on one CPU thread.

Reports the median over repetitions. Run it on an idle machine: the numbers are
meaningless next to other jobs, so the load average is stored with them.

    python scripts/bench_adaptivity.py        # results/adaptivity/timing.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_adaptivity as bench  # noqa: E402

from dagnese_fno.geometry.closed_form import equidistributing_chart, symmetric_chart  # noqa: E402
from dagnese_fno.models.spectral import SpectralConv2d, TruncatedSpectralConv2d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def median_ms(fn, reps: int) -> float:
    fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "adaptivity" / "timing.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    out = {"load_average_1min": os.getloadavg()[0], "threads": 1, "torch": torch.__version__,
           "reps": args.reps, "batch": 20, "spectral_ms": {}, "chart_ms": {}, "forward_ms": {}}
    with torch.no_grad():
        for shape in ((16, 64), (64, 64), (40, 512), (128, 128)):
            x = torch.randn(20, 20, *shape)
            a, b = SpectralConv2d(20, 20, 6, 16), TruncatedSpectralConv2d(20, 20, 6, 16)
            out["spectral_ms"]["x".join(map(str, shape))] = {
                "fft": median_ms(lambda a=a, x=x: a(x), args.reps),
                "truncated": median_ms(lambda b=b, x=x: b(x), args.reps)}
        for name, grid, mode in (("burgers", (16, 64), "slice"), ("geometry", (32, 32), "full")):
            m = torch.rand(20, *grid) + 0.1
            m = m / m.mean((-1, -2), keepdim=True)
            out["chart_ms"][name] = median_ms(
                lambda m=m, g=grid, k=mode: equidistributing_chart(m, g, mode=k), args.reps)
        out["chart_ms"]["geometry_symmetric"] = median_ms(
            lambda m=m: symmetric_chart(m, (32, 32)), args.reps)
        shapes = {"burgers": (1, 16, 512), "geometry": (2, 129, 129)}
        for problem, shape in shapes.items():
            fields = torch.rand(20, *shape)
            arms = ("one", "uniform", "sample", "uniform+", "sample+")
            out["forward_ms"][problem] = {}
            for arm in arms:
                model = bench.build(problem, arm, bench.PROBLEMS[problem]["grid"]).eval()
                out["forward_ms"][problem][arm] = median_ms(
                    lambda f=model, x=fields: f(x), max(3, args.reps // 3))
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
