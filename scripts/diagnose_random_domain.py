#!/usr/bin/env python3
"""The preregistered diagnostic of the random-domain loss (A3 of the preregistration).

One question, decided by quantities fixed in advance: on the geometry benchmark,
is the per-sample mesh's loss against the uniform grid caused by the *chart*
(the mesh built from the first prediction does not locate the boundary well
enough) or by the *predictor* (the networks generalise or optimise worse when a
per-sample mesh is present)?

For every test sample of every seed (the trained `sample`, linear-decoder arm,
weights reproduced from the seed with ``--save-weights``):

* ``err_pred``    the trained model with its own chart (the reported number);
* ``err_oracle``  the *same* trained model on the chart that the model's own
                  pipeline builds from the true target instead of ``v0``
                  (same monitor, ``beta``, ``cap`` and smoothing -- an oracle);
* ``floor_pred`` / ``floor_oracle``
                  the interpolation error of the target on the predicted and the
                  oracle chart -- pure representation, no network;
* ``enrichment``  nodes of the predicted chart within 0.15 of the boundary,
                  relative to the uniform grid's nodes;
* ``det_min``     the smallest ``det J`` of the predicted charts (safety, T4).

Decision rule (fixed in ``docs/FOLLOWUP_PREREG.md``): the chart is the bottleneck
iff ``err_oracle - err_pred <= 0`` and ``|err_oracle - err_pred| >= (floor_pred -
floor_oracle) / 2``; otherwise the failure is optimisation or generalisation.

Usage::

    python scripts/run_adaptivity.py --problem geometry --param 0.02 --arm sample \
        --seed 0 --lr 1.6e-2 --save-weights          # for seeds 0-4, if the weights
                                                     # are not reproduced yet
    python scripts/diagnose_random_domain.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from dagnese_fno.analysis import oracle_chart, relative_errors, round_trip  # noqa: E402
from dagnese_fno.geometry.closed_form import identity_map, sample_bilinear  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BAND = 0.15            # |signed distance| below this counts as "at the boundary"
BATCH = 20
LR = 1.6e-2            # the rate the stored sample runs were trained with


def one_seed(seed: int, weights: Path, param: float) -> dict:
    import run_adaptivity as R  # noqa: PLC0415 (local import)
    name = R.run_name({"problem": "geometry", "param": param, "arm": "sample", "seed": seed,
                       "lr": LR}).replace(".json", ".pt")
    path = weights / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: rerun the training with --save-weights")
    model = R.build("geometry", "sample", R.PROBLEMS["geometry"]["grid"])
    model.load_state_dict(torch.load(path))
    fields, u = R.load("geometry", param, seed)
    fte, ute = fields[R.N_TRAIN:], u[R.N_TRAIN:]
    grid = R.PROBLEMS["geometry"]["grid"]
    model.eval()
    out = {"err_pred": [], "err_oracle": [], "floor_pred": [], "floor_oracle": [],
           "enrich": [], "det_min": []}
    with torch.no_grad():
        for i in range(0, len(ute), BATCH):
            f, target = fte[i:i + BATCH], ute[i:i + BATCH]
            mask = (f[:, 0] > 0).to(torch.float64)
            pred, aux = model(f)
            chart = aux["chart"]
            oracle = oracle_chart(target, grid, mode="full", beta=model.beta,
                                  cap=model.cap, smooth=model.smooth)
            pred_o, _ = model(f, chart_override=oracle)
            out["err_pred"].append(relative_errors(pred, target))
            out["err_oracle"].append(relative_errors(pred_o, target))
            out["floor_pred"].append(relative_errors(mask * round_trip(target, chart), target))
            out["floor_oracle"].append(relative_errors(mask * round_trip(target, oracle), target))
            y1, y2 = chart.nodes()
            d = sample_bilinear(f[:, :1], y1, y2).abs()
            un = identity_map(f.shape[0], grid, f)
            z1, z2 = un.nodes()
            du = sample_bilinear(f[:, :1], z1, z2).abs()
            out["enrich"].append(float((d < BAND).double().mean() / (du < BAND).double().mean()))
            lo, _ = chart.det_extrema()
            out["det_min"].append(lo)
    # enrich is a per-batch float; the rest are per-sample tensors
    res = {k: (float(torch.tensor(v).mean()) if k == "enrich"
               else float(torch.cat(v).mean())) for k, v in out.items()}
    res["seed"] = seed
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--param", type=float, default=0.02)
    ap.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2, 3, 4))
    ap.add_argument("--weights", type=Path, default=ROOT / "results" / "adaptivity" / "weights")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "adaptivity" / "diagnostic")
    args = ap.parse_args()
    per_seed = [one_seed(s, args.weights, args.param) for s in args.seeds]
    mean = {k: float(torch.tensor([r[k] for r in per_seed]).mean())
            for k in ("err_pred", "err_oracle", "floor_pred", "floor_oracle", "enrich", "det_min")}
    d_model = mean["err_oracle"] - mean["err_pred"]
    d_floor = mean["floor_pred"] - mean["floor_oracle"]
    chart_is_the_bottleneck = d_model <= 0 and abs(d_model) >= d_floor / 2
    summary = {
        "problem": "geometry", "param": args.param, "arm": "sample", "seeds": list(args.seeds),
        "per_seed": per_seed, "mean": mean,
        "delta_model": d_model, "delta_floor": d_floor,
        "decision": "chart" if chart_is_the_bottleneck else "predictor",
        "band": BAND, "lr": LR,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "diagnostic.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=1))


if __name__ == "__main__":
    main()
