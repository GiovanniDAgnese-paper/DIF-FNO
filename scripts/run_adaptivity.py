#!/usr/bin/env python
"""The adaptivity study: one run, or the whole suite of the paper.

Every run is a full replication: seed ``s`` draws its own training and test
functions *and* its own initialisation and data order.  Within a seed all arms
see the same data, the same batches and (for the two-stage arms) start from
bit-identical weights, so arms are compared pairwise.

Arms
----
``one``        FNO on the uniform grid (half the parameters).
``uniform``    two stages, both on the uniform grid -- *the* control: same
               parameters, same cost up to the chart.
``shared``     second stage on one optimal mesh for all inputs (T1).
``sample``     second stage on the closed-form mesh of the input (T3).
``symmetric``  the same with the symmetric composition (geometry problem only).
``uniform+``, ``sample+``
               as above with the *nonlinear* decoder (same parameters): the
               other way around the floor of T2, crossed with the mesh.
``geofno``     Geo-FNO: learned deformation and nonlinear decoder.
``deeponet``   DeepONet: branch--trunk inner product with a parameter-matched
               trunk (1-D problems only); the trunk spans a fixed linear space,
               so T2 applies to it.

Problems
--------
``burgers``    viscous shocks in 1-D (Cole--Hopf);
``geometry``   screened Poisson on a random domain per sample;
``layer``      the 2-D travelling shock of ``docs/FOLLOWUP_PREREG.md``: closed
               form, one direction/position/width per input, queried at three
               time levels through a time channel.

Usage
-----
::

    python scripts/run_adaptivity.py --problem burgers --param 0.003 --arm sample --seed 0
    python scripts/run_adaptivity.py --suite paper --shard 0/2     # resumable
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dagnese_fno.analysis import relative_errors, shared_oracle_chart  # noqa: E402
from dagnese_fno.data import burgers_dataset, layer2d_dataset, screened_dataset  # noqa: E402
from dagnese_fno.models import AdaptiveChartOperator, DeepONet, GeoFNO2d  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PROBLEMS = {
    "burgers": {"grid": (16, 64), "modes": (6, 16), "padding": (4, 0), "chart_mode": "slice",
                "in_fields": 1, "masked": False, "width": 20, "sensors": 512},
    "geometry": {"grid": (32, 32), "modes": (10, 10), "padding": (6, 6), "chart_mode": "full",
                 "in_fields": 2, "masked": True, "width": 20},
    # the 2-D travelling shock of docs/FOLLOWUP_PREREG.md (A1); width 16 was fixed
    # there so that every 2-D arm fits the sandbox budget
    "layer": {"grid": (32, 32), "modes": (10, 10), "padding": (6, 6), "chart_mode": "full",
              "in_fields": 2, "masked": False, "width": 16, "times": (0.5, 1.0)},
}
WIDTH, LAYERS, BATCH, N_TRAIN, N_TEST = 20, 4, 20, 500, 100


def load(problem: str, param: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Input fields ``(S, C, P1, P2)`` and targets; cached under ``data/`` (not in Git)."""
    name = (f"adaptivity_layer_s{seed}.pt" if problem == "layer"
            else f"adaptivity_{problem}_{param:g}_s{seed}.pt")
    path = ROOT / "data" / ".cache" / name
    if path.exists():
        d = torch.load(path)
        return d["fields"], d["u"]
    n = N_TRAIN + N_TEST
    if problem == "burgers":
        d = burgers_dataset(param, n, seed=1000 + seed)
        u = d["u"]
        fields = u[:, :1, None].expand(-1, -1, u.shape[1], -1).clone()
    elif problem == "layer":
        d = layer2d_dataset(n, seed=1000 + seed)
        u, fields = d["u"], d["fields"]
    else:
        d = screened_dataset(param, n, seed=1000 + seed)
        u = d["u"]
        fields = torch.stack([d["distance"], d["source"]], dim=1)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(f".{time.time_ns()}.tmp")
    torch.save({"fields": fields, "u": u}, tmp)
    tmp.replace(path)
    return fields, u


def build(problem: str, arm: str, grid: tuple[int, int]) -> torch.nn.Module:
    p = PROBLEMS[problem]
    if arm == "deeponet":
        if problem != "burgers":
            raise ValueError("the DeepONet baseline is defined on the 1-D problems only")
        return DeepONet(sensors=p["sensors"])
    if arm == "geofno":
        latent = (grid[0] + p["padding"][0], grid[1] + p["padding"][1])
        return GeoFNO2d(in_fields=p["in_fields"], nodes=grid, latent_grid=latent, width=p["width"],
                        modes=p["modes"], n_layers=2 * LAYERS, masked=p["masked"])
    return AdaptiveChartOperator(
        in_fields=p["in_fields"], grid=grid, stages=1 if arm == "one" else 2,
        mesh="uniform" if arm == "one" else arm.rstrip("+"),
        decoder="nonlinear" if arm.endswith("+") else "linear", chart_mode=p["chart_mode"],
        width=p["width"], modes=p["modes"], n_layers=LAYERS, padding=p["padding"],
        masked=p["masked"])


def evaluate(model: torch.nn.Module, fields: torch.Tensor, u: torch.Tensor,
             problem: str | None = None) -> dict:
    """Per-sample test errors, plus the extreme values of ``det J`` over all test meshes.

    On the 2-D layer problem each forward pass answers one query time; the
    per-sample error is the mean of the per-time relative errors (each normalised
    by the norm of its own target), and ``test_by_time`` keeps the per-time means.
    """
    if problem == "layer":
        times = PROBLEMS["layer"]["times"]
        model.eval()
        errs, firsts, los, his, folds = [], [], [], [], []
        with torch.no_grad():
            for k, tk in enumerate(times):
                fk = fields.clone()
                fk[:, 1] = tk
                err, first, lo, hi = [], [], [], []
                for i in range(0, len(u), BATCH):
                    pred, aux = model(fk[i:i + BATCH])
                    err.append(relative_errors(pred, u[i:i + BATCH, k]))
                    if aux.get("first") is not None:
                        first.append(relative_errors(aux["first"], u[i:i + BATCH, k]))
                    if aux.get("chart") is not None:
                        a, b = aux["chart"].det_extrema()
                        lo.append(a)
                        hi.append(b)
                errs.append(torch.cat(err))
                if first:
                    firsts.append(torch.cat(first))
                if lo:
                    los.append(torch.cat(lo))
                    his.append(torch.cat(hi))
                if isinstance(model, GeoFNO2d):
                    folds.append(model.folding(fk).mean())
        e = torch.stack(errs, 1)                                    # (S_test, T)
        out = {"test_errors": e.mean(1).tolist(), "test_mean": float(e.mean()),
               "test_by_time": [float(x.mean()) for x in errs]}
        if firsts:
            out["first_stage_mean"] = float(torch.stack(firsts, 1).mean())
        if los:
            out["det_min"], out["det_max"] = float(torch.cat(los).min()), float(torch.cat(his).max())
        if folds:
            out["folded_fraction"] = float(torch.stack(folds).mean())
        return out
    model.eval()
    err, first, lo, hi = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(u), BATCH):
            pred, aux = model(fields[i:i + BATCH])
            err.append(relative_errors(pred, u[i:i + BATCH]))
            if aux.get("first") is not None:
                first.append(relative_errors(aux["first"], u[i:i + BATCH]))
            if aux.get("chart") is not None:
                a, b = aux["chart"].det_extrema()
                lo.append(a)
                hi.append(b)
    out = {"test_errors": torch.cat(err).tolist(), "test_mean": float(torch.cat(err).mean())}
    if first:
        out["first_stage_mean"] = float(torch.cat(first).mean())
    if lo:
        out["det_min"], out["det_max"] = float(torch.cat(lo).min()), float(torch.cat(hi).max())
    if isinstance(model, GeoFNO2d):
        out["folded_fraction"] = float(model.folding(fields).mean())
        out["samples_with_folds"] = float((model.folding(fields) > 0).double().mean())
    return out


def run(problem: str, param: float, arm: str, seed: int, epochs: int, n2: int | None = None,
        lr: float = 2e-3, verbose: bool = True,
        save_dir: Path | None = None) -> dict:
    p = PROBLEMS[problem]
    grid = p["grid"] if n2 is None else (p["grid"][0], n2)
    fields, u = load(problem, param, seed)
    ftr, utr, fte, ute = fields[:N_TRAIN], u[:N_TRAIN], fields[N_TRAIN:], u[N_TRAIN:]
    torch.manual_seed(seed)
    model = build(problem, arm, grid)
    if arm == "shared":
        uu = utr.reshape(-1, *utr.shape[-2:]) if problem == "layer" else utr
        model.set_shared_mesh(shared_oracle_chart(uu, grid, mode=p["chart_mode"],
                                                  beta=model.beta, cap=model.cap))
    n_par = model.count_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    steps = epochs * (N_TRAIN // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    gen = torch.Generator().manual_seed(seed)                   # data order: same for all arms
    q1, q2 = u.shape[-2:]
    pts = torch.stack(torch.meshgrid(torch.linspace(-1, 1, q1), torch.linspace(-1, 1, q2),
                                     indexing="ij"), -1).reshape(-1, 2)
    t0 = time.time()
    history = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N_TRAIN, generator=gen)
        total = 0.0
        for i in range(0, N_TRAIN, BATCH):
            j = perm[i:i + BATCH]
            if problem == "layer":                              # one query time per pass
                main = loss = 0.0
                for k, tk in enumerate(p["times"]):
                    fk = ftr[j].clone()
                    fk[:, 1] = tk                               # the query time as a channel
                    if arm == "geofno":                         # unbiased random query points
                        q = torch.randint(0, len(pts), (BATCH, 1024))
                        pred, _ = model(fk, pts[q])
                        ref = utr[j][:, k].flatten(1).gather(1, q)
                        step = relative_errors(pred.unsqueeze(1), ref.unsqueeze(1)).mean()
                    else:
                        pred, aux = model(fk)
                        step = relative_errors(pred, utr[j][:, k]).mean()
                        if arm != "one":
                            loss = loss + relative_errors(aux["first"], utr[j][:, k]).mean()
                    main = main + step / len(p["times"])
                    loss = loss + step
                loss = loss / len(p["times"])
            elif arm in ("geofno", "deeponet"):                 # unbiased random query points
                q = torch.randint(0, len(pts), (BATCH, 1024))
                pred, _ = model(ftr[j], pts[q])
                ref = utr[j].flatten(1).gather(1, q)
                loss = relative_errors(pred.unsqueeze(1), ref.unsqueeze(1)).mean()
                main = loss
            else:
                pred, aux = model(ftr[j])
                main = relative_errors(pred, utr[j]).mean()
                loss = main if arm == "one" else main + relative_errors(aux["first"],
                                                                        utr[j]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(main.detach()) * len(j) / N_TRAIN
        history.append(total)
        if verbose and (ep % 10 == 9 or ep == epochs - 1):
            print(f"  epoch {ep + 1:3d} train {total:.4f} ({time.time() - t0:.0f}s)", flush=True)
    seconds = time.time() - t0
    if save_dir is not None:
        job = {"problem": problem, "param": param, "arm": arm, "seed": seed, "lr": lr, "n2": n2}
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / (run_name(job).replace(".json", ".pt")))
    return {
        "problem": problem, "param": param, "arm": arm, "seed": seed, "grid": list(grid),
        "epochs": epochs, "lr": lr, "batch": BATCH, "n_train": N_TRAIN, "n_test": N_TEST,
        "width": p["width"], "layers_per_stage": LAYERS, "modes": list(p["modes"]),
        "parameters": n_par, "train_seconds": seconds, "threads": torch.get_num_threads(),
        "torch": torch.__version__, "train_final": history[-1],
        "train_history": [round(h, 6) for h in history], **evaluate(model, fte, ute, problem),
    }


# arms that are not swept take the rate of the closest swept arm with the same decoder
LR_FROM = {"shared": "uniform", "one": "uniform", "symmetric": "sample", "symmetric+": "sample+",
           "shared+": "sample+"}


def selected_rates(folder: Path = ROOT / "results" / "adaptivity" / "lr") -> dict[str, float]:
    """Rate with the lowest mean test error on seed 100, which no reported run uses.

    The sweep is on Burgers, nu = 0.003; the same rates are used for every other problem.
    """
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    expected = {(j["arm"], j["lr"]) for j in suite("lr")}
    missing = expected - {(r["arm"], r["lr"]) for r in runs}
    if missing:
        raise RuntimeError(f"learning-rate sweep incomplete, missing {sorted(missing)}")
    return {arm: min((r for r in runs if r["arm"] == arm), key=lambda r: r["test_mean"])["lr"]
            for arm in {r["arm"] for r in runs}}


def suite(name: str) -> list[dict]:
    """Ordered list of runs: complete seeds first, so a partial suite is still balanced."""
    if name == "smoke":
        return [{"problem": q, "param": v, "arm": a, "seed": 0, "epochs": 1}
                for q, v in (("burgers", 0.01), ("geometry", 0.05)) for a in ("uniform", "sample")]
    if name == "lr":
        return [{"problem": "burgers", "param": 0.003, "arm": a, "seed": 100, "epochs": 40, "lr": r}
                for r in (4e-3, 2e-3, 8e-3, 1e-3, 1.6e-2, 3.2e-2)
                for a in ("sample+", "uniform+", "sample", "geofno", "uniform")]
    if name == "deeponet_lr":
        return [{"problem": "burgers", "param": 0.003, "arm": "deeponet", "seed": 100,
                 "epochs": 40, "lr": r}
                for r in (4e-3, 2e-3, 8e-3, 1e-3, 1.6e-2, 3.2e-2)]
    if name == "budget":
        # docs/FOLLOWUP_PREREG.md (A2): the seed-0 caveat settled or confirmed at
        # twice the training budget, same rates as the 40-epoch runs.  All four
        # arms of the 2x2 cross, so that the interaction is computable at 80 too.
        lr = selected_rates()
        return [{"problem": "burgers", "param": 0.003, "arm": a, "seed": s, "epochs": 80,
                 "lr": lr[a]} for s in range(5) for a in ("uniform+", "sample+", "sample",
                                                         "uniform")]
    if name == "layer":
        # docs/FOLLOWUP_PREREG.md (A1): the 2-D travelling shock, five paired seeds.
        # No new sweep: the rates selected on Burgers are reused (same architecture
        # and protocol; the geometry problem already reused them), as preregistered.
        lr = selected_rates()
        return [{"problem": "layer", "param": 0.0, "arm": a, "seed": s, "epochs": 40,
                 "lr": lr[LR_FROM.get(a, a)]}
                for s in range(5)
                for a in ("uniform", "uniform+", "shared", "shared+", "sample", "sample+",
                          "geofno")]
    if name != "paper":
        raise ValueError(f"unknown suite {name!r}")
    lr = selected_rates()
    jobs = []

    def add(seed: int, problem: str, param: float, arms: tuple[str, ...], **kw) -> None:
        for arm in arms:
            jobs.append({"problem": problem, "param": param, "arm": arm, "seed": seed,
                         "epochs": 40, "lr": lr[LR_FROM.get(arm, arm)], **kw})

    crossed = ("uniform", "sample", "uniform+", "sample+", "geofno")
    for seed in range(5):                                       # primary comparison
        add(seed, "burgers", 0.003, crossed)
    for seed in range(5):                                       # one random domain per sample
        add(seed, "geometry", 0.02, (*crossed, "symmetric+"))
    for seed in range(5):                                       # smooth control, shared mesh,
        add(seed, "burgers", 0.1, ("uniform+", "sample+"))      # and what refinement would do
        add(seed, "burgers", 0.003, ("shared",))
        add(seed, "burgers", 0.003, ("uniform",), n2=128)
    return jobs


def run_name(job: dict) -> str:
    n2 = f"_n{job['n2']}" if job.get("n2") else ""
    lr = f"_lr{job['lr']:g}" if job.get("lr") else ""
    if job["problem"] == "layer":                               # no parameter of its own
        return f"layer_{job['arm']}{n2}{lr}_s{job['seed']}.json"
    return f"{job['problem']}_{job['param']:g}_{job['arm']}{n2}{lr}_s{job['seed']}.json"


SUITE_OUT = {"budget": "budget", "layer": "layer"}              # subfolder of results/adaptivity


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("smoke", "lr", "deeponet_lr", "budget", "layer", "paper"))
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting at i")
    ap.add_argument("--max-seed", type=int, default=None, help="only seeds up to this one")
    ap.add_argument("--problem", choices=tuple(PROBLEMS), default="burgers")
    ap.add_argument("--param", type=float, default=0.003, help="viscosity or delta")
    ap.add_argument("--arm", default="sample",
                    choices=("one", "uniform", "shared", "sample", "symmetric", "uniform+",
                             "sample+", "symmetric+", "geofno", "deeponet"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3, help="single runs only")
    ap.add_argument("--n2", type=int, default=None, help="override the second grid size")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--save-weights", action="store_true",
                    help="store the trained weights under results/adaptivity/weights")
    ap.add_argument("--out", type=Path, default=None,
                    help="defaults to results/adaptivity/runs, or the suite's own folder")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    if args.suite:
        jobs = suite(args.suite)
        if args.max_seed is not None:
            jobs = [j for j in jobs if j["seed"] <= args.max_seed]
    else:
        jobs = [{"problem": args.problem, "param": args.param, "arm": args.arm,
                 "seed": args.seed, "epochs": args.epochs, "n2": args.n2, "lr": args.lr}]
    out = args.out or ROOT / "results" / "adaptivity" / (SUITE_OUT.get(args.suite, "runs"))
    i, n = (int(v) for v in args.shard.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    for job in jobs[i::n]:
        path = out / run_name(job)
        if path.exists():
            continue
        print(path.stem, flush=True)
        res = run(save_dir=ROOT / "results" / "adaptivity" / "weights" if args.save_weights
                  else None, **job)
        path.write_text(json.dumps(res, indent=1) + "\n")
        print(f"  test {res['test_mean']:.4f} first {res.get('first_stage_mean', float('nan')):.4f}"
              f" params {res['parameters']} {res['train_seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
