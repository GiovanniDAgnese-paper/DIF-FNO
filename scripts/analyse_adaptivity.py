#!/usr/bin/env python3
"""Tables of the adaptivity study, from the run JSONs only.

The contrasts below were fixed before any multi-seed run had finished. The unit of
replication is the seed: a seed draws its own data, initialisation and data order, and all
arms share it, so every comparison is paired by seed. The 100 test functions of a seed are
averaged first; they are not independent replications of the training.

    python scripts/analyse_adaptivity.py            # results/adaptivity/{summary.json,TABLE.md}
                                                    # and paper/tables/adaptivity.tex
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dagnese_fno.evaluation.statistics import paired_test, t_interval  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAILED = 0.2          # relative L2 above this: the run did not train (sweep: 0.34-0.35)
LABEL = {"uniform": "uniform mesh, linear decoder", "sample": "per-sample mesh, linear decoder",
         "uniform+": "uniform mesh, nonlinear decoder",
         "sample+": "per-sample mesh, nonlinear decoder",
         "symmetric+": "symmetric per-sample mesh, nonlinear decoder",
         "shared": "shared mesh, linear decoder", "geofno": "Geo-FNO (re-implementation)",
         "uniform_n128": "uniform mesh, linear decoder, 128 nodes"}
# (name, a, b): the difference is error(a) - error(b), so negative favours a
CONTRASTS = [("mesh effect, linear decoder", "sample", "uniform"),
             ("mesh effect, nonlinear decoder", "sample+", "uniform+"),
             ("decoder effect, uniform mesh", "uniform+", "uniform"),
             ("decoder effect, per-sample mesh", "sample+", "sample"),
             ("best uniform against Geo-FNO", "uniform+", "geofno"),
             ("per-sample against Geo-FNO", "sample+", "geofno"),
             ("symmetric against triangular mesh", "symmetric+", "sample+"),
             ("shared against uniform mesh", "shared", "uniform"),
             # added after the results were seen, so that the text can quote an interval
             ("per-sample, 64 nodes, against uniform, 128 nodes (post hoc)", "sample",
              "uniform_n128")]


def load(folder: Path) -> dict:
    """``{(problem, param): {arm: {seed: run}}}``; a duplicate or a non-finite run is an error."""
    out: dict = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        arm = r["arm"]
        if arm == "deeponet":        # follow-up baseline A4; not a Phase 1 arm (analyse_followup.py)
            continue
        default = {"burgers": 64, "geometry": 32}[r["problem"]]
        if r["grid"][1] != default:
            arm += f"_n{r['grid'][1]}"
        if not math.isfinite(r["test_mean"]):
            raise ValueError(f"{path.name}: test error is not finite")
        cell = out.setdefault((r["problem"], r["param"]), {}).setdefault(arm, {})
        if r["seed"] in cell:
            raise ValueError(f"{path.name}: duplicate run")
        cell[r["seed"]] = r
    return out


def compare(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError(f"unpaired seeds: {sorted(set(a) ^ set(b))}")
    seeds = sorted(a)
    return paired_test([a[s]["test_mean"] for s in seeds], [b[s]["test_mean"] for s in seeds])


def analyse(runs: dict, n_seeds: int) -> list[dict]:
    out = []
    for (problem, param), arms in sorted(runs.items()):
        block = {"problem": problem, "param": param, "arms": {}, "contrasts": {}}
        for arm, cell in arms.items():
            if len(cell) != n_seeds:
                raise ValueError(f"{problem} {param} {arm}: {len(cell)} of {n_seeds} seeds")
            err = [cell[s]["test_mean"] for s in sorted(cell)]
            mean, lo, hi = t_interval(err)
            block["arms"][arm] = {
                "mean": mean, "ci": [lo, hi], "per_seed": err,
                "failed": int(sum(e > FAILED for e in err)),
                "train": float(np.mean([c["train_final"] for c in cell.values()])),
                "parameters": next(iter(cell.values()))["parameters"],
                "seconds": float(np.mean([c["train_seconds"] for c in cell.values()])),
                "det_min": min((c["det_min"] for c in cell.values() if c.get("det_min")
                                is not None), default=None)}
        for name, a, b in CONTRASTS:
            if a in arms and b in arms:
                block["contrasts"][name] = compare(arms[a], arms[b])
        if all(k in arms for k in ("uniform", "sample", "uniform+", "sample+")):
            seeds = sorted(arms["uniform"])
            linear = [arms["sample"][s]["test_mean"] - arms["uniform"][s]["test_mean"]
                      for s in seeds]
            nonlin = [arms["sample+"][s]["test_mean"] - arms["uniform+"][s]["test_mean"]
                      for s in seeds]
            block["contrasts"]["interaction (primary)"] = paired_test(nonlin, linear)
        out.append(block)
    return out


def _row(res: dict) -> tuple[float, float, float, float]:
    return (res["mean_diff"], res["ci_low"], res["ci_high"], res["t_pvalue"])


def markdown(blocks: list[dict]) -> str:
    lines = ["# Adaptivity study", "", "Generated by `scripts/analyse_adaptivity.py`; do not edit.",
             "Relative L2 error on test functions, mean over seeds with a 95% t interval.", ""]
    for b in blocks:
        lines += [f"## {b['problem']}, parameter {b['param']:g}", "",
                  "| arm | test | 95% CI | train | failed seeds | parameters | training s |",
                  "|---|---|---|---|---|---|---|"]
        for arm, v in sorted(b["arms"].items(), key=lambda kv: kv[1]["mean"]):
            lines.append(f"| {LABEL.get(arm, arm)} | {v['mean']:.4f} | "
                         f"[{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] | {v['train']:.4f} | "
                         f"{v['failed']} | {v['parameters']:,} | {v['seconds']:.0f} |")
        lines += ["", "| contrast (negative favours the first) | difference | 95% CI | p |",
                  "|---|---|---|---|"]
        for name, res in b["contrasts"].items():
            d, lo, hi, p = _row(res)
            lines.append(f"| {name} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.2g} |")
        lines.append("")
    return "\n".join(lines)


TITLE = {("burgers", 0.003): r"Burgers, $\nu=0.003$", ("burgers", 0.1): r"Burgers, $\nu=0.1$",
         ("geometry", 0.02): r"Random domains, $\delta=0.02$"}


def latex(blocks: list[dict]) -> str:
    lines = ["% generated by scripts/analyse_adaptivity.py; do not edit",
             r"\begin{tabular}{lrrrr}", r"\hline",
             r"arm & test & 95\% CI & train & time (s) \\"]
    for b in blocks:
        title = TITLE.get((b["problem"], b["param"]), f"{b['problem']} {b['param']:g}")
        lines += [r"\hline", rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
        for arm, v in sorted(b["arms"].items(), key=lambda kv: kv[1]["mean"]):
            name = LABEL.get(arm, arm)
            if arm == "geofno" and b["problem"] == "geometry":
                name = "Geo-FNO, not a fair test (see text)"
            lines.append(f"{name} & {v['mean']:.4f} & [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] & "
                         f"{v['train']:.4f} & {v['seconds']:.0f} \\\\")
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


def macros(blocks: list[dict], theory: list[dict]) -> str:
    """Numbers quoted in the text, so that the prose cannot drift from the runs."""
    get = {(b["problem"], b["param"]): b for b in blocks}
    tag = {("burgers", 0.003): "Sharp", ("burgers", 0.1): "Smooth", ("geometry", 0.02): "Geo"}
    out = {}

    def diff(name: str, r: dict) -> None:
        out[name] = f"${r['mean_diff']:+.4f}$ $[{r['ci_low']:+.4f},{r['ci_high']:+.4f}]$"

    for key, t in tag.items():
        if key not in get:
            continue
        arms, con = get[key]["arms"], get[key]["contrasts"]
        for arm, v in arms.items():
            a = {"uniform": "UniLin", "sample": "SamLin", "uniform+": "UniNon", "sample+": "SamNon",
                 "geofno": "GeoFno", "shared": "Shared", "symmetric+": "Sym",
                 "uniform_n128": "Fine"}[arm]
            out[f"{t}{a}"] = f"{v['mean']:.4f}"
            out[f"{t}{a}Time"] = f"{v['seconds']:.0f}"
            out[f"{t}{a}Train"] = f"{v['train']:.4f}"
        for name, m, u in (("Lin", "sample", "uniform"), ("Non", "sample+", "uniform+")):
            if m in arms and u in arms:
                out[f"{t}Rel{name}"] = f"{100 * (arms[m]['mean'] / arms[u]['mean'] - 1):+.0f}"
        for name, c in (("MeshLin", "mesh effect, linear decoder"),
                        ("MeshNon", "mesh effect, nonlinear decoder"),
                        ("DecUni", "decoder effect, uniform mesh"),
                        ("Inter", "interaction (primary)"),
                        ("SharedDiff", "shared against uniform mesh"),
                        ("FineDiff", "per-sample, 64 nodes, against uniform, 128 nodes (post hoc)"),
                        ("SymDiff", "symmetric against triangular mesh"),
                        ("SamVsGeoFno", "per-sample against Geo-FNO")):
            if c in con:
                diff(t + name, con[c])
    for r in theory:
        t = tag.get((r["problem"], r["param"]))
        if t and (r["problem"], r["param"]) in get:
            out[f"{t}Floor"] = f"{r['floor']:.4f}"
            out[f"{t}SamInterp"] = f"{r['sample']:.4f}"
            out[f"{t}Ratio"] = f"{r['floor'] / r['sample']:.2f}"
            arms = get[(r["problem"], r["param"])]["arms"]
            if "uniform" in arms:
                out[f"{t}Share"] = f"{r['floor'] / arms['uniform']['mean']:.2f}"
            if "index_sample" in r:
                out[f"{t}Index"] = f"{r['index_sample']:.1f}"
    rows = json.loads((ROOT / "results" / "adaptivity" / "theory.json").read_text())
    for r in rows["trained_certificates"]:
        t = {"boundary_layer": "Layer", "ridge": "Ridge", "smooth": "Smooth"}[r["field"]]
        out[f"Cert{t}"] = f"{r['all_resolutions_512']:.3f}"
        out[f"Exact{t}"] = f"{min(r['exact_inf'].values()):.3f}"
    folder = ROOT / "results" / "adaptivity" / "exploratory"          # one seed, not in the tables
    for name, arm in (("LongUniNon", "uniform+_lr0.008"), ("LongSamNon", "sample+_lr0.016"),
                      ("LongSamLin", "sample_lr0.016")):
        r = json.loads((folder / f"burgers_0.003_{arm}_s0.json").read_text())
        out[name] = f"{r['test_mean']:.4f}"
    return ("% generated by scripts/analyse_adaptivity.py; do not edit\n"
            + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(out.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=ROOT / "results" / "adaptivity" / "runs")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    blocks = analyse(load(args.runs), args.seeds)
    out = ROOT / "results" / "adaptivity"
    (out / "summary.json").write_text(json.dumps(blocks, indent=1) + "\n")
    (out / "TABLE.md").write_text(markdown(blocks))
    (ROOT / "paper" / "tables" / "adaptivity.tex").write_text(latex(blocks))
    theory = json.loads((out / "theory.json").read_text())["predictions"]
    (ROOT / "paper" / "tables" / "adaptivity_numbers.tex").write_text(macros(blocks, theory))
    print(markdown(blocks))


if __name__ == "__main__":
    main()
