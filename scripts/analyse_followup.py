#!/usr/bin/env python3
"""Preregistered contrasts of the follow-up study, from the run JSONs only.

The contrasts below are exactly those of ``docs/FOLLOWUP_PREREG.md``: the script
was committed, with the document, before any of the new runs was launched, so the
contrasts could not be chosen after seeing the outcomes.  The unit of replication
is the seed; all arms of a seed share data, initialisation and data order, so
every comparison is paired by seed and the interval is a 95% t interval over the
five seed-level differences.  The 100 test functions of a seed are averaged
first; they are not independent replications.

Everything that is not computed here is exploratory; exploratory numbers quoted
in the paper say so in their own words.

    python scripts/analyse_followup.py    # results/adaptivity/{followup_summary.json,FOLLOWUP.md}
                                          # and paper/tables/followup{.tex,_numbers.tex}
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
FAILED = 0.2          # relative L2 above this: the run did not train
SWEEP_SEED = 100      # reserved for rate selection; no reported run uses it

LABEL = {"uniform": "uniform mesh, linear", "sample": "per-sample mesh, linear",
         "uniform+": "uniform mesh, nonlinear", "sample+": "per-sample mesh, nonlinear",
         "shared": "shared mesh, linear", "shared+": "shared mesh, nonlinear",
         "geofno": "Geo-FNO (re-implementation)", "deeponet": "DeepONet (re-implementation)"}

# (name, a, b): the difference is error(a) - error(b), so negative favours a
LAYER_CONTRASTS = [("mesh effect, linear decoder", "sample", "uniform"),
                   ("mesh effect, nonlinear decoder", "sample+", "uniform+"),
                   ("shared against uniform mesh", "shared", "uniform"),
                   ("shared+ against uniform+", "shared+", "uniform+"),
                   ("decoder effect, uniform mesh", "uniform+", "uniform"),
                   ("decoder effect, per-sample mesh", "sample+", "sample"),
                   ("per-sample against Geo-FNO", "sample+", "geofno"),
                   ("uniform+ against Geo-FNO", "uniform+", "geofno")]
BUDGET_CONTRASTS = [("mesh effect, linear decoder at 80 epochs", "sample", "uniform"),
                    ("mesh effect, nonlinear decoder at 80 epochs", "sample+", "uniform+")]
DEEPONET_CONTRASTS = [("deeponet against uniform+ (nonlinear)", "deeponet", "uniform+"),
                      ("deeponet against sample+ (nonlinear)", "deeponet", "sample+"),
                      ("deeponet against uniform (linear)", "deeponet", "uniform")]
BUDGET_ARMS = ("uniform", "uniform+", "sample", "sample+")


def load(folder: Path, epochs: int | None = None) -> dict:
    """``{(problem, param, grid): {arm: {seed: run}}}``; duplicates and bad runs are errors.

    The grid is part of the key because the Phase-1 study stored a refinement arm
    (``n2=128``, grid $16\times128$) alongside the base-grid arm at the same
    (problem, param, arm, seed); keying on grid keeps both without collision.
    """
    out: dict = {}
    if not folder.exists():
        return out
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        if epochs is not None and r["epochs"] != epochs:
            raise ValueError(f"{path.name}: expected {epochs} epochs, found {r['epochs']}")
        if not math.isfinite(r["test_mean"]):
            raise ValueError(f"{path.name}: test error is not finite")
        key = (r["problem"], r.get("param"), tuple(r["grid"]))
        if r["seed"] == SWEEP_SEED:                 # reserved for rate selection
            continue                              # not a reported run
        cell = out.setdefault(key, {}).setdefault(r["arm"], {})
        if r["seed"] in cell:
            raise ValueError(f"{path.name}: duplicate run")
        cell[r["seed"]] = r
    return out


def compare(a: dict, b: dict) -> dict:
    if set(a) != set(b):
        raise ValueError(f"unpaired seeds: {sorted(set(a) ^ set(b))}")
    seeds = sorted(a)
    return paired_test([a[s]["test_mean"] for s in seeds], [b[s]["test_mean"] for s in seeds])


def arms_block(cells: dict, n_seeds: int) -> dict:
    arms = {}
    for arm, cell in cells.items():
        if len(cell) != n_seeds:
            raise ValueError(f"{arm}: {len(cell)} of {n_seeds} seeds")
        err = [cell[s]["test_mean"] for s in sorted(cell)]
        mean, lo, hi = t_interval(err)
        arms[arm] = {"mean": mean, "ci": [lo, hi], "per_seed": err,
                     "failed": int(sum(e > FAILED for e in err)),
                     "train": float(np.mean([c["train_final"] for c in cell.values()])),
                     "parameters": next(iter(cell.values()))["parameters"],
                     "seconds": float(np.mean([c["train_seconds"] for c in cell.values()])),
                     "epochs": next(iter(cell.values()))["epochs"],
                     "by_time": next(iter(cell.values())).get("test_by_time"),
                     "det_min": min((c["det_min"] for c in cell.values() if c.get("det_min")
                                     is not None), default=None)}
    return arms


def analyse(layer: dict, budget: dict, runs: dict, n_seeds: int) -> dict:
    out: dict = {"layer": {}, "budget": {}, "deeponet": {}}

    for key, cells in layer.items():                            # A1: the 2-D travelling shock
        arms = arms_block(cells, n_seeds)
        con = {name: compare(cells[a], cells[b]) for name, a, b in LAYER_CONTRASTS
               if a in cells and b in cells}
        if all(a in cells for a in ("uniform", "sample", "uniform+", "sample+")):
            seeds = sorted(cells["uniform"])
            con["interaction (primary)"] = paired_test(
                [cells["sample+"][s]["test_mean"] - cells["uniform+"][s]["test_mean"]
                 for s in seeds],
                [cells["sample"][s]["test_mean"] - cells["uniform"][s]["test_mean"]
                 for s in seeds])
        out["layer"][str(key)] = {"arms": arms, "contrasts": con}

    for key, cells in budget.items():                           # A2: twice the budget
        arms = arms_block(cells, n_seeds)
        con = {name: compare(cells[a], cells[b]) for name, a, b in BUDGET_CONTRASTS}
        old = runs.get(key, {})
        for arm in BUDGET_ARMS:
            if arm in cells and arm in old:
                con[f"{arm}: 80 epochs against 40"] = compare(cells[arm], old[arm])
        cross = ("uniform", "uniform+", "sample", "sample+")
        if all(a in cells for a in cross) and all(a in old for a in cross):
            seeds = sorted(cells["uniform+"])

            def inter(source: dict, s: int) -> float:
                return (source["sample+"][s]["test_mean"] - source["uniform+"][s]["test_mean"]
                        - (source["sample"][s]["test_mean"] - source["uniform"][s]["test_mean"]))

            con["interaction at 80 epochs"] = paired_test(
                [cells["sample+"][s]["test_mean"] - cells["uniform+"][s]["test_mean"]
                 for s in seeds],
                [cells["sample"][s]["test_mean"] - cells["uniform"][s]["test_mean"]
                 for s in seeds])
            con["interaction at 80 against 40"] = paired_test([inter(cells, s) for s in seeds],
                                                              [inter(old, s) for s in seeds])
        out["budget"][str(key)] = {"arms": arms, "contrasts": con}

    for key, cells in runs.items():                             # A4: the DeepONet baseline
        if "deeponet" not in cells:
            continue
        arms = arms_block({a: cells[a] for a in ("deeponet", "uniform", "uniform+", "sample+")
                           if a in cells}, n_seeds)
        con = {name: compare(cells[a], cells[b]) for name, a, b in DEEPONET_CONTRASTS
               if a in cells and b in cells}
        out["deeponet"][str(key)] = {"arms": arms, "contrasts": con}
    return out


def _row(res: dict) -> tuple[float, float, float, float]:
    return (res["mean_diff"], res["ci_low"], res["ci_high"], res["t_pvalue"])


def markdown(out: dict, diag: dict | None) -> str:
    lines = ["# Follow-up study (preregistered)", "",
             "Generated by `scripts/analyse_followup.py`; do not edit.  The contrasts are",
             "those of `docs/FOLLOWUP_PREREG.md`, fixed before the runs.  Relative L2 error,",
             "mean over seeds with a 95% t interval; negative differences favour the first arm.",
             ""]
    for part, title in (("layer", "A1: the 2-D travelling shock"),
                        ("budget", "A2: twice the training budget (Burgers, nu = 0.003)"),
                        ("deeponet", "A4: the DeepONet baseline (Burgers, nu = 0.003)")):
        for key, block in out[part].items():
            lines += [f"## {title} ({key})", "",
                      "| arm | epochs | test | 95% CI | train | failed | parameters | s |",
                      "|---|---|---|---|---|---|---|---|"]
            for arm, v in sorted(block["arms"].items(), key=lambda kv: kv[1]["mean"]):
                lines.append(f"| {LABEL.get(arm, arm)} | {v['epochs']} | {v['mean']:.4f} | "
                             f"[{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] | {v['train']:.4f} | "
                             f"{v['failed']} | {v['parameters']:,} | {v['seconds']:.0f} |")
            lines += ["", "| contrast (negative favours the first) | difference | 95% CI | p |",
                      "|---|---|---|---|"]
            for name, res in block["contrasts"].items():
                d, lo, hi, p = _row(res)
                lines.append(f"| {name} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.2g} |")
            lines.append("")
    if diag:
        lines += ["## A3: the random-domain diagnostic", "",
                  f"Decision (fixed rule): **{diag['decision']}** is the bottleneck.", "",
                  "| quantity | mean over seeds |", "|---|---|"]
        for k, lab in (("err_pred", "model, own chart"), ("err_oracle", "model, oracle chart"),
                       ("floor_pred", "interpolation floor, own chart"),
                       ("floor_oracle", "interpolation floor, oracle chart"),
                       ("enrich", "node enrichment at the boundary"),
                       ("det_min", "smallest det J of the predicted charts")):
            lines.append(f"| {lab} | {diag['mean'][k]:.4f} |")
        lines += ["", f"delta_model {diag['delta_model']:+.4f}, "
                      f"delta_floor {diag['delta_floor']:+.4f}", ""]
    return "\n".join(lines)


def latex(out: dict) -> str:
    lines = ["% generated by scripts/analyse_followup.py; do not edit",
             r"\begin{tabular}{lrrrr}", r"\hline",
             r"arm & test & 95\% CI & train & time (s) \\"]
    blocks = [("layer", "2-D travelling shock"), ("budget", "Burgers $\\nu=0.003$, 80 epochs"),
              ("deeponet", "Burgers $\\nu=0.003$, DeepONet")]
    for part, title in blocks:
        for _key, block in out[part].items():
            lines += [r"\hline", rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
            for arm, v in sorted(block["arms"].items(), key=lambda kv: kv[1]["mean"]):
                lines.append(f"{LABEL.get(arm, arm)} & {v['mean']:.4f} & "
                             f"[{v['ci'][0]:.4f}, {v['ci'][1]:.4f}] & {v['train']:.4f} & "
                             f"{v['seconds']:.0f} \\\\")
    return "\n".join([*lines, r"\hline", r"\end{tabular}", ""])


def macros(out: dict, diag: dict | None) -> str:
    """Numbers quoted in the text, so that the prose cannot drift from the runs."""
    out_m: dict = {}

    def diff(name: str, r: dict) -> None:
        out_m[name] = f"${r['mean_diff']:+.4f}$ $[{r['ci_low']:+.4f},{r['ci_high']:+.4f}]$"

    layer = out["layer"].get(str(("layer", 0.0, (32, 32))), {})
    for arm, m in (("uniform", "UniLin"), ("uniform+", "UniNon"), ("sample", "SamLin"),
                   ("sample+", "SamNon"), ("shared", "ShaLin"), ("shared+", "ShaNon"),
                   ("geofno", "GeoFno")):
        if arm in layer.get("arms", {}):
            v = layer["arms"][arm]
            out_m[f"Layer{m}"] = f"{v['mean']:.4f}"
            out_m[f"Layer{m}Time"] = f"{v['seconds']:.0f}"
            out_m[f"Layer{m}Train"] = f"{v['train']:.4f}"
            if v.get("by_time"):
                for i, e in enumerate(v["by_time"]):
                    out_m[f"Layer{m}Time{'First' if i == 0 else 'Second'}"] = f"{e:.4f}"
    for name, c in (("MeshLin", "mesh effect, linear decoder"),
                    ("MeshNon", "mesh effect, nonlinear decoder"),
                    ("ShaDiff", "shared against uniform mesh"),
                    ("ShaNDiff", "shared+ against uniform+"),
                    ("Inter", "interaction (primary)"),
                    ("SamGeo", "per-sample against Geo-FNO"),
                    ("UniGeo", "uniform+ against Geo-FNO")):
        if c in layer.get("contrasts", {}):
            diff("Layer" + name, layer["contrasts"][c])

    budget = out["budget"].get(str(("burgers", 0.003, (16, 64))), {})
    for arm, m in (("uniform+", "UniNon"), ("sample+", "SamNon"), ("sample", "SamLin")):
        if arm in budget.get("arms", {}):
            out_m[f"BudLong{m}"] = f"{budget['arms'][arm]['mean']:.4f}"
    for name, c in (("MeshLin", "mesh effect, linear decoder at 80 epochs"),
                    ("MeshNon", "mesh effect, nonlinear decoder at 80 epochs"),
                    ("Inter", "interaction at 80 epochs"),
                    ("InterChange", "interaction at 80 against 40")):
        if c in budget.get("contrasts", {}):
            diff("Bud" + name, budget["contrasts"][c])
    for arm, m in zip(BUDGET_ARMS, ("UniLin", "UniNon", "SamLin", "SamNon")):
        c = f"{arm}: 80 epochs against 40"
        if c in budget.get("contrasts", {}):
            diff(f"Bud{m}Arm", budget["contrasts"][c])

    deep = out["deeponet"].get(str(("burgers", 0.003, (16, 64))), {})
    if "deeponet" in deep.get("arms", {}):
        out_m["DeepErr"] = f"{deep['arms']['deeponet']['mean']:.4f}"
        out_m["DeepParams"] = f"{deep['arms']['deeponet']['parameters']:,}"
        out_m["DeepTime"] = f"{deep['arms']['deeponet']['seconds']:.0f}"
    for name, c in (("VsUniNon", "deeponet against uniform+ (nonlinear)"),
                    ("VsSamNon", "deeponet against sample+ (nonlinear)"),
                    ("VsUniLin", "deeponet against uniform (linear)")):
        if c in deep.get("contrasts", {}):
            diff("Deep" + name, deep["contrasts"][c])

    if diag:
        for k, m in (("err_pred", "ErrPred"), ("err_oracle", "ErrOracle"),
                     ("floor_pred", "FloorPred"), ("floor_oracle", "FloorOracle"),
                     ("enrich", "Enrich"), ("det_min", "DetMin")):
            out_m[f"Diag{m}"] = f"{diag['mean'][k]:.4f}"
        out_m["DiagModel"] = f"${diag['delta_model']:+.4f}$"
        out_m["DiagFloor"] = f"${diag['delta_floor']:+.4f}$"
        out_m["DiagDecision"] = diag["decision"]
    head = "% generated by scripts/analyse_followup.py; do not edit\n"
    return head + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(out_m.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "adaptivity")
    args = ap.parse_args()
    folder = args.root
    layer = load(folder / "layer")
    budget = load(folder / "budget", epochs=80)
    runs = load(folder / "runs", epochs=40)
    if not layer:
        raise SystemExit(f"no layer runs in {folder / 'layer'} yet; nothing to analyse")
    out = analyse(layer, budget, runs, args.seeds)
    diag_path = folder / "diagnostic" / "diagnostic.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else None
    (folder / "followup_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    (folder / "FOLLOWUP.md").write_text(markdown(out, diag))
    (ROOT / "paper" / "tables" / "followup.tex").write_text(latex(out))
    (ROOT / "paper" / "tables" / "followup_numbers.tex").write_text(macros(out, diag))
    print(markdown(out, diag))


if __name__ == "__main__":
    main()
