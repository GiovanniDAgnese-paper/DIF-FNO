#!/usr/bin/env python3
"""Figures of the adaptivity study, from ``theory.json`` and ``summary.json`` only."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


ARMS = {"geofno": "Geo-FNO", "uniform_n128": "uniform, 128 nodes", "uniform": "uniform, lin.",
        "shared": "shared, lin.", "sample": "per-sample, lin.", "uniform+": "uniform, nonlin.",
        "sample+": "per-sample, nonlin.", "symmetric+": "symmetric, nonlin."}
PANELS = {("burgers", 0.003): r"(a) Burgers $\nu=0.003$",
          ("burgers", 0.1): r"(b) Burgers $\nu=0.1$",
          ("geometry", 0.02): r"(c) random domains"}


def results() -> None:
    """Every seed of every arm; a line joins the arms of one seed."""
    blocks = json.loads((ROOT / "results" / "adaptivity" / "summary.json").read_text())
    blocks = {(b["problem"], b["param"]): b["arms"] for b in blocks}
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2), gridspec_kw={"width_ratios": [7, 2.4, 5]})
    for a, (key, title) in zip(ax, PANELS.items()):
        # the Geo-FNO rows on random domains are not a fair test, see the paper
        arms = [k for k in ARMS if k in blocks[key] and (key[0], k) != ("geometry", "geofno")]
        seeds = zip(*(blocks[key][k]["per_seed"] for k in arms))
        for i, values in enumerate(seeds):
            a.plot(range(len(arms)), values, "o-", ms=3.5, lw=0.5, alpha=0.8, label=f"seed {i}")
        a.plot(range(len(arms)), [blocks[key][k]["mean"] for k in arms], "k_", ms=16, label="mean")
        a.set_xticks(range(len(arms)), [ARMS[k] for k in arms], rotation=35, ha="right",
                     fontsize=7)
        a.set_xlim(-0.5, len(arms) - 0.5)
        a.set_ylim(0, None)
        a.set_title(title, fontsize=9)
        a.grid(alpha=0.25, axis="y", lw=0.4)
    ax[0].set_ylabel("relative $L^2$ test error")
    ax[0].legend(fontsize=6, frameon=False, ncol=2, loc="lower right")
    fig.tight_layout()
    out = ROOT / "paper" / "figures" / "adaptivity_results.pdf"
    fig.savefig(out, metadata={"CreationDate": None})
    print(out.relative_to(ROOT))


def main() -> None:
    results()
    d = json.loads((ROOT / "results" / "adaptivity" / "theory.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))

    r = d["refinement"]
    n = [q["n"] for q in r]
    for key, label, style in (("uniform", "uniform", "o-"), ("shared", "shared", "x--"),
                              ("linear_floor", "best linear space", "s:"),
                              ("sample", "per-sample", "D-")):
        ax[0].loglog(n, [q[key] for q in r], style, label=label, ms=4)
    ax[0].set(xlabel="nodes in $x$", ylabel="relative $L^2$ error",
              title=r"(a) representation, Burgers $\nu=0.003$")

    s = d["shared"]
    m = [q["functions"] for q in s]
    ax[1].semilogx(m, [q["index_shared"] for q in s], "o-", ms=4, label="index, same functions")
    ax[1].semilogx(m, [q["gain_held_out"] for q in s], "x--", ms=5, label="gain, new functions")
    ax[1].axhline(1.0, color="0.6", lw=0.8)
    ax[1].set(xlabel="functions used", ylabel="factor over uniform",
              title="(b) a shared mesh overfits")

    p = sorted({(q["n"], q["nu"]): q for q in d["separation"] if q["nu"] == 1e-4}.items())
    n = [k[0] for k, _ in p]
    ax[2].loglog(n, [q["linear_rms"] for _, q in p], "s-", ms=4, label="linear, attained")
    ax[2].loglog(n, [q["linear_bound"] for _, q in p], "s:", ms=3, label="linear, lower bound")
    ax[2].loglog(n, [q["adaptive_sup_bound"] for _, q in p], "D:", ms=3,
                 label="per-sample, upper bound")
    ax[2].loglog(n, [q["adaptive_sup"] for _, q in p], "D-", ms=4, label="per-sample, measured")
    ax[2].set(xlabel="$n$", ylabel="error", title=r"(c) travelling layer, $\nu=10^{-4}$")
    for a, ticks in zip(ax, ([q["n"] for q in r], m, n)):
        a.set_xticks(ticks, [str(t) for t in ticks])            # the sizes that were run
        a.xaxis.set_minor_locator(NullLocator())
        a.legend(fontsize=6.5, frameon=False)
        a.grid(alpha=0.25, which="both", lw=0.4)
    fig.tight_layout()
    out = ROOT / "paper" / "figures" / "adaptivity_theory.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"CreationDate": None})
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
