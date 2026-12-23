#!/usr/bin/env python
"""Largest coefficient gradient of the Darcy benchmark (docs/THEORY.md, P3).

Pointwise conditioning multiplies the Lipschitz constant by
kappa = sqrt(1 + max |grad a|^2).  The coefficients are regenerated with the seeds of the
canonical datasets, and the maximum runs over all their samples.  No PDE is solved.

    python scripts/report_kappa.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from dagnese_fno.data.darcy import sample_coeff_field
from dagnese_fno.data.masks import DOMAINS
from dagnese_fno.training.trainer import max_gradient_norm

ROOT = Path(__file__).resolve().parents[1]


def measure(domain: str) -> dict:
    meta = json.loads((ROOT / "data" / f"darcy_{domain}.json").read_text())
    n = meta["n"]
    mask = np.asarray(DOMAINS[domain].mask_fn(n), dtype=bool)
    rng = np.random.default_rng(meta["seed"])
    a = np.stack([sample_coeff_field(n, mask, rng, n_modes=meta["n_modes"],
                                     contrast=meta["contrast"])
                  for _ in range(meta["n_samples"])])
    grad = max_gradient_norm(torch.tensor(a, dtype=torch.float32), torch.tensor(mask),
                             2.0 / (n - 1))
    return {"domain": domain, "max_grad": float(grad),
            "kappa": float((1.0 + grad ** 2) ** 0.5), "samples": meta["n_samples"]}


def main() -> None:
    rows = [measure(p.stem.removeprefix("darcy_"))
            for p in sorted((ROOT / "data").glob("darcy_*.json"))]
    out = ROOT / "results" / "study" / "KAPPA.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(f"{r['domain']:12s} max|grad a| = {r['max_grad']:.1f}   kappa = {r['kappa']:.1f}")


if __name__ == "__main__":
    main()
