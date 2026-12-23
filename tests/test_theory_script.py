"""The closed-form/trained comparison of ``run_adaptivity_theory.py`` must be like for like."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_trained_chart_is_scored_on_its_own_monitor():
    """Scored on another monitor, a fitted chart looked worse than the identity."""
    study = pytest.importorskip("run_adaptivity_theory")
    for row in study.closed_form(n=32, fine=96, steps=150):
        assert row["loss_trained"] < row["loss_identity"], row["field"]
        assert row["loss_closed"] < row["loss_identity"], row["field"]
