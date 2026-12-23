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


def test_certificates_of_trained_charts_are_sound_and_useful():
    study = pytest.importorskip("run_adaptivity_theory")
    for row in study.trained_certificates(n=32, steps=100, cells=(128,)):
        assert row["sound"], row["field"]
        assert row["all_resolutions_128"] > 100 * row["parameter_free"], row["field"]
