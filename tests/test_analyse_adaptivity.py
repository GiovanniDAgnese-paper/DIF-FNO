"""The analysis must recover a planted effect and refuse incomplete or invalid data."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyse_adaptivity as an  # noqa: E402

PLANTED = {"uniform": 0.055, "sample": 0.038, "uniform+": 0.031, "sample+": 0.037}


def _write(folder, arm, seed, value):
    run = {"problem": "burgers", "param": 0.003, "arm": arm, "seed": seed, "grid": [16, 64],
           "test_mean": value, "train_final": 0.02, "parameters": 1, "train_seconds": 1.0,
           "det_min": 0.2}
    (folder / f"{arm}_{seed}.json").write_text(json.dumps(run))


def _planted(folder):
    for seed in range(5):
        for k, (arm, v) in enumerate(PLANTED.items()):
            _write(folder, arm, seed, v + 0.002 * seed + 1e-4 * ((seed * (k + 2)) % 3))


def test_signs_of_the_planted_effects(tmp_path):
    _planted(tmp_path)
    c = an.analyse(an.load(tmp_path), 5)[0]["contrasts"]
    assert c["mesh effect, linear decoder"]["mean_diff"] == pytest.approx(-0.017, abs=5e-4)
    assert c["mesh effect, nonlinear decoder"]["mean_diff"] == pytest.approx(0.006, abs=5e-4)
    assert c["interaction (primary)"]["mean_diff"] == pytest.approx(0.023, abs=5e-4)


def test_missing_seed_and_nan_are_errors(tmp_path):
    _planted(tmp_path)
    (tmp_path / "sample_3.json").unlink()
    with pytest.raises(ValueError, match="4 of 5 seeds"):
        an.analyse(an.load(tmp_path), 5)
    _write(tmp_path, "sample", 3, float("nan"))
    with pytest.raises(ValueError, match="not finite"):
        an.load(tmp_path)


def test_diverged_run_is_counted(tmp_path):
    _planted(tmp_path)
    _write(tmp_path, "sample+", 2, 0.35)
    assert an.analyse(an.load(tmp_path), 5)[0]["arms"]["sample+"]["failed"] == 1


def test_tables_render_every_arm_and_contrast(tmp_path):
    _planted(tmp_path)
    blocks = an.analyse(an.load(tmp_path), 5)
    text = an.markdown(blocks)
    for arm in PLANTED:
        assert an.LABEL[arm] in text and an.LABEL[arm] in an.latex(blocks)
    for name in blocks[0]["contrasts"]:
        assert f"| {name} |" in text
    assert "nan" not in text
