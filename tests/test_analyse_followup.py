"""The preregistered analysis must recover a planted effect and refuse incomplete data."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyse_followup as af  # noqa: E402

PLANTED = {"uniform": 0.055, "sample": 0.038, "uniform+": 0.031, "sample+": 0.037,
           "shared": 0.054, "shared+": 0.030, "geofno": 0.026}


def _write(folder, arm, seed, value, problem="layer", param=0.0, epochs=40):
    grid = [32, 32] if problem == "layer" else [16, 64]      # the real grids
    run = {"problem": problem, "param": param, "arm": arm, "seed": seed,
           "grid": grid, "epochs": epochs, "test_mean": value, "train_final": 0.02,
           "parameters": 1, "train_seconds": 1.0, "det_min": 0.2,
           "test_by_time": [value, value * 0.9] if problem == "layer" else None}
    if problem != "layer":
        run.pop("test_by_time")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{problem}_{param:g}_{arm}_s{seed}.json").write_text(json.dumps(run))


def _planted(folder, arms=PLANTED, seeds=range(5), **kw):
    for seed in seeds:
        for k, (arm, v) in enumerate(arms.items()):
            _write(folder, arm, seed, v + 0.002 * seed + 1e-4 * ((seed * (k + 2)) % 3), **kw)


def test_layer_contrasts_recover_the_planted_effects(tmp_path):
    _planted(tmp_path / "layer")
    out = af.analyse(af.load(tmp_path / "layer"), af.load(tmp_path / "budget"),
                     af.load(tmp_path / "runs"), 5)
    con = out["layer"][str(("layer", 0.0, (32, 32)))]["contrasts"]
    assert con["mesh effect, linear decoder"]["mean_diff"] == pytest.approx(-0.017, abs=5e-4)
    assert con["mesh effect, nonlinear decoder"]["mean_diff"] == pytest.approx(0.006, abs=5e-4)
    assert con["interaction (primary)"]["mean_diff"] == pytest.approx(0.023, abs=5e-4)
    assert con["per-sample against Geo-FNO"]["mean_diff"] == pytest.approx(0.011, abs=5e-4)


def test_budget_contrasts_pair_against_the_stored_40_epoch_runs(tmp_path):
    _planted(tmp_path / "budget", seeds=range(5), problem="burgers", param=0.003, epochs=80)
    _planted(tmp_path / "runs", seeds=range(5), problem="burgers", param=0.003, epochs=40)
    out = af.analyse(af.load(tmp_path / "layer"), af.load(tmp_path / "budget", epochs=80),
                     af.load(tmp_path / "runs", epochs=40), 5)
    con = out["budget"][str(("burgers", 0.003, (16, 64)))]["contrasts"]
    assert con["mesh effect, nonlinear decoder at 80 epochs"]["mean_diff"] \
        == pytest.approx(0.006, abs=5e-4)
    assert con["interaction at 80 epochs"]["mean_diff"] == pytest.approx(0.023, abs=5e-4)
    assert con["interaction at 80 against 40"]["mean_diff"] == pytest.approx(0.0, abs=5e-4)
    for arm in af.BUDGET_ARMS:
        assert con[f"{arm}: 80 epochs against 40"]["mean_diff"] == pytest.approx(0.0, abs=5e-4)


def test_deeponet_contrasts(tmp_path):
    arms = {k: v for k, v in PLANTED.items() if k in ("uniform", "uniform+", "sample+")}
    arms["deeponet"] = 0.028
    _planted(tmp_path / "runs", arms=arms, problem="burgers", param=0.003, epochs=40)
    out = af.analyse({}, {}, af.load(tmp_path / "runs", epochs=40), 5)
    con = out["deeponet"][str(("burgers", 0.003, (16, 64)))]["contrasts"]
    assert con["deeponet against uniform+ (nonlinear)"]["mean_diff"] \
        == pytest.approx(-0.003, abs=5e-4)


def test_missing_seed_is_an_error(tmp_path):
    _planted(tmp_path / "layer", seeds=range(4))
    with pytest.raises(ValueError, match="seeds"):
        af.analyse(af.load(tmp_path / "layer"), {}, {}, 5)


def test_tables_and_macros_render(tmp_path):
    _planted(tmp_path / "layer")
    out = af.analyse(af.load(tmp_path / "layer"), {}, {}, 5)
    text = af.markdown(out, None)
    for arm in PLANTED:
        assert af.LABEL[arm] in text and af.LABEL[arm] in af.latex(out)
    for name in out["layer"][str(("layer", 0.0, (32, 32)))]["contrasts"]:
        assert f"| {name} |" in text
    assert "nan" not in text
    tex = af.macros(out, None)
    assert "\\LayerMeshLin" in tex and "\\LayerSamGeo" in tex
    assert "\\LayerSamNonTimeFirst" in tex           # per-time numbers reach the macros


def test_the_diagnostic_reaches_the_tables(tmp_path):
    diag = {"problem": "geometry", "param": 0.02, "arm": "sample", "seeds": [0],
            "per_seed": [], "mean": {"err_pred": 0.05, "err_oracle": 0.03, "floor_pred": 0.02,
                                     "floor_oracle": 0.01, "enrich": 2.0, "det_min": 0.3},
            "delta_model": -0.02, "delta_floor": 0.01, "decision": "chart", "band": 0.15,
            "lr": 0.016}
    text = af.markdown({"layer": {}, "budget": {}, "deeponet": {}}, diag)
    assert "**chart**" in text
    tex = af.macros({"layer": {}, "budget": {}, "deeponet": {}}, diag)
    assert "\\newcommand{\\DiagDecision}{chart}" in tex
    assert "\\newcommand{\\DiagErrOracle}{0.0300}" in tex
