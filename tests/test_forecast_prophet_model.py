"""Tests for the Prophet forecasts; most use a stand-in for the library to stay fast."""

import datetime as dt
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import prophet
import pytest

from piracylens.forecast import evaluate as ev
from piracylens.forecast import prophet_model as pm
from piracylens.forecast.preregistration import Bootstrap, load_preregistration

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "forecast_preregistration.yaml"
WEEK = dt.timedelta(days=7)
D = dt.date
H = (1, 2, 3, 4)


@pytest.fixture
def design():
    p = load_preregistration(DESIGN)
    return replace(p, bootstrap=Bootstrap(block_weeks=8, resamples=1000, seed=0))


class FakeProphet:
    """Repeats the last value and records every call."""

    calls: ClassVar[list] = []

    def __init__(self, **options):
        self.options = options

    def fit(self, frame, **options):
        self.frame = frame
        FakeProphet.calls.append((self.options, options, frame))

    def predict(self, ahead):
        FakeProphet.ahead = ahead
        return pd.DataFrame({"yhat": np.full(len(ahead), self.frame["y"].iloc[-1])})


@pytest.fixture
def fake(monkeypatch):
    FakeProphet.calls = []
    monkeypatch.setattr(pm.prophet, "Prophet", FakeProphet)
    return FakeProphet


def test_grid_follows_the_tie_break_order(design):
    assert pm.settings(design) == [
        (False, 0.01),
        (False, 0.05),
        (False, 0.5),
        (True, 0.01),
        (True, 0.05),
        (True, 0.5),
    ]


def test_options_reach_the_library(design, fake):
    known = np.arange(10.0, 30.0)
    f = pm.prophet_forecaster(design, D(2022, 1, 3), design.train.start, (True, 0.05))
    # The log and its inverse cancel out.
    assert f(known, H) == pytest.approx([29] * 4)
    options, fit, frame = fake.calls[0]
    assert options == {
        "growth": "linear",
        "yearly_seasonality": 10,
        "weekly_seasonality": False,
        "daily_seasonality": False,
        "seasonality_mode": "additive",
        "changepoint_prior_scale": 0.05,
        "uncertainty_samples": 0,
    }
    assert fit == {"seed": 0}
    assert frame["y"].to_numpy() == pytest.approx(np.log1p(known))
    assert [t.date() for t in frame["ds"]] == [D(2022, 1, 3) + i * WEEK for i in range(20)]
    last = D(2022, 1, 3) + 19 * WEEK
    assert [t.date() for t in fake.ahead["ds"]] == [last + h * WEEK for h in H]
    pm.prophet_forecaster(design, D(2022, 1, 3), design.train.start, (False, 0.5))(known, H)
    assert fake.calls[1][0]["yearly_seasonality"] is False
    assert fake.calls[1][0]["changepoint_prior_scale"] == 0.5


def test_weeks_before_the_training_start_are_not_fitted(design, fake):
    f = pm.prophet_forecaster(design, D(2020, 12, 21), D(2021, 1, 4), (False, 0.05))
    f(np.arange(1.0, 21.0), H)
    frame = fake.calls[0][2]
    assert frame["ds"].iloc[0].date() == D(2021, 1, 4)
    assert np.expm1(frame["y"].iloc[0]) == pytest.approx(3)
    assert len(frame) == 18


def _series(values):
    return ev.Series(D(2021, 1, 4), np.asarray(values, dtype=float))


def test_every_origin_is_fitted_on_known_weeks_only(design, fake):
    pm.run_series(design, _series(np.arange(234)), (False, 0.05), design.train.start)
    ends = [call[2]["ds"].iloc[-1].date() for call in fake.calls]
    first = design.validation.start - 4 * WEEK
    assert ends == [first + i * WEEK for i in range(55)]


def test_another_refit_rhythm_is_refused(design, fake):
    slow = replace(design, prophet_refit_weeks=4)
    with pytest.raises(ev.EvaluationError, match="refit"):
        pm.run_series(slow, _series(np.arange(234)), (False, 0.05), design.train.start)


def _stub_run(best):
    """Forecasts that miss by 5 with the best setting and by 10 with any other."""

    def run(design, series, setting, train_start):
        assert train_start == design.train.start
        first = series.position(design.validation.start)
        actual = series.values[first : first + len(design.validation)]
        return np.repeat(actual[:, None] + (5 if setting in best else 10), 4, axis=1)

    return run


def test_the_total_picks_the_setting_for_every_series(design, monkeypatch):
    monkeypatch.setattr(pm, "run_series", _stub_run({(True, 0.05)}))
    rng = np.random.default_rng(0)
    series = {
        n: _series(rng.integers(100, 200, 234))
        for n in ("all", "without_vgtrk", "without_ru_market", "owner")
    }
    result = pm.score_prophet(design, series, "mean_last_4_weeks")
    assert result["chosen"] == {"yearly_seasonality": True, "changepoint_prior_scale": 0.05}
    assert [s["mae"] for s in result["settings"]] == [10, 10, 10, 10, 5, 10]
    assert {s["mae"] for s in result["scores"].values()} == {5}
    baselines = ev.score_baselines(design, series)["scores"]
    for name, s in result["scores"].items():
        naive = baselines[name]["last_week"]["mae"]
        mean = baselines[name]["mean_last_4_weeks"]["mae"]
        assert s["relative"] == pytest.approx(5 / naive)
        assert s["baseline_relative"] == pytest.approx(mean / naive)
        assert s["gain_over_best_baseline"][0] == pytest.approx(mean - 5)
        assert (s["mape"] is None) == (name == "owner")
        assert np.shape(s["forecasts"]) == (52, 4)


def test_equal_scores_keep_the_simpler_setting(design, monkeypatch):
    monkeypatch.setattr(pm, "run_series", _stub_run({(True, 0.01), (False, 0.5), (False, 0.05)}))
    result = pm.score_prophet(design, {"all": _series(np.arange(100, 334))}, "last_week")
    assert result["chosen"] == {"yearly_seasonality": False, "changepoint_prior_scale": 0.05}


def test_baselines_from_other_inputs_are_refused(tmp_path):
    path = tmp_path / "b.json"
    with pytest.raises(ev.EvaluationError, match="score the baselines first"):
        pm.read_best_baseline(path, {})
    inputs = {"design_sha256": "a", "series_sha256": "b"}
    ev.write_json(path, {**inputs, "best_baseline": "last_week"})
    assert pm.read_best_baseline(path, inputs) == "last_week"
    for key in inputs:
        with pytest.raises(ev.EvaluationError, match="other inputs"):
            pm.read_best_baseline(path, {**inputs, key: "c"})


def test_real_library_follows_a_trend_and_repeats_itself(design):
    known = np.expm1(5 + 0.01 * np.arange(120.0))
    f = pm.prophet_forecaster(design, D(2021, 1, 4), design.train.start, (False, 0.05))
    first = f(known, H)
    assert first == pytest.approx(np.expm1(5 + 0.01 * np.arange(120.0, 124.0)), rel=0.02)
    assert (f(known, H) == first).all()


def test_installed_version_is_the_one_in_the_design(design):
    assert prophet.__version__ == design.prophet_version


def test_command(tmp_path, monkeypatch, capsys):
    names = ["all", "without_vgtrk", "without_ru_market", *(f"owner{i}" for i in range(10))]
    series = {n: _series(np.arange(100, 334)) for n in names}
    data, out, base = tmp_path / "s", tmp_path / "p.json", tmp_path / "b.json"
    data.write_text("series")
    inputs = {"design_sha256": ev.sha256(DESIGN), "series_sha256": ev.sha256(data)}
    ev.write_json(base, {**inputs, "best_baseline": "mean_last_4_weeks"})
    monkeypatch.setattr(pm, "load_series", lambda path, design: series)
    monkeypatch.setattr(pm, "run_series", _stub_run({(False, 0.01)}))
    argv = ["x", "--design", DESIGN, "--series", data, "--baselines", base, "--out", out]
    monkeypatch.setattr(sys, "argv", [str(a) for a in argv])
    pm.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert {k: result[k] for k in inputs} == inputs
    assert len(result["scores"]) == 13
    assert "validation only" in capsys.readouterr().out
    monkeypatch.setattr(pm.prophet, "__version__", "0.0")
    with pytest.raises(SystemExit, match="the design needs"):
        pm.main()
