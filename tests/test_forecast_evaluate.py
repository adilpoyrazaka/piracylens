"""Tests for the rolling-origin scoring and the baselines."""

import datetime as dt
import json
import sys
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pytest

from piracylens.forecast import evaluate as ev
from piracylens.forecast.preregistration import Bootstrap, Weeks, load_preregistration

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "forecast_preregistration.yaml"
WEEK = dt.timedelta(days=7)
START = dt.date(2021, 1, 4)
H = (1, 2, 3, 4)
RULE = Bootstrap(block_weeks=8, resamples=2000, seed=0)


@pytest.fixture
def design():
    p = load_preregistration(DESIGN)
    return replace(p, groups=replace(p.groups, count=1))


def _targets(first, n):
    return Weeks(START + first * WEEK, START + (first + n) * WEEK - dt.timedelta(days=1))


def _write(path, series):
    rows = [(n, START + i * WEEK, int(v)) for n, vals in series.items() for i, v in enumerate(vals)]
    con = duckdb.connect()
    con.execute("CREATE TABLE t (series VARCHAR, week_start DATE, requests BIGINT)")
    con.executemany("INSERT INTO t VALUES (?, ?, ?)", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)").fetchall()
    return path


def _four(rng=None):
    rng = rng or np.random.default_rng(1)
    return {
        n: rng.integers(50, 150, 234)
        for n in ("all", "without_vgtrk", "without_ru_market", "owner")
    }


def test_baselines_on_a_counting_series():
    known = np.arange(100.0)  # the last known week holds 99, week t holds t
    assert ev.last_week(known, H).tolist() == [99] * 4
    assert ev.mean_last_4_weeks(known, H).tolist() == [97.5] * 4
    # Week 100 is forecast with week 48, and so on.
    assert ev.same_week_last_year(known, H).tolist() == [48, 49, 50, 51]


def test_rolling_forecasts_use_the_right_origin():
    series = ev.Series(START, np.arange(80.0))
    out = ev.rolling_forecasts(series, _targets(60, 10), H, ev.last_week)
    # Week t at horizon h is forecast from week t - h, so the error equals the horizon.
    assert out.shape == (10, 4)
    assert (np.arange(60.0, 70.0)[:, None] - out == np.array(H)).all()


def test_no_forecast_sees_its_own_week_or_a_later_one():
    values = np.random.default_rng(0).integers(1, 100, 80).astype(float)
    targets = _targets(60, 10)
    for forecaster in ev.BASELINE_FORECASTERS.values():
        base = ev.rolling_forecasts(ev.Series(START, values), targets, H, forecaster)
        for week in range(56, 80):
            changed = values.copy()
            changed[week] += 1000
            new = ev.rolling_forecasts(ev.Series(START, changed), targets, H, forecaster)
            for row, column in zip(*np.nonzero(new != base), strict=True):
                assert week <= 60 + row - H[column]


def test_a_forecaster_cannot_change_the_series():
    def spoil(known, horizons):
        known[:] = 0
        return np.zeros(len(horizons))

    series = ev.Series(START, np.arange(80.0))
    ev.rolling_forecasts(series, _targets(60, 10), H, spoil)
    assert series.values.tolist() == list(range(80))


def test_negative_forecasts_become_zero():
    series = ev.Series(START, np.arange(80.0))
    out = ev.rolling_forecasts(
        series, _targets(60, 10), H, lambda known, horizons: np.array([-5.0, 1, 2, 3])
    )
    assert out[0].tolist() == [0, 1, 2, 3]


def test_a_short_history_or_a_missing_forecast_stops():
    series = ev.Series(START, np.arange(80.0))
    ev.rolling_forecasts(series, _targets(55, 10), H, ev.same_week_last_year)
    with pytest.raises(ev.EvaluationError, match="needs 55 weeks"):
        ev.rolling_forecasts(series, _targets(54, 10), H, ev.same_week_last_year)
    with pytest.raises(ev.EvaluationError, match="without a forecast"):
        ev.rolling_forecasts(series, _targets(60, 10), H, lambda k, h: np.full(4, np.nan))


def test_percentage_error():
    series = ev.Series(START, np.array([0.0, 10, 20]))
    errors = np.array([[1.0, 3], [2, 4]])
    assert ev.mape(series, _targets(1, 2), errors) == pytest.approx((10 + 30 + 10 + 20) / 4)
    with pytest.raises(ev.EvaluationError, match="empty weeks"):
        ev.mape(series, _targets(0, 2), errors)


def test_gain_is_positive_when_the_model_is_better():
    baseline, model = np.full((52, 4), 10.0), np.full((52, 4), 7.0)
    assert ev.gain_interval(baseline, model, RULE, 0.95) == (3, 3, 3)
    assert ev.gain_interval(model, baseline, RULE, 0.95) == (-3, -3, -3)
    with pytest.raises(ev.EvaluationError, match="same weeks"):
        ev.gain_interval(baseline, model[1:], RULE, 0.95)


def test_blocks_widen_the_interval_when_neighbouring_weeks_are_alike():
    # 26 good weeks followed by 26 bad ones.
    gain = np.repeat([1.0, -1.0], 26)[:, None] * np.ones((1, 4))
    zero = np.zeros((52, 4))
    _, low, high = ev.gain_interval(gain, zero, RULE, 0.95)
    _, low1, high1 = ev.gain_interval(gain, zero, replace(RULE, block_weeks=1), 0.95)
    assert high - low > 2 * (high1 - low1)
    assert ev.gain_interval(gain, zero, RULE, 0.95) == ev.gain_interval(gain, zero, RULE, 0.95)
    assert ev.gain_interval(gain, zero, replace(RULE, seed=1), 0.95)[1:] != (low, high)
    _, narrow_low, narrow_high = ev.gain_interval(gain, zero, RULE, 0.5)
    assert low < narrow_low < narrow_high < high


def test_every_week_is_drawn_equally_often():
    # A single good week must not count less at the edge than in the middle.
    means = []
    for week in (0, 25, 51):
        gain = np.zeros((52, 1))
        gain[week] = 52
        rule = Bootstrap(block_weeks=8, resamples=1, seed=0)
        draws = [
            ev.gain_interval(gain, np.zeros((52, 1)), replace(rule, seed=s), 0.95)[1]
            for s in range(3000)
        ]
        means.append(np.mean(draws))
    assert np.allclose(means, 1, atol=0.15)


def test_scores_and_best_baseline(tmp_path, design):
    data = _four()
    data["all"] = np.where(np.arange(234) % 2, 90, 110)  # repeats exactly after 52 weeks
    data["owner"] = np.full(234, 7)
    series = ev.load_series(_write(tmp_path / "s.parquet", data), design)
    assert list(series) == [*design.totals, "owner"]
    result = ev.score_baselines(design, series)
    total = result["scores"]["all"]
    assert result["best_baseline"] == "same_week_last_year"
    assert total["last_week"]["relative"] == 1
    # Odd horizons miss by 20, even ones by nothing.
    assert total["last_week"]["mae_by_horizon"] == [20, 0, 20, 0]
    assert total["mean_last_4_weeks"]["mae"] == 10
    assert total["mean_last_4_weeks"]["relative"] == 1
    assert total["same_week_last_year"]["mae"] == 0
    assert total["same_week_last_year"]["gain_over_last_week"][0] == 10
    assert result["scores"]["owner"]["last_week"]["relative"] is None
    assert result["scores"]["owner"]["last_week"]["mape"] is None
    assert total["last_week"]["mape"] == pytest.approx((20 / 90 + 20 / 110) / 4 * 100)


def test_the_relative_score_divides_by_the_last_week_error(tmp_path, design):
    data = _four() | {"all": np.arange(1, 235)}
    total = ev.score_baselines(design, ev.load_series(_write(tmp_path / "s", data), design))
    total = total["scores"]["all"]
    # On a series that grows by one a week the errors are h, h + 1.5 and 52.
    assert total["last_week"]["mae"] == 2.5
    assert total["mean_last_4_weeks"]["relative"] == pytest.approx(4 / 2.5)
    assert total["same_week_last_year"]["relative"] == pytest.approx(52 / 2.5)


def test_the_total_decides_and_equal_scores_follow_the_design_order(tmp_path, design):
    data = _four() | {"all": np.full(234, 5)}
    result = ev.score_baselines(design, ev.load_series(_write(tmp_path / "s", data), design))
    assert result["best_baseline"] == "last_week"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("all"), "missing from the file"),
        (lambda d: d.pop("owner"), "holds 3 series"),
        (lambda d: d.update(owner=np.ones(233)), "ends in week"),
        (lambda d: d.update(owner=np.ones(236)), "ends in week"),
    ],
)
def test_a_wrong_series_file_stops(tmp_path, design, change, message):
    data = _four()
    change(data)
    with pytest.raises(ev.EvaluationError, match=message):
        ev.load_series(_write(tmp_path / "s.parquet", data), design)


def test_a_gap_in_the_weeks_stops(tmp_path, design):
    path = _write(tmp_path / "s.parquet", _four())
    gap = tmp_path / "gap.parquet"
    duckdb.connect().execute(
        f"COPY (SELECT * FROM '{path}' WHERE NOT (series = 'owner' AND week_start = "
        f"DATE '2022-01-03')) TO '{gap}' (FORMAT parquet)"
    ).fetchall()
    with pytest.raises(ev.EvaluationError, match="missing or doubled"):
        ev.load_series(gap, design)
    with pytest.raises(ev.EvaluationError, match="input not found"):
        ev.load_series(tmp_path / "none.parquet", design)


def test_command_writes_the_result_with_its_inputs(tmp_path, monkeypatch, capsys):
    data = _four() | {f"owner{i}": np.random.default_rng(i).integers(0, 9, 234) for i in range(9)}
    path, out = _write(tmp_path / "s.parquet", data), tmp_path / "new" / "r.json"
    monkeypatch.setattr(
        sys, "argv", ["x", "--design", str(DESIGN), "--series", str(path), "--out", str(out)]
    )
    ev.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["series_sha256"] == ev._sha256(path)
    assert result["design_sha256"] == ev._sha256(DESIGN)
    assert len(result["scores"]) == 13
    assert f"baseline to beat: {result['best_baseline']}" in capsys.readouterr().out
    assert [p.name for p in out.parent.iterdir()] == ["r.json"]
