"""Tests for the LSTM forecasts; most use a stand-in network to stay fast."""

import datetime as dt
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from piracylens.forecast import evaluate as ev
from piracylens.forecast import lstm_model as lm
from piracylens.forecast.preregistration import Bootstrap, load_preregistration

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "configs" / "forecast_preregistration.yaml"
WEEK = dt.timedelta(days=7)
START = dt.date(2021, 1, 4)


@pytest.fixture
def design():
    p = load_preregistration(DESIGN)
    return replace(p, bootstrap=Bootstrap(block_weeks=8, resamples=1000, seed=0))


def _series(values, first=START):
    return ev.Series(first, np.asarray(values, dtype=float))


def _random(seed=0, n=234):
    return np.random.default_rng(seed).integers(50, 500, n)


class Fixed:
    """A network that always predicts the same change."""

    def __init__(self, change):
        self.change = change

    def predict(self, inputs, verbose):
        return np.full((len(inputs), 4), self.change)


def _fixed(change, log=None):
    def train(design, data, setting, seed):
        if log is not None:
            log.append((data, setting, seed))
        return Fixed(change), 1

    return train


def test_grid_follows_the_tie_break_order(design):
    assert lm.settings(design) == [(16, 13), (16, 26), (32, 13), (32, 26)]


def test_scale_goes_there_and_back():
    scale = lm.Scale(2.0, 0.5)
    values = np.array([0.0, 7, 1000])
    assert scale.apply(values) == pytest.approx((np.log1p(values) - 2) / 0.5)
    assert scale.undo(scale.apply(values)) == pytest.approx(values)
    assert scale.undo(np.array([-100.0])).tolist() == [0]


def test_windows_targets_and_the_stop_border(design):
    values = np.expm1(np.arange(40) / 10)
    origin = START + 39 * WEEK
    data = lm.training_data(design, {"a": _series(values)}, START, origin, 13)
    scale = data.scales["a"]
    assert scale.mean == pytest.approx(1.95)
    assert scale.std == pytest.approx(np.std(np.arange(40) / 10))
    step = 0.1 / scale.std
    # On a straight line every change is one to four steps.
    for y in (data.train_y, data.stop_y):
        assert y == pytest.approx(np.tile(step * np.arange(1, 5), (len(y), 1)), rel=1e-4)
    # The last 13 known weeks are weeks 27 to 39. First target weeks: 13 to 23 lie before them
    # with all four targets, 27 to 36 inside; 24 to 26 straddle the border and are left out.
    first_target = lambda x: np.round((x[:, -1, 0] * scale.std + scale.mean) * 10 + 1).tolist()
    assert first_target(data.train_x) == list(range(13, 24))
    assert first_target(data.stop_x) == list(range(27, 37))
    assert data.train_x.shape == (11, 13, 1)


def test_training_uses_only_weeks_from_the_start_to_the_origin(design):
    values = _random().astype(float)
    origin = START + 100 * WEEK
    start = START + 10 * WEEK
    base = lm.training_data(design, {"a": _series(values)}, start, origin, 13)
    changed = values.copy()
    changed[101:] = 1e6
    changed[:10] = 1e6
    again = lm.training_data(design, {"a": _series(changed)}, start, origin, 13)
    assert again.scales == base.scales
    assert (again.train_x == base.train_x).all() and (again.stop_y == base.stop_y).all()
    changed[100] += 1
    assert lm.training_data(design, {"a": _series(changed)}, start, origin, 13).scales != (
        base.scales
    )


def test_series_are_scaled_one_by_one_and_all_used(design):
    origin = START + 99 * WEEK
    series = {"big": _series(_random() * 1000), "small": _series(_random(1), START + 50 * WEEK)}
    both = lm.training_data(design, series, START, origin, 13)
    parts = [lm.training_data(design, {n: s}, START, origin, 13) for n, s in series.items()]
    assert (both.train_x == np.concatenate([p.train_x for p in parts])).all()
    assert both.scales["big"] == parts[0].scales["big"]
    assert len(parts[1].train_x) < len(parts[0].train_x)


def test_constant_and_too_short_series(design):
    data = lm.training_data(design, {"a": _series(np.full(60, 5))}, START, START + 59 * WEEK, 13)
    assert data.scales["a"].std == 1 and np.abs(data.train_x).max() < 1e-6
    with pytest.raises(ev.EvaluationError, match="too few known weeks"):
        lm.training_data(design, {"a": _series(np.ones(60))}, START, START + 28 * WEEK, 13)


def test_no_change_repeats_the_last_week(design):
    series = {"a": _series(_random()), "b": _series(_random(1), START + 40 * WEEK)}
    out, epochs = lm.run_setting(design, series, (16, 13), 0, START, _fixed(0.0))
    for name, one in series.items():
        naive = ev.rolling_forecasts(one, design.validation, design.horizons, ev.last_week)
        assert out[name] == pytest.approx(naive, rel=1e-5)
    assert epochs == [1] * 5


def test_change_is_undone_with_the_scale_of_the_refit(design):
    log = []
    series = {"a": _series(_random())}
    out, _ = lm.run_setting(design, series, (16, 13), 0, START, _fixed(0.5, log))
    # The first validation week, one week ahead, comes from the fourth origin of the first refit.
    first = series["a"].position(design.validation.start)
    std = log[0][0].scales["a"].std
    expected = np.expm1(np.log1p(series["a"].values[first - 1]) + 0.5 * std)
    assert out["a"][0, 0] == pytest.approx(expected, rel=1e-5)


def test_refits_happen_every_13_weeks_on_the_weeks_known_by_then(design, monkeypatch):
    seen = []
    real = lm.training_data
    monkeypatch.setattr(lm, "training_data", lambda *a: seen.append(a[2:]) or real(*a))
    log = []
    lm.run_setting(design, {"a": _series(_random())}, (32, 26), 2, START, _fixed(0.0, log))
    first = design.validation.start - 4 * WEEK
    assert seen == [(START, first + i * 13 * WEEK, 26) for i in range(5)]
    assert [entry[1:] for entry in log] == [((32, 26), 2)] * 5


def test_no_forecast_sees_its_own_week_or_a_later_one(design):
    values = _random().astype(float)
    base, _ = lm.run_setting(design, {"a": _series(values)}, (16, 13), 0, START, _fixed(0.3))
    first = 182
    for week in range(175, 234, 3):
        changed = values.copy()
        changed[week] += 300
        new, _ = lm.run_setting(design, {"a": _series(changed)}, (16, 13), 0, START, _fixed(0.3))
        rows, columns = np.nonzero(new["a"] != base["a"])
        for row, column in zip(rows, columns, strict=True):
            assert week <= first + row - design.horizons[column]


def test_seeds_are_averaged_and_the_total_picks_the_setting(design):
    changes = {0: 0.0, 1: 0.1, 2: 0.5}

    def train(design, data, setting, seed):
        # Every setting but one is far off.
        return Fixed(changes[seed] + (0 if setting == (32, 13) else 3)), 7

    series = {n: _series(_random(i)) for i, n in enumerate(("all", "without_vgtrk", "owner"))}
    result = lm.score_lstm(design, series, "mean_last_4_weeks", train)
    assert result["chosen"] == {"units": 32, "input_weeks": 13}
    runs = [
        lm.run_setting(design, series, (32, 13), seed, START, _fixed(change))[0]
        for seed, change in changes.items()
    ]
    for name in series:
        expected = np.mean([run[name] for run in runs], axis=0)
        assert np.array(result["scores"][name]["forecasts"]) == pytest.approx(expected)
    row = result["settings"][2]
    assert row["epochs_by_seed"] == [[7] * 5] * 3
    errors = [ev.absolute_errors(series["all"], design.validation, r["all"]).mean() for r in runs]
    assert row["mae_by_seed"] == pytest.approx(errors)
    assert result["scores"]["all"]["mae"] == pytest.approx(row["mae"])


def test_equal_scores_keep_the_simpler_setting_and_training_starts_in_2021(design, monkeypatch):
    starts = set()
    real = lm.training_data
    monkeypatch.setattr(lm, "training_data", lambda *a: starts.add(a[2]) or real(*a))
    result = lm.score_lstm(design, {"all": _series(_random())}, "last_week", _fixed(0.0))
    assert result["chosen"] == {"units": 16, "input_weeks": 13}
    assert starts == {design.train.start}


def test_network_follows_the_design(design):
    network = lm.build_network(design, (16, 26))
    names = [type(layer).__name__ for layer in network.layers]
    assert names == ["InputLayer", "LSTM", "Dropout", "Dense"]
    assert network.input_shape == (None, 26, 1) and network.output_shape == (None, 4)
    assert network.layers[1].units == 16 and network.layers[2].rate == 0.2
    assert type(network.optimizer).__name__ == "Adam"
    assert float(network.optimizer.learning_rate) == pytest.approx(0.001)
    assert network.optimizer.clipnorm == 1.0
    assert network.loss == "mean_absolute_error"
    # Before any training the network predicts no change.
    assert (network.predict(np.ones((2, 26, 1)), verbose=0) == 0).all()


def test_training_passes_the_design_values_and_keeps_the_best_weights(design, monkeypatch):
    values = 200 + 100 * np.sin(np.arange(120) / 4)
    data = lm.training_data(design, {"a": _series(values)}, START, START + 119 * WEEK, 13)
    seen = {}
    build = lm.build_network

    def spy(*args):
        network = build(*args)
        fit = network.fit

        def record(x, y, **options):
            seen.update(options, x=x)
            return fit(x, y, **options)

        network.fit = record
        return network

    monkeypatch.setattr(lm, "build_network", spy)
    quick = replace(design, lstm_training=replace(design.lstm_training, max_epochs=12, patience=2))
    network, ran = lm.train_network(quick, data, (16, 13), 0)
    assert seen["epochs"] == 12 and seen["batch_size"] == 32 and 1 <= ran <= 12
    assert seen["x"] is data.train_x and seen["validation_data"][0] is data.stop_x
    stop = seen["callbacks"][0]
    assert (stop.monitor, stop.patience, stop.restore_best_weights) == ("val_loss", 2, True)
    # It learned something on a regular wave.
    learned = np.abs(network.predict(data.stop_x, verbose=0) - data.stop_y).mean()
    assert learned < np.abs(data.stop_y).mean()


def test_repeatable_mode_gives_the_same_network_twice():
    code = f"""
import datetime as dt, numpy as np, tensorflow as tf
from dataclasses import replace
from piracylens.forecast import lstm_model as lm
from piracylens.forecast.evaluate import Series
from piracylens.forecast.preregistration import load_preregistration
tf.config.experimental.enable_op_determinism()
p = load_preregistration({str(DESIGN)!r})
p = replace(p, lstm_training=replace(p.lstm_training, max_epochs=3, patience=2))
start = dt.date(2021, 1, 4)
s = {{"a": Series(start, np.random.default_rng(0).integers(50, 500, 120).astype(float))}}
d = lm.training_data(p, s, start, start + dt.timedelta(weeks=119), 13)
a, b, c = (lm.train_network(p, d, (16, 13), k)[0].predict(d.stop_x, verbose=0) for k in (0, 0, 1))
assert (a == b).all() and (a != c).any()
print("same")
"""
    done = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, cwd=ROOT
    )
    assert done.stdout.strip().endswith("same"), done.stderr[-2000:]


def test_command(tmp_path, monkeypatch, capsys):
    import tensorflow as tf

    # The repeatable mode is global and would stay on for the other tests.
    calls = []
    monkeypatch.setattr(
        tf.config.experimental, "enable_op_determinism", lambda: calls.append("repeatable")
    )
    names = ["all", "without_vgtrk", "without_ru_market", *(f"owner{i}" for i in range(10))]
    series = {n: _series(_random(i)) for i, n in enumerate(names)}
    data, out, base = tmp_path / "s", tmp_path / "l.json", tmp_path / "b.json"
    data.write_text("series")
    inputs = {"design_sha256": ev.sha256(DESIGN), "series_sha256": ev.sha256(data)}
    ev.write_json(base, {**inputs, "best_baseline": "mean_last_4_weeks"})
    monkeypatch.setattr(lm, "load_series", lambda path, design: series)
    real = lm.score_lstm
    monkeypatch.setattr(lm, "score_lstm", lambda d, s, b: real(d, s, b, _fixed(0.0)))
    argv = ["x", "--design", DESIGN, "--series", data, "--baselines", base, "--out", out]
    monkeypatch.setattr(sys, "argv", [str(a) for a in argv])
    lm.main()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert calls == ["repeatable"]
    assert {k: result[k] for k in inputs} == inputs
    assert len(result["scores"]) == 13
    assert result["scores"]["all"]["relative"] == pytest.approx(1)
    assert "validation only" in capsys.readouterr().out
