"""Tests for the single reading of the test weeks, on made-up requests and stand-in models."""

import copy
import datetime as dt
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from piracylens.forecast import evaluate as ev
from piracylens.forecast import lstm_model as lm
from piracylens.forecast import prophet_model as pm
from piracylens.forecast import single_reading as sr
from piracylens.forecast.preregistration import Bootstrap
from piracylens.forecast.reading_rules import load_rules
from piracylens.forecast.series import build

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
WEEK = dt.timedelta(days=7)
D = dt.date
INPUTS = {"design_sha256": "d", "series_sha256": "s"}
SERIES = ["all", "without_vgtrk", "without_ru_market", "steady", "vgtrk"]


def _write_table(path, seed=0, change=None):
    """Two owners with random weekly counts from 2019 to the last, incomplete week."""
    rng = np.random.default_rng(seed)
    weeks = [D(2019, 1, 7) + i * WEEK for i in range(407)]
    counts = {g: dict(zip(weeks, rng.integers(5, 60, 407), strict=True)) for g in SERIES[3:]}
    for (group, week), n in (change or {}).items():
        counts[group][week] = n
    rows = [
        (group, "ru" if group == "vgtrk" else "global", week, int(n))
        for group, by_week in counts.items()
        for week, n in by_week.items()
    ]
    con = duckdb.connect()
    con.execute("CREATE TABLE w (g VARCHAR, m VARCHAR, d DATE, n INT)")
    con.executemany("INSERT INTO w VALUES (?, ?, ?, ?)", rows)
    con.execute(
        "COPY (SELECT g AS owner_group, m AS market, d::TIMESTAMP + INTERVAL 5 DAY "
        f"AS requested_at_utc FROM w, range(n)) TO '{path}' (FORMAT parquet)"
    ).fetchall()
    return counts


def _stand_in(offset, log=None):
    """A model that misses every true count by a fixed number, more with the long history."""

    def forecast(design, rules, series, targets, train_start):
        if log is not None:
            log.append((targets.start, train_start, {n: len(s.values) for n, s in series.items()}))
        extra = 0 if train_start == design.train.start else 3
        out = {}
        for name, one in series.items():
            first = one.position(targets.start)
            actual = one.values[first : first + len(targets)]
            out[name] = np.tile(actual[:, None] + offset + extra, (1, 4))
        return out

    return forecast


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A made-up table, its series file and the stored validation results."""
    rules, design = load_rules(
        CONFIGS / "forecast_test_reading.yaml", CONFIGS / "forecast_preregistration.yaml"
    )
    table = tmp_path / "requests.parquet"
    counts = _write_table(table)
    design = replace(
        design,
        table=str(table),
        groups=replace(design.groups, count=2),
        bootstrap=Bootstrap(block_weeks=8, resamples=1000, seed=0),
    )
    log = []
    monkeypatch.setattr(sr, "MODELS", {"prophet": _stand_in(9, log), "lstm": _stand_in(1, log)})
    monkeypatch.setattr(sr.lstm_model, "use_repeatable_cpu", lambda: None)
    series_path = tmp_path / "series.parquet"
    build(design, table, series_path)
    series = ev.load_series(series_path, design)
    best = rules.baseline
    chosen = {
        "prophet": {"yearly_seasonality": False, "changepoint_prior_scale": 0.5},
        "lstm": {"units": 32, "input_weeks": 26},
    }
    baselines = {**INPUTS, **ev.score_baselines(design, series), "best_baseline": best}
    ev.write_json(tmp_path / "validation_baselines.json", baselines)
    for name, model in sr.MODELS.items():
        made = model(design, rules, series, design.validation, design.train.start)
        result = {
            **INPUTS,
            "best_baseline": best,
            "chosen": chosen[name],
            "scores": ev.score_model(design, series, made, best),
        }
        ev.write_json(tmp_path / f"validation_{name}.json", result)
    log.clear()

    class World:
        pass

    w = World()
    w.rules, w.design, w.counts, w.log = rules, design, counts, log
    w.series, w.folder, w.table, w.series_path = series, tmp_path, table, series_path
    w.read = lambda: sr.read_once(design, rules, INPUTS, "r", series_path, tmp_path)
    return w


def _edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def _nothing_saved(world):
    return not (world.folder / sr.FORECASTS).exists() and not (world.folder / sr.REPORT).exists()


def _test_counts(world, name):
    by_owner = [
        [world.counts[g][week] for week in world.design.test.mondays()] for g in ("steady", "vgtrk")
    ]
    steady, vgtrk = (np.array(c, dtype=float) for c in by_owner)
    return {"all": steady + vgtrk, "vgtrk": vgtrk}.get(name, steady)


def test_true_counts_are_the_requests_of_the_test_weeks(world):
    world.read()
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    assert saved["weeks"][0] == "2025-07-07" and saved["weeks"][-1] == "2026-10-12"
    assert list(saved["true_counts"]) == SERIES
    for name in SERIES:
        assert saved["true_counts"][name] == _test_counts(world, name).tolist()


def test_baselines_use_only_earlier_weeks(world):
    world.read()
    saved = json.loads((world.folder / sr.FORECASTS).read_text())["forecasts"]
    known = world.counts["steady"]
    for row, week in ((0, D(2025, 7, 7)), (66, D(2026, 10, 12))):
        for h in (1, 2, 3, 4):
            last = week - h * WEEK
            cells = {b: saved[b]["steady"][row][h - 1] for b in world.design.baselines}
            assert cells["last_week"] == known[last]
            assert cells["mean_last_4_weeks"] == np.mean([known[last - i * WEEK] for i in range(4)])
            assert cells["same_week_last_year"] == known[week - 52 * WEEK]


def test_order_of_the_run(world):
    world.read()
    train, longer = world.design.train.start, world.design.long_history_train_start
    validation, test = world.design.validation.start, world.design.test.start
    assert [(t, s) for t, s, _ in world.log] == [
        (validation, train),
        (validation, train),
        (test, train),
        (test, train),
        (test, longer),
        (test, longer),
    ]
    # The validation check gets series that end with validation: 338 weeks from 2019.
    assert [lengths["all"] for *_, lengths in world.log] == [338, 338, 406, 406, 406, 406]


def test_figures_of_the_report(world):
    report = world.read()
    actual = _test_counts(world, "all")
    known = {
        w: world.counts["steady"][w] + world.counts["vgtrk"][w] for w in world.counts["steady"]
    }
    mondays = world.design.test.mondays()
    last = np.array([[abs(known[w - h * WEEK] - known[w]) for h in (1, 2, 3, 4)] for w in mondays])
    bar = np.array(
        [
            [
                abs(np.mean([known[w - (h + i) * WEEK] for i in range(4)]) - known[w])
                for h in (1, 2, 3, 4)
            ]
            for w in mondays
        ]
    )
    rows = report["scores"]["all"]
    assert rows["last_week"]["mae"] == pytest.approx(last.mean())
    assert rows["last_week"]["relative"] == 1
    assert rows["mean_last_4_weeks"]["mae_by_horizon"] == pytest.approx(bar.mean(axis=0))
    assert "gain_over_baseline" not in rows["mean_last_4_weeks"]
    lstm = rows["lstm"]
    assert lstm["mae"] == pytest.approx(1)
    assert lstm["relative"] == pytest.approx(1 / last.mean())
    assert lstm["mape"] == pytest.approx((100 / actual).mean())
    assert lstm["gain_over_baseline"][0] == pytest.approx(bar.mean() - 1)
    assert lstm["long_history"]["mae"] == pytest.approx(4)
    assert lstm["long_history"]["change_in_mae"] == pytest.approx(3)
    assert lstm["long_history"]["relative"] == pytest.approx(4 / last.mean())
    in_2025 = np.array([w.year == 2025 for w in mondays])
    by_year = rows["mean_last_4_weeks"]["by_year"]
    assert {y: v["weeks"] for y, v in by_year.items()} == {"2025": 26, "2026": 41}
    assert by_year["2025"]["mae"] == pytest.approx(bar[in_2025].mean())
    assert by_year["2026"]["relative"] == pytest.approx(
        bar[~in_2025].mean() / last[~in_2025].mean()
    )
    assert "mape" not in report["scores"]["vgtrk"]["lstm"]
    assert "long_history" not in rows["last_week"]


def test_the_lstm_on_the_total_decides(world):
    report = world.read()
    gain = report["scores"]["all"]["lstm"]["gain_over_baseline"]
    deciding = report["deciding_gain"]
    assert [deciding["requests"], *deciding["interval"]] == gain
    assert (deciding["model"], deciding["series"]) == ("lstm", "all")
    assert report["verdict"] == "beats_baseline"
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    swapped = copy.deepcopy(saved)
    for name in SERIES:
        if name != "all":
            swapped["forecasts"]["lstm"][name] = (np.zeros((67, 4)) - 1000).tolist()
    swapped["forecasts"]["prophet"]["all"] = (np.zeros((67, 4)) - 1000).tolist()
    assert sr.make_report(world.design, world.rules, swapped)["verdict"] == "beats_baseline"
    swapped["forecasts"]["lstm"]["all"] = (np.zeros((67, 4)) - 1000).tolist()
    assert sr.make_report(world.design, world.rules, swapped)["verdict"] == "worse_than_baseline"


def test_percentage_error_is_blank_with_an_empty_week_and_silent_series_stay(world, capsys):
    world.read()
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    saved["true_counts"]["all"][5] = 0.0
    saved["true_counts"]["steady"] = [0.0] * 67
    for model in saved["forecasts"].values():
        model["steady"] = np.zeros((67, 4)).tolist()
    report = sr.make_report(world.design, world.rules, saved)
    assert all(row["mape"] is None for row in report["scores"]["all"].values())
    assert report["scores"]["without_vgtrk"]["lstm"]["mape"] is not None
    assert report["scores"]["steady"]["lstm"]["relative"] is None
    assert report["scores"]["steady"]["lstm"]["by_year"]["2025"]["relative"] is None
    sr.print_report(world.design, report)
    assert "steady" in capsys.readouterr().out


def test_nothing_about_the_test_is_printed_before_the_forecasts_are_saved(
    world, monkeypatch, capsys
):
    seen = {}
    real = sr.save_forecasts

    def spy(path, *args):
        seen["before"] = capsys.readouterr().out
        real(path, *args)

    monkeypatch.setattr(sr, "save_forecasts", spy)
    world.read()
    lines = [line.split(" (")[0] for line in seen["before"].splitlines()]
    assert lines == [
        "validation repeated: prophet",
        "validation repeated: lstm",
        "validation results match; reading the test weeks",
        "test weeks forecast: prophet",
        "test weeks forecast: lstm",
        "test weeks forecast: prophet_long_history",
        "test weeks forecast: lstm_long_history",
    ]


def test_a_finished_reading_is_refused_and_files_are_read_only(world):
    world.read()
    for name in (sr.FORECASTS, sr.REPORT):
        assert not os.stat(world.folder / name).st_mode & 0o222
    before = (world.folder / sr.REPORT).read_bytes()
    with pytest.raises(ev.EvaluationError, match="already read"):
        world.read()
    assert (world.folder / sr.REPORT).read_bytes() == before


def test_after_a_break_only_the_report_is_made(world, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sr, "make_report", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            world.read()
    saved = (world.folder / sr.FORECASTS).read_bytes()
    assert not (world.folder / sr.REPORT).exists()
    monkeypatch.setattr(sr, "MODELS", None)
    monkeypatch.setattr(sr, "make_series", None)
    assert world.read()["verdict"] == "beats_baseline"
    assert (world.folder / sr.FORECASTS).read_bytes() == saved


def test_a_break_before_saving_leaves_nothing(world, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(sr, "forecast_test", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            world.read()
    assert _nothing_saved(world)
    world.read()


def test_saved_forecasts_from_other_rules_are_refused(world):
    world.read()
    (world.folder / sr.REPORT).unlink()
    with pytest.raises(ev.EvaluationError, match="other inputs"):
        sr.read_once(world.design, world.rules, INPUTS, "x", world.series_path, world.folder)


def _shift_forecast(by):
    def change(data):
        data["scores"]["vgtrk"]["forecasts"][51][3] += by

    return change


def _shift_error(data):
    data["scores"]["steady"]["same_week_last_year"]["mae_by_horizon"][2] += 0.02


def _shift_mean(data):
    data["scores"]["steady"]["last_week"]["mae"] += 0.02


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("lstm", _shift_forecast(0.02), "lstm: validation results differ"),
        ("prophet", _shift_forecast(-0.02), "prophet: validation results differ"),
        ("prophet", _shift_forecast(float("nan")), "prophet: validation results differ"),
        ("baselines", _shift_error, "baselines: validation results differ"),
        ("baselines", _shift_mean, "baselines: validation results differ"),
        ("lstm", lambda d: d.update(design_sha256="x"), "made from other inputs"),
        ("baselines", lambda d: d.update(series_sha256="x"), "made from other inputs"),
        ("prophet", lambda d: d.update(best_baseline="last_week"), "another baseline"),
        ("lstm", lambda d: d["chosen"].update(units=16), "another lstm setting"),
        ("prophet", lambda d: d["chosen"].update(yearly_seasonality=True), "another prophet"),
        ("lstm", lambda d: d["scores"].pop("steady"), "cover other series"),
        ("baselines", lambda d: d["scores"].pop("steady"), "cover other series"),
        ("lstm", lambda d: d["scores"]["all"]["forecasts"].pop(), "another shape"),
    ],
)
def test_the_reading_stops_before_the_test_if_validation_differs(
    world, monkeypatch, name, change, message
):
    monkeypatch.setattr(sr, "make_series", lambda *a: pytest.fail("the test weeks were read"))
    _edit(world.folder / f"validation_{name}.json", change)
    with pytest.raises(ev.EvaluationError, match=message):
        world.read()
    assert _nothing_saved(world)


def test_a_difference_within_the_tolerance_passes(world):
    _edit(world.folder / "validation_lstm.json", _shift_forecast(0.009))
    world.read()
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    assert saved["validation_differences"]["lstm"] == pytest.approx(0.009)


def test_a_missing_validation_result_stops(world):
    (world.folder / "validation_prophet.json").unlink()
    with pytest.raises(ev.EvaluationError, match="input not found"):
        world.read()


@pytest.mark.parametrize("week", [D(2019, 1, 7), D(2025, 6, 23)])
def test_a_changed_week_up_to_validation_stops(world, week):
    _write_table(world.table, change={("steady", week): 70})
    with pytest.raises(ev.EvaluationError, match="up to validation changed"):
        world.read()
    assert _nothing_saved(world)


def test_a_change_after_validation_does_not_stop(world):
    _write_table(world.table, change={("steady", D(2025, 6, 30)): 70})
    world.read()


def test_saving_refuses_missing_values(world):
    series = sr.read_test_series(world.design, world.table, world.series)
    forecasts = sr.forecast_test(world.design, world.rules, series)
    path = world.folder / sr.FORECASTS
    broken = copy.deepcopy(forecasts)
    broken["lstm"]["all"][3, 1] = np.nan
    with pytest.raises(ev.EvaluationError, match="lstm: a test week"):
        sr.save_forecasts(path, world.design, series, broken, {})
    del forecasts["prophet"]["steady"]
    with pytest.raises(ev.EvaluationError, match="prophet: a test week"):
        sr.save_forecasts(path, world.design, series, forecasts, {})
    assert _nothing_saved(world)


class _Network:
    def predict(self, inputs, verbose):
        return np.zeros((len(inputs), 4))


def test_lstm_gets_the_chosen_setting_every_seed_and_six_trainings(world, monkeypatch):
    calls = []

    def train(design, data, setting, seed):
        calls.append((setting, seed, len(data.train_x)))
        network = _Network()
        network.predict = lambda inputs, verbose: np.full((len(inputs), 4), float(seed))
        return network, 1

    monkeypatch.setattr(lm, "train_network", train)
    series = sr.read_test_series(world.design, world.table, world.series)
    design, rules = world.design, world.rules
    out = sr.forecast_lstm(design, rules, series, design.test, design.train.start)
    assert [c[:2] for c in calls] == [((32, 26), seed) for seed in (0, 1, 2) for _ in range(6)]
    # 13 more known weeks at every refit give 13 more windows for each of the five series.
    assert np.diff([c[2] for c in calls[:6]]).tolist() == [65] * 5
    monkeypatch.setattr(lm, "train_network", lambda d, x, s, seed: (_Network(), 1))
    flat = sr.forecast_lstm(design, rules, series, design.test, design.train.start)
    first = series["all"].position(design.test.start)
    # Without a predicted change the last known week is repeated.
    assert flat["all"][0] == pytest.approx(series["all"].values[first - 4 : first][::-1])
    one = lm.run_setting(
        design, series, (32, 26), 1, design.train.start, lambda *a: train(*a), design.test
    )[0]
    zero, two = (
        lm.run_setting(design, series, (32, 26), s, design.train.start, train, design.test)[0]
        for s in (0, 2)
    )
    assert out["all"] == pytest.approx((zero["all"] + one["all"] + two["all"]) / 3)


def test_lstm_trains_from_the_start_it_is_given(world, monkeypatch):
    starts = set()
    real = lm.training_data
    monkeypatch.setattr(lm, "training_data", lambda *a: starts.add(a[2]) or real(*a))
    monkeypatch.setattr(lm, "train_network", lambda d, x, s, seed: (_Network(), 1))
    series = sr.read_test_series(world.design, world.table, world.series)
    longer = world.design.long_history_train_start
    sr.forecast_lstm(world.design, world.rules, series, world.design.test, longer)
    assert starts == {longer}


def test_library_version_and_repeatable_mode_come_first(world, monkeypatch):
    order = []
    monkeypatch.setattr(sr.prophet_model, "check_library", lambda d: order.append("version"))
    monkeypatch.setattr(sr.lstm_model, "use_repeatable_cpu", lambda: order.append("repeatable"))
    real = sr.check_validation
    monkeypatch.setattr(sr, "check_validation", lambda *a: order.append("check") or real(*a))
    world.read()
    assert order == ["version", "repeatable", "check"]


def test_forecasts_of_other_weeks_are_refused(world):
    world.read()
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    saved["weeks"] = ["2025-06-30", *saved["weeks"][:-1]]
    with pytest.raises(ev.EvaluationError, match="other weeks"):
        sr.make_report(world.design, world.rules, saved)


def test_prophet_gets_the_chosen_setting_the_start_and_only_known_weeks(world, monkeypatch):
    calls = []

    class Fake:
        def __init__(self, **options):
            self.options = options

        def fit(self, frame, **options):
            self.frame = frame
            calls.append((self.options, frame["ds"].iloc[0].date(), frame["ds"].iloc[-1].date()))

        def predict(self, ahead):
            assert ahead["ds"].min() > self.frame["ds"].max()
            return pd.DataFrame({"yhat": np.zeros(len(ahead))})

    monkeypatch.setattr(pm.prophet, "Prophet", Fake)
    series = {"all": sr.read_test_series(world.design, world.table, world.series)["all"]}
    for start in (world.design.train.start, world.design.long_history_train_start):
        calls.clear()
        sr.forecast_prophet(world.design, world.rules, series, world.design.test, start)
        assert {first for _, first, _ in calls} == {start}
        assert [last for *_, last in calls] == [D(2025, 6, 9) + i * WEEK for i in range(70)]
        assert {(o["yearly_seasonality"], o["changepoint_prior_scale"]) for o, *_ in calls} == {
            (False, 0.5)
        }


def test_command(world, monkeypatch, capsys):
    monkeypatch.setattr(sr, "load_rules", lambda rules, design: (world.rules, world.design))
    design, rules = (
        CONFIGS / "forecast_preregistration.yaml",
        CONFIGS / "forecast_test_reading.yaml",
    )
    inputs = {"design_sha256": ev.sha256(design), "series_sha256": ev.sha256(world.series_path)}
    for name in ("baselines", "prophet", "lstm"):
        _edit(world.folder / f"validation_{name}.json", lambda d: d.update(inputs))
    argv = ["x", "--design", design, "--rules", rules]
    argv += ["--series", world.series_path, "--results", world.folder]
    monkeypatch.setattr(sys, "argv", [str(a) for a in argv])
    sr.main()
    printed = capsys.readouterr().out
    assert "VERDICT beats_baseline: lstm against mean_last_4_weeks on all" in printed
    report = json.loads((world.folder / sr.REPORT).read_text())
    assert report["rules_sha256"] == ev.sha256(rules)
    assert report["forecasts_sha256"] == ev.sha256(world.folder / sr.FORECASTS)
    saved = json.loads((world.folder / sr.FORECASTS).read_text())
    assert saved["table_sha256"] == ev.sha256(world.table)
    with pytest.raises(SystemExit, match="STOP: .*already read"):
        sr.main()
    world.series_path.unlink()
    with pytest.raises(SystemExit, match="STOP: input not found"):
        sr.main()
