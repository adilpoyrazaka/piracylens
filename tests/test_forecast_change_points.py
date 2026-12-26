"""Tests for the description of level shifts, on made-up series."""

import copy
import datetime as dt
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from piracylens.forecast import change_points as cp
from piracylens.forecast import evaluate as ev
from piracylens.forecast.preregistration import load_preregistration

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULES = CONFIGS / "forecast_change_points.yaml"
DESIGN = CONFIGS / "forecast_preregistration.yaml"
WEEK = dt.timedelta(days=7)
TOTALS = ("all", "without_vgtrk", "without_ru_market")


def _raw():
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _with(path, value):
    data = copy.deepcopy(_raw())
    *parents, last = path.split(".")
    section = data
    for name in parents:
        section = section[name]
    section[last] = value
    return data


def _persistent(rng, n, share=0.9):
    out = [rng.standard_normal() / np.sqrt(1 - share**2)]
    for _ in range(n - 1):
        out.append(share * out[-1] + rng.standard_normal())
    return np.array(out)


def test_repo_rules_hold_the_agreed_search():
    rules = cp.load_shift_rules(RULES)
    assert rules == cp.ShiftRules(TOTALS, 13, 2000, 0.9, 0.05, 0)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("fixed_on", None, "quoted ISO date"),
        ("series", ["all"], "series must be"),
        ("period", "test", "period must be"),
        ("runs", True, "runs must be"),
        ("reported", "causes", "reported must be"),
        ("stl_figure.weeks", "all", "stl_figure must be"),
        ("search.shift_in", "mean", "shift_in must be"),
        ("search.method", "greedy", "method must be"),
        ("search.min_weeks_between_shifts", 1, "whole number >= 2"),
        ("search.min_weeks_between_shifts", 13.0, "whole number >= 2"),
        ("strictness.made_up_series", 10, "whole number >= 100"),
        ("strictness.seed", -1, "whole number >= 0"),
        ("strictness.persistence", 1.0, "between 0 and 1"),
        ("strictness.share_with_false_shift", 0.0, "between 0 and 1"),
        ("strictness.other", 1, "unexpected fields"),
        ("other", 1, "unexpected fields"),
    ],
)
def test_changed_rules_are_rejected(path, value, message):
    with pytest.raises(cp.RulesError, match=message):
        cp.parse_shift_rules(_with(path, value))


@pytest.mark.parametrize("section", sorted(_raw()))
def test_missing_section_is_rejected(section):
    data = _raw()
    del data[section]
    with pytest.raises(cp.RulesError, match="missing fields"):
        cp.parse_shift_rules(data)


def test_search_agrees_with_trying_every_split():
    values = np.random.default_rng(1).normal(size=17)
    errors, splits = cp.best_splits(values, 3)
    assert len(errors) == 5
    for shifts in range(5):
        best = min(
            (sum(((part - part.mean()) ** 2).sum() for part in np.split(values, at)), at)
            for at in itertools.combinations(range(1, 17), shifts)
            if min(np.diff([0, *at, 17])) >= 3
        )
        assert errors[shifts] == pytest.approx(best[0])
        assert splits[shifts] == list(best[1])


def test_a_clear_step_is_found_in_its_week_and_a_short_one_is_not():
    rng = np.random.default_rng(2)
    values = rng.normal(0, 0.05, 120)
    values[70:] += 1
    assert cp.find_shifts(values, 13, 50) == [70]
    spike = rng.normal(0, 0.05, 120)
    spike[60:66] += 0.3
    assert cp.find_shifts(spike, 13, 50) == []


def test_two_steps_are_found_and_the_amount_decides():
    values = np.random.default_rng(3).normal(0, 0.05, 150)
    values[50:] += 1
    values[100:] -= 0.5
    assert cp.find_shifts(values, 13, 50) == [50, 100]
    assert cp.find_shifts(values, 13, 1e9) == []


def test_needed_strictness_is_the_border():
    values = _persistent(np.random.default_rng(4), 100)
    needed = cp.needed_strictness(values, 13)
    assert cp.find_shifts(values, 13, needed * 1.0001) == []
    assert cp.find_shifts(values, 13, needed * 0.9999) != []
    assert cp.needed_strictness(values * 7 + 3, 13) == pytest.approx(needed)
    assert cp.needed_strictness(values[:20], 13) == 0


def test_made_up_series_are_as_persistent_as_the_rules_say():
    rules = replace(cp.load_shift_rules(RULES), made_up_series=3000)
    made = cp.made_up_series(60, rules)
    assert made.shape == (3000, 60)
    assert np.corrcoef(made[:, 30], made[:, 31])[0, 1] == pytest.approx(0.9, abs=0.02)
    # The spread is the same from the first week on.
    assert made[:, [0, 1, 59]].std(axis=0) == pytest.approx([1 / np.sqrt(0.19)] * 3, rel=0.05)


def test_made_up_series_repeat():
    rules = replace(cp.load_shift_rules(RULES), made_up_series=100)
    assert np.array_equal(cp.made_up_series(30, rules), cp.made_up_series(30, rules))


def test_at_most_the_allowed_share_shows_a_false_shift():
    rules = replace(cp.load_shift_rules(RULES), made_up_series=400)
    amount = cp.strictness(100, rules)
    own = [bool(cp.find_shifts(one, 13, amount)) for one in cp.made_up_series(100, rules)]
    assert 0.04 <= np.mean(own) <= 0.05
    rng = np.random.default_rng(5)
    fresh = [bool(cp.find_shifts(_persistent(rng, 100), 13, amount)) for _ in range(400)]
    assert np.mean(fresh) < 0.1


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three totals with one known step, a finished reading and quick settings."""
    design = load_preregistration(DESIGN)
    first = dt.date(2019, 1, 7)
    rng = np.random.default_rng(6)
    levels = np.where(np.arange(406) < 304, 1000, 250)  # step in the week of 2024-11-04
    series = {
        name: ev.Series(first, np.round(levels * np.exp(rng.normal(0, 0.05, 406))))
        for name in TOTALS
    }
    flat = np.round(500 * np.exp(rng.normal(0, 0.05, 406)))
    series["without_ru_market"] = ev.Series(first, flat)
    rules = replace(cp.load_shift_rules(RULES), made_up_series=100)
    inputs = {"design_sha256": "d", "series_sha256": "s", "rules_sha256": "r"}
    start = series["all"].position(design.test.start)
    saved = {
        **inputs,
        "true_counts": {n: s.values[start:].tolist() for n, s in series.items()},
    }
    (tmp_path / cp.FORECASTS).write_text(json.dumps(saved))
    (tmp_path / cp.REPORT).write_text("{}")
    monkeypatch.setattr(cp, "load_series", lambda path, design: series)
    monkeypatch.setattr(cp, "read_test_series", lambda design, table, old: old)

    class World:
        pass

    w = World()
    w.design, w.rules, w.series, w.folder, w.inputs = design, rules, series, tmp_path, inputs
    w.run = lambda: cp.run_once(design, rules, inputs, tmp_path / "x.parquet", tmp_path)
    return w


def test_shift_weeks_and_levels(world, capsys):
    result = world.run()
    assert result["weeks"] == 302
    counts = world.series["all"].values
    # The training start is week 104 of the series.
    before, after = counts[104:304].mean(), counts[304:].mean()
    assert result["series"]["all"]["shifts"] == [
        {
            "first_week": "2024-11-04",
            "mean_before": pytest.approx(before),
            "mean_after": pytest.approx(after),
        }
    ]
    assert [(x["first_week"], x["weeks"]) for x in result["series"]["all"]["levels"]] == [
        ("2021-01-04", 200),
        ("2024-11-04", 102),
    ]
    assert result["series"]["without_ru_market"]["shifts"] == []
    cp.print_result(result)
    printed = capsys.readouterr().out
    assert "without_ru_market: no shift found" in printed
    assert "from 2024-11-04" in printed and "(-75%)" in printed


def test_the_search_uses_log_counts(world, monkeypatch):
    seen = []
    real = cp.find_shifts
    monkeypatch.setattr(cp, "find_shifts", lambda v, *a: seen.append(v) or real(v, *a))
    world.run()
    assert seen[0] == pytest.approx(np.log1p(world.series["all"].values[104:]))


def test_runs_once_and_only_after_the_reading(world):
    (world.folder / cp.REPORT).rename(world.folder / "away")
    with pytest.raises(ev.EvaluationError, match="not read yet"):
        world.run()
    (world.folder / "away").rename(world.folder / cp.REPORT)
    world.run()
    for name in (cp.RESULT, cp.SHIFT_FIGURE, cp.STL_FIGURE):
        assert (world.folder / name).stat().st_size > 0
    with pytest.raises(ev.EvaluationError, match="already run"):
        world.run()


def _saved(world, change):
    path = world.folder / cp.FORECASTS
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(design_sha256="x"), "other inputs"),
        (lambda d: d.update(series_sha256="x"), "other inputs"),
        (lambda d: d["true_counts"]["all"].__setitem__(66, 1.0), "differ from the reading"),
    ],
)
def test_other_data_than_in_the_reading_stops(world, change, message):
    _saved(world, change)
    with pytest.raises(ev.EvaluationError, match=message):
        world.run()
    assert not (world.folder / cp.RESULT).exists()


def test_a_series_of_another_length_stops(world):
    short = {n: ev.Series(s.first_week, s.values[:-1]) for n, s in world.series.items()}
    with pytest.raises(ev.EvaluationError, match="does not cover"):
        cp.describe(world.design, world.rules, short)


def test_a_series_that_starts_late_stops(world):
    late = {n: ev.Series(dt.date(2021, 1, 11), s.values[105:]) for n, s in world.series.items()}
    with pytest.raises(ev.EvaluationError, match="does not cover"):
        cp.describe(world.design, world.rules, late)


def test_stl_gets_only_the_training_weeks(world, monkeypatch):
    from statsmodels.tsa import seasonal

    seen = {}
    real = seasonal.STL

    def spy(values, **options):
        seen.update(options, values=values)
        return real(values, **options)

    monkeypatch.setattr(seasonal, "STL", spy)
    cp.draw_stl(world.folder / "stl.png", world.design, world.series["all"])
    assert seen["values"] == pytest.approx(np.log1p(world.series["all"].values[104:286]))
    assert (seen["period"], seen["robust"]) == (52, False)


def test_command(world, monkeypatch, capsys):
    path = world.folder / "series.parquet"
    path.write_text("x")
    _saved(
        world, lambda d: d.update(design_sha256=ev.sha256(DESIGN), series_sha256=ev.sha256(path))
    )
    monkeypatch.setattr(cp, "load_shift_rules", lambda path: world.rules)
    argv = ["x", "--design", DESIGN, "--rules", RULES, "--series", path, "--results", world.folder]
    monkeypatch.setattr(sys, "argv", [str(a) for a in argv])
    cp.main()
    assert "names no cause" in capsys.readouterr().out
    result = json.loads((world.folder / cp.RESULT).read_text())
    assert result["rules_sha256"] == ev.sha256(RULES)
    with pytest.raises(SystemExit, match="STOP: .*already run"):
        cp.main()
    path.unlink()
    with pytest.raises(SystemExit, match="STOP: input not found"):
        cp.main()
