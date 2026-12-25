"""Tests for the rules of the single reading of the test weeks."""

import hashlib
from pathlib import Path

import pytest
import yaml

from piracylens.forecast.preregistration import load_preregistration
from piracylens.forecast.reading_rules import FIXED, RulesError, load_rules, parse_rules

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULES = CONFIGS / "forecast_test_reading.yaml"
DESIGN = CONFIGS / "forecast_preregistration.yaml"
SHA256 = hashlib.sha256(DESIGN.read_bytes()).hexdigest()


def _raw() -> dict:
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _parse(data: object):
    return parse_rules(data, load_preregistration(DESIGN), SHA256)


def _with(path: str, value: object) -> dict:
    data = _raw()
    *parents, last = path.split(".")
    section = data
    for name in parents:
        section = section[name]
    section[last] = value
    return data


def test_repo_rules_hold_the_agreed_reading():
    rules, design = load_rules(RULES, DESIGN)
    assert (rules.lstm_units, rules.lstm_input_weeks) == (32, 26)
    assert (rules.prophet_yearly, rules.prophet_changepoint_scale) == (False, 0.5)
    assert rules.baseline == "mean_last_4_weeks"
    assert rules.baseline in design.baselines
    assert rules.tolerance_requests == 0.01
    assert _raw()["verdict"]["model"] == "lstm"
    assert _raw()["verdict"]["series"] == "all"
    assert _raw()["lstm_trainings"] == {"first_known_until_week": "2025-06-09", "count": 6}


def test_reported_models_cover_the_baselines_of_the_design():
    baselines = load_preregistration(DESIGN).baselines
    assert _raw()["reported"]["models"] == [*baselines, "prophet", "lstm"]


def test_rules_are_refused_with_another_design_file(tmp_path):
    changed = tmp_path / "design.yaml"
    changed.write_bytes(DESIGN.read_bytes() + b"\n")
    with pytest.raises(RulesError, match="another design file"):
        load_rules(RULES, changed)


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.1, 300.0), "beats_baseline"),
        ((0.0, 300.0), "no_difference_shown"),
        ((-27.0, 353.0), "no_difference_shown"),
        ((-300.0, 0.0), "no_difference_shown"),
        ((-300.0, -0.1), "worse_than_baseline"),
    ],
)
def test_verdict_needs_the_whole_interval_on_one_side_of_zero(interval, expected):
    assert _parse(_raw()).verdict(interval) == expected


@pytest.mark.parametrize("interval", [(2.0, 1.0), (float("nan"), 1.0)])
def test_verdict_refuses_what_is_not_an_interval(interval):
    with pytest.raises(RulesError, match="not an interval"):
        _parse(_raw()).verdict(interval)


@pytest.mark.parametrize("path", [f"{s}.{f}" for s, fields in FIXED.items() for f in fields])
def test_every_fixed_choice_is_enforced(path):
    with pytest.raises(RulesError, match=f"{path} must be"):
        _parse(_with(path, "something_else"))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("fixed_on", None, "quoted ISO date"),
        ("fixed_on", "soon", "quoted ISO date"),
        ("change_log", None, "must be a list"),
        ("models.lstm.units", 64, "not a setting of the design"),
        ("models.lstm.units", 32.0, "not a setting of the design"),
        ("models.lstm.input_weeks", 52, "not a setting of the design"),
        ("models.prophet.yearly_seasonality", 0, "not a setting of the design"),
        ("models.prophet.changepoint_prior_scale", 1.0, "not a setting of the design"),
        ("models.other", {}, "unexpected fields"),
        ("models.lstm.seeds", [0], "unexpected fields"),
        ("models.prophet.holidays", True, "unexpected fields"),
        ("reported.per_horizon", 1, "per_horizon must be True"),
        ("lstm_trainings.first_known_until_week", "2025-06-30", "must be '2025-06-09'"),
        ("lstm_trainings.count", 5, "count must be 6"),
        ("lstm_trainings.extra", 1, "unexpected fields"),
        ("validation_check.tolerance_requests", 0.0, "between 0 and 0.1"),
        ("validation_check.tolerance_requests", 1.0, "between 0 and 0.1"),
        ("validation_check.tolerance_requests", True, "between 0 and 0.1"),
        ("validation_check.tolerance_requests", "0.01", "between 0 and 0.1"),
        ("validation_check.rebuilt_series", "similar", "rebuilt_series must be"),
        ("validation_check.extra", 1, "unexpected fields"),
        ("verdict.second_model", "prophet", "unexpected fields"),
        ("extra", 1, "unexpected fields"),
    ],
)
def test_changed_rules_are_rejected(path, value, message):
    with pytest.raises(RulesError, match=message):
        _parse(_with(path, value))


@pytest.mark.parametrize("section", sorted(_raw()))
def test_missing_section_is_rejected(section):
    data = _raw()
    del data[section]
    with pytest.raises(RulesError, match="missing fields"):
        _parse(data)


@pytest.mark.parametrize("data", [None, [], "text"])
def test_a_file_without_sections_is_rejected(data):
    with pytest.raises(RulesError, match="must be a mapping"):
        _parse(data)
