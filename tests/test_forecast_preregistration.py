"""Tests for the pre-registered forecast design file and its loader."""

import copy
import datetime as dt
from pathlib import Path

import pytest
import yaml

from piracylens.data.aliases import load_aliases
from piracylens.forecast.preregistration import (
    PreregistrationError,
    load_preregistration,
    parse_preregistration,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DESIGN = CONFIGS / "forecast_preregistration.yaml"
_DROP = object()


@pytest.fixture
def raw():
    with DESIGN.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _edit(doc, path, value):
    doc = copy.deepcopy(doc)
    node = doc
    for key in path[:-1]:
        node = node[key]
    if value is _DROP:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return doc


def test_repo_design_file_holds_the_agreed_rules():
    p = load_preregistration(DESIGN)
    assert (p.train.start, p.train.end) == (dt.date(2021, 1, 4), dt.date(2024, 6, 30))
    assert (p.validation.start, p.validation.end) == (dt.date(2024, 7, 1), dt.date(2025, 6, 29))
    assert (p.test.start, p.test.end) == (dt.date(2025, 7, 7), dt.date(2026, 10, 18))
    assert (len(p.train), len(p.validation), len(p.test)) == (182, 52, 67)
    assert p.horizons == (1, 2, 3, 4)
    assert p.totals == ("all", "without_vgtrk", "without_ru_market")
    assert (p.groups.count, len(p.groups.rank_window), p.groups.min_active_weeks) == (10, 52, 26)
    assert p.baselines == ("last_week", "same_week_last_year", "mean_last_4_weeks")
    assert (p.prophet_refit_weeks, p.lstm_refit_weeks) == (1, 13)
    assert p.prophet_yearly == (False, True)
    assert p.prophet_changepoint_scales == (0.01, 0.05, 0.5)
    assert (p.lstm_input_weeks, p.lstm_units, p.lstm_seeds) == ((13, 26), (16, 32), (0, 1, 2))
    assert p.confidence == 0.95
    assert (p.bootstrap.block_weeks, p.bootstrap.resamples) == (8, 10_000)
    assert (p.start_rule.window_weeks, p.start_rule.min_active_weeks) == (13, 7)
    assert (p.prophet_version, p.prophet_yearly_waves, p.prophet_seed) == ("1.6.0", 10, 0)
    assert p.long_history_train_start == dt.date(2019, 1, 7)
    assert p.known_yearly_totals == {2025: 1_716_542, 2026: 961_961}


def test_test_weeks_were_not_seen_and_the_last_week_is_whole():
    p = load_preregistration(DESIGN)
    assert p.series_seen_until < p.test.start
    mondays = p.test.mondays()
    assert mondays[0] == p.test.start and mondays[-1] + dt.timedelta(days=6) == p.test.end
    assert p.test.end + dt.timedelta(days=7) > p.data_end


def test_groups_without_a_series_exist_in_the_alias_file():
    names = {row.group for row in load_aliases(CONFIGS / "owner_aliases.yaml", "owner")}
    assert set(load_preregistration(DESIGN).groups.never_own_series) <= names
    assert "vgtrk" in names


def test_lstm_training_settings():
    t = load_preregistration(DESIGN).lstm_training
    assert (t.dropout, t.learning_rate, t.clip_norm) == (0.2, 0.001, 1.0)
    assert (t.batch_size, t.max_epochs, t.stop_weeks, t.patience) == (32, 200, 13, 10)


SECTIONS = [
    "known_before",
    "data",
    "target",
    "periods",
    "series",
    "evaluation",
    "baselines",
    "prophet",
    "lstm",
    "metrics",
    "claim",
    "checks",
    "description",
    "breaks",
]


@pytest.mark.parametrize("section", SECTIONS)
def test_missing_or_extra_fields_are_rejected(raw, section):
    with pytest.raises(PreregistrationError, match="missing fields"):
        parse_preregistration(_edit(raw, (section,), _DROP))
    if section != "baselines":
        with pytest.raises(PreregistrationError, match="unexpected fields"):
            parse_preregistration(_edit(raw, (section, "typo"), 1))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("periods", "train", "start"), "2021-01-05", "Monday"),
        (("periods", "test", "end"), "2026-10-17", "Sunday"),
        (("periods", "train", "end"), "2024-06-23", "right after train"),
        (("periods", "validation", "end"), "2025-06-22", "between validation and test"),
        (("periods", "test", "start"), "2025-07-14", "between validation and test"),
        (("periods", "test", "end"), "2026-10-25", "last whole week"),
        (("periods", "test", "end"), "2026-10-11", "last whole week"),
        (("periods", "test", "start"), dt.date(2025, 7, 7), "quoted ISO date"),
        (("periods", "test_readings"), 2, "test_readings"),
        (("known_before", "series_seen_until"), "2025-07-07", "already seen"),
        (("known_before", "yearly_totals"), {2025: 5}, "quoted year"),
        (("known_before", "yearly_totals"), {}, "non-empty mapping"),
        (("known_before", "yearly_totals"), {"25": 5}, "quoted year"),
        (("data", "table"), " ", "data.table"),
        (("periods", "train"), "2021", "must be a mapping"),
        (("series", "groups", "never_own_series"), [""], "group names"),
        (("target", "unit"), "urls", "target.unit"),
        (("target", "horizons_weeks"), [1, 2, 4], "without gaps"),
        (("target", "horizons_weeks"), [2, 3], "without gaps"),
        (("series", "totals"), ["all"], "series.totals"),
        (("series", "groups", "rank_window", "end"), "2024-07-07", "end with it"),
        (("series", "groups", "min_active_weeks"), 53, "longer than"),
        (("series", "groups", "count"), True, "integer"),
        (("series", "groups", "never_own_series"), ["a", "a"], "duplicates"),
        (("evaluation", "select_on"), "test", "select_on"),
        (("evaluation", "refit_every_weeks", "lstm"), 0, "integer"),
        (("baselines",), ["last_week"], "baselines"),
        (("prophet", "yearly_seasonality"), [True], "yearly_seasonality"),
        (("prophet", "yearly_seasonality"), [True, False], "yearly_seasonality"),
        (("prophet", "changepoint_prior_scale"), [], "non-empty list"),
        (("lstm", "units"), [], "non-empty list"),
        (("periods", "train", "start"), "2024-07-08", "start is after end"),
        (("prophet", "yearly_seasonality"), [0, 1], "yearly_seasonality"),
        (("prophet", "changepoint_prior_scale"), [0.5, 0.05], "increase"),
        (("prophet", "changepoint_prior_scale"), [0, 0.05], "positive"),
        (("prophet", "holidays"), 0, "holidays"),
        (("lstm", "seeds"), [0, 0], "duplicates"),
        (("lstm", "chosen_setting_used_for"), "all", "chosen_setting_used_for"),
        (("lstm", "training"), None, "must be a mapping"),
        (("lstm", "training", "epochs"), 5, "unexpected fields"),
        (("lstm", "training", "layers"), "two_lstm", "layers"),
        (("lstm", "training", "loss"), "mse", "loss"),
        (("lstm", "training", "dropout"), 20, "between 0 and 1"),
        (("lstm", "training", "learning_rate"), 1, "between 0 and 1"),
        (("lstm", "training", "clip_norm"), 0, "positive"),
        (("lstm", "training", "batch_size"), 0, "integer"),
        (("lstm", "training", "max_epochs"), 0, "integer"),
        (("lstm", "training", "stop_weeks"), 3, "integer >= 4"),
        (("lstm", "training", "patience"), 200, "shorter than"),
        (("metrics", "primary"), "mape", "metrics.primary"),
        (("claim", "confidence"), 95, "between 0 and 1"),
        (("claim", "bootstrap", "method"), "iid", "circular_moving_block"),
        (("claim", "bootstrap", "block_weeks"), 3, "integer >= 4"),
        (("claim", "bootstrap", "block_weeks"), 34, "too long"),
        (("claim", "bootstrap", "resamples"), 10, "integer >= 1000"),
        (("checks", "long_history_train_start"), "2019-01-01", "Monday"),
        (("checks", "long_history_train_start"), "2021-01-04", "before the train start"),
        (("checks", "report_test_years"), [2026], "exactly the test years"),
        (("breaks", "manual_markers"), True, "manual_markers"),
        (("description", "stl_decomposition"), "model_input", "stl_decomposition"),
        (("series", "start", "decided_on"), "all_weeks", "train_weeks"),
        (("series", "start", "min_active_weeks"), 14, "more weeks"),
        (("series", "start", "window_weeks"), 183, "more weeks"),
        (("prophet", "version"), 1.6, "quoted version"),
        (("prophet", "growth"), "flat", "prophet.growth"),
        (("prophet", "yearly_waves"), 0, "integer"),
        (("prophet", "seasonality_mode"), "multiplicative", "seasonality_mode"),
        (("prophet", "chosen_setting_used_for"), "all", "chosen_setting_used_for"),
        (("changes",), {}, "must be a list"),
        (("changes",), [{"date": "2026-12-25", "text": " "}], "what changed"),
        (("changes",), [{"date": "yesterday", "text": "x"}], "ISO date"),
    ],
)
def test_broken_designs_are_rejected(raw, path, value, message):
    with pytest.raises(PreregistrationError, match=message):
        parse_preregistration(_edit(raw, path, value))
