"""Pre-registered design of the weekly request forecast.

The design file fixes the target, the periods, the series, the models, the score and the rule
for claiming a win before any forecast is made. This module loads it under a strict schema:
missing or unknown fields, weeks that do not start on a Monday, periods that overlap and
unknown method names are rejected, so a typo cannot silently change the design.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path("configs/forecast_preregistration.yaml")

WEEK = dt.timedelta(days=7)
DAY = dt.timedelta(days=1)
TOTALS = ("all", "without_vgtrk", "without_ru_market")
BASELINES = ("last_week", "same_week_last_year", "mean_last_4_weeks")

# Fields that have one meaning only; the code implements exactly this value.
_FIXED = {
    ("target", "unit"): "requests",
    ("target", "frequency"): "week_monday_start",
    ("periods", "test_readings"): 1,
    ("evaluation", "scheme"): "rolling_origin_expanding",
    ("evaluation", "select_on"): "all",
    ("evaluation", "negative_forecasts"): "set_to_zero",
    ("prophet", "transform"): "log1p",
    ("prophet", "growth"): "linear",
    ("prophet", "seasonality_mode"): "additive",
    ("prophet", "other_settings"): "library_defaults",
    ("prophet", "output"): "point_forecast",
    ("prophet", "chosen_setting_used_for"): "all_series",
    ("prophet", "holidays"): False,
    ("prophet", "tie_break"): "no_seasonality_then_smaller_scale",
    ("lstm", "shared_across_series"): True,
    ("lstm", "transform"): "log1p",
    ("lstm", "scaling"): "per_series_training_weeks",
    ("lstm", "tie_break"): "fewer_units_then_shorter_input",
    ("lstm", "chosen_setting_used_for"): "all_series",
    ("metrics", "primary"): "mae_relative_to_last_week",
    ("metrics", "mape_on"): "totals",
    ("claim", "series"): "all",
    ("claim", "gain"): "baseline_mae_minus_model_mae",
    ("description", "stl_decomposition"): "train_weeks_figure_only",
    ("breaks", "manual_markers"): False,
    ("breaks", "change_point_analysis"): "after_test_description_only",
}

_SCHEMA = {
    "known_before": {"series_seen_until", "yearly_totals"},
    "data": {"table", "data_end"},
    "target": {"unit", "frequency", "horizons_weeks"},
    "periods": {"train", "validation", "input_only_week", "test", "test_readings"},
    "series": {"totals", "start", "groups"},
    "evaluation": {"scheme", "refit_every_weeks", "select_on", "negative_forecasts"},
    "prophet": {
        "version",
        "transform",
        "growth",
        "yearly_seasonality",
        "changepoint_prior_scale",
        "yearly_waves",
        "seasonality_mode",
        "holidays",
        "other_settings",
        "seed",
        "output",
        "chosen_setting_used_for",
        "tie_break",
    },
    "lstm": {
        "shared_across_series",
        "transform",
        "scaling",
        "input_weeks",
        "units",
        "seeds",
        "tie_break",
        "chosen_setting_used_for",
        "training",
    },
    "metrics": {"primary", "mape_on"},
    "claim": {"series", "gain", "confidence", "bootstrap"},
    "checks": {"long_history_train_start", "report_test_years"},
    "description": {"stl_decomposition"},
    "breaks": {"manual_markers", "change_point_analysis"},
}


_TRAINING_FIXED = {
    "layers": "one_lstm_dropout_dense",
    "predicts": "change_from_last_week",
    "loss": "mean_absolute_error_equal_windows",
    "optimizer": "adam",
    "refit": "from_scratch",
}


class PreregistrationError(ValueError):
    """Raised when the forecast design file violates the schema."""


@dataclass(frozen=True)
class Weeks:
    """An inclusive range of whole weeks, from a Monday to a Sunday."""

    start: dt.date
    end: dt.date

    def mondays(self) -> tuple[dt.date, ...]:
        return tuple(self.start + i * WEEK for i in range(len(self)))

    def __len__(self) -> int:
        return (self.end + DAY - self.start).days // 7


@dataclass(frozen=True)
class StartRule:
    """Where a series starts: enough active weeks in the window that begins there."""

    window_weeks: int
    min_active_weeks: int


@dataclass(frozen=True)
class GroupRule:
    """How the owner groups with a series of their own are picked."""

    count: int
    rank_window: Weeks
    min_active_weeks: int
    never_own_series: tuple[str, ...]


@dataclass(frozen=True)
class Bootstrap:
    """Resampling of target weeks for the interval of a gain."""

    block_weeks: int
    resamples: int
    seed: int


@dataclass(frozen=True)
class LstmTraining:
    """How a network is trained at every refit."""

    dropout: float
    learning_rate: float
    clip_norm: float
    batch_size: int
    max_epochs: int
    stop_weeks: int
    patience: int


@dataclass(frozen=True)
class Preregistration:
    """Validated forecast design."""

    table: str
    data_end: dt.date
    series_seen_until: dt.date
    known_yearly_totals: Mapping[int, int]
    horizons: tuple[int, ...]
    train: Weeks
    validation: Weeks
    input_only_week: dt.date
    test: Weeks
    totals: tuple[str, ...]
    start_rule: StartRule
    groups: GroupRule
    prophet_refit_weeks: int
    lstm_refit_weeks: int
    baselines: tuple[str, ...]
    prophet_version: str
    prophet_yearly: tuple[bool, ...]
    prophet_changepoint_scales: tuple[float, ...]
    prophet_yearly_waves: int
    prophet_seed: int
    lstm_input_weeks: tuple[int, ...]
    lstm_units: tuple[int, ...]
    lstm_seeds: tuple[int, ...]
    lstm_training: LstmTraining
    confidence: float
    bootstrap: Bootstrap
    long_history_train_start: dt.date
    report_test_years: tuple[int, ...]


def load_preregistration(path: str | Path = DEFAULT_PATH) -> Preregistration:
    """Read and validate the forecast design file."""
    with Path(path).open(encoding="utf-8") as f:
        return parse_preregistration(yaml.safe_load(f))


def parse_preregistration(data: Any) -> Preregistration:
    """Validate an already parsed design document."""
    top = _mapping(data, {*_SCHEMA, "baselines", "changes"}, "top level")
    for section, fields in _SCHEMA.items():
        _mapping(top[section], fields, section)
    for (section, field), expected in _FIXED.items():
        value = top[section][field]
        # The type is compared too, because 1 == True in Python.
        if type(value) is not type(expected) or value != expected:
            raise PreregistrationError(f"{section}.{field} must be {expected!r}, got {value!r}")

    _changes(top["changes"])
    known, periods = top["known_before"], top["periods"]
    seen_until = _date(known["series_seen_until"], "known_before.series_seen_until")
    totals = known["yearly_totals"]
    if not isinstance(totals, dict) or not totals:
        raise PreregistrationError("known_before.yearly_totals must be a non-empty mapping")
    for year, value in totals.items():
        if not (isinstance(year, str) and year.isdigit() and len(year) == 4):
            raise PreregistrationError(f"known_before.yearly_totals: {year!r} is not a quoted year")
        _int(value, f"known_before.yearly_totals.{year}", 1)

    table = top["data"]["table"]
    if not isinstance(table, str) or not table.strip():
        raise PreregistrationError("data.table must be a non-empty string")
    data_end = _date(top["data"]["data_end"], "data.data_end")

    train, validation, test = (
        _weeks(periods[name], f"periods.{name}") for name in ("train", "validation", "test")
    )
    gap = _date(periods["input_only_week"], "periods.input_only_week")
    if validation.start != train.end + DAY:
        raise PreregistrationError("periods: validation must start right after train")
    if gap != validation.end + DAY or test.start != gap + WEEK:
        raise PreregistrationError(
            "periods: input_only_week must be the one week between validation and test"
        )
    if test.start <= seen_until:
        raise PreregistrationError("periods.test starts on a day that was already seen")
    if not test.end <= data_end < test.end + WEEK:
        raise PreregistrationError("periods.test must end with the last whole week of the data")

    horizons = _ints(top["target"]["horizons_weeks"], "target.horizons_weeks", 1)
    if horizons != tuple(range(1, len(horizons) + 1)):
        raise PreregistrationError("target.horizons_weeks must count up from 1 without gaps")

    if top["series"]["totals"] != list(TOTALS):
        raise PreregistrationError(f"series.totals must be {list(TOTALS)}")
    if top["baselines"] != list(BASELINES):
        raise PreregistrationError(f"baselines must be {list(BASELINES)}")
    start_rule = _start_rule(top["series"]["start"], train)
    groups = _groups(top["series"]["groups"], train)

    refit = _mapping(
        top["evaluation"]["refit_every_weeks"], {"prophet", "lstm"}, "evaluation.refit_every_weeks"
    )
    yearly = top["prophet"]["yearly_seasonality"]
    if not isinstance(yearly, list) or [type(v) for v in yearly] != [bool, bool]:
        raise PreregistrationError("prophet.yearly_seasonality must list false and true")
    if yearly != [False, True]:
        raise PreregistrationError("prophet.yearly_seasonality must be [false, true]")
    version = top["prophet"]["version"]
    if not isinstance(version, str) or not version.strip():
        raise PreregistrationError("prophet.version must be a quoted version")

    claim = top["claim"]
    boot = _mapping(
        claim["bootstrap"], {"method", "block_weeks", "resamples", "seed"}, "claim.bootstrap"
    )
    if boot["method"] != "circular_moving_block":
        raise PreregistrationError("claim.bootstrap.method must be 'circular_moving_block'")
    bootstrap = Bootstrap(
        block_weeks=_int(boot["block_weeks"], "claim.bootstrap.block_weeks", len(horizons)),
        resamples=_int(boot["resamples"], "claim.bootstrap.resamples", 1000),
        seed=_int(boot["seed"], "claim.bootstrap.seed", 0),
    )
    if bootstrap.block_weeks * 2 > len(test):
        raise PreregistrationError("claim.bootstrap.block_weeks is too long for the test period")

    long_start = _date(top["checks"]["long_history_train_start"], "checks.long_history_train_start")
    if long_start.weekday() != 0 or long_start >= train.start:
        raise PreregistrationError(
            "checks.long_history_train_start must be a Monday before the train start"
        )
    years = _ints(top["checks"]["report_test_years"], "checks.report_test_years", 1)
    if set(years) != {monday.year for monday in test.mondays()}:
        raise PreregistrationError("checks.report_test_years must cover exactly the test years")

    return Preregistration(
        table=table,
        data_end=data_end,
        series_seen_until=seen_until,
        known_yearly_totals={int(y): v for y, v in totals.items()},
        horizons=horizons,
        train=train,
        validation=validation,
        input_only_week=gap,
        test=test,
        totals=TOTALS,
        start_rule=start_rule,
        groups=groups,
        prophet_refit_weeks=_int(refit["prophet"], "evaluation.refit_every_weeks.prophet", 1),
        lstm_refit_weeks=_int(refit["lstm"], "evaluation.refit_every_weeks.lstm", 1),
        baselines=BASELINES,
        prophet_version=version,
        prophet_yearly=tuple(yearly),
        prophet_changepoint_scales=_positives(
            top["prophet"]["changepoint_prior_scale"], "prophet.changepoint_prior_scale"
        ),
        prophet_yearly_waves=_int(top["prophet"]["yearly_waves"], "prophet.yearly_waves", 1),
        prophet_seed=_int(top["prophet"]["seed"], "prophet.seed", 0),
        lstm_input_weeks=_ints(top["lstm"]["input_weeks"], "lstm.input_weeks", 1),
        lstm_units=_ints(top["lstm"]["units"], "lstm.units", 1),
        lstm_seeds=_ints(top["lstm"]["seeds"], "lstm.seeds", 0),
        lstm_training=_lstm_training(top["lstm"]["training"], horizons),
        confidence=_share(claim["confidence"], "claim.confidence"),
        bootstrap=bootstrap,
        long_history_train_start=long_start,
        report_test_years=years,
    )


def _lstm_training(obj: Any, horizons: tuple[int, ...]) -> LstmTraining:
    where = "lstm.training"
    numbers = set(LstmTraining.__dataclass_fields__)
    t = _mapping(obj, numbers | set(_TRAINING_FIXED), where)
    for field, expected in _TRAINING_FIXED.items():
        if t[field] != expected:
            raise PreregistrationError(f"{where}.{field} must be {expected!r}, got {t[field]!r}")
    training = LstmTraining(
        dropout=_share(t["dropout"], f"{where}.dropout"),
        learning_rate=_share(t["learning_rate"], f"{where}.learning_rate"),
        clip_norm=_positives([t["clip_norm"]], f"{where}.clip_norm")[0],
        batch_size=_int(t["batch_size"], f"{where}.batch_size", 1),
        max_epochs=_int(t["max_epochs"], f"{where}.max_epochs", 1),
        stop_weeks=_int(t["stop_weeks"], f"{where}.stop_weeks", len(horizons)),
        patience=_int(t["patience"], f"{where}.patience", 1),
    )
    if training.patience >= training.max_epochs:
        raise PreregistrationError(f"{where}.patience must be shorter than max_epochs")
    return training


def _changes(obj: Any) -> None:
    if not isinstance(obj, list):
        raise PreregistrationError("changes must be a list")
    for i, change in enumerate(obj):
        c = _mapping(change, {"date", "text"}, f"changes[{i}]")
        _date(c["date"], f"changes[{i}].date")
        if not isinstance(c["text"], str) or not c["text"].strip():
            raise PreregistrationError(f"changes[{i}].text must say what changed and why")


def _start_rule(obj: Any, train: Weeks) -> StartRule:
    where = "series.start"
    s = _mapping(obj, {"window_weeks", "min_active_weeks", "decided_on"}, where)
    if s["decided_on"] != "train_weeks":
        raise PreregistrationError(f"{where}.decided_on must be 'train_weeks'")
    window = _int(s["window_weeks"], f"{where}.window_weeks", 1)
    active = _int(s["min_active_weeks"], f"{where}.min_active_weeks", 1)
    if active > window or window > len(train):
        raise PreregistrationError(f"{where}: more weeks are asked for than there are")
    return StartRule(window, active)


def _groups(obj: Any, train: Weeks) -> GroupRule:
    where = "series.groups"
    g = _mapping(obj, {"count", "rank_window", "min_active_weeks", "never_own_series"}, where)
    window = _weeks(g["rank_window"], f"{where}.rank_window")
    if window.end != train.end or window.start < train.start:
        raise PreregistrationError(
            f"{where}.rank_window must lie in the train period and end with it"
        )
    active = _int(g["min_active_weeks"], f"{where}.min_active_weeks", 1)
    if active > len(window):
        raise PreregistrationError(f"{where}.min_active_weeks is longer than the rank window")
    never = g["never_own_series"]
    if not isinstance(never, list) or not all(isinstance(n, str) and n.strip() for n in never):
        raise PreregistrationError(f"{where}.never_own_series must be a list of group names")
    if len(set(never)) != len(never):
        raise PreregistrationError(f"{where}.never_own_series contains duplicates")
    return GroupRule(_int(g["count"], f"{where}.count", 1), window, active, tuple(never))


def _mapping(obj: Any, fields: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise PreregistrationError(f"{where} must be a mapping")
    missing = sorted(fields - set(obj))
    extra = sorted(str(k) for k in set(obj) - fields)
    if missing or extra:
        raise PreregistrationError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj


def _date(value: Any, name: str) -> dt.date:
    if not isinstance(value, str):
        raise PreregistrationError(f"{name} must be a quoted ISO date, got {value!r}")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise PreregistrationError(f"{name} is not an ISO date: {value!r}") from exc


def _weeks(obj: Any, where: str) -> Weeks:
    w = _mapping(obj, {"start", "end"}, where)
    weeks = Weeks(_date(w["start"], f"{where}.start"), _date(w["end"], f"{where}.end"))
    if weeks.start.weekday() != 0 or weeks.end.weekday() != 6:
        raise PreregistrationError(f"{where} must run from a Monday to a Sunday")
    if weeks.start > weeks.end:
        raise PreregistrationError(f"{where}: start is after end")
    return weeks


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PreregistrationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _ints(value: Any, name: str, minimum: int) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise PreregistrationError(f"{name} must be a non-empty list")
    out = tuple(_int(v, name, minimum) for v in value)
    if list(out) != sorted(set(out)):
        raise PreregistrationError(f"{name} must increase without duplicates")
    return out


def _positives(value: Any, name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise PreregistrationError(f"{name} must be a non-empty list")
    if any(isinstance(v, bool) or not isinstance(v, int | float) or v <= 0 for v in value):
        raise PreregistrationError(f"{name} must contain positive numbers only")
    if value != sorted(set(value)):
        raise PreregistrationError(f"{name} must increase without duplicates")
    return tuple(float(v) for v in value)


def _share(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, float) or not 0 < value < 1:
        raise PreregistrationError(f"{name} must be a number between 0 and 1, got {value!r}")
    return value
