"""Rules of the single reading of the test weeks.

The rules file was fixed before any test week was read. This module loads it under a strict
schema and refuses it if it does not belong to the design file, or if it names a setting or a
training calendar that does not follow from the design.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from piracylens.forecast.preregistration import (
    DEFAULT_PATH,
    WEEK,
    Preregistration,
    load_preregistration,
)

RULES = Path("configs/forecast_test_reading.yaml")

# Choices the code of the reading relies on; changing one means changing the rules.
FIXED: Mapping[str, Mapping[str, Any]] = {
    "verdict": {
        "model": "lstm",
        "baseline": "mean_last_4_weeks",
        "series": "all",
        "weeks": "all_test_weeks",
        "horizons": "averaged",
        "interval_above_zero": "beats_baseline",
        "interval_below_zero": "worse_than_baseline",
        "otherwise": "no_difference_shown",
    },
    "reported": {
        "models": ["last_week", "same_week_last_year", "mean_last_4_weeks", "prophet", "lstm"],
        "series": "all_series_of_the_design",
        "intervals_of_gains_over_baseline": "all_test_weeks_only",
        "per_horizon": True,
        "per_year_of_monday": True,
        "long_history_models": ["prophet", "lstm"],
    },
    "empty_weeks": {"silent_series": "kept_as_zeros", "percentage_error": "blank"},
    "reading": {
        "saved_first": "forecasts_of_all_models_and_true_counts",
        "after_forecasts_exist": "report_only",
        "after_report_exists": "refuse",
    },
}
_TOP = {
    "fixed_on",
    "design_sha256",
    "models",
    "lstm_trainings",
    "validation_check",
    "change_log",
    *FIXED,
}


class RulesError(ValueError):
    """Raised when the rules file violates the schema or does not fit the design."""


@dataclass(frozen=True)
class ReadingRules:
    """Validated rules of the reading."""

    lstm_units: int
    lstm_input_weeks: int
    prophet_yearly: bool
    prophet_changepoint_scale: float
    baseline: str
    tolerance_requests: float

    def verdict(self, interval: tuple[float, float]) -> str:
        """Return what the interval of the deciding gain says, in the words of the rules."""
        low, high = interval
        if not low <= high:
            raise RulesError(f"not an interval: {interval}")
        words = FIXED["verdict"]
        if low > 0:
            return words["interval_above_zero"]
        if high < 0:
            return words["interval_below_zero"]
        return words["otherwise"]


def load_rules(
    path: str | Path = RULES, design_path: str | Path = DEFAULT_PATH
) -> tuple[ReadingRules, Preregistration]:
    """Read the rules with the design file they belong to."""
    design = load_preregistration(design_path)
    design_sha256 = hashlib.sha256(Path(design_path).read_bytes()).hexdigest()
    with Path(path).open(encoding="utf-8") as f:
        return parse_rules(yaml.safe_load(f), design, design_sha256), design


def parse_rules(data: Any, design: Preregistration, design_sha256: str) -> ReadingRules:
    """Validate an already parsed rules document against the design."""
    top = _mapping(data, _TOP, "top level")
    try:
        dt.date.fromisoformat(top["fixed_on"])
    except (TypeError, ValueError) as exc:
        raise RulesError("fixed_on must be a quoted ISO date") from exc
    if not isinstance(top["change_log"], list):
        raise RulesError("change_log must be a list")
    if top["design_sha256"] != design_sha256:
        raise RulesError("the rules belong to another design file")
    for section, expected in FIXED.items():
        _fixed(_mapping(top[section], set(expected), section), expected, section)

    models = _mapping(top["models"], {"lstm", "prophet"}, "models")
    lstm = _mapping(models["lstm"], {"units", "input_weeks"}, "models.lstm")
    prophet = _mapping(
        models["prophet"], {"yearly_seasonality", "changepoint_prior_scale"}, "models.prophet"
    )
    for where, value, grid in (
        ("lstm.units", lstm["units"], design.lstm_units),
        ("lstm.input_weeks", lstm["input_weeks"], design.lstm_input_weeks),
        ("prophet.yearly_seasonality", prophet["yearly_seasonality"], design.prophet_yearly),
        (
            "prophet.changepoint_prior_scale",
            prophet["changepoint_prior_scale"],
            design.prophet_changepoint_scales,
        ),
    ):
        if not any(_same(value, allowed) for allowed in grid):
            raise RulesError(f"models.{where}: {value!r} is not a setting of the design")

    ahead = max(design.horizons)
    forecasts = len(design.test) + ahead - 1
    calendar = {
        "first_known_until_week": (design.test.start - ahead * WEEK).isoformat(),
        "count": -(-forecasts // design.lstm_refit_weeks),
    }
    trainings = _mapping(top["lstm_trainings"], set(calendar), "lstm_trainings")
    _fixed(trainings, calendar, "lstm_trainings")

    check = _mapping(
        top["validation_check"], {"tolerance_requests", "rebuilt_series"}, "validation_check"
    )
    _fixed(check, {"rebuilt_series": "identical_up_to_validation_end"}, "validation_check")
    tolerance = check["tolerance_requests"]
    if type(tolerance) is not float or not 0 < tolerance <= 0.1:
        raise RulesError("validation_check.tolerance_requests must lie between 0 and 0.1")

    return ReadingRules(
        lstm_units=lstm["units"],
        lstm_input_weeks=lstm["input_weeks"],
        prophet_yearly=prophet["yearly_seasonality"],
        prophet_changepoint_scale=prophet["changepoint_prior_scale"],
        baseline=FIXED["verdict"]["baseline"],
        tolerance_requests=tolerance,
    )


def _same(value: Any, expected: Any) -> bool:
    """Compare with types, because 1 == True in Python."""
    return json.dumps(value, default=repr) == json.dumps(expected)


def _fixed(obj: Mapping[str, Any], expected: Mapping[str, Any], where: str) -> None:
    for name, value in expected.items():
        if not _same(obj[name], value):
            raise RulesError(f"{where}.{name} must be {value!r}")


def _mapping(obj: Any, required: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise RulesError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise RulesError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj
