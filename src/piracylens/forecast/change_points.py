"""Describe when the weekly request level shifted, by configs/forecast_change_points.yaml.

Runs only after the test weeks were read and changes no result of the forecast. A shift is a
change of the mean of the log counts. Every way of splitting the weeks is compared, and each
shift must lower the squared error by more than a fixed amount, in units of the variance of
the week-to-week changes. That amount is set on made-up series without any shift in which
neighbouring weeks are as alike as in the real ones, because ordinary settings would find
shifts there that do not exist. Also draws the parts of the training weeks (trend, yearly
pattern, rest) as a figure.

Usage (from the repo root):
    python -m piracylens.forecast.change_points
"""

from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from piracylens.forecast.evaluate import (
    DEFAULT_SERIES,
    EvaluationError,
    Series,
    load_series,
    sha256,
    write_json,
)
from piracylens.forecast.preregistration import (
    DEFAULT_PATH,
    WEEK,
    Preregistration,
    load_preregistration,
)
from piracylens.forecast.series import SeriesError
from piracylens.forecast.single_reading import FORECASTS, REPORT, RESULTS, read_test_series

RULES = Path("configs/forecast_change_points.yaml")
RESULT = "change_points.json"
SHIFT_FIGURE = "change_points.png"
STL_FIGURE = "stl_training_weeks.png"

# Choices the code relies on; changing one means changing the rules.
_FIXED: dict[str, Any] = {
    "series": ["all", "without_vgtrk", "without_ru_market"],
    "period": "training_start_to_test_end",
    "reported": "first_week_and_mean_requests_before_and_after",
    "runs": 1,
    "stl_figure": {"series": "all", "weeks": "training", "period_weeks": 52, "robust": False},
}
_SEARCH_FIXED = {
    "shift_in": "mean_of_log_counts",
    "method": "exact_search_over_all_splits",
}


class RulesError(ValueError):
    """Raised when the rules file violates the schema."""


@dataclass(frozen=True)
class ShiftRules:
    """Validated rules of the search."""

    series: tuple[str, ...]
    min_weeks: int
    made_up_series: int
    persistence: float
    false_share: float
    seed: int


def load_shift_rules(path: str | Path = RULES) -> ShiftRules:
    with Path(path).open(encoding="utf-8") as f:
        return parse_shift_rules(yaml.safe_load(f))


def parse_shift_rules(data: Any) -> ShiftRules:
    """Validate an already parsed rules document."""
    top = _mapping(data, {"fixed_on", "search", "strictness", *_FIXED}, "top level")
    try:
        dt.date.fromisoformat(top["fixed_on"])
    except (TypeError, ValueError) as exc:
        raise RulesError("fixed_on must be a quoted ISO date") from exc
    search = _mapping(top["search"], {"min_weeks_between_shifts", *_SEARCH_FIXED}, "search")
    for where, obj, fixed in (("top level", top, _FIXED), ("search", search, _SEARCH_FIXED)):
        for name, expected in fixed.items():
            # Compared as text, because 1 == True in Python.
            if json.dumps(obj[name], default=repr, sort_keys=True) != json.dumps(
                expected, sort_keys=True
            ):
                raise RulesError(f"{where}: {name} must be {expected!r}")
    strict = _mapping(
        top["strictness"],
        {"made_up_series", "persistence", "share_with_false_shift", "seed"},
        "strictness",
    )
    for where, value, low in (
        ("search.min_weeks_between_shifts", search["min_weeks_between_shifts"], 2),
        ("strictness.made_up_series", strict["made_up_series"], 100),
        ("strictness.seed", strict["seed"], 0),
    ):
        if type(value) is not int or value < low:
            raise RulesError(f"{where} must be a whole number >= {low}")
    for name in ("persistence", "share_with_false_shift"):
        if type(strict[name]) is not float or not 0 < strict[name] < 1:
            raise RulesError(f"strictness.{name} must lie between 0 and 1")
    return ShiftRules(
        series=tuple(top["series"]),
        min_weeks=search["min_weeks_between_shifts"],
        made_up_series=strict["made_up_series"],
        persistence=strict["persistence"],
        false_share=strict["share_with_false_shift"],
        seed=strict["seed"],
    )


def _mapping(obj: Any, required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise RulesError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise RulesError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj


def best_splits(values: np.ndarray, min_weeks: int) -> tuple[np.ndarray, list[list[int]]]:
    """For 0, 1, 2, ... shifts: the lowest squared error and the first weeks after each shift."""
    n = len(values)
    if n < min_weeks:
        raise EvaluationError(f"{n} weeks are too few for a stretch of {min_weeks}")
    centred = values - values.mean()
    sums = np.concatenate([[0.0], np.cumsum(centred)])
    squares = np.concatenate([[0.0], np.cumsum(centred**2)])
    start, end = np.arange(n + 1)[:, None], np.arange(n + 1)[None, :]
    length = np.maximum(end - start, 1)
    # Squared error of one stretch from start up to, not including, end.
    error = squares[None, :] - squares[:, None] - (sums[None, :] - sums[:, None]) ** 2 / length
    error = np.where(end - start >= min_weeks, np.maximum(error, 0.0), np.inf)
    lowest = error[0].copy()
    errors, came_from = [lowest[n]], []
    for _ in range(n // min_weeks - 1):
        options = lowest[:, None] + error
        came_from.append(options.argmin(axis=0))
        lowest = options.min(axis=0)
        errors.append(lowest[n])
    splits = []
    for shifts in range(len(errors)):
        at, weeks = n, []
        for step in reversed(came_from[:shifts]):
            at = int(step[at])
            weeks.append(at)
        splits.append(weeks[::-1])
    return np.array(errors), splits


def change_unit(values: np.ndarray) -> float:
    """Variance of the week-to-week changes; a rare shift hardly moves it."""
    return float(np.var(np.diff(values)))


def needed_strictness(values: np.ndarray, min_weeks: int) -> float:
    """The smallest amount per shift with which this series shows no shift."""
    errors, _ = best_splits(values, min_weeks)
    if len(errors) == 1:
        return 0.0
    saved = (errors[0] - errors[1:]) / np.arange(1, len(errors))
    return float(saved.max() / change_unit(values))


def made_up_series(weeks: int, rules: ShiftRules) -> np.ndarray:
    """Series without a shift in which each week keeps a share of the week before."""
    rng = np.random.default_rng(rules.seed)
    noise = rng.standard_normal((rules.made_up_series, weeks))
    out = np.empty_like(noise)
    # The first week has the spread that all later weeks have.
    out[:, 0] = noise[:, 0] / np.sqrt(1 - rules.persistence**2)
    for t in range(1, weeks):
        out[:, t] = rules.persistence * out[:, t - 1] + noise[:, t]
    return out


def strictness(weeks: int, rules: ShiftRules) -> float:
    """The amount per shift that at most the allowed share of made-up series exceeds."""
    needed = [needed_strictness(one, rules.min_weeks) for one in made_up_series(weeks, rules)]
    return float(np.quantile(needed, 1 - rules.false_share, method="higher"))


def find_shifts(values: np.ndarray, min_weeks: int, amount: float) -> list[int]:
    """Positions of the first week after each shift; empty if no shift is worth the amount."""
    errors, splits = best_splits(values, min_weeks)
    total = errors + amount * change_unit(values) * np.arange(len(errors))
    # argmin() keeps the first of equal totals, which has fewer shifts.
    return splits[int(total.argmin())]


def describe(
    design: Preregistration, rules: ShiftRules, series: dict[str, Series]
) -> dict[str, Any]:
    """Search every series and give the mean weekly requests of each stretch."""
    weeks = (design.test.mondays()[-1] - design.train.start).days // 7 + 1
    amount = strictness(weeks, rules)
    out = {}
    for name in rules.series:
        one = series[name]
        first = one.position(design.train.start)
        if first < 0 or len(one.values) - first != weeks:
            raise EvaluationError(f"{name}: does not cover the training start to the test end")
        counts = one.values[first:]
        shifts = find_shifts(np.log1p(counts), rules.min_weeks, amount)
        borders = [0, *shifts, weeks]
        means = [float(counts[a:b].mean()) for a, b in itertools.pairwise(borders)]
        out[name] = {
            "levels": [
                {
                    "first_week": (design.train.start + a * WEEK).isoformat(),
                    "weeks": b - a,
                    "mean_requests": mean,
                }
                for a, b, mean in zip(borders, borders[1:], means, strict=False)
            ],
            "shifts": [
                {
                    "first_week": (design.train.start + at * WEEK).isoformat(),
                    "mean_before": before,
                    "mean_after": after,
                }
                for at, before, after in zip(shifts, means, means[1:], strict=False)
            ],
        }
    return {"weeks": weeks, "strictness": amount, "series": out}


def _figure(rows: int, height: float):
    # Draws without a display and leaves the global state of the library alone.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, height), layout="constrained")
    FigureCanvasAgg(figure)
    return figure, figure.subplots(rows, 1, sharex=True)


def draw_shifts(
    path: Path, design: Preregistration, series: dict[str, Series], result: dict[str, Any]
) -> None:
    figure, axes = _figure(len(result["series"]), 8)
    for axis, (name, found) in zip(axes, result["series"].items(), strict=True):
        first = series[name].position(design.train.start)
        counts = series[name].values[first:]
        weeks = [design.train.start + i * WEEK for i in range(len(counts))]
        axis.plot(weeks, counts, color="0.6", linewidth=1)
        for level in found["levels"]:
            start = dt.date.fromisoformat(level["first_week"])
            end = start + level["weeks"] * WEEK
            axis.plot([start, end], [level["mean_requests"]] * 2, color="C3", linewidth=2)
        axis.axvline(design.test.start, color="0.3", linestyle=":")
        axis.set_ylim(bottom=0)
        axis.set_title(name, loc="left")
        axis.set_ylabel("requests per week")
    axes[-1].set_xlabel("red: mean of each stretch; dotted line: first test week")
    figure.savefig(path, dpi=150)


def draw_stl(path: Path, design: Preregistration, one: Series) -> None:
    """Trend, yearly pattern and rest of the training weeks on log counts."""
    from statsmodels.tsa.seasonal import STL

    rule = _FIXED["stl_figure"]
    first = one.position(design.train.start)
    logs = np.log1p(one.values[first : first + len(design.train)])
    parts = STL(logs, period=rule["period_weeks"], robust=rule["robust"]).fit()
    figure, axes = _figure(4, 9)
    rows = {
        "log counts": logs,
        "trend": parts.trend,
        "yearly pattern": parts.seasonal,
        "rest": parts.resid,
    }
    for axis, (title, values) in zip(axes, rows.items(), strict=True):
        axis.plot(design.train.mondays(), values, color="C0", linewidth=1)
        axis.set_title(title, loc="left")
    figure.savefig(path, dpi=150)


def run_once(
    design: Preregistration,
    rules: ShiftRules,
    inputs: dict[str, str],
    series_path: Path,
    folder: Path,
) -> dict[str, Any]:
    """Describe the shifts after the reading; refuse a second run."""
    if (folder / RESULT).exists():
        raise EvaluationError(f"{folder / RESULT} exists: the search was already run")
    if not (folder / REPORT).is_file():
        raise EvaluationError("the test weeks were not read yet")
    saved = json.loads((folder / FORECASTS).read_text(encoding="utf-8"))
    if any(saved.get(key) != inputs[key] for key in ("design_sha256", "series_sha256")):
        raise EvaluationError("the reading was made from other inputs")
    series = read_test_series(design, Path(design.table), load_series(series_path, design))
    for name, one in series.items():
        first = one.position(design.test.start)
        if one.values[first:].tolist() != saved["true_counts"][name]:
            raise EvaluationError(f"{name}: the test weeks differ from the reading")
    result = {**inputs, **describe(design, rules, series)}
    draw_shifts(folder / SHIFT_FIGURE, design, series, result)
    draw_stl(folder / STL_FIGURE, design, series[_FIXED["stl_figure"]["series"]])
    write_json(folder / RESULT, result)
    return result


def print_result(result: dict[str, Any]) -> None:
    print(f"{result['weeks']} weeks, amount per shift {result['strictness']:.1f} change variances")
    for name, found in result["series"].items():
        if not found["shifts"]:
            print(f"  {name}: no shift found")
        for shift in found["shifts"]:
            before, after = shift["mean_before"], shift["mean_after"]
            change = f"{after / before - 1:+.0%}" if before else "-"
            print(
                f"  {name:<20} from {shift['first_week']}: "
                f"{before:>8,.0f} -> {after:>8,.0f} requests a week ({change})"
            )
    print("description only: it names no cause and changes no result")


def main() -> None:
    parser = argparse.ArgumentParser(description="Describe shifts of the weekly level.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--rules", type=Path, default=RULES)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    t0 = time.perf_counter()
    design, rules = load_preregistration(args.design), load_shift_rules(args.rules)
    if not args.series.is_file():
        raise SystemExit(f"STOP: input not found: {args.series}")
    inputs = {
        "design_sha256": sha256(args.design),
        "series_sha256": sha256(args.series),
        "rules_sha256": sha256(args.rules),
    }
    try:
        result = run_once(design, rules, inputs, args.series, args.results)
    except (EvaluationError, SeriesError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc
    print_result(result)
    print(f"-> {args.results / RESULT} and two figures ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
