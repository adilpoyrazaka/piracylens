"""Score weekly forecasts on the validation weeks, starting with the three baselines.

Rolling origin: before each forecast only the whole weeks known by then are used. Every target
week is forecast once per horizon, so all horizons are scored on the same weeks. The score is
the mean absolute error over weeks and horizons, divided by that of repeating the last week.
The baseline that later models have to beat is the best one on the in-scope total.

Only the series file is read, which ends with the validation period.

Usage (from the repo root):
    python -m piracylens.forecast.evaluate
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from piracylens.forecast.preregistration import (
    DEFAULT_PATH,
    WEEK,
    Bootstrap,
    Preregistration,
    Weeks,
    load_preregistration,
)
from piracylens.forecast.series import DEFAULT_OUT as DEFAULT_SERIES

DEFAULT_RESULT = Path("data/interim/forecast/validation_baselines.json")
REFERENCE = "last_week"
YEAR_WEEKS = 52

# Takes the known weeks, oldest first, and the horizons; returns one forecast per horizon.
Forecaster = Callable[[np.ndarray, tuple[int, ...]], np.ndarray]


class EvaluationError(RuntimeError):
    """Raised when the series file does not fit the design."""


@dataclass(frozen=True)
class Series:
    """A weekly series without gaps."""

    first_week: dt.date
    values: np.ndarray

    def position(self, week: dt.date) -> int:
        return (week - self.first_week).days // 7


def last_week(known: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    return np.full(len(horizons), known[-1])


def same_week_last_year(known: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    return np.array([known[len(known) - 1 + h - YEAR_WEEKS] for h in horizons])


def mean_last_4_weeks(known: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
    return np.full(len(horizons), known[-4:].mean())


BASELINE_FORECASTERS: dict[str, Forecaster] = {
    "last_week": last_week,
    "same_week_last_year": same_week_last_year,
    "mean_last_4_weeks": mean_last_4_weeks,
}


def load_series(path: Path, design: Preregistration) -> dict[str, Series]:
    """Read the series file; stop on gaps or on any other end than the validation period."""
    if not path.is_file():
        raise EvaluationError(f"input not found: {path}; build the weekly series first")
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT series, week_start, requests FROM read_parquet('{path}') ORDER BY series, week_start"
    ).fetchall()
    grouped: dict[str, list[tuple[dt.date, int]]] = {}
    for name, week, requests in rows:
        grouped.setdefault(name, []).append((week, requests))
    if missing := [n for n in design.totals if n not in grouped]:
        raise EvaluationError(f"series missing from the file: {missing}")
    if len(grouped) != len(design.totals) + design.groups.count:
        raise EvaluationError(f"the file holds {len(grouped)} series")
    names = [*design.totals, *sorted(set(grouped) - set(design.totals))]
    end = design.validation.mondays()[-1]
    out = {}
    for name in names:
        weeks = [week for week, _ in grouped[name]]
        if weeks != [weeks[0] + i * WEEK for i in range(len(weeks))]:
            raise EvaluationError(f"{name}: weeks are missing or doubled")
        if weeks[-1] != end:
            raise EvaluationError(f"{name}: ends in week {weeks[-1]}, expected {end}")
        out[name] = Series(weeks[0], np.array([n for _, n in grouped[name]], dtype=float))
    return out


def rolling_forecasts(
    series: Series, targets: Weeks, horizons: tuple[int, ...], forecaster: Forecaster
) -> np.ndarray:
    """Forecast every target week at every horizon; rows are weeks, columns horizons."""
    first = series.position(targets.start)
    last = first + len(targets) - 1
    needed = max(horizons) + YEAR_WEEKS - 1
    if first < needed:
        raise EvaluationError(f"the series needs {needed} weeks before {targets.start}")
    out = np.full((len(targets), len(horizons)), np.nan)
    # At origin o, weeks 0..o are known.
    for origin in range(first - max(horizons), last - min(horizons) + 1):
        forecast = np.maximum(forecaster(series.values[: origin + 1].copy(), horizons), 0.0)
        for column, h in enumerate(horizons):
            if first <= origin + h <= last:
                out[origin + h - first, column] = forecast[column]
    if np.isnan(out).any():
        raise EvaluationError("a target week was left without a forecast")
    return out


def absolute_errors(series: Series, targets: Weeks, forecasts: np.ndarray) -> np.ndarray:
    first = series.position(targets.start)
    actual = series.values[first : first + len(targets)]
    return np.abs(forecasts - actual[:, None])


def mape(series: Series, targets: Weeks, errors: np.ndarray) -> float:
    """Mean absolute percentage error; stops on an empty week instead of dividing by zero."""
    first = series.position(targets.start)
    actual = series.values[first : first + len(targets)]
    if (actual == 0).any():
        raise EvaluationError("the percentage error is not defined for empty weeks")
    return float((errors / actual[:, None]).mean() * 100)


def gain_interval(
    baseline: np.ndarray, model: np.ndarray, rule: Bootstrap, confidence: float
) -> tuple[float, float, float]:
    """Gain in mean absolute error with its interval, resampling blocks of target weeks."""
    if baseline.shape != model.shape:
        raise EvaluationError("the two models were not scored on the same weeks")
    weekly = baseline.mean(axis=1) - model.mean(axis=1)
    n = len(weekly)
    rng = np.random.default_rng(rule.seed)
    starts = rng.integers(0, n, size=(rule.resamples, -(-n // rule.block_weeks)))
    picks = (starts[:, :, None] + np.arange(rule.block_weeks)) % n
    means = weekly[picks.reshape(rule.resamples, -1)[:, :n]].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(weekly.mean()), float(low), float(high)


def score_baselines(design: Preregistration, series: dict[str, Series]) -> dict:
    """Score the baselines of the design on the validation weeks of every series."""
    targets, horizons = design.validation, design.horizons
    scores: dict[str, dict] = {}
    for name, one in series.items():
        errors = {
            b: absolute_errors(
                one, targets, rolling_forecasts(one, targets, horizons, BASELINE_FORECASTERS[b])
            )
            for b in design.baselines
        }
        reference = errors[REFERENCE].mean()
        scores[name] = {}
        for b, e in errors.items():
            gain, low, high = gain_interval(
                errors[REFERENCE], e, design.bootstrap, design.confidence
            )
            scores[name][b] = {
                "mae": float(e.mean()),
                "relative": float(e.mean() / reference) if reference else None,
                "mae_by_horizon": [float(v) for v in e.mean(axis=0)],
                "gain_over_last_week": [gain, low, high],
                "mape": mape(one, targets, e) if name in design.totals else None,
            }
    on_total = scores["all"]
    # min() keeps the first of equal scores, which is the order of the design file.
    best = min(design.baselines, key=lambda b: on_total[b]["mae"])
    return {"best_baseline": best, "scores": scores}


def score_model(
    design: Preregistration,
    series: dict[str, Series],
    forecasts: dict[str, np.ndarray],
    best_baseline: str,
) -> dict[str, dict]:
    """Score a model's validation forecasts on every series against the best baseline."""
    targets = design.validation
    scores = {}
    for name, one in series.items():
        errors = absolute_errors(one, targets, forecasts[name])
        base = {
            b: absolute_errors(
                one,
                targets,
                rolling_forecasts(one, targets, design.horizons, BASELINE_FORECASTERS[b]),
            )
            for b in (REFERENCE, best_baseline)
        }
        reference = base[REFERENCE].mean()
        baseline = base[best_baseline]
        scores[name] = {
            "mae": float(errors.mean()),
            "relative": float(errors.mean() / reference) if reference else None,
            "baseline_relative": float(baseline.mean() / reference) if reference else None,
            "mae_by_horizon": [float(v) for v in errors.mean(axis=0)],
            "gain_over_best_baseline": list(
                gain_interval(baseline, errors, design.bootstrap, design.confidence)
            ),
            "mape": mape(one, targets, errors) if name in design.totals else None,
            "forecasts": forecasts[name].tolist(),
        }
    return scores


def print_scores(result: dict) -> None:
    """Print a model's scores next to the best baseline."""
    print(f"error relative to last_week | {result['best_baseline']} | gain with interval")
    for name, s in result["scores"].items():
        relative, base = (
            "-" if v is None else f"{v:.3f}" for v in (s["relative"], s["baseline_relative"])
        )
        gain, low, high = s["gain_over_best_baseline"]
        print(
            f"  {name:<20} {relative:>6} | {base:>6} | {gain:>+7,.0f} [{low:+,.0f}, {high:+,.0f}]"
        )
    total = result["scores"]["all"]
    steps = " ".join(f"{m:,.0f}" for m in total["mae_by_horizon"])
    print(f"in-scope total: MAE per horizon {steps} | MAPE {total['mape']:.1f} %")
    print("validation only: whether a model wins is decided on the test weeks")


def read_best_baseline(path: Path, inputs: dict[str, str]) -> str:
    """The baseline to beat, if it was scored with the same design and series files."""
    if not path.is_file():
        raise EvaluationError(f"input not found: {path}; score the baselines first")
    stored = json.loads(path.read_text(encoding="utf-8"))
    if any(stored.get(key) != value for key, value in inputs.items()):
        raise EvaluationError(f"{path} was made from other inputs; score the baselines again")
    return stored["best_baseline"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, result: dict) -> None:
    """Write through a temp file, so an interrupted run leaves no half-written result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _print(design: Preregistration, result: dict) -> None:
    v = design.validation
    print(f"validation weeks {v.start} to {v.end}: {len(v)}, horizons {list(design.horizons)}")
    print("mean absolute error of last_week, then each baseline relative to it:")
    print(f"  {'series':<20} {'MAE':>7} " + " ".join(f"{b:>20}" for b in design.baselines))
    for name, by_model in result["scores"].items():
        cells = (by_model[b]["relative"] for b in design.baselines)
        text = " ".join(f"{'-' if c is None else format(c, '.3f'):>20}" for c in cells)
        print(f"  {name:<20} {by_model[REFERENCE]['mae']:>7,.0f} {text}")
    print("in-scope total: MAE per horizon | MAPE % | gain over last_week with interval")
    for b in design.baselines:
        s = result["scores"]["all"][b]
        gain, low, high = s["gain_over_last_week"]
        steps = " ".join(f"{m:>6,.0f}" for m in s["mae_by_horizon"])
        print(f"  {b:<20} {steps} | {s['mape']:>5.1f} | {gain:>+7,.0f} [{low:+,.0f}, {high:+,.0f}]")
    print(f"baseline to beat: {result['best_baseline']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the forecast baselines on validation.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULT)
    args = parser.parse_args()
    design = load_preregistration(args.design)
    try:
        result = score_baselines(design, load_series(args.series, design))
    except EvaluationError as exc:
        raise SystemExit(f"STOP: {exc}") from exc
    result = {
        "design_sha256": sha256(args.design),
        "series_sha256": sha256(args.series),
        **result,
    }
    write_json(args.out, result)
    _print(design, result)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
