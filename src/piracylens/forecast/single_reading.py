"""The single reading of the test weeks, by the rules in configs/forecast_test_reading.yaml.

Before any test week is read, the validation forecasts are made again and must match the
stored ones. Then the series are counted up to the end of the test period, and the baselines,
Prophet and the LSTM forecast every test week from the weeks known by then; both models also
run with the longer training history. All forecasts and the true counts are saved before any
error is computed. The report is made from the saved file alone. If a run breaks off after
the forecasts were saved, the next one only makes the report; once a report exists, the
command refuses to run.

Usage (from the repo root):
    python -m piracylens.forecast.single_reading
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from piracylens.forecast import lstm_model, prophet_model
from piracylens.forecast.evaluate import (
    BASELINE_FORECASTERS,
    DEFAULT_SERIES,
    REFERENCE,
    EvaluationError,
    Series,
    gain_interval,
    load_series,
    rolling_forecasts,
    score_baselines,
    sha256,
    write_json,
)
from piracylens.forecast.preregistration import DEFAULT_PATH, Preregistration, Weeks
from piracylens.forecast.reading_rules import FIXED, RULES, ReadingRules, load_rules
from piracylens.forecast.series import SeriesError, make_series

RESULTS = Path("data/interim/forecast")
FORECASTS = "test_forecasts.json"
REPORT = "test_reading.json"
LONG = "_long_history"

Forecasts = dict[str, dict[str, np.ndarray]]  # model, series: weeks x horizons


def read_validation(
    folder: Path, inputs: dict[str, str], rules: ReadingRules, design: Preregistration
) -> dict[str, dict]:
    """Read the stored validation results; stop if they do not fit the rules or the inputs."""
    stored = {}
    for name in ("baselines", "prophet", "lstm"):
        path = folder / f"validation_{name}.json"
        if not path.is_file():
            raise EvaluationError(f"input not found: {path}")
        stored[name] = json.loads(path.read_text(encoding="utf-8"))
        if any(stored[name].get(key) != value for key, value in inputs.items()):
            raise EvaluationError(f"{path} was made from other inputs")
        if stored[name]["best_baseline"] != rules.baseline:
            raise EvaluationError(f"{path} names another baseline than the rules")
    chosen = {
        "prophet": {
            "yearly_seasonality": rules.prophet_yearly,
            "changepoint_prior_scale": rules.prophet_changepoint_scale,
        },
        "lstm": {"units": rules.lstm_units, "input_weeks": rules.lstm_input_weeks},
    }
    for name, setting in chosen.items():
        if stored[name]["chosen"] != setting:
            raise EvaluationError(f"validation chose another {name} setting than the rules name")
    return stored


def forecast_prophet(
    design: Preregistration,
    rules: ReadingRules,
    series: dict[str, Series],
    targets: Weeks,
    train_start: dt.date,
) -> dict[str, np.ndarray]:
    setting = (rules.prophet_yearly, rules.prophet_changepoint_scale)
    return {
        name: prophet_model.run_series(design, one, setting, train_start, targets)
        for name, one in series.items()
    }


def forecast_lstm(
    design: Preregistration,
    rules: ReadingRules,
    series: dict[str, Series],
    targets: Weeks,
    train_start: dt.date,
) -> dict[str, np.ndarray]:
    setting = (rules.lstm_units, rules.lstm_input_weeks)
    runs = [
        lstm_model.run_setting(
            design, series, setting, seed, train_start, lstm_model.train_network, targets
        )[0]
        for seed in design.lstm_seeds
    ]
    return {name: np.mean([run[name] for run in runs], axis=0) for name in series}


MODELS = {"prophet": forecast_prophet, "lstm": forecast_lstm}


def check_validation(
    design: Preregistration, rules: ReadingRules, series: dict[str, Series], stored: dict[str, dict]
) -> dict[str, float]:
    """Repeat the validation results; return the largest difference per model, in requests."""
    again = score_baselines(design, series)["scores"]
    if set(again) != set(stored["baselines"]["scores"]):
        raise EvaluationError("the stored baselines cover other series")
    pairs = [
        (stored["baselines"]["scores"][name][b][key], again[name][b][key])
        for name in series
        for b in design.baselines
        for key in ("mae", "mae_by_horizon")
    ]
    largest = {"baselines": _largest(_difference(a, b) for a, b in pairs)}
    _stop_if_different("baselines", largest["baselines"], rules)
    for model, forecast in MODELS.items():
        t0 = time.perf_counter()
        scores = stored[model]["scores"]
        if set(scores) != set(series):
            raise EvaluationError(f"the stored {model} forecasts cover other series")
        made = forecast(design, rules, series, design.validation, design.train.start)
        largest[model] = _largest(_difference(scores[n]["forecasts"], made[n]) for n in series)
        _stop_if_different(model, largest[model], rules)
        _done(f"validation repeated: {model}", t0)
    return largest


def _largest(differences: Iterable[float]) -> float:
    # The built-in max() can skip a missing value.
    return float(np.max(list(differences)))


def _difference(stored: Any, made: Any) -> float:
    a, b = np.asarray(stored, dtype=float), np.asarray(made, dtype=float)
    if a.shape != b.shape:
        raise EvaluationError("a stored validation result has another shape")
    return float(np.abs(a - b).max())


def _stop_if_different(model: str, difference: float, rules: ReadingRules) -> None:
    # Written so that a missing value stops the reading too.
    if not difference <= rules.tolerance_requests:
        raise EvaluationError(
            f"{model}: validation results differ by {difference:.4f} requests; "
            "no test week was read"
        )


def read_test_series(
    design: Preregistration, table: Path, validation_series: dict[str, Series]
) -> dict[str, Series]:
    """Count the series up to the end of the test; stop if the earlier weeks changed."""
    counted, _, _ = make_series(duckdb.connect(), design, table, design.test)
    if set(counted) != set(validation_series):
        raise EvaluationError("the rebuilt series are not those of validation")
    out = {}
    for name, old in validation_series.items():
        weeks = counted[name]
        new = Series(weeks[0][0], np.array([n for _, n in weeks], dtype=float))
        same_start = new.first_week == old.first_week
        if not same_start or not np.array_equal(new.values[: len(old.values)], old.values):
            raise EvaluationError(f"{name}: the weeks up to validation changed")
        out[name] = new
    return out


def forecast_test(
    design: Preregistration, rules: ReadingRules, series: dict[str, Series]
) -> Forecasts:
    """Forecast every test week with every model of the rules; prints no figure."""
    targets = design.test
    out: Forecasts = {
        b: {
            name: rolling_forecasts(one, targets, design.horizons, BASELINE_FORECASTERS[b])
            for name, one in series.items()
        }
        for b in design.baselines
    }
    starts = {"": design.train.start, LONG: design.long_history_train_start}
    for suffix, start in starts.items():
        for model, forecast in MODELS.items():
            t0 = time.perf_counter()
            out[model + suffix] = forecast(design, rules, series, targets, start)
            _done(f"test weeks forecast: {model}{suffix}", t0)
    return out


def save_forecasts(
    path: Path,
    design: Preregistration,
    series: dict[str, Series],
    forecasts: Forecasts,
    facts: dict[str, Any],
) -> None:
    """Save the true counts and all forecasts together, read-only."""
    first = {name: one.position(design.test.start) for name, one in series.items()}
    actual = {n: one.values[first[n] : first[n] + len(design.test)] for n, one in series.items()}
    for by_series in ({"counts": actual}, forecasts):
        for name, values in by_series.items():
            if set(values) != set(series) or any(
                len(v) != len(design.test) or not np.isfinite(v).all() for v in values.values()
            ):
                raise EvaluationError(f"{name}: a test week or a series is missing")
    write_json(
        path,
        {
            **facts,
            "weeks": [week.isoformat() for week in design.test.mondays()],
            "true_counts": {n: v.tolist() for n, v in actual.items()},
            "forecasts": {
                m: {n: v.tolist() for n, v in by_series.items()}
                for m, by_series in forecasts.items()
            },
        },
    )
    path.chmod(0o444)


def _summary(errors: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    mae, base = float(errors.mean()), float(reference.mean())
    return {"mae": mae, "relative": mae / base if base else None}


def make_report(design: Preregistration, rules: ReadingRules, saved: dict[str, Any]) -> dict:
    """Compute every figure of the rules from the saved forecasts and true counts."""
    weeks = [dt.date.fromisoformat(week) for week in saved["weeks"]]
    if weeks != list(design.test.mondays()):
        raise EvaluationError("the saved forecasts cover other weeks than the design")
    models = FIXED["reported"]["models"]
    years = np.array([week.year for week in weeks])
    scores: dict[str, dict] = {}
    for name, counts in saved["true_counts"].items():
        actual = np.array(counts)
        errors = {
            model: np.abs(np.array(by_series[name]) - actual[:, None])
            for model, by_series in saved["forecasts"].items()
        }
        reference = errors[REFERENCE]
        scores[name] = {}
        for model in models:
            e = errors[model]
            row = {
                **_summary(e, reference),
                "mae_by_horizon": e.mean(axis=0).tolist(),
                "by_year": {
                    str(y): {
                        "weeks": int((years == y).sum()),
                        **_summary(e[years == y], reference[years == y]),
                    }
                    for y in design.report_test_years
                },
            }
            if model != rules.baseline:
                row["gain_over_baseline"] = list(
                    gain_interval(errors[rules.baseline], e, design.bootstrap, design.confidence)
                )
            if name in design.totals:
                empty = bool((actual == 0).any())
                row["mape"] = None if empty else float((e / actual[:, None]).mean() * 100)
            if model in FIXED["reported"]["long_history_models"]:
                longer = _summary(errors[model + LONG], reference)
                row["long_history"] = {**longer, "change_in_mae": longer["mae"] - row["mae"]}
            scores[name][model] = row
    deciding = FIXED["verdict"]
    gain, low, high = scores[deciding["series"]][deciding["model"]]["gain_over_baseline"]
    return {
        "verdict": rules.verdict((low, high)),
        "deciding_gain": {
            "model": deciding["model"],
            "baseline": rules.baseline,
            "series": deciding["series"],
            "requests": gain,
            "interval": [low, high],
        },
        "scores": scores,
    }


def _number(value: float | None, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def print_report(design: Preregistration, report: dict) -> None:
    models = FIXED["reported"]["models"]
    d = report["deciding_gain"]
    low, high = d["interval"]
    print(f"test weeks {design.test.start} to {design.test.end}: {len(design.test)}")
    print(
        f"VERDICT {report['verdict']}: {d['model']} against {d['baseline']} on {d['series']}, "
        f"gain {d['requests']:+,.1f} [{low:+,.1f}, {high:+,.1f}] requests"
    )
    print("everything below is description")
    print("error relative to last_week:")
    print(f"  {'series':<20}" + "".join(f"{m:>21}" for m in models))
    for name, row in report["scores"].items():
        cells = "".join(f"{_number(row[m]['relative'], '.3f'):>21}" for m in models)
        print(f"  {name:<20}{cells}")
    print(f"gain over {d['baseline']} in requests, with interval:")
    for name, row in report["scores"].items():
        for m in ("prophet", "lstm"):
            gain, low, high = row[m]["gain_over_baseline"]
            print(f"  {name:<20} {m:<8} {gain:>+9,.0f} [{low:+,.0f}, {high:+,.0f}]")
    print("totals: MAE | per week ahead | percentage error")
    for name in design.totals:
        for m in models:
            s = report["scores"][name][m]
            steps = " ".join(f"{v:>7,.0f}" for v in s["mae_by_horizon"])
            print(f"  {name:<20} {m:<20} {s['mae']:>7,.0f} | {steps} | {_number(s['mape'], '.1f')}")
    print("by year of the Monday, error relative to last_week in the same weeks:")
    for name in design.totals:
        for m in models:
            by_year = report["scores"][name][m]["by_year"]
            cells = "  ".join(
                f"{y} ({v['weeks']} weeks) {_number(v['relative'], '.3f')}"
                for y, v in by_year.items()
            )
            print(f"  {name:<20} {m:<20} {cells}")
    print(f"training from {design.long_history_train_start}: relative error | change in MAE")
    for name, row in report["scores"].items():
        for m in FIXED["reported"]["long_history_models"]:
            longer = row[m]["long_history"]
            print(
                f"  {name:<20} {m:<8} {_number(longer['relative'], '.3f'):>7} | "
                f"{longer['change_in_mae']:>+9,.0f}"
            )


def _done(what: str, t0: float) -> None:
    print(f"{what} ({time.perf_counter() - t0:.0f}s)", flush=True)


def read_once(
    design: Preregistration,
    rules: ReadingRules,
    inputs: dict[str, str],
    rules_sha256: str,
    series_path: Path,
    folder: Path,
) -> dict:
    """Run the reading, or only its last step if the forecasts were saved before."""
    forecasts_path, report_path = folder / FORECASTS, folder / REPORT
    if report_path.exists():
        raise EvaluationError(f"{report_path} exists: the test weeks were already read")
    identity = {**inputs, "rules_sha256": rules_sha256}
    if forecasts_path.exists():
        print(f"{forecasts_path} exists: only the report is made", flush=True)
    else:
        prophet_model.check_library(design)
        lstm_model.use_repeatable_cpu()
        series = load_series(series_path, design)
        stored = read_validation(folder, inputs, rules, design)
        largest = check_validation(design, rules, series, stored)
        print("validation results match; reading the test weeks", flush=True)
        test_series = read_test_series(design, Path(design.table), series)
        forecasts = forecast_test(design, rules, test_series)
        facts = {
            **identity,
            "table_sha256": sha256(Path(design.table)),
            "validation_differences": largest,
        }
        save_forecasts(forecasts_path, design, test_series, forecasts, facts)
        print(f"-> {forecasts_path}", flush=True)
    saved = json.loads(forecasts_path.read_text(encoding="utf-8"))
    if any(saved.get(key) != value for key, value in identity.items()):
        raise EvaluationError(f"{forecasts_path} was made from other inputs")
    report = {
        **identity,
        "forecasts_sha256": sha256(forecasts_path),
        **make_report(design, rules, saved),
    }
    write_json(report_path, report)
    report_path.chmod(0o444)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Read the test weeks once.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--rules", type=Path, default=RULES)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    t0 = time.perf_counter()
    rules, design = load_rules(args.rules, args.design)
    if not args.series.is_file():
        raise SystemExit(f"STOP: input not found: {args.series}")
    inputs = {"design_sha256": sha256(args.design), "series_sha256": sha256(args.series)}
    try:
        report = read_once(design, rules, inputs, sha256(args.rules), args.series, args.results)
    except (EvaluationError, SeriesError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc
    print_report(design, report)
    print(f"-> {args.results / REPORT} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
