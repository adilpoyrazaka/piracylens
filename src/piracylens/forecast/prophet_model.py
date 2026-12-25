"""Prophet on the validation weeks: pick one of the pre-registered settings and score it.

Prophet models the logarithm of the weekly requests as a trend that can bend, with or without
a yearly pattern. It is refitted before every forecast on all weeks known by then, from the
start of the main training window. The setting with the lowest error on the in-scope total is
used for every series. The result says nothing about winning: that is decided once, on the test
weeks.

Usage (from the repo root):
    python -m piracylens.forecast.prophet_model
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import prophet

from piracylens.forecast.evaluate import (
    BASELINE_FORECASTERS,
    DEFAULT_RESULT,
    DEFAULT_SERIES,
    REFERENCE,
    EvaluationError,
    Forecaster,
    Series,
    absolute_errors,
    gain_interval,
    load_series,
    mape,
    rolling_forecasts,
    sha256,
    write_json,
)
from piracylens.forecast.preregistration import (
    DEFAULT_PATH,
    WEEK,
    Preregistration,
    load_preregistration,
)

DEFAULT_OUT = Path("data/interim/forecast/validation_prophet.json")

Setting = tuple[bool, float]  # yearly seasonality, trend flexibility


def settings(design: Preregistration) -> list[Setting]:
    """The grid in tie-break order: no seasonality first, then the stiffer trend."""
    return [(y, s) for y in design.prophet_yearly for s in design.prophet_changepoint_scales]


def label(setting: Setting) -> str:
    return f"{'yearly' if setting[0] else 'no seasonality'}, trend flexibility {setting[1]}"


def prophet_forecaster(
    design: Preregistration, first_week: dt.date, train_start: dt.date, setting: Setting
) -> Forecaster:
    """A forecaster for a series whose first known value belongs to first_week."""
    yearly, scale = setting
    skip = max((train_start - first_week).days // 7, 0)

    def forecast(known: np.ndarray, horizons: tuple[int, ...]) -> np.ndarray:
        weeks = [first_week + i * WEEK for i in range(skip, len(known))]
        frame = pd.DataFrame({"ds": pd.to_datetime(weeks), "y": np.log1p(known[skip:])})
        model = prophet.Prophet(
            growth="linear",
            yearly_seasonality=design.prophet_yearly_waves if yearly else False,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
            changepoint_prior_scale=scale,
            uncertainty_samples=0,
        )
        model.fit(frame, seed=design.prophet_seed)
        ahead = pd.DataFrame({"ds": pd.to_datetime([weeks[-1] + h * WEEK for h in horizons])})
        return np.expm1(model.predict(ahead)["yhat"].to_numpy())

    return forecast


def run_series(
    design: Preregistration, series: Series, setting: Setting, train_start: dt.date
) -> np.ndarray:
    """Forecast every validation week of one series with one setting."""
    if design.prophet_refit_weeks != 1:
        raise EvaluationError("only a refit before every forecast is implemented")
    forecaster = prophet_forecaster(design, series.first_week, train_start, setting)
    return rolling_forecasts(series, design.validation, design.horizons, forecaster)


def score_prophet(design: Preregistration, series: dict[str, Series], best_baseline: str) -> dict:
    """Pick the setting on the in-scope total, then score it on every series."""
    targets, start = design.validation, design.train.start
    total = series["all"]
    tried = {}
    for setting in settings(design):
        forecasts = run_series(design, total, setting, start)
        tried[setting] = (forecasts, absolute_errors(total, targets, forecasts).mean())
        print(f"  {label(setting):<42} MAE {tried[setting][1]:>7,.0f}", flush=True)
    # min() keeps the first of equal scores, which is the tie-break order.
    chosen = min(tried, key=lambda s: tried[s][1])

    scores = {}
    for name, one in series.items():
        forecasts = tried[chosen][0] if name == "all" else run_series(design, one, chosen, start)
        errors = absolute_errors(one, targets, forecasts)
        base = {
            b: absolute_errors(
                one,
                targets,
                rolling_forecasts(one, targets, design.horizons, BASELINE_FORECASTERS[b]),
            )
            for b in (REFERENCE, best_baseline)
        }
        reference = base[REFERENCE].mean()
        scores[name] = {
            "mae": float(errors.mean()),
            "relative": float(errors.mean() / reference) if reference else None,
            "baseline_relative": float(base[best_baseline].mean() / reference)
            if reference
            else None,
            "mae_by_horizon": [float(v) for v in errors.mean(axis=0)],
            "gain_over_best_baseline": list(
                gain_interval(base[best_baseline], errors, design.bootstrap, design.confidence)
            ),
            "mape": mape(one, targets, errors) if name in design.totals else None,
            "forecasts": forecasts.tolist(),
        }
    return {
        "best_baseline": best_baseline,
        "settings": [
            {"yearly_seasonality": y, "changepoint_prior_scale": s, "mae": float(mae)}
            for (y, s), (_, mae) in tried.items()
        ],
        "chosen": {"yearly_seasonality": chosen[0], "changepoint_prior_scale": chosen[1]},
        "scores": scores,
    }


def read_best_baseline(path: Path, inputs: dict[str, str]) -> str:
    """The baseline to beat, if it was scored with the same design and series files."""
    if not path.is_file():
        raise EvaluationError(f"input not found: {path}; score the baselines first")
    stored = json.loads(path.read_text(encoding="utf-8"))
    if any(stored.get(key) != value for key, value in inputs.items()):
        raise EvaluationError(f"{path} was made from other inputs; score the baselines again")
    return stored["best_baseline"]


def _print(result: dict) -> None:
    chosen = result["chosen"]
    setting = (chosen["yearly_seasonality"], chosen["changepoint_prior_scale"])
    print(f"chosen on the in-scope total: {label(setting)}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose and score Prophet on validation.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--baselines", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    design = load_preregistration(args.design)
    t0 = time.perf_counter()
    try:
        if prophet.__version__ != design.prophet_version:
            raise EvaluationError(
                f"prophet {prophet.__version__} is installed, the design needs "
                f"{design.prophet_version}"
            )
        series = load_series(args.series, design)
        inputs = {"design_sha256": sha256(args.design), "series_sha256": sha256(args.series)}
        best = read_best_baseline(args.baselines, inputs)
        result = {**inputs, **score_prophet(design, series, best)}
    except EvaluationError as exc:
        raise SystemExit(f"STOP: {exc}") from exc
    write_json(args.out, result)
    _print(result)
    print(f"-> {args.out} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
