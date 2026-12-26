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
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import prophet

from piracylens.forecast.evaluate import (
    DEFAULT_RESULT,
    DEFAULT_SERIES,
    EvaluationError,
    Forecaster,
    Series,
    absolute_errors,
    load_series,
    print_scores,
    read_best_baseline,
    rolling_forecasts,
    score_model,
    sha256,
    write_json,
)
from piracylens.forecast.preregistration import (
    DEFAULT_PATH,
    WEEK,
    Preregistration,
    Weeks,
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
    design: Preregistration,
    series: Series,
    setting: Setting,
    train_start: dt.date,
    targets: Weeks | None = None,
) -> np.ndarray:
    """Forecast every target week of one series with one setting; validation by default."""
    if design.prophet_refit_weeks != 1:
        raise EvaluationError("only a refit before every forecast is implemented")
    forecaster = prophet_forecaster(design, series.first_week, train_start, setting)
    return rolling_forecasts(series, targets or design.validation, design.horizons, forecaster)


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

    forecasts = {
        name: tried[chosen][0] if name == "all" else run_series(design, one, chosen, start)
        for name, one in series.items()
    }
    return {
        "best_baseline": best_baseline,
        "settings": [
            {"yearly_seasonality": y, "changepoint_prior_scale": s, "mae": float(mae)}
            for (y, s), (_, mae) in tried.items()
        ],
        "chosen": {"yearly_seasonality": chosen[0], "changepoint_prior_scale": chosen[1]},
        "scores": score_model(design, series, forecasts, best_baseline),
    }


def _print(result: dict) -> None:
    chosen = result["chosen"]
    setting = (chosen["yearly_seasonality"], chosen["changepoint_prior_scale"])
    print(f"chosen on the in-scope total: {label(setting)}")
    print_scores(result)


def check_library(design: Preregistration) -> None:
    """Stop if another version than the one of the design is installed; quiet its log."""
    for name in ("prophet", "cmdstanpy"):
        logging.getLogger(name).setLevel(logging.ERROR)
    if prophet.__version__ != design.prophet_version:
        raise EvaluationError(
            f"prophet {prophet.__version__} is installed, the design needs {design.prophet_version}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose and score Prophet on validation.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--baselines", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    design = load_preregistration(args.design)
    t0 = time.perf_counter()
    try:
        check_library(design)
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
