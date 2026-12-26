"""One small LSTM for all series on the validation weeks: pick a setting and score it.

The network sees the last weeks of a series on scaled log counts and predicts the change from
the last known week for each week ahead. It is trained from scratch at every refit on all
series together, only on weeks known by then; until the next refit the network and the scale
stay fixed and only the input moves on. The last known weeks are kept out of the weight
updates and decide when to stop. The forecasts of the seeds are averaged. The setting with the
lowest error on the in-scope total is used for every series; whether the model wins is decided
once, on the test weeks.

Usage (from the repo root):
    python -m piracylens.forecast.lstm_model
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from piracylens.forecast.evaluate import (
    DEFAULT_RESULT,
    DEFAULT_SERIES,
    EvaluationError,
    Series,
    absolute_errors,
    load_series,
    print_scores,
    read_best_baseline,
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

DEFAULT_OUT = Path("data/interim/forecast/validation_lstm.json")

Setting = tuple[int, int]  # units, input weeks


@dataclass(frozen=True)
class Scale:
    """Mean and standard deviation of the log counts known at a refit."""

    mean: float
    std: float

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (np.log1p(values) - self.mean) / self.std

    def undo(self, scaled: np.ndarray) -> np.ndarray:
        return np.maximum(np.expm1(scaled * self.std + self.mean), 0.0)


@dataclass(frozen=True)
class TrainingData:
    """Windows of all series at one refit; stop windows decide when training ends."""

    train_x: np.ndarray
    train_y: np.ndarray
    stop_x: np.ndarray
    stop_y: np.ndarray
    scales: dict[str, Scale]


def settings(design: Preregistration) -> list[Setting]:
    """The grid in tie-break order: fewer units first, then the shorter input."""
    return [(u, n) for u in design.lstm_units for n in design.lstm_input_weeks]


def known_values(series: Series, train_start: dt.date, origin: dt.date) -> np.ndarray:
    """Values from the training start, or the later start of the series, up to the origin."""
    first = max(series.position(train_start), 0)
    return series.values[first : series.position(origin) + 1]


def training_data(
    design: Preregistration,
    series: dict[str, Series],
    train_start: dt.date,
    origin: dt.date,
    input_weeks: int,
) -> TrainingData:
    """Build the windows of every series from the weeks known at the origin."""
    ahead = len(design.horizons)
    parts: dict[str, list] = {"train_x": [], "train_y": [], "stop_x": [], "stop_y": []}
    scales = {}
    for name, one in series.items():
        known = known_values(one, train_start, origin)
        logs = np.log1p(known)
        # A constant series is only centred: its standard deviation is zero or a rounding error.
        spread = float(logs.std()) if np.ptp(known) > 0 else 1.0
        scales[name] = Scale(float(logs.mean()), spread)
        scaled = scales[name].apply(known)
        border = len(scaled) - design.lstm_training.stop_weeks
        for target in range(input_weeks, len(scaled) - ahead + 1):
            if target >= border:
                kind = "stop"
            elif target + ahead <= border:
                kind = "train"
            else:
                continue
            parts[f"{kind}_x"].append(scaled[target - input_weeks : target])
            parts[f"{kind}_y"].append(scaled[target : target + ahead] - scaled[target - 1])
    if not parts["train_x"] or not parts["stop_x"]:
        raise EvaluationError(f"too few known weeks at {origin} for {input_weeks} weeks of input")
    arrays = {key: np.array(rows, dtype="float32") for key, rows in parts.items()}
    arrays["train_x"] = arrays["train_x"][..., None]
    arrays["stop_x"] = arrays["stop_x"][..., None]
    return TrainingData(**arrays, scales=scales)


def _keras():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras

    return keras


def build_network(design: Preregistration, setting: Setting):
    """One LSTM layer, dropout and one output per week ahead, starting at 'no change'."""
    keras = _keras()
    units, input_weeks = setting
    rules = design.lstm_training
    inputs = keras.Input((input_weeks, 1))
    x = keras.layers.LSTM(units)(inputs)
    x = keras.layers.Dropout(rules.dropout)(x)
    outputs = keras.layers.Dense(len(design.horizons), kernel_initializer="zeros")(x)
    network = keras.Model(inputs, outputs)
    network.compile(
        optimizer=keras.optimizers.Adam(rules.learning_rate, clipnorm=rules.clip_norm),
        loss="mean_absolute_error",
    )
    return network


def train_network(design: Preregistration, data: TrainingData, setting: Setting, seed: int):
    """Train from scratch; return the network with its best weights and the epochs run."""
    keras = _keras()
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    rules = design.lstm_training
    network = build_network(design, setting)
    history = network.fit(
        data.train_x,
        data.train_y,
        validation_data=(data.stop_x, data.stop_y),
        batch_size=rules.batch_size,
        epochs=rules.max_epochs,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=rules.patience, restore_best_weights=True
            )
        ],
        verbose=0,
    )
    return network, len(history.history["loss"])


def run_setting(
    design: Preregistration,
    series: dict[str, Series],
    setting: Setting,
    seed: int,
    train_start: dt.date,
    train=train_network,
    targets: Weeks | None = None,
) -> tuple[dict[str, np.ndarray], list[int]]:
    """Forecast every target week of every series with one seed; validation by default."""
    targets, horizons = targets or design.validation, design.horizons
    input_weeks = setting[1]
    first_origin = targets.start - max(horizons) * WEEK
    origins = [first_origin + i * WEEK for i in range(len(targets) + max(horizons) - 1)]
    out = {name: np.full((len(targets), len(horizons)), np.nan) for name in series}
    epochs = []
    for at in range(0, len(origins), design.lstm_refit_weeks):
        data = training_data(design, series, train_start, origins[at], input_weeks)
        network, ran = train(design, data, setting, seed)
        epochs.append(ran)
        block = origins[at : at + design.lstm_refit_weeks]
        inputs = np.array(
            [
                data.scales[name].apply(known_values(one, train_start, origin)[-input_weeks:])
                for name, one in series.items()
                for origin in block
            ],
            dtype="float32",
        )
        changes = np.asarray(network.predict(inputs[..., None], verbose=0), dtype=float)
        rows = iter(zip(inputs[:, -1].astype(float), changes, strict=True))
        for name in series:
            for origin in block:
                last, change = next(rows)
                forecast = data.scales[name].undo(last + change)
                for column, h in enumerate(horizons):
                    row = (origin + h * WEEK - targets.start).days // 7
                    if 0 <= row < len(targets):
                        out[name][row, column] = forecast[column]
    if any(np.isnan(cells).any() for cells in out.values()):
        raise EvaluationError("a target week was left without a forecast")
    return out, epochs


def score_lstm(
    design: Preregistration, series: dict[str, Series], best_baseline: str, train=train_network
) -> dict:
    """Pick the setting on the in-scope total, then score it on every series."""
    targets, total = design.validation, series["all"]
    tried, rows = {}, []
    for setting in settings(design):
        t0 = time.perf_counter()
        runs = [
            run_setting(design, series, setting, seed, design.train.start, train)
            for seed in design.lstm_seeds
        ]
        tried[setting] = {n: np.mean([run[n] for run, _ in runs], axis=0) for n in series}
        mae = float(absolute_errors(total, targets, tried[setting]["all"]).mean())
        by_seed = [float(absolute_errors(total, targets, run["all"]).mean()) for run, _ in runs]
        rows.append(
            {
                "units": setting[0],
                "input_weeks": setting[1],
                "mae": mae,
                "mae_by_seed": by_seed,
                "epochs_by_seed": [epochs for _, epochs in runs],
            }
        )
        seeds = " ".join(f"{m:,.0f}" for m in by_seed)
        print(
            f"  {setting[0]} units, {setting[1]} weeks of input: MAE {mae:>7,.0f} "
            f"(seeds {seeds}; {time.perf_counter() - t0:.0f}s)",
            flush=True,
        )
    # min() keeps the first of equal scores, which is the tie-break order.
    best = min(rows, key=lambda r: r["mae"])
    chosen = (best["units"], best["input_weeks"])
    return {
        "best_baseline": best_baseline,
        "settings": rows,
        "chosen": {"units": chosen[0], "input_weeks": chosen[1]},
        "scores": score_model(design, series, tried[chosen], best_baseline),
    }


def use_repeatable_cpu() -> None:
    """Train on the CPU in TensorFlow's repeatable mode."""
    _keras()
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose and score the LSTM on validation.")
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--series", type=Path, default=DEFAULT_SERIES)
    parser.add_argument("--baselines", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    design = load_preregistration(args.design)
    use_repeatable_cpu()
    t0 = time.perf_counter()
    try:
        series = load_series(args.series, design)
        inputs = {"design_sha256": sha256(args.design), "series_sha256": sha256(args.series)}
        best = read_best_baseline(args.baselines, inputs)
        result = {**inputs, **score_lstm(design, series, best)}
    except EvaluationError as exc:
        raise SystemExit(f"STOP: {exc}") from exc
    write_json(args.out, result)
    chosen = result["chosen"]
    print(
        f"chosen on the in-scope total: {chosen['units']} units, "
        f"{chosen['input_weeks']} weeks of input"
    )
    print_scores(result)
    print(f"-> {args.out} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
