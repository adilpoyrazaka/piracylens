"""Report of the single reading of the test films, from saved clip scores alone.

Everything here starts from the clip scores the reading saved, so it can be
repeated without opening a clip or running a model. All intervals of a set of
clips, those of single models and those of gains, rest on the same resampled
blocks of time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from piracylens.detect.evaluate import (
    METRICS,
    ClipTable,
    moment_report,
    resampled_rows,
    type_metrics,
)
from piracylens.detect.preregistration import Design
from piracylens.detect.reading_rules import ReadingRules
from piracylens.detect.validation import UNDISTORTED

FIELDS = (*METRICS, "false_alarms")
HASH, FROZEN, TUNED = "perceptual_hash", "frozen_network", "fine_tuned_network"
PCA = "_with_pca"
MODELS = (HASH, FROZEN, FROZEN + PCA, TUNED, TUNED + PCA)
DECIDING = "fine_tuned_over_frozen_network"
GAINS: Mapping[str, tuple[str, str]] = {
    DECIDING: (TUNED, FROZEN),
    "fine_tuned_over_perceptual_hash": (TUNED, HASH),
    "frozen_over_perceptual_hash": (FROZEN, HASH),
}


@dataclass(frozen=True)
class SavedReading:
    """What the reading saves: scores and moments per model and version of the clips."""

    table: ClipTable
    scores: Mapping[str, Mapping[str, np.ndarray]]
    moments: Mapping[str, Mapping[str, np.ndarray]]
    thresholds: Mapping[str, float]
    search_ms: Mapping[str, float]


def type_groups(design: Design) -> dict[str, tuple[str, ...]]:
    """Return the groups of distortion types the figures are averaged over."""
    training = tuple(design.distortions["training"])
    test_only = tuple(design.distortions["test_only"])
    return {"all": training + test_only, "training": training, "test_only": test_only}


def build_report(saved: SavedReading, design: Design, rules: ReadingRules) -> dict[str, Any]:
    """Return the verdict and everything that is reported beside it."""
    groups = type_groups(design)
    films = np.array(saved.table.film_of_clip)
    every = _Figures(saved, np.arange(len(films)), design, with_intervals=True)
    per_film = {
        film: _Figures(
            saved,
            np.flatnonzero(films == film),
            design,
            with_intervals=film == rules.live_action_film,
        )
        for film in sorted(set(saved.table.film_of_clip))
    }
    deciding = every.gain(*GAINS[DECIDING], groups["all"])
    return {
        "set": "test",
        "clips": len(films),
        "verdict": {"result": rules.verdict(tuple(deciding["interval"])), DECIDING: deciding},
        "gains": {
            name: {
                **every.gains(*pair, groups),
                "per_film": {film: part.gains(*pair, groups) for film, part in per_film.items()},
            }
            for name, pair in GAINS.items()
        },
        "models": {
            model: {
                "threshold": saved.thresholds[model],
                "search_ms_per_clip": saved.search_ms[model],
                **every.metrics(model, groups),
                "undistorted": type_metrics(
                    saved.scores[model][UNDISTORTED],
                    saved.table.own_film,
                    saved.thresholds[model],
                ),
                "per_film": {
                    film: {"clips": part.clips, **part.metrics(model, groups)}
                    for film, part in per_film.items()
                },
            }
            for model in MODELS
        },
        "right_moment": {
            "tolerance_s": design.moment_check["tolerance_s"],
            **{
                model: {
                    group: moment_report(
                        {t: shares[t] for t in types},
                        shares[UNDISTORTED],
                        saved.table,
                        design.evidence,
                        design.seed,
                    )
                    for group, types in groups.items()
                }
                for model, shares in saved.moments.items()
            },
        },
    }


class _Figures:
    """Metrics of all models on some of the clips, and on the resampled clips."""

    def __init__(
        self, saved: SavedReading, rows: np.ndarray, design: Design, with_intervals: bool
    ) -> None:
        self.clips = len(rows)
        self._types = type_groups(design)["all"]
        self._tail = (1 - design.evidence["confidence"]) / 2
        whole = saved.table
        table = ClipTable(
            film_ids=whole.film_ids,
            own_film=whole.own_film[rows],
            film_of_clip=tuple(whole.film_of_clip[i] for i in rows),
            starts=whole.starts[rows],
        )

        def measure(part: np.ndarray) -> np.ndarray:
            own, clips = table.own_film[part], rows[part]
            figures = np.empty((len(MODELS), len(self._types), len(FIELDS)))
            for m, model in enumerate(MODELS):
                for t, name in enumerate(self._types):
                    scores = saved.scores[model][name][clips]
                    metrics = type_metrics(scores, own, saved.thresholds[model])
                    figures[m, t] = [metrics[field] for field in FIELDS]
            return figures

        # Axes: model, type, metric; the draws have the resample first.
        self._point = measure(np.arange(len(rows)))
        self._draws = None
        if with_intervals:
            rng = np.random.default_rng(design.seed)
            blocks = design.evidence["block_seconds"]
            self._draws = np.array(
                [
                    measure(resampled_rows(table, blocks, rng))
                    for _ in range(design.evidence["bootstrap_resamples"])
                ]
            )

    def metrics(self, model: str, groups: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        """Return one model's figures per group of types and per type."""
        m = MODELS.index(model)

        def figures(types: Sequence[str]) -> dict[str, Any]:
            chosen = [self._types.index(t) for t in types]
            return {
                name: self._entry(lambda x, f=f: x[..., m, chosen, f].mean(axis=-1))
                for f, name in enumerate(FIELDS)
            }

        return self._per_group_and_type(figures, groups)

    def gain(self, first: str, second: str, types: Sequence[str]) -> dict[str, Any]:
        """Return how much higher the mean average precision of first is."""
        a, b = MODELS.index(first), MODELS.index(second)
        chosen = [self._types.index(t) for t in types]
        f = FIELDS.index("average_precision")
        return self._entry(
            lambda x: x[..., a, chosen, f].mean(axis=-1) - x[..., b, chosen, f].mean(axis=-1)
        )

    def gains(self, first: str, second: str, groups: Mapping[str, Sequence[str]]) -> dict[str, Any]:
        """Return the gain per group of types and per type."""
        return self._per_group_and_type(lambda types: self.gain(first, second, types), groups)

    def _per_group_and_type(self, figures: Any, groups: Mapping[str, Sequence[str]]) -> Any:
        return {
            "groups": {name: figures(types) for name, types in groups.items()},
            "per_type": {t: figures([t]) for t in self._types},
        }

    def _entry(self, figure: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {"value": float(figure(self._point))}
        if self._draws is not None:
            low, high = np.quantile(figure(self._draws), [self._tail, 1 - self._tail])
            entry["interval"] = [float(low), float(high)]
        return entry


def print_report(report: Mapping[str, Any], decimals: int) -> None:
    """Print the verdict first, then the gains and the tables of every model."""

    def signed(entry: Mapping[str, Any]) -> str:
        text = f"{entry['value']:+.{decimals}f}"
        if "interval" in entry:
            low, high = entry["interval"]
            text += f"  [{low:+.{decimals}f}, {high:+.{decimals}f}]"
        return text

    verdict = report["verdict"]
    print(f"\n{report['clips']} test clips")
    print(f"VERDICT: {verdict['result']}")
    print(f"gain of the fine-tuned over the frozen network: {signed(verdict[DECIDING])}")
    for name, gain in report["gains"].items():
        print(f"\ngain in mean average precision, {name.replace('_', ' ')}")
        for label, entry in {**gain["groups"], **gain["per_type"]}.items():
            print(f"  {label:22}{signed(entry)}")
        for film, part in gain["per_film"].items():
            for group, entry in part["groups"].items():
                print(f"  {film + ', ' + group:32}{signed(entry)}")

    for model, result in report["models"].items():
        print(
            f"\n{model.replace('_', ' ')}: threshold {result['threshold']:.4f}, "
            f"search {result['search_ms_per_clip']:.1f} ms"
        )
        print(f"  {'':32}{'AP':>8}{'ROC-AUC':>9}{'P@1':>8}{'found':>8}{'alarms':>8}")

        def line(label: str, entry: Mapping[str, Any]) -> None:
            v = [entry[f]["value"] if isinstance(entry[f], dict) else entry[f] for f in FIELDS]
            print(f"  {label:32}{v[0]:8.4f}{v[1]:9.4f}{v[2]:8.3f}{v[3]:8.3f}{v[4]:8.3f}")

        line("undistorted (ref.)", result["undistorted"])
        for label, entry in {**result["per_type"], **result["groups"]}.items():
            line(label, entry)
        for film, part in result["per_film"].items():
            for group, entry in part["groups"].items():
                line(f"{film} ({part['clips']}), {group}", entry)
        for group, entry in result["groups"].items():
            for field in ("average_precision", "copies_found", "false_alarms"):
                low, high = entry[field]["interval"]
                print(f"  {group}, {field.replace('_', ' ')}: interval {low:.4f} to {high:.4f}")

    moments = report["right_moment"]
    print(f"\nright moment within {moments['tolerance_s']} s (extra check)")
    for model in (m for m in MODELS if m in moments):
        entry = moments[model]
        print(f"  {model.replace('_', ' ')}")
        for name, value in entry["all"].items():
            if name != "mean":
                print(f"    {name:22}{value['value']:.3f}")
        for group, values in entry.items():
            low, high = values["mean"]["interval"]
            print(
                f"    {'mean, ' + group:22}{values['mean']['value']:.3f}  [{low:.3f}, {high:.3f}]"
            )
