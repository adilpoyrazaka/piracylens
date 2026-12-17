"""Scoring of copy detection, shared by every model.

A model turns pictures into similarities between a clip's frames and the
catalogue's frames. Everything after that happens here, in the same way for each
model: clip scores, the threshold, the metrics and their intervals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

METRICS = ("average_precision", "roc_auc", "precision_at_1", "copies_found")


@dataclass(frozen=True)
class ClipTable:
    """The clips behind a score table, one entry per row."""

    film_ids: tuple[str, ...]
    own_film: np.ndarray
    film_of_clip: tuple[str, ...]
    starts: np.ndarray

    @classmethod
    def build(cls, film_ids: Sequence[str], clips: Sequence[tuple[str, int]]) -> ClipTable:
        """Build the table from (film, first second) pairs; film_ids are the columns."""
        position = {film_id: i for i, film_id in enumerate(film_ids)}
        return cls(
            film_ids=tuple(film_ids),
            own_film=np.array([position[film_id] for film_id, _ in clips]),
            film_of_clip=tuple(film_id for film_id, _ in clips),
            starts=np.array([start for _, start in clips]),
        )


def film_scores(similarity: np.ndarray, film_of_frame: np.ndarray, films: int) -> np.ndarray:
    """Return a clip's score for each film.

    similarity has one row per clip frame and one column per catalogue frame. The
    score is the mean over the clip's frames of the best similarity within a film.
    """
    return np.array([similarity[:, film_of_frame == i].max(axis=1).mean() for i in range(films)])


def right_moment_share(
    similarity: np.ndarray, seconds: np.ndarray, taken_at: np.ndarray, tolerance_s: float
) -> float:
    """Return how often a clip's frames find their own moment in their own film.

    similarity has one row per clip frame and one column per catalogue frame of the
    clip's own film; seconds are the instants of the columns, taken_at those of the
    rows. If several columns are equally similar, their share of right ones counts.
    """
    best = similarity == similarity.max(axis=1, keepdims=True)
    right = np.abs(seconds[None, :] - taken_at[:, None]) <= tolerance_s
    return float(((best & right).sum(axis=1) / best.sum(axis=1)).mean())


def copy_and_other_scores(scores: np.ndarray, own_film: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return each clip's score with its own film in the catalogue and without it."""
    without = scores.copy()
    without[np.arange(len(scores)), own_film] = -np.inf
    return scores.max(axis=1), without.max(axis=1)


def false_alarm_threshold(non_copies: np.ndarray, rate: float) -> float:
    """Return the lowest threshold that flags at most this share of the non-copies.

    A clip is flagged when its score reaches the threshold.
    """
    allowed = int(rate * non_copies.size + 1e-9)
    highest_unflagged = np.sort(non_copies, axis=None)[::-1][allowed]
    return float(np.nextafter(highest_unflagged, np.inf))


def type_metrics(scores: np.ndarray, own_film: np.ndarray, threshold: float) -> dict[str, float]:
    """Return the metrics of one distortion type from its clip by film scores."""
    copies, others = copy_and_other_scores(scores, own_film)
    labels = np.repeat([1, 0], len(scores))
    both = np.concatenate([copies, others])
    return {
        "average_precision": float(average_precision_score(labels, both)),
        "roc_auc": float(roc_auc_score(labels, both)),
        "precision_at_1": float((scores.argmax(axis=1) == own_film).mean()),
        "copies_found": float((copies >= threshold).mean()),
        "false_alarms": float((others >= threshold).mean()),
    }


def all_metrics(
    scores: Mapping[str, np.ndarray], own_film: np.ndarray, threshold: float
) -> dict[str, dict[str, float]]:
    """Return the metrics per type and their mean, every type weighing the same."""
    result = {name: type_metrics(s, own_film, threshold) for name, s in scores.items()}
    fields = next(iter(result.values()))
    result["mean"] = {f: float(np.mean([r[f] for r in result.values()])) for f in fields}
    return result


def resampled_rows(table: ClipTable, block_seconds: int, rng: np.random.Generator) -> np.ndarray:
    """Draw whole blocks of time with replacement within each film; return their rows."""
    rows: list[np.ndarray] = []
    films = np.array(table.film_of_clip)
    blocks = table.starts // block_seconds
    for film_id in sorted(set(table.film_of_clip)):
        in_film = films == film_id
        names = np.unique(blocks[in_film])
        for block in rng.choice(names, size=len(names)):
            rows.append(np.flatnonzero(in_film & (blocks == block)))
    return np.concatenate(rows)


def intervals(
    scores: Mapping[str, np.ndarray],
    table: ClipTable,
    threshold: float,
    evidence: Mapping[str, Any],
    seed: int,
) -> dict[str, dict[str, list[float]]]:
    """Return percentile intervals of every metric, with the threshold held fixed."""
    rng = np.random.default_rng(seed)
    draws: dict[tuple[str, str], list[float]] = {}
    for _ in range(evidence["bootstrap_resamples"]):
        rows = resampled_rows(table, evidence["block_seconds"], rng)
        part = {name: s[rows] for name, s in scores.items()}
        for name, metrics in all_metrics(part, table.own_film[rows], threshold).items():
            for field in METRICS:
                draws.setdefault((name, field), []).append(metrics[field])
    tail = (1 - evidence["confidence"]) / 2
    result: dict[str, dict[str, list[float]]] = {}
    for (name, field), values in draws.items():
        low, high = np.quantile(values, [tail, 1 - tail])
        result.setdefault(name, {})[field] = [float(low), float(high)]
    return result


def gain_interval(
    first: Mapping[str, np.ndarray],
    second: Mapping[str, np.ndarray],
    table: ClipTable,
    evidence: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Return how much higher the mean average precision of first is, with its interval.

    Both models are scored on the same resampled clips, the ones of intervals().
    """

    def gain(rows: np.ndarray) -> float:
        own = table.own_film[rows]
        means = [
            all_metrics({n: s[rows] for n, s in scores.items()}, own, 0.0)["mean"]
            for scores in (first, second)
        ]
        return means[0]["average_precision"] - means[1]["average_precision"]

    if set(first) != set(second):
        raise ValueError("the two models were scored on different distortion types")
    rng = np.random.default_rng(seed)
    draws = [
        gain(resampled_rows(table, evidence["block_seconds"], rng))
        for _ in range(evidence["bootstrap_resamples"])
    ]
    tail = (1 - evidence["confidence"]) / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return {"value": gain(np.arange(len(table.starts))), "interval": [float(low), float(high)]}


def moment_report(
    shares: Mapping[str, np.ndarray],
    reference: np.ndarray,
    table: ClipTable,
    evidence: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Return the share of right moments per type, on average and for undistorted clips.

    shares holds one value per clip for each type. The intervals use the same
    resampled clips as intervals().
    """
    values = {**shares, "mean": np.mean(list(shares.values()), axis=0), "undistorted": reference}
    rng = np.random.default_rng(seed)
    draws = [
        resampled_rows(table, evidence["block_seconds"], rng)
        for _ in range(evidence["bootstrap_resamples"])
    ]
    tail = (1 - evidence["confidence"]) / 2
    films = np.array(table.film_of_clip)
    result: dict[str, Any] = {}
    for name, v in values.items():
        low, high = np.quantile([v[rows].mean() for rows in draws], [tail, 1 - tail])
        result[name] = {
            "value": float(v.mean()),
            "interval": [float(low), float(high)],
            "per_film": {f: float(v[films == f].mean()) for f in sorted(set(table.film_of_clip))},
        }
    return result


def report(
    scores: Mapping[str, np.ndarray],
    reference: np.ndarray,
    table: ClipTable,
    threshold: float,
    evidence: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Return every figure of one model: per type, per film and for undistorted clips."""
    films = np.array(table.film_of_clip)
    per_film = {}
    for film_id in sorted(set(table.film_of_clip)):
        rows = np.flatnonzero(films == film_id)
        part = {name: s[rows] for name, s in scores.items()}
        per_film[film_id] = {
            "clips": len(rows),
            **all_metrics(part, table.own_film[rows], threshold),
        }
    return {
        "clips": len(films),
        "threshold": threshold,
        "per_type": all_metrics(scores, table.own_film, threshold),
        "intervals": intervals(scores, table, threshold, evidence, seed),
        "per_film": per_film,
        "undistorted": type_metrics(reference, table.own_film, threshold),
    }
