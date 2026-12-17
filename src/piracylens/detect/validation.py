"""Steps every copy detection model shares when it is scored on the validation clips.

Reading the frames, distorting the clips, and turning clip scores into a result
file are the same for each model, so that results differ only by the model.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.distort import distort, draw_params
from piracylens.detect.evaluate import (
    ClipTable,
    copy_and_other_scores,
    false_alarm_threshold,
    moment_report,
    report,
    right_moment_share,
)
from piracylens.detect.extract_frames import clip_path
from piracylens.detect.preregistration import Design

UNDISTORTED = "undistorted"


class EvaluationError(RuntimeError):
    """Raised when the inputs of an evaluation do not belong to the design."""


def load_index(folder: Path, design: Design, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Read the frame index and make sure it was made from this design and these films."""
    path = folder / "index.json"
    if not path.exists():
        raise EvaluationError(f"{path} is missing; extract the frames first")
    index = json.loads(path.read_text(encoding="utf-8"))
    if index["seed"] != design.seed or index["sampling"] != dict(design.sampling):
        raise EvaluationError("the frames were extracted under other sampling rules")
    films = index["films"]
    if {film_id: f["sha256"] for film_id, f in films.items()} != {
        film_id: entry["sha256"] for film_id, entry in manifest.items()
    }:
        raise EvaluationError("the frames were extracted from other film files")
    return films


def read_image(path: Path) -> np.ndarray:
    """Read one stored frame."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise EvaluationError(f"{path} is missing or cannot be read")
    return image


def clip_versions(
    film_id: str, clip: Mapping[str, Any], types: Sequence[str], design: Design, folder: Path
) -> Iterator[tuple[str, list[np.ndarray]]]:
    """Yield a clip's frames undistorted, then once per type, one strength for the clip."""
    start = clip["start"]
    frames = [read_image(clip_path(folder, film_id, start, s)) for s in clip["seconds"]]
    yield UNDISTORTED, frames
    for name in types:
        params = draw_params(
            name, design.distortions["settings"][name], design.seed, film_id, start
        )
        yield name, [distort(name, frame, params) for frame in frames]


def summarize(
    model: str,
    all_scores: Mapping[str, np.ndarray],
    table: ClipTable,
    search_ms_per_clip: float,
    design: Design,
) -> dict[str, Any]:
    """Set the model's threshold and return every figure of its validation result."""
    scores = {name: s for name, s in all_scores.items() if name != UNDISTORTED}
    non_copies = np.concatenate(
        [copy_and_other_scores(s, table.own_film)[1] for s in scores.values()]
    )
    threshold = false_alarm_threshold(non_copies, design.metrics["false_alarm_rate"])
    return {
        "model": model,
        "set": "validation",
        "non_copies": int(non_copies.size),
        "non_copies_flagged": int((non_copies >= threshold).sum()),
        "search_ms_per_clip": search_ms_per_clip,
        **report(scores, all_scores[UNDISTORTED], table, threshold, design.evidence, design.seed),
    }


class MomentCheck:
    """Collects how often clip frames find their own moment in their own film."""

    def __init__(
        self,
        clips: Sequence[tuple[str, Mapping[str, Any]]],
        film_of_frame: np.ndarray,
        second_of_frame: np.ndarray,
        table: ClipTable,
        design: Design,
    ) -> None:
        self._clips, self._table, self._design = clips, table, design
        self._columns = [np.flatnonzero(film_of_frame == own) for own in table.own_film]
        self._seconds = second_of_frame
        self._shares: dict[str, np.ndarray] = {}

    def add(self, name: str, clip: int, similarity: np.ndarray) -> None:
        """Add one version of one clip, with its similarity to every catalogue frame."""
        entry, columns = self._clips[clip][1], self._columns[clip]
        values = self._shares.setdefault(name, np.full(len(self._clips), np.nan))
        values[clip] = right_moment_share(
            similarity[:, columns],
            self._seconds[columns],
            np.array(entry["seconds"]) + entry["shift_s"],
            self._design.moment_check["tolerance_s"],
        )

    def result(self) -> dict[str, Any]:
        """Return the figures of the check, per type and for undistorted clips."""
        if any(np.isnan(values).any() for values in self._shares.values()):
            raise EvaluationError("the moment check is missing clips")
        shares = {name: v for name, v in self._shares.items() if name != UNDISTORTED}
        return {
            "tolerance_s": self._design.moment_check["tolerance_s"],
            **moment_report(
                shares,
                self._shares[UNDISTORTED],
                self._table,
                self._design.evidence,
                self._design.seed,
            ),
        }


def save_json(path: Path, result: Mapping[str, Any]) -> None:
    """Write a result file, replacing an earlier one only when it is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def save_scores(path: Path, scores: Mapping[str, np.ndarray], table: ClipTable) -> None:
    """Write the clip by film scores with the clips they belong to."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temp,
        film_ids=np.array(table.film_ids),
        film_of_clip=np.array(table.film_of_clip),
        starts=table.starts,
        **scores,
    )
    os.replace(temp, path)


def load_scores(path: Path, types: Sequence[str], table: ClipTable) -> dict[str, np.ndarray]:
    """Read another model's stored scores and make sure they cover the same clips."""
    if not path.exists():
        raise EvaluationError(f"{path} is missing; run that model first")
    with np.load(path) as saved:
        if (
            tuple(saved["film_ids"].tolist()) != table.film_ids
            or tuple(saved["film_of_clip"].tolist()) != table.film_of_clip
            or not np.array_equal(saved["starts"], table.starts)
        ):
            raise EvaluationError(f"{path} holds other clips or films")
        return {name: saved[name] for name in types}


def print_result(result: Mapping[str, Any]) -> None:
    """Print the figures of one model as a table."""
    print(
        f"threshold {result['threshold']:.4f}: {result['non_copies_flagged']} of "
        f"{result['non_copies']} non-copies flagged; search {result['search_ms_per_clip']:.1f} ms"
    )
    print(f"{'':22}{'AP':>7}{'ROC-AUC':>9}{'P@1':>7}{'found':>7}{'alarms':>8}")

    def line(label: str, m: Mapping[str, float]) -> None:
        print(
            f"{label:22}{m['average_precision']:7.3f}{m['roc_auc']:9.3f}"
            f"{m['precision_at_1']:7.3f}{m['copies_found']:7.3f}{m['false_alarms']:8.3f}"
        )

    line("undistorted (ref.)", result["undistorted"])
    for name, metrics in result["per_type"].items():
        line(name, metrics)
    for field, (low, high) in result["intervals"]["mean"].items():
        print(f"mean {field}: interval {low:.3f} to {high:.3f}")
    for film_id, metrics in result["per_film"].items():
        line(f"{film_id} ({metrics['clips']})", metrics["mean"])


def print_moments(result: Mapping[str, Any]) -> None:
    """Print the moment check of one model as a table."""
    films = sorted(result["mean"]["per_film"])
    print(f"right moment within {result['tolerance_s']} s (extra check)")
    print(f"{'':22}{'share':>7}{'interval':>16}  " + "  ".join(films))
    for name in (UNDISTORTED, *(n for n in result if n not in ("tolerance_s", UNDISTORTED))):
        entry = result[name]
        low, high = entry["interval"]
        per_film = "  ".join(f"{entry['per_film'][f]:{len(f)}.3f}" for f in films)
        print(f"{name:22}{entry['value']:7.3f}{low:9.3f}-{high:.3f}  {per_film}")
