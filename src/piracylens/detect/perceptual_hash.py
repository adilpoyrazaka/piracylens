"""Perceptual hash baseline of the copy detection study, on the validation clips.

Each picture becomes 64 bits; the similarity of two pictures is their share of
equal bits. Clips are distorted on the fly and scored against the catalogue of
all films. Only validation clips are read.

Usage (from the repo root):
    python -m piracylens.detect.perceptual_hash --dry-run
    python -m piracylens.detect.perceptual_hash
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.distort import distort, draw_params
from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.evaluate import (
    ClipTable,
    copy_and_other_scores,
    false_alarm_threshold,
    film_scores,
    report,
)
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DESIGN, Design, load_design

OUT_DIR = Path("data/interim/detection")
NAME = "phash_validation"
UNDISTORTED = "undistorted"
WORKERS = 8


class EvaluationError(RuntimeError):
    """Raised when the extracted frames do not belong to the design."""


def perceptual_hash(image: np.ndarray, input_size: int, hash_size: int) -> np.ndarray:
    """Return the picture's bits as a flat array of True and False."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (input_size, input_size), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:hash_size, :hash_size]
    return (low > np.median(low)).ravel()


def equal_bits(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the share of equal bits for every row of first with every row of second."""
    a, b = first.astype(np.float32) * 2 - 1, second.astype(np.float32) * 2 - 1
    return (a @ b.T + a.shape[1]) / (2 * a.shape[1])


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


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Evaluate the perceptual hash on validation.")
    parser.add_argument("--dry-run", action="store_true", help="time one clip, print no score")
    args = parser.parse_args(argv)

    design = load_design(DESIGN, load_films(FILMS).films)
    design.require("perceptual_hash")
    sizes = design.models["perceptual_hash"]
    types = list(design.distortions["training"])
    cv2.setNumThreads(1)
    try:
        films = load_index(FRAMES, design, load_manifest(MANIFEST))
        film_ids = sorted(films)
        clips = [(f, clip) for f in design.split.validation for clip in films[f]["clips"]]

        def hashes(images: Sequence[np.ndarray]) -> np.ndarray:
            return np.array([perceptual_hash(image, **sizes) for image in images])

        def hash_clip(item: tuple[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
            versions = clip_versions(*item, types, design, FRAMES)
            return {name: hashes(images) for name, images in versions}

        frames = sum(len(clip["seconds"]) for _, clip in clips)
        print(
            f"{len(clips)} validation clips, {frames} frames, {len(types)} types; catalogue of "
            f"{sum(len(f['catalogue']) for f in films.values()):,} frames from {len(films)} films"
        )
        if args.dry_run:
            begin = time.perf_counter()
            hash_clip(clips[0])
            print(f"one clip with all its versions: {time.perf_counter() - begin:.1f} s")
            return 0

        begin = time.perf_counter()
        paths = [
            (i, catalogue_path(FRAMES, film_id, second))
            for i, film_id in enumerate(film_ids)
            for second in films[film_id]["catalogue"]
        ]
        with ThreadPoolExecutor(WORKERS) as pool:
            catalogue = np.array(
                list(pool.map(lambda item: perceptual_hash(read_image(item[1]), **sizes), paths))
            )
            print(f"catalogue hashed: {time.perf_counter() - begin:.0f} s", flush=True)
            hashed = list(pool.map(hash_clip, clips))
        print(f"clips distorted and hashed: {time.perf_counter() - begin:.0f} s", flush=True)

        film_of_frame = np.array([i for i, _ in paths])
        searching = time.perf_counter()
        scores = {
            name: np.array(
                [
                    film_scores(equal_bits(h[name], catalogue), film_of_frame, len(film_ids))
                    for h in hashed
                ]
            )
            for name in (UNDISTORTED, *types)
        }
        per_clip_ms = (time.perf_counter() - searching) / (len(clips) * len(scores)) * 1000
    except (EvaluationError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1

    reference = scores.pop(UNDISTORTED)
    table = ClipTable.build(film_ids, [(film_id, clip["start"]) for film_id, clip in clips])
    non_copies = np.concatenate(
        [copy_and_other_scores(s, table.own_film)[1] for s in scores.values()]
    )
    threshold = false_alarm_threshold(non_copies, design.metrics["false_alarm_rate"])
    result = {
        "model": "phash",
        "set": "validation",
        "non_copies": int(non_copies.size),
        "non_copies_flagged": int((non_copies >= threshold).sum()),
        "search_ms_per_clip": per_clip_ms,
        **report(scores, reference, table, threshold, design.evidence, design.seed),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temp = OUT_DIR / f"{NAME}.tmp.npz"
    np.savez_compressed(
        temp,
        film_ids=np.array(film_ids),
        film_of_clip=np.array(table.film_of_clip),
        starts=table.starts,
        **{UNDISTORTED: reference},
        **scores,
    )
    os.replace(temp, OUT_DIR / f"{NAME}.npz")
    temp_json = OUT_DIR / f"{NAME}.json.tmp"
    temp_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(temp_json, OUT_DIR / f"{NAME}.json")
    _print(result)
    print(f"written {OUT_DIR / NAME}.json and .npz, {time.perf_counter() - begin:.0f} s in total")
    return 0


def _print(result: Mapping[str, Any]) -> None:
    print(
        f"threshold {result['threshold']:.4f}: {result['non_copies_flagged']} of "
        f"{result['non_copies']} non-copies flagged; search {result['search_ms_per_clip']:.1f} ms"
    )
    header = f"{'':22}{'AP':>7}{'ROC-AUC':>9}{'P@1':>7}{'found':>7}{'alarms':>8}"
    print(header)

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


if __name__ == "__main__":
    raise SystemExit(main())
