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
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.evaluate import ClipTable, film_scores
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DESIGN, load_design
from piracylens.detect.validation import (
    UNDISTORTED,
    EvaluationError,
    MomentCheck,
    clip_versions,
    load_index,
    print_moments,
    print_result,
    read_image,
    save_json,
    save_scores,
    summarize,
)

OUT_DIR = Path("data/interim/detection")
NAME = "phash_validation"
WORKERS = 8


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
            (i, second, catalogue_path(FRAMES, film_id, second))
            for i, film_id in enumerate(film_ids)
            for second in films[film_id]["catalogue"]
        ]
        with ThreadPoolExecutor(WORKERS) as pool:
            catalogue = np.array(
                list(pool.map(lambda item: perceptual_hash(read_image(item[2]), **sizes), paths))
            )
            print(f"catalogue hashed: {time.perf_counter() - begin:.0f} s", flush=True)
            hashed = list(pool.map(hash_clip, clips))
        print(f"clips distorted and hashed: {time.perf_counter() - begin:.0f} s", flush=True)

        film_of_frame = np.array([i for i, _, _ in paths])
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

        table = ClipTable.build(film_ids, [(film_id, clip["start"]) for film_id, clip in clips])
        second_of_frame = np.array([second for _, second, _ in paths])
        moments = MomentCheck(clips, film_of_frame, second_of_frame, table, design)
        for name in scores:
            for i, h in enumerate(hashed):
                moments.add(name, i, equal_bits(h[name], catalogue))
        moment_result = moments.result()
    except (EvaluationError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1

    result = summarize("phash", scores, table, per_clip_ms, design)
    result["right_moment"] = moment_result
    save_scores(OUT_DIR / f"{NAME}.npz", scores, table)
    save_json(OUT_DIR / f"{NAME}.json", result)
    print_result(result)
    print_moments(moment_result)
    print(f"written {OUT_DIR / NAME}.json and .npz, {time.perf_counter() - begin:.0f} s in total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
