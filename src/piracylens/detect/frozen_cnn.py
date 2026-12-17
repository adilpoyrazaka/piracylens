"""Frozen network baseline of the copy detection study, on the validation clips.

Both backbones of the design are scored with their ImageNet weights, without any
training, with and without PCA. The better one without PCA is the frozen network
that the fine-tuned one is later compared with. Only validation clips are read.

Usage (from the repo root):
    python -m piracylens.detect.frozen_cnn --dry-run
    python -m piracylens.detect.frozen_cnn
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.evaluate import ClipTable, film_scores, gain_interval
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path
from piracylens.detect.films import load_films
from piracylens.detect.networks import (
    BATCH,
    NetworkError,
    embed,
    fit_pca,
    load_frozen,
    prepare,
    shorten,
)
from piracylens.detect.preregistration import DESIGN, load_design
from piracylens.detect.validation import (
    UNDISTORTED,
    EvaluationError,
    MomentCheck,
    clip_versions,
    load_index,
    load_scores,
    print_moments,
    print_result,
    read_image,
    save_json,
    save_scores,
    summarize,
)

OUT_DIR = Path("data/interim/detection")
NAME = "frozen_cnn_validation"
PHASH = "phash_validation.npz"
WORKERS = 8


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Evaluate the frozen networks on validation.")
    parser.add_argument("--dry-run", action="store_true", help="time one clip, print no score")
    args = parser.parse_args(argv)

    design = load_design(DESIGN, load_films(FILMS).films)
    design.require("frozen_cnn")
    rules = design.models["networks"]
    size = rules["input_size"]
    types = list(design.distortions["training"])
    versions = (UNDISTORTED, *types)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    try:
        films = load_index(FRAMES, design, load_manifest(MANIFEST))
        film_ids = sorted(films)
        clips = [(f, clip) for f in design.split.validation for clip in films[f]["clips"]]
        table = ClipTable.build(film_ids, [(film_id, clip["start"]) for film_id, clip in clips])
        paths = [
            (film_id, second, catalogue_path(FRAMES, film_id, second))
            for film_id in film_ids
            for second in films[film_id]["catalogue"]
        ]
        film_of_frame = np.array([film_ids.index(film_id) for film_id, _, _ in paths])
        second_of_frame = np.array([second for _, second, _ in paths])
        in_training = np.array([film_id in design.split.train for film_id, _, _ in paths])
        clip_frames = sum(len(clip["seconds"]) for _, clip in clips) * len(versions)
        print(
            f"{len(clips)} validation clips in {len(versions)} versions, {clip_frames:,} pictures; "
            f"catalogue of {len(paths):,} frames, {int(in_training.sum()):,} of them for PCA"
        )

        def prepared_clip(item: tuple[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
            return {
                name: np.array([prepare(image, size) for image in images])
                for name, images in clip_versions(*item, types, design, FRAMES)
            }

        if args.dry_run:
            return _dry_run(design, prepared_clip, clips, len(paths) + clip_frames)

        phash = load_scores(OUT_DIR / PHASH, types, table)
        with ThreadPoolExecutor(WORKERS) as pool:
            catalogue = np.array(
                list(pool.map(lambda item: prepare(read_image(item[2]), size), paths))
            )
            prepared = list(pool.map(prepared_clip, clips))
        print(f"pictures prepared: {time.perf_counter() - begin:.0f} s", flush=True)

        # Clips one after another, and each clip's versions in the same order.
        lengths = [len(clip[name]) for clip in prepared for name in versions]
        pictures = np.concatenate([clip[name] for clip in prepared for name in versions])
        ends = np.cumsum(lengths)
        del prepared

        summary: dict[str, Any] = {"set": "validation", "versions": rules["versions"]}
        summary["networks"] = {}
        for backbone in design.models["backbones"]:
            network = load_frozen(backbone, rules)
            started = time.perf_counter()
            vectors = {"catalogue": embed(network, catalogue), "clips": embed(network, pictures)}
            seconds = time.perf_counter() - started
            per_picture_ms = seconds / (len(catalogue) + len(pictures)) * 1000
            print(f"\n{backbone}: {per_picture_ms:.1f} ms per picture, {seconds:.0f} s", flush=True)
            pca = fit_pca(vectors["catalogue"][in_training], rules)
            short = {name: shorten(pca, v) for name, v in vectors.items()}
            entry = {
                "ms_per_picture": per_picture_ms,
                "vector_size": int(vectors["catalogue"].shape[1]),
                "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
            }
            for label, part in (("without_pca", vectors), ("with_pca", short)):
                searching = time.perf_counter()
                rows = [
                    film_scores(
                        part["clips"][end - n : end] @ part["catalogue"].T,
                        film_of_frame,
                        len(film_ids),
                    )
                    for n, end in zip(lengths, ends, strict=True)
                ]
                per_clip_ms = (time.perf_counter() - searching) / len(rows) * 1000
                grid = np.array(rows).reshape(len(clips), len(versions), len(film_ids))
                scores = {name: grid[:, i] for i, name in enumerate(versions)}
                result = summarize(
                    f"frozen {backbone}, {label}", scores, table, per_clip_ms, design
                )
                result["gain_over_phash"] = gain_interval(
                    {name: scores[name] for name in types},
                    phash,
                    table,
                    design.evidence,
                    design.seed,
                )
                if label == "without_pca":
                    moments = MomentCheck(clips, film_of_frame, second_of_frame, table, design)
                    for row, (n, end) in enumerate(zip(lengths, ends, strict=True)):
                        clip, version = divmod(row, len(versions))
                        similarity = part["clips"][end - n : end] @ part["catalogue"].T
                        moments.add(versions[version], clip, similarity)
                    result["right_moment"] = moments.result()
                stem = f"frozen_{backbone.lower()}_{label}_validation"
                save_scores(OUT_DIR / f"{stem}.npz", scores, table)
                save_json(OUT_DIR / f"{stem}.json", result)
                entry[label] = {
                    "average_precision": result["per_type"]["mean"]["average_precision"],
                    "file": f"{stem}.json",
                }
                print(f"\n{backbone} {label.replace('_', ' ')}")
                print_result(result)
                low, high = result["gain_over_phash"]["interval"]
                print(
                    f"mean average precision above the perceptual hash by "
                    f"{result['gain_over_phash']['value']:+.3f}: interval {low:+.3f} to {high:+.3f}"
                )
                if "right_moment" in result:
                    print_moments(result["right_moment"])
            print(
                f"PCA keeps {entry['pca_explained_variance']:.1%} of the variance of the "
                f"training frames in {rules['pca_components']} of {entry['vector_size']:,} numbers"
            )
            summary["networks"][backbone] = entry
    except (EvaluationError, NetworkError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1

    # The first backbone wins a tie.
    summary["frozen_network"] = max(
        design.models["backbones"],
        key=lambda name: summary["networks"][name]["without_pca"]["average_precision"],
    )
    save_json(OUT_DIR / f"{NAME}.json", summary)
    print(f"\nfrozen network for every later comparison: {summary['frozen_network']}")
    print(f"written {OUT_DIR / NAME}.json, {time.perf_counter() - begin:.0f} s in total")
    return 0


def _dry_run(design: Any, prepared_clip: Any, clips: list[Any], total: int) -> int:
    started = time.perf_counter()
    pictures = np.concatenate(list(prepared_clip(clips[0]).values()))
    print(f"one clip prepared in all versions: {time.perf_counter() - started:.1f} s")
    batch = np.resize(pictures, (BATCH, *pictures.shape[1:]))
    for backbone in design.models["backbones"]:
        network = load_frozen(backbone, design.models["networks"])
        embed(network, batch)
        started = time.perf_counter()
        vectors = np.concatenate([embed(network, batch) for _ in range(3)])
        each = (time.perf_counter() - started) / len(vectors)
        print(
            f"{backbone}: weights match the design, {vectors.shape[1]:,} numbers per picture, "
            f"{each * 1000:.1f} ms each, about {each * total:.0f} s for {total:,} pictures"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
