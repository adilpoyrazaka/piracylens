"""Fine-tuned networks of the copy detection study, scored on the validation clips.

The trained candidates are scored exactly like the frozen networks, with and
without PCA, and one is chosen by the rule of the design file: the simplest
candidate that is not clearly worse than the best, without PCA. Gains over the
perceptual hash and the frozen networks are reported beside it and change
nothing. Only validation clips are read.

Usage (from the repo root):
    python -m piracylens.detect.fine_tuned --dry-run
    python -m piracylens.detect.fine_tuned
    python -m piracylens.detect.fine_tuned --repeats
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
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
    Network,
    NetworkError,
    check_versions,
    embed,
    fit_pca,
    prepare,
    prepare_colours,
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

MODELS = Path("data/interim/detection_models")
OUT_DIR = Path("data/interim/detection")
NAME = "fine_tuned_validation"
REPEATS_NAME = "fine_tuned_repeats_validation"
WORKERS = 8

Candidate = tuple[str, int]


def model_name(backbone: str, blocks: int, repeat: int) -> str:
    """Return the file name the training gives a network, without its suffix."""
    return f"{backbone.lower()}_{blocks}_unfrozen_repeat_{repeat}"


def candidates(design: Any) -> list[Candidate]:
    """Return the candidates from the simplest up: fewer blocks, then the backbone order."""
    return [(b, n) for n in design.models["unfrozen_blocks"] for b in design.models["backbones"]]


def load_trained_model(backbone: str, blocks: int, repeat: int, design: Any) -> Any:
    """Return a trained Keras model after checking it is the file its training recorded."""
    name = model_name(backbone, blocks, repeat)
    path, record_path = MODELS / f"{name}.keras", MODELS / f"{name}.json"
    if not path.exists() or not record_path.exists():
        raise NetworkError(f"{path} or its record is missing; train it first")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != record["sha256"]:
        raise NetworkError(f"{path.name} has the hash {found[:12]}, its record {record['sha256']}")
    if record["design_sha256"] != hashlib.sha256(Path(DESIGN).read_bytes()).hexdigest():
        raise NetworkError(f"{name} was trained under another design file")
    if (record["backbone"], record["unfrozen_blocks"], record["repeat"]) != (
        backbone,
        blocks,
        repeat,
    ):
        raise NetworkError(f"the record of {name} describes another network")
    check_versions(design.models["networks"])
    import keras

    return keras.saving.load_model(path, compile=False)


def load_trained(backbone: str, blocks: int, repeat: int, design: Any) -> Network:
    """Return the function that applies a trained network to prepared pictures."""
    model = load_trained_model(backbone, blocks, repeat, design)

    def apply(pictures: np.ndarray) -> np.ndarray:
        return model.predict_on_batch(prepare_colours(backbone, pictures))

    return apply


def choose(
    order: Sequence[Candidate],
    average_precision: Mapping[Candidate, float],
    gain: Callable[[Candidate, Candidate], Mapping[str, Any]],
) -> tuple[Candidate, dict[str, Any]]:
    """Return the simplest candidate that is not clearly worse than the best.

    Clearly worse means that the whole interval of the best one's gain over it lies
    above zero. A tie for the best goes to the simpler candidate.
    """
    best = max(order, key=lambda c: average_precision[c])
    steps: dict[str, Any] = {}
    for candidate in order:
        if candidate == best:
            steps[model_name(*candidate, 0)] = {"best": True}
            return candidate, {"best": model_name(*best, 0), "steps": steps}
        interval = gain(best, candidate)
        worse = interval["interval"][0] > 0
        steps[model_name(*candidate, 0)] = {"best_gain": interval, "clearly_worse": worse}
        if not worse:
            return candidate, {"best": model_name(*best, 0), "steps": steps}
    raise AssertionError("the best candidate is always reached")


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Score the fine-tuned networks on validation.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="check and time, print no score")
    group.add_argument("--repeats", action="store_true", help="score the chosen one's repeats")
    args = parser.parse_args(argv)

    design = load_design(DESIGN, load_films(FILMS).films)
    design.require("training")
    rules = design.models["networks"]
    size = rules["input_size"]
    types = list(design.distortions["training"])
    versions = (UNDISTORTED, *types)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    try:
        if args.repeats:
            chosen = _chosen(design)
            runs = [
                (*chosen, r) for r in range(1, design.models["training"]["repeats_of_chosen"] + 1)
            ]
        else:
            runs = [(*c, 0) for c in candidates(design)]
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

        def prepared_clip(item: tuple[str, Mapping[str, Any]]) -> dict[str, np.ndarray]:
            return {
                name: np.array([prepare(image, size) for image in images])
                for name, images in clip_versions(*item, types, design, FRAMES)
            }

        networks = {run: load_trained(*run, design) for run in runs}
        print(f"{len(networks)} trained networks match their records and the design file")
        if args.dry_run:
            total = len(paths) + sum(len(c["seconds"]) for _, c in clips) * len(versions)
            return _dry_run(networks, prepared_clip(clips[0]), total)

        others = {
            "perceptual hash": load_scores(OUT_DIR / "phash_validation.npz", types, table),
            **{
                backbone: load_scores(
                    OUT_DIR / f"frozen_{backbone.lower()}_without_pca_validation.npz",
                    types,
                    table,
                )
                for backbone in design.models["backbones"]
            },
        }
        frozen = json.loads((OUT_DIR / "frozen_cnn_validation.json").read_text("utf-8"))
        frozen_network = frozen["frozen_network"]

        with ThreadPoolExecutor(WORKERS) as pool:
            catalogue = np.array(
                list(pool.map(lambda item: prepare(read_image(item[2]), size), paths))
            )
            prepared = list(pool.map(prepared_clip, clips))
        lengths = [len(clip[name]) for clip in prepared for name in versions]
        pictures = np.concatenate([clip[name] for clip in prepared for name in versions])
        ends = np.cumsum(lengths)
        del prepared
        print(f"pictures prepared: {time.perf_counter() - begin:.0f} s", flush=True)

        def gain(first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]) -> Any:
            return gain_interval(first, second, table, design.evidence, design.seed)

        scored: dict[tuple[str, int, int], dict[str, np.ndarray]] = {}
        entries: dict[str, Any] = {}
        for run, network in networks.items():
            name = model_name(*run)
            started = time.perf_counter()
            vectors = {"catalogue": embed(network, catalogue), "clips": embed(network, pictures)}
            seconds = time.perf_counter() - started
            per_picture_ms = seconds / (len(catalogue) + len(pictures)) * 1000
            print(f"\n{name}: {per_picture_ms:.1f} ms per picture, {seconds:.0f} s", flush=True)
            pca = fit_pca(vectors["catalogue"][in_training], rules)
            short = {part: shorten(pca, v) for part, v in vectors.items()}
            entry: dict[str, Any] = {
                "ms_per_picture": per_picture_ms,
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
                scores = {version: grid[:, i] for i, version in enumerate(versions)}
                result = summarize(
                    f"fine-tuned {name}, {label}", scores, table, per_clip_ms, design
                )
                if label == "without_pca":
                    typed = {t: scores[t] for t in types}
                    scored[run] = typed
                    gains = result["gains"] = {
                        "over_perceptual_hash": gain(typed, others["perceptual hash"]),
                        "over_frozen_network": gain(typed, others[frozen_network]),
                        "over_own_frozen_backbone": gain(typed, others[run[0]]),
                    }
                    moments = MomentCheck(clips, film_of_frame, second_of_frame, table, design)
                    for row, (n, end) in enumerate(zip(lengths, ends, strict=True)):
                        clip, version = divmod(row, len(versions))
                        similarity = part["clips"][end - n : end] @ part["catalogue"].T
                        moments.add(versions[version], clip, similarity)
                    result["right_moment"] = moments.result()
                stem = f"fine_tuned_{name}_{label}_validation"
                save_scores(OUT_DIR / f"{stem}.npz", scores, table)
                save_json(OUT_DIR / f"{stem}.json", result)
                entry[label] = {
                    "average_precision": result["per_type"]["mean"]["average_precision"],
                    "file": f"{stem}.json",
                }
                print(f"\n{name} {label.replace('_', ' ')}")
                print_result(result)
                for what, g in result.get("gains", {}).items():
                    low, high = g["interval"]
                    print(
                        f"gain {what.replace('_', ' ')}: {g['value']:+.3f}, "
                        f"interval {low:+.3f} to {high:+.3f}"
                    )
                if "right_moment" in result:
                    print_moments(result["right_moment"])
            entry["gains"] = gains
            entries[name] = entry
    except (EvaluationError, NetworkError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1

    summary: dict[str, Any] = {"set": "validation", "frozen_network": frozen_network}
    if args.repeats:
        summary["chosen"] = model_name(*runs[0][:2], 0)
        summary["repeats"] = entries
        save_json(OUT_DIR / f"{REPEATS_NAME}.json", summary)
        print(f"\nwritten {OUT_DIR / REPEATS_NAME}.json")
        return 0

    order = candidates(design)
    chosen, steps = choose(
        order,
        {c: entries[model_name(*c, 0)]["without_pca"]["average_precision"] for c in order},
        lambda best, other: gain(scored[(*best, 0)], scored[(*other, 0)]),
    )
    summary.update(candidates=entries, choice=steps, chosen=model_name(*chosen, 0))
    save_json(OUT_DIR / f"{NAME}.json", summary)
    print(f"\nbest without PCA: {steps['best']}")
    for name, step in steps["steps"].items():
        if "best_gain" in step:
            low, high = step["best_gain"]["interval"]
            verdict = "clearly worse" if step["clearly_worse"] else "not clearly worse"
            print(f"{name}: best one's gain interval {low:+.3f} to {high:+.3f}, {verdict}")
    print(f"chosen: {summary['chosen']}")
    print(f"written {OUT_DIR / NAME}.json, {time.perf_counter() - begin:.0f} s in total")
    return 0


def _chosen(design: Any) -> Candidate:
    path = OUT_DIR / f"{NAME}.json"
    if not path.exists():
        raise EvaluationError(f"{path} is missing; score the candidates first")
    chosen = json.loads(path.read_text(encoding="utf-8"))["chosen"]
    for candidate in candidates(design):
        if model_name(*candidate, 0) == chosen:
            return candidate
    raise EvaluationError(f"{chosen} is not a candidate of the design file")


def _dry_run(networks: Mapping[Any, Network], clip: Mapping[str, np.ndarray], total: int) -> int:
    pictures = np.concatenate(list(clip.values()))
    for run, network in networks.items():
        embed(network, pictures[:8])
        started = time.perf_counter()
        embed(network, pictures)
        each = (time.perf_counter() - started) / len(pictures)
        print(
            f"{model_name(*run)}: {each * 1000:.1f} ms per picture, about "
            f"{each * total / 60:.0f} min for about {total:,} pictures"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
