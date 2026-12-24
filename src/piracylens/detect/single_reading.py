"""The single reading of the test films of the copy detection study.

The rules are in configs/detection_test_reading.yaml, fixed before this command
was written. The command first scores the validation clips again and stops unless
the stored scores come out. Only then are test clips opened. The scores of all
models are saved together before any figure is computed; from then on only the
report can be made again, and once it exists the command refuses to run.

Usage (from the repo root):
    python -m piracylens.detect.single_reading --dry-run
    python -m piracylens.detect.single_reading
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.evaluate import (
    ClipTable,
    copy_and_other_scores,
    false_alarm_threshold,
    film_scores,
    right_moment_share,
)
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path
from piracylens.detect.films import load_films
from piracylens.detect.fine_tuned import load_trained, model_name
from piracylens.detect.networks import (
    Network,
    NetworkError,
    embed,
    fit_pca,
    load_frozen,
    prepare,
    shorten,
)
from piracylens.detect.perceptual_hash import equal_bits, perceptual_hash
from piracylens.detect.preregistration import DESIGN, Design
from piracylens.detect.reading_report import (
    FROZEN,
    HASH,
    MODELS,
    PCA,
    TUNED,
    SavedReading,
    build_report,
    print_report,
    type_groups,
)
from piracylens.detect.reading_rules import RULES, ReadingRules, load_rules
from piracylens.detect.validation import (
    UNDISTORTED,
    EvaluationError,
    clip_versions,
    load_index,
    load_scores,
    read_image,
    save_json,
)

OUT_DIR = Path("data/interim/detection")
SCORES = "test_reading_scores.npz"
REPORT = "test_reading.json"
WORKERS = 8

Clips = list[tuple[str, Mapping[str, Any]]]


@dataclass(frozen=True)
class Catalogue:
    """The catalogue's frames in the order of their rows."""

    film_ids: tuple[str, ...]
    paths: tuple[Path, ...]
    film_of_frame: np.ndarray
    second_of_frame: np.ndarray
    in_training: np.ndarray


@dataclass(frozen=True)
class Pictures:
    """Prepared pictures and hashes; for clips, clip after clip and version after version."""

    small: np.ndarray
    hashes: np.ndarray
    lengths: tuple[int, ...] = ()


class Models:
    """The five models of the reading, with the catalogue already turned into vectors."""

    def __init__(
        self,
        networks: Mapping[str, Network],
        pictures: Pictures,
        in_training: np.ndarray,
        design: Design,
    ) -> None:
        self._networks = networks
        self._catalogue = {HASH: pictures.hashes}
        self._pca = {}
        for name, network in networks.items():
            vectors = embed(network, pictures.small)
            self._pca[name] = fit_pca(vectors[in_training], design.models["networks"])
            self._catalogue[name] = vectors
            self._catalogue[name + PCA] = shorten(self._pca[name], vectors)

    def vectors(self, pictures: Pictures) -> dict[str, np.ndarray]:
        """Return what every model makes of the clips' pictures."""
        result = {HASH: pictures.hashes}
        for name, network in self._networks.items():
            result[name] = embed(network, pictures.small)
            result[name + PCA] = shorten(self._pca[name], result[name])
        return {name: result[name] for name in MODELS}

    def similarity(self, name: str, rows: np.ndarray) -> np.ndarray:
        """Return the similarity of some of the clips' pictures to every catalogue frame."""
        if name == HASH:
            return equal_bits(rows, self._catalogue[name])
        return rows @ self._catalogue[name].T


def score_clips(
    models: Models,
    vectors: Mapping[str, np.ndarray],
    lengths: Sequence[int],
    versions: Sequence[str],
    frames: Catalogue,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Return every model's clip by film scores per version, and its search time per clip."""
    ends = np.cumsum(lengths)
    scores, search_ms = {}, {}
    for name, rows in vectors.items():
        started = time.perf_counter()
        grid = np.array(
            [
                film_scores(
                    models.similarity(name, rows[end - n : end]),
                    frames.film_of_frame,
                    len(frames.film_ids),
                )
                for n, end in zip(lengths, ends, strict=True)
            ]
        )
        search_ms[name] = (time.perf_counter() - started) / len(grid) * 1000
        grid = grid.reshape(-1, len(versions), len(frames.film_ids))
        scores[name] = {version: grid[:, i] for i, version in enumerate(versions)}
    return scores, search_ms


def find_moments(
    models: Models,
    vectors: Mapping[str, np.ndarray],
    lengths: Sequence[int],
    clips: Clips,
    versions: Sequence[str],
    frames: Catalogue,
    tolerance_s: float,
) -> dict[str, dict[str, np.ndarray]]:
    """Return per clip how often its frames find their moment, for the models without PCA."""
    ends = np.cumsum(lengths)
    result = {}
    for name in (HASH, FROZEN, TUNED):
        shares = np.empty((len(clips), len(versions)))
        for row, (n, end) in enumerate(zip(lengths, ends, strict=True)):
            clip, version = divmod(row, len(versions))
            film_id, entry = clips[clip]
            own = np.flatnonzero(frames.film_of_frame == frames.film_ids.index(film_id))
            shares[clip, version] = right_moment_share(
                models.similarity(name, vectors[name][end - n : end])[:, own],
                frames.second_of_frame[own],
                np.array(entry["seconds"]) + entry["shift_s"],
                tolerance_s,
            )
        result[name] = {version: shares[:, i] for i, version in enumerate(versions)}
    return result


def largest_difference(found: Mapping[str, np.ndarray], stored: Mapping[str, np.ndarray]) -> float:
    """Return the largest difference between two sets of clip by film scores."""
    if set(found) != set(stored):
        raise EvaluationError("the stored validation scores cover other versions of the clips")
    return max(float(np.abs(found[name] - stored[name]).max()) for name in stored)


def save_reading(path: Path, saved: SavedReading, hashes: Mapping[str, str]) -> None:
    """Write everything the report needs in one file, which appears only when complete."""
    arrays = {
        f"{kind}|{model}|{version}": values
        for kind, part in (("scores", saved.scores), ("moments", saved.moments))
        for model, versions in part.items()
        for version, values in versions.items()
    }
    about = {
        "film_ids": saved.table.film_ids,
        "film_of_clip": saved.table.film_of_clip,
        "thresholds": saved.thresholds,
        "search_ms": saved.search_ms,
        **hashes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, about=json.dumps(about), starts=saved.table.starts, **arrays)
    os.replace(temp, path)


def load_reading(path: Path, design_sha256: str) -> SavedReading:
    """Read the saved scores and make sure they were made under the same design."""
    with np.load(path) as data:
        about = json.loads(str(data["about"]))
        if about["design_sha256"] != design_sha256:
            raise EvaluationError(f"{path} was made under another design file")
        parts: dict[str, dict[str, dict[str, np.ndarray]]] = {"scores": {}, "moments": {}}
        for key in data.files:
            if "|" in key:
                kind, model, version = key.split("|")
                parts[kind].setdefault(model, {})[version] = data[key]
        starts = data["starts"].tolist()
    return SavedReading(
        table=ClipTable.build(
            about["film_ids"], list(zip(about["film_of_clip"], starts, strict=True))
        ),
        thresholds=about["thresholds"],
        search_ms=about["search_ms"],
        **parts,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Read the test films once.")
    parser.add_argument(
        "--dry-run", action="store_true", help="check and time on one validation clip"
    )
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    scores_path, report_path = OUT_DIR / SCORES, OUT_DIR / REPORT
    try:
        if report_path.exists():
            raise EvaluationError(f"{report_path} exists: the test films have been read")
        rules, design = load_rules(RULES, load_films(FILMS).films)
        design.require("training")
        hashes = {"design_sha256": _sha256(DESIGN), "rules_sha256": _sha256(RULES)}
        if scores_path.exists():
            print(f"{scores_path} exists: no clip is scored, only the report is made")
            if args.dry_run:
                return 0
        else:
            if args.dry_run:
                return _dry_run(rules, design)
            saved = _read_test_films(rules, design, begin)
            save_reading(scores_path, saved, hashes)
            print(f"scores of all models saved: {scores_path}", flush=True)
        saved = load_reading(scores_path, hashes["design_sha256"])
        report = {**hashes, **build_report(saved, design, rules)}
    except (EvaluationError, NetworkError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    save_json(report_path, report)
    print_report(report, rules.decimals_of_gains)
    print(f"\nwritten {report_path}, {time.perf_counter() - begin:.0f} s in total")
    return 0


@dataclass(frozen=True)
class Reproduced:
    """What is ready once the stored validation scores have come out again."""

    films: Mapping[str, Any]
    frames: Catalogue
    networks: Mapping[str, Network]
    models: Models
    thresholds: Mapping[str, float]


def reproduce_validation(
    rules: ReadingRules, design: Design, begin: float, unopened: str
) -> Reproduced:
    """Score the validation clips again; stop unless every stored score comes out."""
    films, frames, networks = _inputs(rules, design)
    versions = (UNDISTORTED, *design.distortions["training"])
    clips = _clips(films, design.split.validation)
    table = _table(frames, clips)
    stored, thresholds = _stored_validation(rules, design, table, versions)
    models = Models(networks, _catalogue_pictures(frames, design), frames.in_training, design)
    print(f"catalogue ready: {time.perf_counter() - begin:.0f} s", flush=True)
    pictures = _clip_pictures(clips, versions, design)
    scores, _ = score_clips(models, models.vectors(pictures), pictures.lengths, versions, frames)
    differences = {name: largest_difference(scores[name], stored[name]) for name in MODELS}
    for name, difference in differences.items():
        print(f"validation, {name}: largest difference from the stored scores {difference:.2e}")
    if not all(d <= rules.score_tolerance for d in differences.values()):
        raise EvaluationError(f"the stored validation scores were not reproduced; no {unopened}")
    return Reproduced(films, frames, networks, models, thresholds)


def _read_test_films(rules: ReadingRules, design: Design, begin: float) -> SavedReading:
    def done(what: str) -> None:
        print(f"{what}: {time.perf_counter() - begin:.0f} s", flush=True)

    ready = reproduce_validation(rules, design, begin, "test clip was opened")
    films, frames, models = ready.films, ready.frames, ready.models
    done("validation scores reproduced, now the test clips are opened")

    clips = _clips(films, design.split.test)
    versions = (UNDISTORTED, *type_groups(design)["all"])
    pictures = _clip_pictures(clips, versions, design)
    done(f"{len(clips)} test clips prepared in {len(versions)} versions")
    vectors, lengths = models.vectors(pictures), pictures.lengths
    scores, search_ms = score_clips(models, vectors, lengths, versions, frames)
    tolerance_s = design.moment_check["tolerance_s"]
    moments = find_moments(models, vectors, lengths, clips, versions, frames, tolerance_s)
    done("test clips scored")
    return SavedReading(_table(frames, clips), scores, moments, ready.thresholds, search_ms)


def _inputs(
    rules: ReadingRules, design: Design
) -> tuple[dict[str, Any], Catalogue, dict[str, Network]]:
    films = load_index(FRAMES, design, load_manifest(MANIFEST))
    film_ids = tuple(sorted(films))
    rows = [(f, s) for f in film_ids for s in films[f]["catalogue"]]
    frames = Catalogue(
        film_ids=film_ids,
        paths=tuple(catalogue_path(FRAMES, f, s) for f, s in rows),
        film_of_frame=np.array([film_ids.index(f) for f, _ in rows]),
        second_of_frame=np.array([s for _, s in rows]),
        in_training=np.array([f in design.split.train for f, _ in rows]),
    )
    networks = {
        FROZEN: load_frozen(rules.frozen_network, design.models["networks"]),
        TUNED: load_trained(rules.backbone, rules.unfrozen_blocks, rules.repeat, design),
    }
    return films, frames, networks


def _stored_validation(
    rules: ReadingRules, design: Design, table: ClipTable, versions: Sequence[str]
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Return the stored validation scores and thresholds of the models the rules name."""
    tuned = model_name(rules.backbone, rules.unfrozen_blocks, rules.repeat)
    for file, key, expected in (
        ("frozen_cnn_validation.json", "frozen_network", rules.frozen_network),
        ("fine_tuned_validation.json", "chosen", tuned),
    ):
        found = json.loads((OUT_DIR / file).read_text(encoding="utf-8"))[key]
        if found != expected:
            raise EvaluationError(f"{file} names {found}, the rules name {expected}")
    stems = {HASH: "phash"}
    networks = {FROZEN: f"frozen_{rules.frozen_network.lower()}", TUNED: f"fine_tuned_{tuned}"}
    for name, stem in networks.items():
        stems[name], stems[name + PCA] = f"{stem}_without_pca", f"{stem}_with_pca"
    scores, thresholds = {}, {}
    for name in MODELS:
        path = OUT_DIR / f"{stems[name]}_validation.npz"
        scores[name] = load_scores(path, versions, table)
        result = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        thresholds[name] = result["threshold"]
        non_copies = np.concatenate(
            [
                copy_and_other_scores(s, table.own_film)[1]
                for version, s in scores[name].items()
                if version != UNDISTORTED
            ]
        )
        rate = design.metrics["false_alarm_rate"]
        if false_alarm_threshold(non_copies, rate) != thresholds[name]:
            raise EvaluationError(f"the threshold stored for {name} does not fit its scores")
    return scores, thresholds


def _clips(films: Mapping[str, Any], film_ids: Sequence[str]) -> Clips:
    return [(film_id, clip) for film_id in film_ids for clip in films[film_id]["clips"]]


def _table(frames: Catalogue, clips: Clips) -> ClipTable:
    return ClipTable.build(frames.film_ids, [(film_id, clip["start"]) for film_id, clip in clips])


def _picture(design: Design) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    size, bits = design.models["networks"]["input_size"], design.models["perceptual_hash"]
    return lambda image: (prepare(image, size), perceptual_hash(image, **bits))


def _catalogue_pictures(frames: Catalogue, design: Design) -> Pictures:
    picture = _picture(design)
    with ThreadPoolExecutor(WORKERS) as pool:
        both = list(pool.map(lambda path: picture(read_image(path)), frames.paths))
    return Pictures(np.array([b[0] for b in both]), np.array([b[1] for b in both]))


def _clip_pictures(clips: Clips, versions: Sequence[str], design: Design) -> Pictures:
    picture = _picture(design)

    def one(item: tuple[str, Mapping[str, Any]]) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        made = clip_versions(*item, versions[1:], design, FRAMES)
        return [[picture(image) for image in images] for _, images in made]

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = [version for clip in pool.map(one, clips) for version in clip]
    return Pictures(
        np.array([small for row in rows for small, _ in row]),
        np.array([bits for row in rows for _, bits in row]),
        tuple(len(row) for row in rows),
    )


def check_inputs(
    rules: ReadingRules, design: Design
) -> tuple[dict[str, Any], Catalogue, dict[str, Network]]:
    """Load what validation is scored with and make sure that it fits together."""
    films, frames, networks = _inputs(rules, design)
    versions = (UNDISTORTED, *design.distortions["training"])
    clips = _clips(films, design.split.validation)
    _stored_validation(rules, design, _table(frames, clips), versions)
    print("networks, stored validation results and rules fit together")
    return films, frames, networks


def _dry_run(rules: ReadingRules, design: Design) -> int:
    films, frames, networks = check_inputs(rules, design)
    versions = (UNDISTORTED, *design.distortions["training"])
    clips = _clips(films, design.split.validation)

    def count(film_ids: Sequence[str], types: int) -> int:
        return sum(len(clip["seconds"]) for _, clip in _clips(films, film_ids)) * (types + 1)

    test_clips = len(_clips(films, design.split.test))
    validation = count(design.split.validation, len(design.distortions["training"]))
    test = count(design.split.test, len(type_groups(design)["all"]))
    total = len(frames.paths) + validation + test
    print(
        f"{len(frames.paths):,} catalogue frames, {validation:,} validation pictures and "
        f"{test:,} test pictures from {test_clips} clips"
    )
    started = time.perf_counter()
    pictures = _clip_pictures(clips[:1], versions, design)
    print(f"one validation clip prepared: {time.perf_counter() - started:.1f} s")
    minutes = 0.0
    for name, network in networks.items():
        embed(network, pictures.small)
        started = time.perf_counter()
        embed(network, pictures.small)
        each = (time.perf_counter() - started) / len(pictures.small)
        minutes += each * total / 60
        print(f"{name}: {each * 1000:.1f} ms per picture, about {each * total / 60:.0f} min")
    print(f"networks in total: about {minutes:.0f} min; no test clip was opened")
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
