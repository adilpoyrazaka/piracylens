"""The single reading of the outside test of the copy detection study.

The rules are in the design file and in configs/detection_outside_reading.yaml, fixed
before any outside picture was opened; the clips were settled by outside_frames. The
command first scores the validation clips again and stops unless the stored scores
come out. The scores of all models are saved together before any figure is computed;
from then on only the report can be made again, and once it exists the command
refuses to run.

Usage (from the repo root):
    python -m piracylens.detect.outside_reading --dry-run
    python -m piracylens.detect.outside_reading
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect import single_reading as study
from piracylens.detect.download_films import FILMS, sha256_of
from piracylens.detect.evaluate import METRICS, film_scores, type_metrics
from piracylens.detect.films import load_films
from piracylens.detect.networks import Network, NetworkError, embed, prepare
from piracylens.detect.outside_frames import OUT_DIR as FRAMES
from piracylens.detect.outside_frames import (
    RULES,
    load_details,
    query_path,
    reference_path,
)
from piracylens.detect.perceptual_hash import equal_bits, perceptual_hash
from piracylens.detect.preregistration import DESIGN, Design
from piracylens.detect.reading_report import FROZEN, HASH, TUNED
from piracylens.detect.reading_rules import RULES as STUDY_RULES
from piracylens.detect.reading_rules import ReadingRules, RulesError, load_rules
from piracylens.detect.validation import EvaluationError, read_image, save_json

# The clips settled by outside_frames on 2026-12-24, before any model saw them.
INDEX_SHA256 = "0621da90245753bb7f930694cec26f5cb2a07ff74e40b1d0ab013d9f650cf06b"
OUT_DIR = Path("data/interim/detection")
SCORES = "outside_reading_scores.npz"
REPORT = "outside_reading.json"
MODELS = (HASH, FROZEN, TUNED)
FIELDS = (*METRICS, "false_alarms")
MATCHED, EVERY = "matched", "all_references"
# Pictures held in memory at once; a multiple of the networks' batch.
PART = 4096
WORKERS = 8


@dataclass(frozen=True)
class OutsideSet:
    """The settled clips and references in the order of the score tables.

    Row i of a table is clip i, column i its own reference.
    """

    query_ids: tuple[str, ...]
    ref_ids: tuple[str, ...]
    clip_frames: tuple[tuple[int, ...], ...]
    ref_seconds: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SavedScores:
    """What the reading saves: clip by reference scores of every model."""

    scores: Mapping[str, np.ndarray]
    matched: np.ndarray
    thresholds: Mapping[str, float]


def load_outside_set(folder: Path) -> OutsideSet:
    """Return the usable clips of the index, after checking that it is the settled one."""
    path = folder / "index.json"
    if sha256_of(path) != INDEX_SHA256:
        raise EvaluationError(f"{path} is not the settled set of clips")
    clips = json.loads(path.read_text(encoding="utf-8"))["clips"]
    kept = {q: entry for q, entry in sorted(clips.items()) if "left_out" not in entry}
    return OutsideSet(
        query_ids=tuple(kept),
        ref_ids=tuple(entry["ref_id"] for entry in kept.values()),
        clip_frames=tuple(tuple(entry["frames"]) for entry in kept.values()),
        ref_seconds=tuple(tuple(entry["reference_seconds"]) for entry in kept.values()),
    )


def matched_references(outside: OutsideSet, frames: int, seed: int) -> np.ndarray:
    """Return which references form the matched catalogue, as one flag per column."""
    by_name = sorted(range(len(outside.ref_ids)), key=lambda i: outside.ref_ids[i])
    chosen = np.zeros(len(by_name), dtype=bool)
    held = 0
    for position in np.random.default_rng(seed).permutation(len(by_name)):
        if held >= frames:
            break
        column = by_name[position]
        chosen[column] = True
        held += len(outside.ref_seconds[column])
    if held < frames:
        raise EvaluationError(f"all references together hold only {held} frames, not {frames}")
    return chosen


def catalogue_scores(scores: np.ndarray, matched: np.ndarray | None) -> np.ndarray:
    """Return the scores in one catalogue: all references, or the matched and the own ones."""
    if matched is None:
        return scores
    visible = matched[None, :] | np.eye(len(scores), dtype=bool)
    return np.where(visible, scores, -np.inf)


def score_outside(
    networks: Mapping[str, Network], outside: OutsideSet, design: Design, begin: float
) -> dict[str, np.ndarray]:
    """Return every model's clip by reference scores."""
    queries = [
        query_path(FRAMES, q, n)
        for q, numbers in zip(outside.query_ids, outside.clip_frames, strict=True)
        for n in numbers
    ]
    references = [
        reference_path(FRAMES, r, s)
        for r, seconds in zip(outside.ref_ids, outside.ref_seconds, strict=True)
        for s in seconds
    ]
    clips = _vectors(networks, queries, design)
    print(f"{len(queries):,} clip pictures done: {time.perf_counter() - begin:.0f} s", flush=True)
    catalogue = _vectors(networks, references, design)
    print(
        f"{len(references):,} reference pictures done: {time.perf_counter() - begin:.0f} s",
        flush=True,
    )
    lengths = [len(seconds) for seconds in outside.ref_seconds]
    ref_of_frame = np.repeat(np.arange(len(lengths)), lengths)
    ends = np.cumsum([len(numbers) for numbers in outside.clip_frames])
    scores = {}
    for name in MODELS:
        rows = []
        for part in np.split(clips[name], ends[:-1]):
            if name == HASH:
                similarity = equal_bits(part, catalogue[name])
            else:
                similarity = part @ catalogue[name].T
            rows.append(film_scores(similarity, ref_of_frame, len(lengths)))
        scores[name] = np.array(rows)
        if not np.isfinite(scores[name]).all():
            raise EvaluationError(f"{name} gave a score that is not a number")
    return scores


def build_report(
    saved: SavedScores, on_test: Mapping[str, float], design: Design
) -> dict[str, Any]:
    """Return the answer to the one question and everything reported beside it."""
    clips = len(saved.matched)
    evidence = design.evidence
    tail = (1 - evidence["confidence"]) / 2
    tables = {
        catalogue: {
            model: catalogue_scores(saved.scores[model], chosen).astype(np.float64)
            for model in MODELS
        }
        for catalogue, chosen in ((MATCHED, saved.matched), (EVERY, None))
    }

    def measure(rows: np.ndarray) -> np.ndarray:
        figures = np.empty((len(tables), len(MODELS), len(FIELDS)))
        for c, table in enumerate(tables.values()):
            for m, model in enumerate(MODELS):
                found = type_metrics(table[model][rows], rows, saved.thresholds[model])
                figures[c, m] = [found[field] for field in FIELDS]
        return figures

    point = measure(np.arange(clips))
    rng = np.random.default_rng(design.seed)
    draws = np.array(
        [
            measure(rng.integers(0, clips, size=clips))
            for _ in range(evidence["bootstrap_resamples"])
        ]
    )

    def entry(value: float, drawn: np.ndarray) -> dict[str, Any]:
        low, high = np.quantile(drawn, [tail, 1 - tail])
        return {"value": float(value), "interval": [float(low), float(high)]}

    precision = FIELDS.index("average_precision")
    tuned, frozen = MODELS.index(TUNED), MODELS.index(FROZEN)
    catalogues = {}
    for c, name in enumerate(tables):
        gain = point[c, tuned, precision] - point[c, frozen, precision]
        gains = draws[:, c, tuned, precision] - draws[:, c, frozen, precision]
        catalogues[name] = {
            "models": {
                model: {
                    field: entry(point[c, m, f], draws[:, c, m, f])
                    for f, field in enumerate(FIELDS)
                }
                for m, model in enumerate(MODELS)
            },
            "fine_tuned_over_frozen_network": entry(gain, gains),
        }
    return {
        "set": "outside",
        "clips": clips,
        "matched_references": int(saved.matched.sum()),
        "thresholds": dict(saved.thresholds),
        "verdict": judge(catalogues[MATCHED]["models"][TUNED], on_test),
        "catalogues": catalogues,
    }


def judge(tuned: Mapping[str, Any], on_test: Mapping[str, float]) -> dict[str, Any]:
    """Say whether the fine-tuned network drops clearly against its test figures."""
    fewer = tuned["copies_found"]["interval"][1] < on_test["copies_found"]
    more = tuned["false_alarms"]["interval"][0] > on_test["false_alarms"]
    return {
        "result": "clear_drop" if fewer or more else "no_clear_drop",
        "clearly_fewer_copies_found": fewer,
        "clearly_more_false_alarms": more,
        "on_test_films": dict(on_test),
        "outside": {name: tuned[name] for name in on_test},
    }


def print_report(report: Mapping[str, Any]) -> None:
    """Print the verdict first, then both catalogues."""

    def span(entry: Mapping[str, Any], form: str) -> str:
        low, high = entry["interval"]
        return f"{entry['value']:{form}} [{low:{form}}, {high:{form}}]"

    verdict = report["verdict"]
    print(f"\n{report['clips']} outside clips")
    print(f"VERDICT: {verdict['result']}")
    for name, value in verdict["on_test_films"].items():
        print(
            f"  {name.replace('_', ' ')}: {span(verdict['outside'][name], '.6f')}, "
            f"on the test films {value:.6f}"
        )
    for name, part in report["catalogues"].items():
        note = f" ({report['matched_references']} drawn)" if name == MATCHED else ""
        print(f"\ncatalogue: {name.replace('_', ' ')}{note}")
        for model, figures in part["models"].items():
            print(f"  {model.replace('_', ' ')}, threshold {report['thresholds'][model]:.4f}")
            for field in FIELDS:
                print(f"    {field.replace('_', ' '):20}{span(figures[field], '.4f')}")
        gain = span(part["fine_tuned_over_frozen_network"], "+.6f")
        print(f"  gain in average precision, fine-tuned over frozen: {gain}")


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Read the outside test once.")
    parser.add_argument(
        "--dry-run", action="store_true", help="check the inputs, open no outside picture"
    )
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    scores_path, report_path = OUT_DIR / SCORES, OUT_DIR / REPORT
    try:
        if report_path.exists():
            raise EvaluationError(f"{report_path} exists: the outside test has been read")
        details = load_details(RULES, DESIGN)
        rules, design = load_rules(STUDY_RULES, load_films(FILMS).films)
        on_test = _test_figures(OUT_DIR / study.REPORT, details["test_reading_sha256"])
        outside = load_outside_set(FRAMES)
        frames = design.extras["outside_settings"]["catalogue_frames"]
        matched = matched_references(outside, frames, design.seed)
        if args.dry_run:
            _dry_run(rules, design, outside, matched, scores_path.exists())
            return 0
        if scores_path.exists():
            print(f"{scores_path} exists: no clip is scored, only the report is made")
        else:
            ready = study.reproduce_validation(
                rules, design, begin, "model has seen an outside clip"
            )
            print("validation scores reproduced, now the outside clips are opened", flush=True)
            scores = score_outside(ready.networks, outside, design, begin)
            thresholds = {name: ready.thresholds[name] for name in MODELS}
            _save(scores_path, SavedScores(scores, matched, thresholds), outside)
            print(f"scores of all models saved: {scores_path}", flush=True)
        saved = _load(scores_path, outside)
        report = {**details, "index_sha256": INDEX_SHA256, **build_report(saved, on_test, design)}
    except (EvaluationError, NetworkError, RulesError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    save_json(report_path, report)
    print_report(report)
    print(f"\nwritten {report_path}, {time.perf_counter() - begin:.0f} s in total")
    return 0


def _test_figures(path: Path, sha256: str) -> dict[str, float]:
    """Return the fine-tuned network's figures on the test films, over all types."""
    if sha256_of(path) != sha256:
        raise EvaluationError(f"{path} is not the test result named by the rules")
    model = json.loads(path.read_text(encoding="utf-8"))["models"][TUNED]
    return {
        name: model["groups"]["all"][name]["value"] for name in ("copies_found", "false_alarms")
    }


def _vectors(
    networks: Mapping[str, Network], paths: Sequence[Path], design: Design
) -> dict[str, np.ndarray]:
    size, bits = design.models["networks"]["input_size"], design.models["perceptual_hash"]

    def one(path: Path) -> tuple[np.ndarray, np.ndarray]:
        image = read_image(path)
        return prepare(image, size), perceptual_hash(image, **bits)

    parts: dict[str, list[np.ndarray]] = {name: [] for name in MODELS}
    with ThreadPoolExecutor(WORKERS) as pool:
        for first in range(0, len(paths), PART):
            both = list(pool.map(one, paths[first : first + PART]))
            small = np.array([pair[0] for pair in both])
            parts[HASH].append(np.array([pair[1] for pair in both]))
            for name in (FROZEN, TUNED):
                parts[name].append(embed(networks[name], small))
    return {name: np.concatenate(part) for name, part in parts.items()}


def _save(path: Path, saved: SavedScores, outside: OutsideSet) -> None:
    about = {
        "index_sha256": INDEX_SHA256,
        "query_ids": outside.query_ids,
        "ref_ids": outside.ref_ids,
        "thresholds": saved.thresholds,
    }
    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, about=json.dumps(about), matched=saved.matched, **saved.scores)
    os.replace(temp, path)


def _load(path: Path, outside: OutsideSet) -> SavedScores:
    with np.load(path) as data:
        about = json.loads(str(data["about"]))
        same = (
            about["index_sha256"] == INDEX_SHA256
            and tuple(about["query_ids"]) == outside.query_ids
            and tuple(about["ref_ids"]) == outside.ref_ids
        )
        if not same:
            raise EvaluationError(f"{path} was made for another set of clips")
        scores = {name: data[name] for name in MODELS}
        return SavedScores(scores, data["matched"], about["thresholds"])


def _dry_run(
    rules: ReadingRules,
    design: Design,
    outside: OutsideSet,
    matched: np.ndarray,
    scores_exist: bool,
) -> None:
    clip_pictures = sum(map(len, outside.clip_frames))
    ref_pictures = sum(map(len, outside.ref_seconds))
    held = sum(len(outside.ref_seconds[i]) for i in np.flatnonzero(matched))
    print(
        f"{len(outside.query_ids)} clips with {clip_pictures:,} pictures, "
        f"{len(outside.ref_ids)} references with {ref_pictures:,}"
    )
    print(f"matched catalogue: {int(matched.sum())} references with {held:,} pictures")
    if scores_exist:
        print("the scores exist: a run would only make the report")
        return
    paths = [
        path
        for q, numbers in zip(outside.query_ids, outside.clip_frames, strict=True)
        for path in (query_path(FRAMES, q, n) for n in numbers)
    ] + [
        path
        for r, seconds in zip(outside.ref_ids, outside.ref_seconds, strict=True)
        for path in (reference_path(FRAMES, r, s) for s in seconds)
    ]
    missing = sum(not path.exists() for path in paths)
    if missing:
        raise EvaluationError(f"{missing} pictures of the settled clips are missing")
    print("every picture is there; none was opened")
    study.check_inputs(rules, design)


if __name__ == "__main__":
    raise SystemExit(main())
