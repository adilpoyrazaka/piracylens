"""Extract the frames of the outside test: one clip per query and its reference.

The rules are in the design file and, made exact, in
configs/detection_outside_reading.yaml. No model is loaded here. Which clips stay is
settled by this command alone, before anything is scored, and fixed by the hash of the
index it writes.

Usage (from the repo root):
    python -m piracylens.detect.outside_frames --dry-run
    python -m piracylens.detect.outside_frames
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from piracylens.detect.download_films import FILMS, DownloadError, sha256_of
from piracylens.detect.extract_frames import ExtractionError, frame_index, is_flat
from piracylens.detect.films import load_films
from piracylens.detect.outside_videos import OUT_DIR as VIDEO_DIR
from piracylens.detect.outside_videos import (
    RECORD,
    CopiedPart,
    choose_parts,
    find_ground_truth,
    load_record,
    usable_parts,
)
from piracylens.detect.preregistration import DESIGN, Design, load_design
from piracylens.detect.reading_rules import RulesError

RULES = Path("configs/detection_outside_reading.yaml")
OUT_DIR = Path("data/interim/outside_frames")
WORKERS = 8
# A frame shown this much earlier or later than planned is reported.
LATE_S = 0.5

# The choices the code of the outside test carries out; the file must say the same.
FIXED: Mapping[str, Any] = {
    "frames": {
        "clip_start": "random_per_query",
        "extra_shift": False,
        "reference_cuts": "none",
        "unreadable_frames": "skipped",
    },
    "order": "frames_before_models",
    "matched_catalogue_draws": 1,
    "resampled": "clips_with_their_reference",
    "verdict": {
        "clear_drop": "interval_wholly_on_the_worse_side",
        "touching": "no_clear_drop",
    },
    "reported": ["baselines", "all_references", "gain_over_frozen_network"],
    "reading": {
        "validation_reproduced_first": True,
        "saved_first": "clip_scores_of_all_models",
        "after_report_exists": "refuse",
    },
}
HASHES = ("design_sha256", "videos_sha256", "test_reading_sha256")


@dataclass(frozen=True)
class Extracted:
    """What one video gave: the numbers of the kept frames and what was lost."""

    kept: tuple[int, ...]
    flat: int
    unreadable: int
    off_by_s: float


def load_details(path: Path, design_path: Path) -> dict[str, str]:
    """Check the rules file against this code and the design; return its hashes."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"fixed_on", "change_log", *HASHES, *FIXED}:
        raise RulesError(f"{path} has missing or unexpected sections")
    if type(data["fixed_on"]) is not dt.date or not isinstance(data["change_log"], list):
        raise RulesError(f"{path} needs a date and a change log")
    for name, value in FIXED.items():
        if data[name] != value:
            raise RulesError(f"{path}: {name} must be {value}")
    if data["design_sha256"] != sha256_of(design_path):
        raise RulesError(f"{path} belongs to another design file")
    return {name: data[name] for name in HASHES}


def clip_start(part: CopiedPart, seed: int, clip_seconds: int, margin_s: float) -> float:
    """Return where the clip starts in its query; it depends on nothing but the seed."""
    first = part.query_start + margin_s
    last = part.query_end - margin_s - clip_seconds
    if last < first:
        raise ExtractionError(f"{part.query_id}: the copied part is too short")
    digest = hashlib.sha256(f"{seed}:outside:{part.query_id}".encode()).digest()
    share = (int.from_bytes(digest[:8], "big") >> 11) / 2**53
    return first + share * (last - first)


def query_path(folder: Path, query_id: str, number: int) -> Path:
    """Return the file of one clip frame, numbered from the start of the clip."""
    return folder / "queries" / query_id / f"{number:02d}.jpg"


def reference_path(folder: Path, ref_id: str, second: int) -> Path:
    """Return the file of one reference frame."""
    return folder / "references" / ref_id / f"{second:04d}.jpg"


def extract(
    video: Path, instants: Sequence[float], fps: float, paths: Sequence[Path], sampling: Any
) -> Extracted:
    """Write the frames on screen at the given instants, except flat and unreadable ones."""
    targets: dict[int, list[int]] = {}
    for number, instant in enumerate(instants):
        targets.setdefault(frame_index(0, instant, fps), []).append(number)
    kept, flat, off_by = [], 0, 0.0
    options = [cv2.IMWRITE_JPEG_QUALITY, sampling["jpeg_quality"]]
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(targets) + 1):
            if not capture.grab():
                break
            if index not in targets:
                continue
            shown_at = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            decoded, image = capture.retrieve()
            if not decoded:
                continue
            off_by = max(off_by, *(abs(shown_at - instants[n]) for n in targets[index]))
            if is_flat(image, sampling["min_luma_std"]):
                flat += len(targets[index])
                continue
            data = cv2.imencode(".jpg", image, options)[1].tobytes()
            for number in targets[index]:
                paths[number].parent.mkdir(parents=True, exist_ok=True)
                paths[number].write_bytes(data)
                kept.append(number)
    finally:
        capture.release()
    return Extracted(tuple(kept), flat, len(instants) - len(kept) - flat, off_by)


def extract_clip(
    part: CopiedPart, record: Mapping[str, Mapping[str, Any]], design: Design, folder: Path
) -> tuple[dict[str, Any], dict[str, Extracted]]:
    """Extract a query's clip and its reference; say why if the clip cannot be used."""
    sampling, videos = design.sampling, VIDEO_DIR / "videos"
    for video_id in (part.query_id, part.ref_id):
        path = videos / f"{video_id}.mp4"
        if not path.exists() or sha256_of(path) != record[video_id]["sha256"]:
            raise ExtractionError(f"{path} is missing or differs from the record")
    seconds = sampling["clip_seconds"]
    margin = design.extras["outside_settings"]["edge_margin_s"]
    start = clip_start(part, design.seed, seconds, margin)
    clip = extract(
        videos / f"{part.query_id}.mp4",
        [start + i for i in range(seconds)],
        record[part.query_id]["fps"],
        [query_path(folder, part.query_id, i) for i in range(seconds)],
        sampling,
    )
    stated = record[part.ref_id]
    length = math.ceil(stated["frames"] / stated["fps"])
    reference = extract(
        videos / f"{part.ref_id}.mp4",
        range(length),
        stated["fps"],
        [reference_path(folder, part.ref_id, s) for s in range(length)],
        sampling,
    )
    entry: dict[str, Any] = {
        "ref_id": part.ref_id,
        "start_s": start,
        "frames": clip.kept,
        "reference_seconds": reference.kept,
    }
    if len(clip.kept) < sampling["min_clip_frames"]:
        entry["left_out"] = f"{len(clip.kept)} clip frames left"
    elif not reference.kept:
        entry["left_out"] = "no reference frame left"
    if "left_out" in entry:
        shutil.rmtree(folder / "queries" / part.query_id, ignore_errors=True)
        shutil.rmtree(folder / "references" / part.ref_id, ignore_errors=True)
    return entry, {"clip": clip, "reference": reference}


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Extract the frames of the outside test.")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, open no video")
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    temp = OUT_DIR.with_name(OUT_DIR.name + ".tmp")
    begin = time.perf_counter()
    try:
        details = load_details(RULES, DESIGN)
        design = load_design(DESIGN, load_films(FILMS).films)
        rules = design.extras["outside_settings"]
        if sha256_of(VIDEO_DIR / RECORD) != details["videos_sha256"]:
            raise ExtractionError(f"{VIDEO_DIR / RECORD} is not the record named by the rules")
        record = load_record(VIDEO_DIR / RECORD)
        truth = find_ground_truth(VIDEO_DIR, rules["ground_truth_sha256"])
        parts = usable_parts(choose_parts(truth, rules), record)
        if len({part.ref_id for part in parts}) != len(parts):
            raise ExtractionError("some clips share a reference; the rules rely on one each")
        stated = [math.ceil(record[p.ref_id]["frames"] / record[p.ref_id]["fps"]) for p in parts]
        print(
            f"planned: {len(parts):,} clips with {len(parts) * design.sampling['clip_seconds']:,} "
            f"frames; {len(parts):,} references with {sum(stated):,} frames"
        )
        if args.dry_run:
            print(f"free disk {shutil.disk_usage('.').free / 1e9:.0f} GB; no video was opened")
            return 0
        if OUT_DIR.exists():
            raise ExtractionError(f"{OUT_DIR} exists already; the clips are settled")
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir(parents=True)
        entries, results = {}, []
        with ThreadPoolExecutor(WORKERS) as pool:
            work = pool.map(lambda part: extract_clip(part, record, design, temp), parts)
            for done, (part, (entry, found)) in enumerate(zip(parts, work, strict=True), start=1):
                entries[part.query_id] = entry
                results.append(found)
                if done % 100 == 0 or done == len(parts):
                    passed = time.perf_counter() - begin
                    print(f"{done:,} of {len(parts):,} clips: {passed:.0f} s", flush=True)
        index = {"seed": design.seed, **details, "sampling": dict(design.sampling)}
        index["clips"] = entries
        text = json.dumps(index, indent=1, sort_keys=True) + "\n"
        (temp / "index.json").write_text(text, encoding="utf-8")
        temp.rename(OUT_DIR)
    except (ExtractionError, DownloadError, RulesError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    _print_result(entries, results)
    size = sum(path.stat().st_size for path in OUT_DIR.rglob("*.jpg"))
    print(f"written {OUT_DIR}: {size / 1e9:.2f} GB, {time.perf_counter() - begin:.0f} s in total")
    print(f"index sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


def _print_result(
    entries: Mapping[str, Mapping[str, Any]], results: Sequence[Mapping[str, Extracted]]
) -> None:
    for name in ("clip", "reference"):
        part = [result[name] for result in results]
        late = sum(e.off_by_s > LATE_S for e in part)
        print(
            f"{name} frames: {sum(len(e.kept) for e in part):,} kept, "
            f"{sum(e.flat for e in part):,} flat, {sum(e.unreadable for e in part):,} unreadable; "
            f"{late} videos off by more than {LATE_S} s, largest {max(e.off_by_s for e in part):.2f} s"
        )
    for query_id, entry in entries.items():
        if "left_out" in entry:
            print(f"left out: {query_id}, {entry['left_out']}")
    kept = [entry for entry in entries.values() if "left_out" not in entry]
    print(
        f"{len(kept):,} of {len(entries):,} clips can be used, "
        f"{sum(len(e['frames']) for e in kept):,} clip frames and "
        f"{sum(len(e['reference_seconds']) for e in kept):,} reference frames"
    )


if __name__ == "__main__":
    raise SystemExit(main())
