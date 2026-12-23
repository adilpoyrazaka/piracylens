"""Download the videos of the outside test: queries of Meta's VSC2022 and their references.

The design file says which copies are used: every test query with exactly one copied
part that is long enough. This command picks them from the ground truth, fetches each
query and its reference, and records what it received. No model is run and no picture
is looked at. A video that cannot be fetched or read after the attempts the design
allows is left out with its clip; a failure while the server itself cannot be reached
does not count as an attempt.

The videos fall under the dataset's own license agreement and are for local use only.
Everything stays in data/, which is not part of the repository.

Usage (from the repo root):
    python -m piracylens.detect.outside_videos --dry-run
    python -m piracylens.detect.outside_videos --license-accepted
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any

from piracylens.detect.download_films import CHUNK, FILMS, DownloadError, probe, sha256_of
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DESIGN, load_design

BASE = "https://dl.fbaipublicfiles.com/video_similarity_challenge/46ef53734a4/"
LIST_URL = BASE + "vsc_url_list.txt"
LICENSE_PAGE = (
    "https://www.drivendata.org/competitions/219/competition-meta-vsc-desc-open/page/770/"
)
OUT_DIR = Path("data/raw/vsc22")
RECORD = "outside_videos.json"
TIMEOUT_S = 60
WORKERS = 6
SAVE_EVERY = 25
SIZE_SAMPLE = 60
# Pauses before the second and the third attempt; judgment.
PAUSE_S = 2.0
FIELDS = ("query_id", "ref_id", "query_start", "query_end", "ref_start", "ref_end")

Opener = Callable[[str, str], Any]


@dataclass(frozen=True)
class CopiedPart:
    """The only copied part of a query and where it comes from; times in seconds."""

    query_id: str
    ref_id: str
    query_start: float
    query_end: float
    ref_start: float
    ref_end: float


class ServerUnreachable(DownloadError):
    """Raised when the server does not answer at all, so no video can be blamed."""


def open_url(url: str, method: str = "GET") -> Any:
    """Open an address of the dataset, and no other."""
    if not url.startswith(BASE):
        raise DownloadError(f"address outside the dataset: {url!r}")
    request = urllib.request.Request(url, method=method, headers={"User-Agent": "piracylens"})
    return urllib.request.urlopen(request, timeout=TIMEOUT_S)


def find_ground_truth(folder: Path, sha256: str) -> Path:
    """Return the ground truth file the design names by its hash."""
    for path in sorted(folder.glob("*.csv")):
        if sha256_of(path) == sha256:
            return path
    raise DownloadError(f"no CSV file in {folder} has the hash of the design's ground truth")


def choose_parts(path: Path, rules: Mapping[str, Any]) -> list[CopiedPart]:
    """Return the copied part of every query the design uses, by query."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or not set(FIELDS) <= set(rows[0]):
        raise DownloadError(f"{path} does not have the columns {FIELDS}")
    count = Counter(row["query_id"] for row in rows)
    parts = []
    for row in rows:
        if count[row["query_id"]] != rules["copied_parts_per_query"]:
            continue
        if not all((row[field] or "").strip() for field in FIELDS):
            continue
        part = CopiedPart(
            row["query_id"], row["ref_id"], *(float(row[field]) for field in FIELDS[2:])
        )
        if part.query_end - part.query_start >= rules["min_copied_part_s"]:
            parts.append(part)
    return sorted(parts, key=lambda part: part.query_id)


def find_addresses(list_file: Path, video_ids: Iterable[str]) -> dict[str, str]:
    """Return the address of every video; each must be listed exactly once."""
    wanted = set(video_ids)
    found: dict[str, list[str]] = {video_id: [] for video_id in wanted}
    for line in list_file.read_text(encoding="utf-8").splitlines():
        url = line.strip()
        name = url.rpartition("/")[2]
        if name.endswith(".mp4") and name.removesuffix(".mp4") in wanted:
            found[name.removesuffix(".mp4")].append(url)
    wrong = sorted(video_id for video_id, urls in found.items() if len(urls) != 1)
    if wrong:
        raise DownloadError(f"{len(wrong)} videos are not listed exactly once, first {wrong[0]}")
    for url in (urls[0] for urls in found.values()):
        if not url.startswith(BASE):
            raise DownloadError(f"address outside the dataset: {url!r}")
    return {video_id: found[video_id][0] for video_id in sorted(wanted)}


def fetch_video(url: str, target: Path, opener: Opener) -> dict[str, Any]:
    """Bring one video into place and describe it; nothing is left behind on failure."""
    part = target.with_name(target.stem + ".part.mp4")
    digest, size = hashlib.sha256(), 0
    try:
        with opener(url, "GET") as response, part.open("wb") as out:
            expected = response.headers.get("Content-Length")
            while chunk := response.read(CHUNK):
                out.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size == 0 or (expected is not None and int(expected) != size):
            raise DownloadError(f"{target.name}: received {size} bytes, announced {expected}")
        found = probe(part)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return {"bytes": size, "sha256": digest.hexdigest(), **asdict(found)}


def check_server(opener: Opener) -> None:
    """Stop if the address list cannot be reached either: then the network is to blame."""
    try:
        with opener(LIST_URL, "HEAD"):
            return
    except OSError as error:
        raise ServerUnreachable(f"the server cannot be reached: {error}") from error


def fetch_with_attempts(
    url: str, target: Path, failed_before: int, allowed: int, opener: Opener
) -> dict[str, Any]:
    """Fetch a video in at most the allowed number of attempts; describe it or its failure."""
    failed, reason = failed_before, "no attempt left"
    while failed < allowed:
        if failed > failed_before:
            time.sleep(PAUSE_S * (failed - failed_before))
        try:
            return {"failed_attempts": failed, **fetch_video(url, target, opener)}
        except (DownloadError, OSError, HTTPException) as error:
            check_server(opener)
            failed += 1
            reason = str(error)
    return {"failed_attempts": failed, "left_out": reason}


def load_record(path: Path) -> dict[str, dict[str, Any]]:
    """Return what earlier runs received, by video."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_record(path: Path, record: Mapping[str, Mapping[str, Any]]) -> str:
    """Write the record through a temporary file and return its SHA-256."""
    text = json.dumps(record, indent=1, sort_keys=True) + "\n"
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)
    return hashlib.sha256(text.encode()).hexdigest()


def download_all(
    addresses: Mapping[str, str], folder: Path, allowed: int, opener: Opener
) -> dict[str, dict[str, Any]]:
    """Fetch every video that is not there yet and keep the record up to date."""
    videos = folder / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    record = load_record(folder / RECORD)
    waiting = []
    for video_id in addresses:
        entry, path = record.get(video_id), videos / f"{video_id}.mp4"
        if entry is None or "left_out" in entry:
            if entry is None or entry["failed_attempts"] < allowed:
                waiting.append(video_id)
        elif not path.exists() or path.stat().st_size != entry["bytes"]:
            raise DownloadError(f"{path} is missing or differs from the record")
    print(f"{len(addresses) - len(waiting):,} videos settled before, {len(waiting):,} to fetch")
    begin, received = time.perf_counter(), 0
    pool = ThreadPoolExecutor(WORKERS)
    tasks = {
        pool.submit(
            fetch_with_attempts,
            addresses[video_id],
            videos / f"{video_id}.mp4",
            record.get(video_id, {}).get("failed_attempts", 0),
            allowed,
            opener,
        ): video_id
        for video_id in waiting
    }
    try:
        for done, task in enumerate(as_completed(tasks), start=1):
            entry = record[tasks[task]] = task.result()
            received += entry.get("bytes", 0)
            if done % SAVE_EVERY == 0:
                save_record(folder / RECORD, record)
            if done % 100 == 0 or done == len(waiting):
                print(
                    f"{done:,} of {len(waiting):,}: {received / 1e9:.2f} GB, "
                    f"{time.perf_counter() - begin:.0f} s",
                    flush=True,
                )
    finally:
        # Tasks that have not started are dropped; what has arrived is recorded.
        pool.shutdown(wait=True, cancel_futures=True)
        for task, video_id in tasks.items():
            if task.done() and not task.cancelled() and task.exception() is None:
                record[video_id] = task.result()
        save_record(folder / RECORD, record)
    return {video_id: record[video_id] for video_id in addresses}


def usable_parts(
    parts: Sequence[CopiedPart], record: Mapping[str, Mapping[str, Any]]
) -> list[CopiedPart]:
    """Return the parts whose query and reference both arrived."""
    return [
        part
        for part in parts
        if not any("left_out" in record[video] for video in (part.query_id, part.ref_id))
    ]


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Download the videos of the outside test.")
    parser.add_argument("--dry-run", action="store_true", help="ask for sizes, fetch no video")
    parser.add_argument(
        "--license-accepted",
        action="store_true",
        help=f"you have read and accept the dataset's license agreement: {LICENSE_PAGE}",
    )
    args = parser.parse_args(argv)
    if not args.dry_run and not args.license_accepted:
        print(
            f"STOP: read the license agreement first ({LICENSE_PAGE}), "
            "then run again with --license-accepted",
            file=sys.stderr,
        )
        return 1
    try:
        design = load_design(DESIGN, load_films(FILMS).films)
        rules = design.extras["outside_settings"]
        truth = find_ground_truth(OUT_DIR, rules["ground_truth_sha256"])
        parts = choose_parts(truth, rules)
        references = {part.ref_id for part in parts}
        addresses = find_addresses(
            OUT_DIR / "vsc_url_list.txt", {part.query_id for part in parts} | references
        )
        print(f"{len(parts):,} queries with {len(references):,} references are used")
        folders = Counter(url.removeprefix(BASE).rpartition("/")[0] for url in addresses.values())
        print("folders:", ", ".join(f"{name} {n:,}" for name, n in sorted(folders.items())))
        if args.dry_run:
            _print_sizes(addresses, design.seed, open_url)
            return 0
        record = download_all(addresses, OUT_DIR, rules["download_attempts"], open_url)
    except (DownloadError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    left_out = {v: e["left_out"] for v, e in record.items() if "left_out" in e}
    for video_id, reason in sorted(left_out.items()):
        print(f"left out: {video_id}, {reason}")
    kept = usable_parts(parts, record)
    print(
        f"{len(record) - len(left_out):,} videos, "
        f"{sum(e.get('bytes', 0) for e in record.values()) / 1e9:.2f} GB; "
        f"{len(left_out)} left out; {len(kept):,} of {len(parts):,} clips can be used"
    )
    print(f"record {OUT_DIR / RECORD}, sha256 {sha256_of(OUT_DIR / RECORD)}")
    return 0


def _print_sizes(addresses: Mapping[str, str], seed: int, opener: Opener) -> None:
    sample = random.Random(seed).sample(sorted(addresses), min(SIZE_SAMPLE, len(addresses)))

    def size(video_id: str) -> int | None:
        try:
            with opener(addresses[video_id], "HEAD") as response:
                length = response.headers.get("Content-Length")
        except OSError:
            return None
        return int(length) if length else None

    with ThreadPoolExecutor(WORKERS) as pool:
        sizes = [s for s in pool.map(size, sample) if s is not None]
    if not sizes:
        raise DownloadError("the server gave no size for any video of the sample")
    total = sum(sizes) / len(sizes) * len(addresses)
    print(
        f"sizes of {len(sizes)} of {len(sample)} sampled videos: about {total / 1e9:.1f} GB in "
        f"all; free disk {shutil.disk_usage('.').free / 1e9:.0f} GB; no video was fetched"
    )


if __name__ == "__main__":
    raise SystemExit(main())
