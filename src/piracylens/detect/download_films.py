"""Download the source films and record exactly which files were used.

Each film of the list is fetched from Blender's video site at the listed
height. A file is accepted only if its size matches what the site reports and
its picture height and duration match the list; its hash then goes into the
manifest. A film that is already in the manifest must match its recorded hash.

Usage (from the repo root):
    python -m piracylens.detect.download_films --dry-run
    python -m piracylens.detect.download_films
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import cv2

from piracylens.detect.films import OFFICIAL_DOMAIN, Film, load_films

SITE = "https://video.blender.org"
FILMS = Path("configs/detection_films.yaml")
MANIFEST = Path("configs/detection_films_manifest.json")
OUT_DIR = Path("data/raw/films")

# Judgment, not measured: the list holds rounded figures from the site.
SIZE_TOLERANCE_MB = 1.0
DURATION_TOLERANCE_S = 2.0
CHUNK = 1 << 20
TIMEOUT_S = 60

Opener = Callable[[str], BinaryIO]


class DownloadError(RuntimeError):
    """Raised when a film file does not match the list, the site or the manifest."""


@dataclass(frozen=True)
class Remote:
    """One downloadable file as described by the site."""

    url: str
    size: int


@dataclass(frozen=True)
class Probe:
    """Picture properties read from a video file."""

    width: int
    height: int
    fps: float
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps


def open_url(url: str) -> BinaryIO:
    """Open an address for reading."""
    request = urllib.request.Request(url, headers={"User-Agent": "piracylens-film-download"})
    return urllib.request.urlopen(request, timeout=TIMEOUT_S)


def find_remote(film: Film, opener: Opener) -> Remote:
    """Return the site's file for the film at the listed height."""
    with opener(f"{SITE}/api/v1/videos/{film.video_id}") as response:
        video = json.load(response)
    if not video.get("downloadEnabled"):
        raise DownloadError(f"{film.id}: the site does not allow downloading this film")
    # Plain files come first; playlist files are used only when there is no plain one.
    files = list(video.get("files") or [])
    for playlist in video.get("streamingPlaylists") or []:
        files += playlist.get("files") or []
    for item in files:
        if item["resolution"]["id"] == film.height:
            remote = Remote(url=item["fileDownloadUrl"], size=item["size"])
            break
    else:
        raise DownloadError(f"{film.id}: no file at height {film.height} on the site")
    parts = urlsplit(remote.url)
    if parts.scheme != "https" or not (parts.hostname or "").endswith("." + OFFICIAL_DOMAIN):
        raise DownloadError(f"{film.id}: unexpected download address {remote.url}")
    if abs(remote.size / 1e6 - film.approx_mb) > SIZE_TOLERANCE_MB:
        raise DownloadError(
            f"{film.id}: the site now offers {remote.size / 1e6:.1f} MB, listed {film.approx_mb} MB"
        )
    return remote


def fetch(remote: Remote, target: Path, opener: Opener) -> str:
    """Download to target, check the exact size and return the SHA-256."""
    digest = hashlib.sha256()
    size = 0
    with opener(remote.url) as response, target.open("wb") as out:
        while chunk := response.read(CHUNK):
            out.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if size != remote.size:
        raise DownloadError(f"{target.name}: received {size} bytes, the site reports {remote.size}")
    return digest.hexdigest()


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def probe(path: Path) -> Probe:
    """Read the picture properties of a video and make sure a frame decodes."""
    capture = cv2.VideoCapture(str(path))
    try:
        decoded, _ = capture.read()
        found = Probe(
            width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(capture.get(cv2.CAP_PROP_FPS)),
            frames=int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        capture.release()
    if not decoded or found.fps <= 0 or found.frames <= 0:
        raise DownloadError(f"{path.name}: not a readable video")
    return found


def check_probe(film: Film, found: Probe) -> None:
    """Compare the file's height and duration with the list."""
    if found.height != film.height:
        raise DownloadError(f"{film.id}: height {found.height}, listed {film.height}")
    if abs(found.duration_s - film.duration_s) > DURATION_TOLERANCE_S:
        raise DownloadError(
            f"{film.id}: duration {found.duration_s:.1f} s, listed {film.duration_s} s"
        )


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    """Return the manifest entries by film id, empty if there is no manifest yet."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(path: Path, entries: Mapping[str, Mapping[str, Any]]) -> None:
    """Write the manifest through a temporary file."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def download_film(
    film: Film,
    out_dir: Path,
    recorded: Mapping[str, Any] | None,
    opener: Opener,
) -> tuple[str, dict[str, Any]]:
    """Bring one film into place and return what was done with its manifest entry."""
    target = out_dir / f"{film.id}.mp4"
    if recorded is not None and recorded["video_id"] != film.video_id:
        raise DownloadError(f"{film.id}: the manifest describes another video")
    if recorded is not None and target.exists():
        if sha256_of(target) != recorded["sha256"]:
            raise DownloadError(f"{film.id}: the local file differs from the manifest")
        return "kept", dict(recorded)

    remote = find_remote(film, opener)
    out_dir.mkdir(parents=True, exist_ok=True)
    part = out_dir / f"{film.id}.part.mp4"
    try:
        digest = fetch(remote, part, opener)
        if recorded is not None and digest != recorded["sha256"]:
            raise DownloadError(f"{film.id}: the site's file differs from the manifest")
        found = probe(part)
        check_probe(film, found)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    if recorded is not None:
        return "restored", dict(recorded)
    return "downloaded", {
        "video_id": film.video_id,
        "url": remote.url,
        "bytes": remote.size,
        "sha256": digest,
        **asdict(found),
        "downloaded_on": dt.date.today().isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Download the copy detection source films.")
    parser.add_argument("--dry-run", action="store_true", help="check the site, download nothing")
    args = parser.parse_args(argv)

    films = load_films(FILMS).films
    try:
        if args.dry_run:
            total = 0
            for film in films:
                remote = find_remote(film, open_url)
                total += remote.size
                print(f"{film.id}: {film.height} lines, {remote.size:,} bytes")
            free = shutil.disk_usage(".").free
            print(f"total: {total:,} bytes in {len(films)} films; free disk {free / 1e9:.0f} GB")
            return 0
        entries = load_manifest(MANIFEST)
        for film in films:
            start = time.perf_counter()
            action, entry = download_film(film, OUT_DIR, entries.get(film.id), open_url)
            if film.id not in entries:
                entries[film.id] = entry
                save_manifest(MANIFEST, entries)
            print(
                f"{film.id}: {action}, {entry['bytes']:,} bytes, "
                f"{entry['width']}x{entry['height']}, {entry['frames'] / entry['fps']:.1f} s, "
                f"sha256 {entry['sha256'][:12]}, took {time.perf_counter() - start:.0f} s",
                flush=True,
            )
        print(f"{len(films)} films in {OUT_DIR}, manifest {MANIFEST}")
    except (DownloadError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
