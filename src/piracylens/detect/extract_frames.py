"""Extract the undistorted catalogue and clip frames of the copy detection study.

The catalogue holds the frame at every whole second that is not cut. Clips are
taken from the same stretches of film, but at instants shifted against the
catalogue, so that a copy never relies on an identical frame being there. Flat
frames are dropped. Everything is written to a temporary folder that gets its
final name only when all films are done.

Usage (from the repo root):
    python -m piracylens.detect.extract_frames --dry-run
    python -m piracylens.detect.extract_frames
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.cuts import Cut, kept_seconds, load_cuts
from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest, sha256_of
from piracylens.detect.download_films import OUT_DIR as FILM_DIR
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DESIGN, load_design

OUT_DIR = Path("data/interim/detection_frames")
SETS = ("train", "validation", "test")


class ExtractionError(RuntimeError):
    """Raised when a film file or the output folder is not as expected."""


@dataclass(frozen=True)
class Clip:
    """One clip: its first second, its shift and the seconds whose frames it holds."""

    start: int
    shift_s: float
    seconds: tuple[int, ...]


@dataclass(frozen=True)
class FilmFrames:
    """Catalogue seconds and clips of one film."""

    catalogue: tuple[int, ...]
    clips: tuple[Clip, ...]


def clip_shift(seed: int, film_id: str, start: int) -> float:
    """Return the clip's shift in [0, 1) seconds; it depends on nothing else."""
    digest = hashlib.sha256(f"{seed}:shift:{film_id}:{start}".encode()).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


def frame_index(second: int, shift_s: float, fps: float) -> int:
    """Return the number of the frame on screen at second + shift_s."""
    return int((second + shift_s) * fps)


def plan_film(
    film_id: str, cuts: Iterable[Cut], frames: int, fps: float, seed: int, clip_seconds: int
) -> FilmFrames:
    """Lay out the catalogue seconds and the clips of one film."""
    seconds = kept_seconds(cuts, math.ceil(frames / fps))
    kept = set(seconds)
    clips: list[Clip] = []
    free_from = 0
    for start in seconds:
        # The second after the clip must be kept too: a shifted last frame lies
        # between two inspected instants, and a title could start there.
        if start >= free_from and all(start + i in kept for i in range(clip_seconds + 1)):
            clips.append(
                Clip(
                    start=start,
                    shift_s=clip_shift(seed, film_id, start),
                    seconds=tuple(range(start, start + clip_seconds)),
                )
            )
            free_from = start + clip_seconds
    return FilmFrames(catalogue=tuple(seconds), clips=tuple(clips))


def is_flat(image: np.ndarray, min_luma_std: float) -> bool:
    """Tell whether the picture's brightness spread is below the minimum."""
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std()) < min_luma_std


def catalogue_path(folder: Path, film_id: str, second: int) -> Path:
    """Return the file of one catalogue frame."""
    return folder / "catalogue" / film_id / f"{second:04d}.jpg"


def clip_path(folder: Path, film_id: str, start: int, second: int) -> Path:
    """Return the file of one clip frame."""
    return folder / "clips" / film_id / f"{start:04d}" / f"{second:04d}.jpg"


def extract_film(
    video: Path,
    film_id: str,
    plan: FilmFrames,
    fps: float,
    sampling: Mapping[str, Any],
    folder: Path,
) -> tuple[FilmFrames, int]:
    """Write the planned frames that are not flat; return what is left and the bytes."""
    targets: dict[int, list[Path]] = {}
    for second in plan.catalogue:
        path = catalogue_path(folder, film_id, second)
        targets.setdefault(frame_index(second, 0, fps), []).append(path)
    for clip in plan.clips:
        for second in clip.seconds:
            path = clip_path(folder, film_id, clip.start, second)
            targets.setdefault(frame_index(second, clip.shift_s, fps), []).append(path)

    written: dict[Path, int] = {}
    options = [cv2.IMWRITE_JPEG_QUALITY, sampling["jpeg_quality"]]
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(targets) + 1):
            if not capture.grab():
                raise ExtractionError(f"{film_id}: the film ends before frame {index}")
            if index not in targets:
                continue
            decoded, image = capture.retrieve()
            if not decoded:
                raise ExtractionError(f"{film_id}: frame {index} cannot be decoded")
            if is_flat(image, sampling["min_luma_std"]):
                continue
            data = cv2.imencode(".jpg", image, options)[1].tobytes()
            for path in targets[index]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                written[path] = len(data)
    finally:
        capture.release()

    clips = []
    for clip in plan.clips:
        paths = {s: clip_path(folder, film_id, clip.start, s) for s in clip.seconds}
        left = tuple(s for s in clip.seconds if paths[s] in written)
        if len(left) >= sampling["min_clip_frames"]:
            clips.append(Clip(start=clip.start, shift_s=clip.shift_s, seconds=left))
            continue
        for second in left:
            written.pop(paths[second])
            paths[second].unlink()
        if left:
            paths[left[0]].parent.rmdir()
    catalogue = tuple(s for s in plan.catalogue if catalogue_path(folder, film_id, s) in written)
    return FilmFrames(catalogue=catalogue, clips=tuple(clips)), sum(written.values())


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Extract the copy detection frames.")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, read no film")
    args = parser.parse_args(argv)

    films = load_films(FILMS).films
    design = load_design(DESIGN, films)
    design.require("frames")
    sampling = design.sampling
    cuts = load_cuts(sampling["cuts_file"], films)
    manifest = load_manifest(MANIFEST)
    set_of = {film_id: name for name in SETS for film_id in getattr(design.split, name)}
    plans = {
        film.id: plan_film(
            film.id,
            cuts[film.id],
            manifest[film.id]["frames"],
            manifest[film.id]["fps"],
            design.seed,
            sampling["clip_seconds"],
        )
        for film in films
    }
    if args.dry_run:
        _print_totals("planned", plans, set_of)
        print(f"free disk {shutil.disk_usage('.').free / 1e9:.0f} GB")
        return 0

    temp = OUT_DIR.with_name(OUT_DIR.name + ".tmp")
    try:
        if OUT_DIR.exists():
            raise ExtractionError(f"{OUT_DIR} exists already; remove it to extract again")
        for film in films:
            path = FILM_DIR / f"{film.id}.mp4"
            if not path.exists() or sha256_of(path) != manifest[film.id]["sha256"]:
                raise ExtractionError(f"{path} is missing or differs from the manifest")
        print(f"{len(films)} films match the manifest", flush=True)
        if temp.exists():
            shutil.rmtree(temp)
        temp.mkdir(parents=True)

        begin = time.perf_counter()
        found: dict[str, FilmFrames] = {}
        total = 0
        for film in films:
            start = time.perf_counter()
            plan = plans[film.id]
            left, size = extract_film(
                FILM_DIR / f"{film.id}.mp4",
                film.id,
                plan,
                manifest[film.id]["fps"],
                sampling,
                temp,
            )
            found[film.id] = left
            total += size
            print(
                f"{film.id} ({set_of[film.id]}): "
                f"catalogue {len(left.catalogue)} of {len(plan.catalogue)}, "
                f"clips {len(left.clips)} of {len(plan.clips)}, "
                f"clip frames {_clip_frames(left)} of {_clip_frames(plan)}, "
                f"{size / 1e6:.0f} MB, {time.perf_counter() - start:.0f} s",
                flush=True,
            )
        index = {
            "seed": design.seed,
            "sampling": dict(sampling),
            "films": {
                film_id: {
                    "set": set_of[film_id],
                    "sha256": manifest[film_id]["sha256"],
                    "fps": manifest[film_id]["fps"],
                    **asdict(left),
                }
                for film_id, left in found.items()
            },
        }
        text = json.dumps(index, indent=1, sort_keys=True) + "\n"
        (temp / "index.json").write_text(text, encoding="utf-8")
        temp.rename(OUT_DIR)
        _print_totals("kept", found, set_of)
        print(
            f"written {OUT_DIR}: {total / 1e9:.2f} GB in {time.perf_counter() - begin:.0f} s, "
            f"index sha256 {hashlib.sha256(text.encode()).hexdigest()[:12]}"
        )
    except (ExtractionError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    return 0


def _clip_frames(film: FilmFrames) -> int:
    return sum(len(clip.seconds) for clip in film.clips)


def _print_totals(label: str, films: Mapping[str, FilmFrames], set_of: Mapping[str, str]) -> None:
    for name in SETS:
        part = [film for film_id, film in films.items() if set_of[film_id] == name]
        print(
            f"{label} {name}: {len(part)} films, "
            f"{sum(len(film.catalogue) for film in part):,} catalogue frames, "
            f"{sum(len(film.clips) for film in part):,} clips, "
            f"{sum(_clip_frames(film) for film in part):,} clip frames"
        )


if __name__ == "__main__":
    raise SystemExit(main())
