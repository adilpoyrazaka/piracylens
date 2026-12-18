"""Pack the frames of the training films into one file, for training on another machine.

The pack holds the frame index and the catalogue and clip frames of the training
films, exactly as the index lists them, and nothing of the validation or test
films, so a network trained elsewhere cannot see them. It is an uncompressed tar
(the frames are JPEG already) with a SHA-256 line for every file, and it is
reproducible: the same frames always give the same pack and the same hash.

Usage (from the repo root):
    python -m piracylens.detect.pack_frames --dry-run
    python -m piracylens.detect.pack_frames training_frames.tar
"""

from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import tarfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DESIGN, load_design
from piracylens.detect.validation import EvaluationError, load_index

SUMS = "training_pack.sha256"


class PackError(RuntimeError):
    """Raised when the pack cannot be made or does not read back intact."""


def training_files(films: Mapping[str, Any], design: Any, frames: Path) -> list[Path]:
    """Return the index and every frame of the training films that the index lists."""
    held_out = set(design.split.validation) | set(design.split.test)
    if held_out & set(design.split.train):
        raise PackError("a training film is also a validation or test film")
    files = [frames / "index.json"]
    for film_id in sorted(design.split.train):
        film = films[film_id]
        files += [catalogue_path(frames, film_id, s) for s in film["catalogue"]]
        files += [
            clip_path(frames, film_id, clip["start"], s)
            for clip in film["clips"]
            for s in clip["seconds"]
        ]
    if len(set(files)) != len(files):
        raise PackError("the index lists a frame twice")
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise PackError(f"{len(missing)} listed files are missing, e.g. {missing[0]}")
    return files


def _member(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = size, 0o644, 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def write_pack(files: list[Path], out: Path) -> str:
    """Write the pack, read it back file by file, and return its SHA-256."""
    if out.exists():
        raise PackError(f"{out} exists; a pack is never overwritten")
    for path in files:
        if path.is_absolute() or ".." in path.parts:
            raise PackError(f"{path} is not a path inside the repo")
    temp = out.with_name(out.name + ".part")
    temp.unlink(missing_ok=True)
    expected = {}
    with tarfile.open(temp, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            data = path.read_bytes()
            expected[path.as_posix()] = hashlib.sha256(data).hexdigest()
            tar.addfile(_member(path.as_posix(), len(data)), io.BytesIO(data))
        listing = "".join(f"{h}  {name}\n" for name, h in expected.items()).encode()
        tar.addfile(_member(SUMS, len(listing)), io.BytesIO(listing))

    seen = set()
    with tarfile.open(temp) as tar:
        for info in tar:
            if info.name == SUMS:
                continue
            data = tar.extractfile(info).read()
            if expected.get(info.name) != hashlib.sha256(data).hexdigest() or info.name in seen:
                temp.unlink()
                raise PackError(f"{info.name} did not read back intact")
            seen.add(info.name)
    if seen != set(expected):
        temp.unlink()
        raise PackError(f"read back {len(seen)} files, expected {len(expected)}")
    temp.rename(out)
    digest = hashlib.sha256()
    with out.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Pack the frames of the training films.")
    parser.add_argument("out", nargs="?", type=Path, help="the tar file to write")
    parser.add_argument("--dry-run", action="store_true", help="list and count, write nothing")
    args = parser.parse_args(argv)
    if not args.dry_run and args.out is None:
        parser.error("give the tar file to write, or --dry-run")

    design = load_design(DESIGN, load_films(FILMS).films)
    try:
        films = load_index(FRAMES, design, load_manifest(MANIFEST))
        files = training_files(films, design, FRAMES)
        size = sum(p.stat().st_size for p in files)
        print(
            f"{len(files):,} files, {size / 1e9:.2f} GB, from the training films "
            f"{', '.join(sorted(design.split.train))}"
        )
        if args.dry_run:
            return 0
        free = shutil.disk_usage(args.out.resolve().parent).free
        if free < 2 * size:
            raise PackError(f"{free / 1e9:.1f} GB free, {2 * size / 1e9:.1f} GB needed")
        digest = write_pack(files, args.out)
    except (EvaluationError, PackError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    print(f"read back {len(files):,} files intact")
    print(f"{args.out.name}: {args.out.stat().st_size:,} bytes, sha256 {digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
