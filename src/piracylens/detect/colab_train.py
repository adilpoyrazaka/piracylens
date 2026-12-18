"""Train networks on a rented GPU, such as Google Colab, from a pack of training frames.

The pack made by pack_frames is copied from a mounted drive, checked against its
hash, unpacked, and every frame is checked against the pack's own list. Each run
is then trained by the training command in a process of its own, and its network
and record are copied back to the drive and checked there. A network already on
the drive is checked and kept, so an interrupted run can simply be started again.

Usage (from the repo root on the GPU machine, without installing the package):
    PYTHONPATH=src python -m piracylens.detect.colab_train \\
        --pack /content/drive/MyDrive/piracylens/piracylens_training_frames.tar \\
        --pack-sha256 <hash printed by pack_frames> \\
        --save /content/drive/MyDrive/piracylens/models \\
        --run ResNet50 1 1 --run ResNet50 1 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

from piracylens.detect.download_films import FILMS
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.films import load_films
from piracylens.detect.fine_tuned import candidates, model_name
from piracylens.detect.pack_frames import SUMS
from piracylens.detect.preregistration import DESIGN, load_design
from piracylens.detect.train import OUT_DIR as MODELS

LOCAL_PACK = Path("data/interim/training_pack.tar")
# TensorFlow's start-up and tracing messages, which say nothing about the run.
NOISE = re.compile(r"^(WARNING|[IWE]\d{4} |To enable the following)|retracing|tf\.function")

Run = tuple[str, int, int]


class ColabError(RuntimeError):
    """Raised when the frames or a trained network are not what they should be."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_runs(runs: list[Run], design: Any) -> None:
    """Stop unless every run is a candidate of the design and a valid repeat."""
    repeats = design.models["training"]["repeats_of_chosen"]
    for backbone, blocks, repeat in runs:
        if (backbone, blocks) not in candidates(design) or not 0 <= repeat <= repeats:
            raise ColabError(f"{backbone} {blocks} {repeat} is not a run of the design file")


def frames_intact() -> bool:
    """Return whether unpacked frames are present and every one has its listed hash."""
    if not Path(SUMS).exists() or not (FRAMES / "index.json").exists():
        return False
    for line in Path(SUMS).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if not path.is_file() or sha256_of(path) != digest:
            return False
    return True


def unpack(pack: Path, expected: str) -> int:
    """Copy the pack, check its hash, unpack it and check every file; return the count."""
    if not pack.exists():
        raise ColabError(f"{pack} not found; is the drive mounted?")
    LOCAL_PACK.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pack, LOCAL_PACK)
    try:
        found = sha256_of(LOCAL_PACK)
        if found != expected:
            raise ColabError(f"the pack has the hash {found[:12]}, expected {expected[:12]}")
        with tarfile.open(LOCAL_PACK) as tar:
            # The data filter refuses absolute paths, links and anything outside the folder.
            tar.extractall(".", filter="data")
    finally:
        LOCAL_PACK.unlink(missing_ok=True)
    if not frames_intact():
        raise ColabError("an unpacked file does not have the hash in the pack's list")
    return len(Path(SUMS).read_text(encoding="utf-8").splitlines())


def train(run: Run) -> int:
    """Train one run in a process of its own, print its lines as they come, return its code."""
    backbone, blocks, repeat = run
    command = [sys.executable, "-u", "-m", "piracylens.detect.train"]
    command += ["--backbone", backbone, "--blocks", str(blocks), "--repeat", str(repeat)]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, ["src", os.environ.get("PYTHONPATH")])),
    }
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            if not NOISE.search(line):
                print(line, end="", flush=True)
    return process.returncode


def saved_intact(folder: Path, name: str) -> bool:
    """Return whether a network and its record are in the folder and agree on the hash."""
    network, record = folder / f"{name}.keras", folder / f"{name}.json"
    if not network.exists() or not record.exists():
        return False
    expected = json.loads(record.read_text(encoding="utf-8"))["sha256"]
    if sha256_of(network) != expected:
        raise ColabError(f"{network} does not have the hash of its record; remove both by hand")
    return True


def copy_back(name: str, save: Path) -> str:
    """Copy a trained network and its record to the drive and check the copy."""
    save.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".keras"):
        temp = save / f"{name}{suffix}.part"
        shutil.copyfile(MODELS / f"{name}{suffix}", temp)
        os.replace(temp, save / f"{name}{suffix}")
    if not saved_intact(save, name):
        raise ColabError(f"the copy of {name} on the drive is incomplete")
    return sha256_of(save / f"{name}.keras")


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Train networks on a GPU machine from a pack.")
    parser.add_argument("--pack", type=Path, required=True, help="the pack on the mounted drive")
    parser.add_argument("--pack-sha256", required=True, help="the hash pack_frames printed")
    parser.add_argument("--save", type=Path, required=True, help="folder on the drive")
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        required=True,
        metavar=("BACKBONE", "BLOCKS", "REPEAT"),
        help="one network to train; give it once per network",
    )
    args = parser.parse_args(argv)
    try:
        runs = [(b, int(n), int(r)) for b, n, r in args.run]
    except ValueError:
        parser.error("BLOCKS and REPEAT must be whole numbers")

    try:
        check_runs(runs, load_design(DESIGN, load_films(FILMS).films))
        if frames_intact():
            print("frames already unpacked and intact", flush=True)
        else:
            print(f"{unpack(args.pack, args.pack_sha256):,} frames unpacked and intact", flush=True)
        for run in runs:
            name = model_name(*run)
            if saved_intact(args.save, name):
                print(f"== {name} already on the drive and intact, skipped", flush=True)
                continue
            print(f"== {name}", flush=True)
            if train(run) != 0:
                raise ColabError(f"the training of {name} stopped; nothing of it was copied")
            print(f"== {name} copied to the drive: {copy_back(name, args.save)[:12]}", flush=True)
    except (ColabError, OSError, tarfile.TarError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    print("ALL RUNS DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
