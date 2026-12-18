"""Pictures the networks are trained on: distorted clip frames and their right frames.

Everything drawn here depends only on the seed, the repeat and the round, never on
the network, so all candidates see the same pictures in the same order. Only the
films of the training set are read, and only the training types are used.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from piracylens.detect.distort import distort, draw_params
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.networks import prepare
from piracylens.detect.preregistration import Design
from piracylens.detect.validation import read_image

WORKERS = os.cpu_count() or 4


@dataclass(frozen=True)
class Pair:
    """A clip frame, the instant it was taken, and the second of its right frame."""

    film_id: str
    start: int
    second: int
    taken_at: float
    right_second: int


def find_pairs(films: Mapping[str, Any], design: Design) -> tuple[list[Pair], int]:
    """Return one pair per clip frame of the training films, and how many had no right frame."""
    within = design.models["training"]["right_frame_within_s"]
    pairs, without = [], 0
    for film_id in design.split.train:
        catalogue = films[film_id]["catalogue"]
        for clip in films[film_id]["clips"]:
            for second in clip["seconds"]:
                taken_at = second + clip["shift_s"]
                right = min(catalogue, key=lambda s: (abs(s - taken_at), s))
                if abs(right - taken_at) > within:
                    without += 1
                else:
                    pairs.append(Pair(film_id, clip["start"], second, taken_at, right))
    return pairs, without


def round_order(pairs: int, seed: int, repeat: int, number: int) -> list[int]:
    """Return the order of the pairs in one round."""
    order = list(range(pairs))
    random.Random(f"{seed}:training-order:{repeat}:{number}").shuffle(order)
    return order


def drawn_distortion(
    pair: Pair, design: Design, repeat: int, number: int
) -> tuple[str, dict[str, Any]]:
    """Return the type and the strength of the distortion of a pair in one round."""
    types = design.distortions["training"]
    key = f"training-{repeat}-{number}-{pair.film_id}"
    name = random.Random(f"{design.seed}:{key}:{pair.second}").choice(types)
    settings = design.distortions["settings"][name]
    return name, draw_params(name, settings, design.seed, key, pair.second)


def wrong_frames(pairs: list[Pair], gap_s: float) -> np.ndarray:
    """Mark, for every pair of a step, which right frames of the others are wrong for it."""
    films = np.array([p.film_id for p in pairs])
    taken_at = np.array([p.taken_at for p in pairs])
    seconds = np.array([p.right_second for p in pairs])
    far = np.abs(seconds[None, :] - taken_at[:, None]) >= gap_s
    return (films[None, :] != films[:, None]) | far


def distorted_picture(
    pair: Pair, design: Design, frames: Path, repeat: int, number: int
) -> np.ndarray:
    """Return the prepared picture of a pair's clip frame, distorted for one round."""
    name, params = drawn_distortion(pair, design, repeat, number)
    image = read_image(clip_path(frames, pair.film_id, pair.start, pair.second))
    return prepare(distort(name, image, params), design.models["networks"]["input_size"])


def right_pictures(pairs: list[Pair], design: Design, frames: Path) -> np.ndarray:
    """Return the prepared right frame of every pair."""
    size = design.models["networks"]["input_size"]
    with ThreadPoolExecutor(WORKERS) as pool:
        return np.array(
            list(
                pool.map(
                    lambda p: prepare(
                        read_image(catalogue_path(frames, p.film_id, p.right_second)), size
                    ),
                    pairs,
                )
            )
        )


def stored_pictures(
    pairs: list[Pair], design: Design, frames: Path, folder: Path, repeat: int
) -> np.ndarray:
    """Return the distorted pictures of all rounds, made once and then read from disk.

    The array has one entry per round and pair. A stored file is used only if it was
    made from the same pairs, frames and rules.
    """
    size, rounds = design.models["networks"]["input_size"], design.models["training"]["rounds"]
    key = {
        "seed": design.seed,
        "repeat": repeat,
        "rounds": rounds,
        "input_size": size,
        "types": list(design.distortions["training"]),
        "settings": {n: design.distortions["settings"][n] for n in design.distortions["training"]},
        "pairs": len(pairs),
        "frames": hashlib.sha256((frames / "index.json").read_bytes()).hexdigest(),
    }
    path, note = folder / f"pictures_{repeat}.npy", folder / f"pictures_{repeat}.json"
    if path.exists() and note.exists() and json.loads(note.read_text("utf-8")) == key:
        return np.load(path, mmap_mode="r")
    folder.mkdir(parents=True, exist_ok=True)
    note.unlink(missing_ok=True)
    stored = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(rounds, len(pairs), size, size, 3)
    )
    with ThreadPoolExecutor(WORKERS) as pool:
        for number in range(rounds):
            made = pool.map(
                lambda p, n=number: distorted_picture(p, design, frames, repeat, n), pairs
            )
            for i, picture in enumerate(made):
                stored[number, i] = picture
            print(f"pictures of round {number + 1} of {rounds} made", flush=True)
    stored.flush()
    # The note comes last, so a broken-off file is never taken for a complete one.
    note.write_text(json.dumps(key), encoding="utf-8")
    return np.load(path, mmap_mode="r")
