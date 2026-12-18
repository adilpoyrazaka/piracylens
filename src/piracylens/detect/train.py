"""Train the last blocks of a backbone with a triplet loss, on the training films only.

Nothing is scored here: the command reports the loss, not how well copies are
found. It needs a GPU to finish in reasonable time, and runs from source where the
package cannot be installed (PYTHONPATH=src).

Usage (from the repo root):
    python -m piracylens.detect.train --dry-run
    python -m piracylens.detect.train --backbone ResNet50 --blocks 1
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.films import load_films
from piracylens.detect.networks import NetworkError, embed, load_pretrained, prepare_colours
from piracylens.detect.preregistration import DESIGN, load_design
from piracylens.detect.training_pairs import (
    Pair,
    distorted_picture,
    find_pairs,
    right_pictures,
    round_order,
    stored_pictures,
    wrong_frames,
)
from piracylens.detect.validation import EvaluationError, load_index, save_json

OUT_DIR = Path("data/interim/detection_models")
PICTURES = Path("data/interim/detection_training")


class TrainingError(RuntimeError):
    """Raised when a training has failed technically."""


def unfreeze(model: Any, last_blocks: list[list[str]], blocks: int) -> list[str]:
    """Make the last blocks trainable, except batch normalization; return their layers."""
    from keras.layers import BatchNormalization

    prefixes = tuple(f"{name}_" for step in last_blocks[:blocks] for name in step)
    found = {p for p in prefixes if any(layer.name.startswith(p) for layer in model.layers)}
    if found != set(prefixes):
        raise TrainingError(f"no layers found for {sorted(set(prefixes) - found)}")
    model.trainable = True
    for layer in model.layers:
        layer.trainable = layer.name.startswith(prefixes) and not isinstance(
            layer, BatchNormalization
        )
    return [layer.name for layer in model.layers if layer.trainable_weights]


def triplet_loss(distorted: Any, right: Any, wrong: Any, margin: float) -> tuple[Any, Any]:
    """Return the mean loss of a step and the share of pairs that count in it.

    distorted and right hold one vector of length one per pair; wrong marks which
    right frames of other pairs are wrong frames. The most similar wrong frame is
    used among those less similar than the right frame by less than the margin.
    """
    import tensorflow as tf

    similarity = tf.matmul(distorted, right, transpose_b=True)
    own = tf.linalg.diag_part(similarity)[:, None]
    usable = wrong & (similarity < own) & (similarity > own - margin)
    nearest = tf.reduce_max(tf.where(usable, similarity, -2.0), axis=1)
    counts = tf.cast(tf.reduce_any(usable, axis=1), tf.float32)
    losses = counts * (nearest - own[:, 0] + margin)
    return tf.reduce_sum(losses) / tf.maximum(tf.reduce_sum(counts), 1.0), tf.reduce_mean(counts)


def build_step(model: Any, rules: Mapping[str, Any]) -> Callable[..., tuple[Any, Any]]:
    """Return the function that makes one training step on prepared numbers."""
    import tensorflow as tf
    from keras.optimizers import Adam

    optimizer = Adam(learning_rate=rules["learning_rate"])
    optimizer.build(model.trainable_variables)

    @tf.function(reduce_retracing=True)
    def step(numbers: Any, wrong: Any) -> tuple[Any, Any]:
        with tf.GradientTape() as tape:
            # The same computation as in use: no dropout, stored normalization.
            vectors = tf.math.l2_normalize(model(numbers, training=False), axis=1)
            distorted, right = tf.split(vectors, 2)
            loss, share = triplet_loss(distorted, right, wrong, rules["margin"])
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables, strict=True))
        return loss, share

    return step


def similarity_between_films(vectors: np.ndarray, films: np.ndarray) -> float:
    """Return the mean similarity of frames of different films; near 1 means collapse."""
    similarity = vectors @ vectors.T
    return float(similarity[films[:, None] != films[None, :]].mean())


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Train one candidate network.")
    parser.add_argument("--dry-run", action="store_true", help="time every candidate, save nothing")
    parser.add_argument("--backbone")
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--repeat", type=int, default=0, help="0 is the version that is tested")
    args = parser.parse_args(argv)

    design = load_design(DESIGN, load_films(FILMS).films)
    design.require("training")
    rules = design.models["training"]
    candidates = [
        (b, n) for n in design.models["unfrozen_blocks"] for b in design.models["backbones"]
    ]
    if not args.dry_run and (args.backbone, args.blocks) not in candidates:
        parser.error(f"choose --backbone and --blocks from {candidates}")
    if not 0 <= args.repeat <= rules["repeats_of_chosen"]:
        parser.error(f"--repeat must be 0 to {rules['repeats_of_chosen']}")
    cv2.setNumThreads(1)
    try:
        films = load_index(FRAMES, design, load_manifest(MANIFEST))
        pairs, without = find_pairs(films, design)
        steps = len(pairs) // rules["pairs_per_step"]
        print(
            f"{len(pairs):,} pairs from {len(design.split.train)} training films ({without} clip "
            f"frames without a right frame); {steps} steps per round, {rules['rounds']} rounds"
        )
        if steps == 0:
            raise TrainingError("too few pairs for one step")
        if args.dry_run:
            _dry_run(design, pairs, candidates, steps)
            return 0
        _train(design, pairs, steps, args.backbone, args.blocks, args.repeat)
    except (EvaluationError, NetworkError, TrainingError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    return 0


def _device() -> str:
    import tensorflow as tf

    names = [
        tf.config.experimental.get_device_details(gpu).get("device_name", "GPU")
        for gpu in tf.config.list_physical_devices("GPU")
    ]
    return ", ".join(names) or "no GPU"


def _train(
    design: Any, pairs: list[Pair], steps: int, backbone: str, blocks: int, repeat: int
) -> None:
    rules = design.models["training"]
    name = f"{backbone.lower()}_{blocks}_unfrozen_repeat_{repeat}"
    path = OUT_DIR / f"{name}.keras"
    if path.exists():
        raise TrainingError(f"{path} exists; a trained network is never overwritten")

    model, network = load_pretrained(backbone, design.models["networks"])
    trained = unfreeze(model, rules["last_blocks"][backbone], blocks)
    size = sum(math.prod(w.shape) for w in model.trainable_weights)
    print(f"{name}: {size:,} weights trained in {len(trained)} layers, on {_device()}", flush=True)

    begin = time.perf_counter()
    right = right_pictures(pairs, design, FRAMES)
    pictures = stored_pictures(pairs, design, FRAMES, PICTURES, repeat)
    print(f"pictures ready: {time.perf_counter() - begin:.0f} s", flush=True)
    films = np.array([p.film_id for p in pairs])
    before = similarity_between_films(embed(network, right), films)

    step = build_step(model, rules)
    per_step, history = rules["pairs_per_step"], []
    for number in range(rules["rounds"]):
        started = time.perf_counter()
        order = round_order(len(pairs), design.seed, repeat, number)
        losses, shares = [], []
        for i in range(steps):
            rows = order[i * per_step : (i + 1) * per_step]
            both = np.concatenate([pictures[number][rows], right[rows]])
            wrong = wrong_frames([pairs[r] for r in rows], rules["same_film_gap_s"])
            loss, share = step(prepare_colours(backbone, both), wrong)
            losses.append(float(loss))
            shares.append(float(share))
            if not math.isfinite(losses[-1]):
                raise TrainingError(f"the loss of step {i + 1}, round {number + 1} is not finite")
        history.append({"loss": float(np.mean(losses)), "pairs_counted": float(np.mean(shares))})
        print(
            f"round {number + 1:2}: loss {history[-1]['loss']:.4f}, pairs counted "
            f"{history[-1]['pairs_counted']:.1%}, {time.perf_counter() - started:.0f} s",
            flush=True,
        )

    after = similarity_between_films(embed(network, right), films)
    print(f"similarity between films: {before:.3f} before, {after:.3f} after")
    if after >= rules["collapsed_at_similarity"]:
        raise TrainingError("the vectors have collapsed; nothing was saved")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    temp = OUT_DIR / f"{name}.tmp.keras"
    model.save(temp)
    digest = hashlib.sha256(temp.read_bytes()).hexdigest()
    save_json(
        OUT_DIR / f"{name}.json",
        {
            "backbone": backbone,
            "unfrozen_blocks": blocks,
            "repeat": repeat,
            "sha256": digest,
            "design_sha256": hashlib.sha256(Path(DESIGN).read_bytes()).hexdigest(),
            "versions": design.models["networks"]["versions"],
            "python": platform.python_version(),
            "device": _device(),
            "pairs": len(pairs),
            "weights_trained": size,
            "layers_trained": trained,
            "similarity_between_films": {"before": before, "after": after},
            "rounds": history,
            "seconds": time.perf_counter() - begin,
        },
    )
    os.replace(temp, path)
    print(f"written {path}, sha256 {digest}, {time.perf_counter() - begin:.0f} s in total")


def _dry_run(design: Any, pairs: list[Pair], candidates: list[tuple[str, int]], steps: int) -> None:
    rules = design.models["training"]
    per_step, rounds = rules["pairs_per_step"], rules["rounds"]
    rows = round_order(len(pairs), design.seed, 0, 0)[:per_step]
    chosen = [pairs[r] for r in rows]
    started = time.perf_counter()
    distorted = np.array([distorted_picture(p, design, FRAMES, 0, 0) for p in chosen])
    each = (time.perf_counter() - started) / per_step
    total = len(pairs) * rounds
    cores = os.cpu_count() or 1
    print(
        f"distorted pictures: {each * 1000:.0f} ms each on one core; {total:,} take about "
        f"{each * total / cores / 60:.0f} min on {cores} cores and {total * distorted[0].nbytes / 1e9:.1f} "
        f"GB of disk, once for all candidates"
    )
    both = np.concatenate([distorted, right_pictures(chosen, design, FRAMES)])
    wrong = wrong_frames(chosen, rules["same_film_gap_s"])
    print(f"device: {_device()}")
    for backbone, blocks in candidates:
        model, _ = load_pretrained(backbone, design.models["networks"])
        trained = unfreeze(model, rules["last_blocks"][backbone], blocks)
        step = build_step(model, rules)
        step(prepare_colours(backbone, both), wrong)[0].numpy()
        started = time.perf_counter()
        for _ in range(10):
            loss = float(step(prepare_colours(backbone, both), wrong)[0])
        seconds = (time.perf_counter() - started) / 10
        print(
            f"{backbone}, {blocks} unfrozen: {len(trained)} layers, loss finite "
            f"{math.isfinite(loss)}, {seconds * 1000:.0f} ms per step, about "
            f"{seconds * steps * rounds / 60:.0f} min for {steps * rounds:,} steps",
            flush=True,
        )


if __name__ == "__main__":
    raise SystemExit(main())
