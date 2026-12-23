"""Heat maps (Grad-CAM) of the copy detection networks on a few test clips.

The rules are in configs/detection_grad_cam.yaml, fixed before any map was made.
A map shows how much each cell of the last picture layer adds to the similarity
between a distorted picture and the catalogue frame its network ranks first. The
networks average that layer over the picture, so the gradient of the product with
the frame's vector is the same in every cell and the map can be written down
exactly: its cells add up to the similarity.

Usage (from the repo root):
    python -m piracylens.detect.grad_cam
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from piracylens.detect.distort import distort, draw_params
from piracylens.detect.download_films import FILMS, MANIFEST, load_manifest
from piracylens.detect.extract_frames import OUT_DIR as FRAMES
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.fine_tuned import load_trained_model
from piracylens.detect.networks import (
    BATCH,
    NetworkError,
    embed,
    load_pretrained,
    prepare,
    prepare_colours,
)
from piracylens.detect.preregistration import Design
from piracylens.detect.reading_report import FROZEN, TUNED, type_groups
from piracylens.detect.reading_rules import RULES as READING_RULES
from piracylens.detect.reading_rules import RulesError, load_rules
from piracylens.detect.validation import EvaluationError, load_index, read_image, save_json

RULES = Path("configs/detection_grad_cam.yaml")
READING = Path("data/interim/detection/test_reading.json")
OUT_DIR = Path("data/interim/detection/grad_cam")
WORKERS = 8
# Cells may miss the similarity by rounding only.
ROUNDING = 1e-4

# The choices this code carries out; the rules file must say the same.
FIXED: Mapping[str, Any] = {
    "clips": {"drawn_from": "test", "types": "every_type_equally_often", "frame": "middle"},
    "networks": [FROZEN, TUNED],
    "map": {
        "layer": "conv5_block3_out",
        "explained": "similarity_to_first_ranked_catalogue_frame",
        "gradient_of": "product_before_scaling",
        "cells_add_up_to": "similarity",
        "colour_scale": "shared_by_both_networks_per_picture",
    },
    "publishing": {"sheets_in_repository": False, "left_out_in_public": ["tears-of-steel"]},
}

# Sizes of the sheets, in pixels.
CELL = (320, 180)
CAPTION = 24
ROWS_PER_SHEET = 10


@dataclass(frozen=True)
class Drawn:
    """One drawn picture: the middle frame of a clip with its distortion type."""

    film_id: str
    start: int
    second: int
    type_name: str


@dataclass(frozen=True)
class Explained:
    """One network's map of a picture and the catalogue frame it belongs to."""

    cells: np.ndarray
    similarity: float
    frame: int


def check_rules(path: Path) -> None:
    """Stop unless the rules file says what this code does."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"fixed_on", "change_log", *FIXED}:
        raise RulesError(f"{path} has missing or unexpected sections")
    if type(data["fixed_on"]) is not dt.date or not isinstance(data["change_log"], list):
        raise RulesError(f"{path} needs a date and a change log")
    for name, value in FIXED.items():
        if data[name] != value:
            raise RulesError(f"{path}: {name} must be {value}")


def draw(
    clips: Sequence[tuple[str, Mapping[str, Any]]], types: Sequence[str], count: int, seed: int
) -> list[Drawn]:
    """Draw clips without replacement and give every type to equally many of them."""
    if count % len(types):
        raise EvaluationError(f"{count} clips cannot be shared equally by {len(types)} types")
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(clips), size=count, replace=False)
    drawn = []
    # The rows come in random order, so handing out the types in order is random too.
    for position, row in enumerate(rows):
        film_id, clip = clips[row]
        seconds = clip["seconds"]
        name = types[position % len(types)]
        drawn.append(Drawn(film_id, clip["start"], seconds[len(seconds) // 2], name))
    return sorted(drawn, key=lambda d: (types.index(d.type_name), d.film_id, d.start))


def explain(features: np.ndarray, catalogue: np.ndarray) -> Explained:
    """Return the map of one picture from its last picture layer.

    The picture's vector is the mean of the layer over its cells. With a catalogue
    frame's vector of length one, the similarity is their product divided by the
    length of the picture's vector, which is a sum over the cells.
    """
    vector = features.mean(axis=(0, 1))
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise NetworkError("a picture gave an empty or invalid vector")
    similarities = catalogue @ (vector / length)
    frame = int(np.argmax(similarities))
    cells = features @ catalogue[frame] / (features.shape[0] * features.shape[1] * length)
    if abs(cells.sum() - similarities[frame]) > ROUNDING:
        raise NetworkError("the cells of a map do not add up to its similarity")
    return Explained(cells, float(similarities[frame]), frame)


def features_and_vectors(
    model: Any, backbone: str, pictures: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the last picture layer and the vectors of length one of prepared pictures."""
    import keras

    both = keras.Model(model.inputs, [model.get_layer(FIXED["map"]["layer"]).output, model.output])
    parts = [
        both.predict_on_batch(prepare_colours(backbone, pictures[i : i + BATCH]))
        for i in range(0, len(pictures), BATCH)
    ]
    features = np.concatenate([part[0] for part in parts])
    vectors = np.concatenate([part[1] for part in parts])
    if np.abs(features.mean(axis=(1, 2)) - vectors).max() > ROUNDING * np.abs(vectors).max():
        raise NetworkError("the network's vector is not the mean of its last picture layer")
    return features, vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def overlay(image: np.ndarray, cells: np.ndarray, top: float) -> np.ndarray:
    """Lay a map over its picture; top is the value shown in the strongest colour."""
    height, width = image.shape[:2]
    shares = np.clip(cells / top, 0, 1)
    levels = np.rint(255 * shares).astype(np.uint8)
    large = cv2.resize(levels, (width, height), interpolation=cv2.INTER_LINEAR)
    # Over a grey picture, so that every colour in the result comes from the map.
    grey = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(grey, 0.4, cv2.applyColorMap(large, cv2.COLORMAP_INFERNO), 0.6, 0)


def tile(image: np.ndarray, caption: str) -> np.ndarray:
    """Fit a picture into one cell of a sheet, under its caption."""
    scale = min(CELL[0] / image.shape[1], CELL[1] / image.shape[0])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    cell = np.zeros((CELL[1] + CAPTION, CELL[0], 3), dtype=np.uint8)
    left, top = (CELL[0] - size[0]) // 2, CAPTION + (CELL[1] - size[1]) // 2
    cell[top : top + size[1], left : left + size[0]] = small
    font, white = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255)
    cv2.putText(cell, caption, (4, 16), font, 0.4, white, 1, cv2.LINE_AA)
    return cell


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description="Make heat maps for drawn test clips.")
    parser.parse_args(argv)
    cv2.setNumThreads(1)
    begin = time.perf_counter()
    try:
        check_rules(RULES)
        if not READING.exists():
            raise EvaluationError(f"{READING} is missing: read the test films first")
        rules, design = load_rules(READING_RULES, load_films(FILMS).films)
        films = load_index(FRAMES, design, load_manifest(MANIFEST))
        clips = [(f, clip) for f in design.split.test for clip in films[f]["clips"]]
        types = type_groups(design)["all"]
        drawn = draw(clips, types, design.extras["grad_cam_clips"], design.seed)
        settings = design.models["networks"]
        models = {
            FROZEN: (rules.frozen_network, load_pretrained(rules.frozen_network, settings)[0]),
            TUNED: (
                rules.backbone,
                load_trained_model(rules.backbone, rules.unfrozen_blocks, rules.repeat, design),
            ),
        }
        rows = [(f, s) for f in sorted(films) for s in films[f]["catalogue"]]
        params = [_params(item, design) for item in drawn]
        images = [
            distort(
                item.type_name,
                read_image(clip_path(FRAMES, item.film_id, item.start, item.second)),
                chosen,
            )
            for item, chosen in zip(drawn, params, strict=True)
        ]
        explained = _explain_all(models, rows, images, settings["input_size"], begin)
        sheets = _sheets(drawn, images, explained, rows)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for number, sheet in enumerate(sheets, start=1):
            path = OUT_DIR / f"grad_cam_sheet_{number}.png"
            if not cv2.imwrite(str(path), sheet):
                raise OSError(f"{path} could not be written")
            print(f"written {path}")
    except (EvaluationError, NetworkError, RulesError, OSError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        return 1
    entries = []
    for i, item in enumerate(drawn):
        entry: dict[str, Any] = {**vars(item), "params": params[i], "networks": {}}
        for name, results in explained.items():
            film_id, second = rows[results[i].frame]
            entry["networks"][name] = {
                "similarity": results[i].similarity,
                "ranked_first": {"film_id": film_id, "second": second},
                "cells": results[i].cells.tolist(),
            }
            print(
                f"{item.type_name:20}{item.film_id:16}{item.second:>5} s  {name:20}"
                f"{results[i].similarity:.3f}  {film_id} {second} s"
            )
        entries.append(entry)
    save_json(OUT_DIR / "grad_cam.json", {"seed": design.seed, "pictures": entries})
    print(f"written {OUT_DIR / 'grad_cam.json'}, {time.perf_counter() - begin:.0f} s in total")
    return 0


def _params(item: Drawn, design: Design) -> dict[str, Any]:
    settings = design.distortions["settings"][item.type_name]
    return draw_params(item.type_name, settings, design.seed, item.film_id, item.start)


def _explain_all(
    models: Mapping[str, tuple[str, Any]],
    rows: Sequence[tuple[str, int]],
    images: Sequence[np.ndarray],
    input_size: int,
    begin: float,
) -> dict[str, list[Explained]]:
    def catalogue_picture(row: tuple[str, int]) -> np.ndarray:
        return prepare(read_image(catalogue_path(FRAMES, *row)), input_size)

    with ThreadPoolExecutor(WORKERS) as pool:
        catalogue = np.array(list(pool.map(catalogue_picture, rows)))
    pictures = np.array([prepare(image, input_size) for image in images])
    explained = {}
    for name, (backbone, model) in models.items():

        def apply(part: np.ndarray, model: Any = model, backbone: str = backbone) -> np.ndarray:
            return model.predict_on_batch(prepare_colours(backbone, part))

        vectors = embed(apply, catalogue)
        features, _ = features_and_vectors(model, backbone, pictures)
        explained[name] = [explain(part, vectors) for part in features]
        print(f"{name} explained: {time.perf_counter() - begin:.0f} s", flush=True)
    return explained


def _sheets(
    drawn: Sequence[Drawn],
    images: Sequence[np.ndarray],
    explained: Mapping[str, Sequence[Explained]],
    rows: Sequence[tuple[str, int]],
) -> list[np.ndarray]:
    lines = []
    for i, (item, image) in enumerate(zip(drawn, images, strict=True)):
        # One colour scale for both networks, so that their maps can be compared.
        top = max(float(results[i].cells.max()) for results in explained.values())
        tiles = [tile(image, f"{item.type_name} | {item.film_id} {item.second} s")]
        for name, results in explained.items():
            film_id, second = rows[results[i].frame]
            verdict = "right film" if film_id == item.film_id else "WRONG FILM"
            short = name.removesuffix("_network").replace("_", " ")
            tiles.append(
                tile(
                    overlay(image, results[i].cells, top),
                    f"{short}: {results[i].similarity:.3f}, {verdict}",
                )
            )
            frame = read_image(catalogue_path(FRAMES, film_id, second))
            tiles.append(tile(frame, f"ranked first: {film_id} {second} s"))
        lines.append(np.hstack(tiles))
    return [np.vstack(lines[i : i + ROWS_PER_SHEET]) for i in range(0, len(lines), ROWS_PER_SHEET)]


if __name__ == "__main__":
    raise SystemExit(main())
