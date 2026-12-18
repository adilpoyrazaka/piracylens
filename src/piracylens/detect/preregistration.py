"""Pre-registered design of the copy detection study.

The design file fixes the film split, the sampling, the distortion types, the
models, the metrics and the evidence rule before any model output exists. This
module loads it under a strict schema, redraws the split from the film list and
refuses to hand out a design whose slots for a step are still empty.
"""

from __future__ import annotations

import datetime as dt
import random
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from piracylens.detect.films import Film

DESIGN = Path("configs/detection_preregistration.yaml")
MAX_DRAWS = 10_000

# Choices the later code relies on; changing one means changing the study.
FIXED: Mapping[str, Any] = {
    "sampling.frames_per_second": 1,
    "sampling.clip_shift_s": 1,
    "models.loss": "triplet",
    "models.with_and_without_pca": True,
    "metrics.main": "mean_average_precision",
    "metrics.business": "copies_found_at_false_alarm_rate",
    "metrics.threshold_from": "all_validation_types_together",
}

# Slots that must be filled before a step may start.
STEP_SLOTS: Mapping[str, tuple[str, ...]] = {
    "frames": ("sampling.cuts_file",),
    "perceptual_hash": ("sampling.cuts_file", "distortions.settings"),
    "frozen_cnn": ("sampling.cuts_file", "distortions.settings", "extras.outside_test"),
    "training": (
        "sampling.cuts_file",
        "distortions.settings",
        "models.training",
        "extras.outside_test",
    ),
}

# Choices the code of the networks relies on.
_NETWORKS_FIXED: Mapping[str, Any] = {
    "picture": "whole_frame_to_square",
    "output": "averaged_last_features",
    "vector_length": "one",
    "pca_whitening": False,
    "pca_fitted_on": "training_catalogue_frames",
    "frozen_network": "best_on_validation_without_pca",
}
_NETWORKS = frozenset({"input_size", "pca_components", "weights_md5", "versions", *_NETWORKS_FIXED})

# Choices the code of the training relies on.
_TRAINING_FIXED: Mapping[str, Any] = {
    "wrong_frame": "semi_hard",
    "distortion": "one_training_type_per_frame",
    "batch_normalization": "frozen",
    "dropout": False,
    "optimizer": "adam",
    "kept": "last_round",
}
_TRAINING_WHOLE = (
    "pairs_per_step",
    "right_frame_within_s",
    "same_film_gap_s",
    "repeats_of_chosen",
    "rounds",
)
_TRAINING_SHARES = ("margin", "learning_rate", "collapsed_at_similarity")
_TRAINING = frozenset({"last_blocks", *_TRAINING_FIXED, *_TRAINING_WHOLE, *_TRAINING_SHARES})

# The outside test whose rules are written down, and the choices its code relies on.
OUTSIDE_TEST = "vsc22"
_OUTSIDE_FIXED: Mapping[str, Any] = {
    "queries": "test",
    "references": "validation",
    "copied_parts_per_query": 1,
    "own_distortions": False,
    "catalogues": ["matched", "all_references"],
    "with_pca": False,
    "resampled_unit": "reference_video",
    "clear_drop": {
        "catalogue": "matched",
        "figures": ["copies_found", "false_alarms"],
        "compared_with": "mean_over_all_types_on_test",
    },
}
_OUTSIDE = frozenset(
    {
        "ground_truth_sha256",
        "min_copied_part_s",
        "edge_margin_s",
        "catalogue_frames",
        "models",
        "download_attempts",
        *_OUTSIDE_FIXED,
    }
)

_SCHEMA: Mapping[str, frozenset[str]] = {
    "split": frozenset(
        {
            "drawn_test_films",
            "drawn_validation_films",
            "min_minutes",
            "train",
            "validation",
            "test",
        }
    ),
    "sampling": frozenset(
        {
            "frames_per_second",
            "clip_seconds",
            "min_luma_std",
            "cuts_file",
            "clip_shift_s",
            "min_clip_frames",
            "jpeg_quality",
        }
    ),
    "distortions": frozenset({"training", "test_only", "settings"}),
    "models": frozenset(
        {
            "baselines",
            "perceptual_hash",
            "backbones",
            "unfrozen_blocks",
            "choice",
            "loss",
            "with_and_without_pca",
            "networks",
            "training",
        }
    ),
    "metrics": frozenset({"main", "others", "business", "false_alarm_rate", "threshold_from"}),
    "evidence": frozenset({"bootstrap_resamples", "block_seconds", "confidence", "test_reads"}),
    "moment_check": frozenset({"tolerance_s", "models", "with_pca"}),
    "extras": frozenset(
        {"grad_cam_clips", "outside_test_options", "outside_test", "outside_settings"}
    ),
}
_TOP = frozenset({"fixed_on", "seed", "change_log", *_SCHEMA})
_MIN_MINUTES = frozenset({"train", "validation", "drawn_test"})

# Ranges of every distortion type, with the widest limits that still make sense.
_RANGES: Mapping[str, Mapping[str, tuple[float, float]]] = {
    "reencode": {"jpeg_quality": (1, 100)},
    "resize": {"scale": (0.01, 1)},
    "crop": {"kept_share": (0.1, 1)},
    "brightness_contrast": {"contrast": (0.1, 3), "brightness": (-1, 1)},
    "blur": {"sigma_share_of_width": (0.0001, 0.1)},
    "text_overlay": {"height_share": (0.01, 0.5), "opacity": (0.1, 1)},
    "mirror": {},
    "rotation": {"degrees": (0.1, 45)},
    "picture_in_picture": {"scale": (0.05, 1)},
    "screen_recording": {
        "corner_shift": (0.001, 0.4),
        "sigma_share_of_width": (0.0001, 0.1),
        "gamma": (0.1, 5),
    },
}
_WHOLE = frozenset({"jpeg_quality"})

# Lists to draw from; None means any text.
_CHOICES: Mapping[str, Mapping[str, frozenset[str] | None]] = {
    "text_overlay": {
        "positions": frozenset({"top", "center", "bottom"}),
        "colors": frozenset({"white", "black", "red", "green"}),
        "phrases": None,
    },
    "picture_in_picture": {
        "positions": frozenset({"top_left", "top_right", "bottom_left", "bottom_right", "center"}),
    },
}


class DesignError(ValueError):
    """Raised when the design file violates the schema or a needed slot is empty."""


@dataclass(frozen=True)
class Split:
    """Film ids per set, each in alphabetical order."""

    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]


@dataclass(frozen=True)
class Design:
    """Validated design; sections keep the names used in the file."""

    seed: int
    split: Split
    sampling: Mapping[str, Any]
    distortions: Mapping[str, Any]
    models: Mapping[str, Any]
    metrics: Mapping[str, Any]
    evidence: Mapping[str, Any]
    moment_check: Mapping[str, Any]
    extras: Mapping[str, Any]

    def require(self, step: str) -> None:
        """Stop unless every slot the step needs is filled."""
        empty = []
        for slot in STEP_SLOTS[step]:
            section, field = slot.split(".")
            if getattr(self, section)[field] is None:
                empty.append(slot)
        if empty:
            raise DesignError(f"cannot start {step}: empty slots {empty}")


def load_design(path: str | Path, films: Iterable[Film]) -> Design:
    """Read and validate the design file against the film list."""
    with Path(path).open(encoding="utf-8") as f:
        return parse_design(yaml.safe_load(f), films)


def parse_design(data: Any, films: Iterable[Film]) -> Design:
    """Validate an already parsed design document."""
    top = _mapping(data, _TOP, "top level")
    sections = {name: _mapping(top[name], fields, name) for name, fields in _SCHEMA.items()}
    if type(top["fixed_on"]) is not dt.date:
        raise DesignError("fixed_on must be a date")
    if not isinstance(top["change_log"], list):
        raise DesignError("change_log must be a list")
    seed = _positive_int(top, "seed", "top level")
    for name, expected in FIXED.items():
        section, field = name.split(".")
        if sections[section][field] != expected:
            raise DesignError(f"{name} must be {expected!r}")

    sampling, evidence = sections["sampling"], sections["evidence"]
    for name in ("clip_seconds", "min_luma_std", "min_clip_frames", "jpeg_quality"):
        _positive_int(sampling, name, "sampling")
    if sampling["min_clip_frames"] > sampling["clip_seconds"]:
        raise DesignError("sampling.min_clip_frames is more than a clip holds")
    if sampling["jpeg_quality"] > 100:
        raise DesignError("sampling.jpeg_quality must be at most 100")
    for name in ("bootstrap_resamples", "block_seconds", "test_reads"):
        _positive_int(evidence, name, "evidence")
    if evidence["block_seconds"] % sampling["clip_seconds"]:
        raise DesignError("evidence.block_seconds must hold a whole number of clips")
    _share(evidence, "confidence", "evidence")
    _share(sections["metrics"], "false_alarm_rate", "metrics")
    _names(sections["metrics"], "others", "metrics")

    distortions = sections["distortions"]
    seen = _names(distortions, "training", "distortions")
    unseen = _names(distortions, "test_only", "distortions")
    if set(seen) & set(unseen):
        raise DesignError(
            f"distortions both trained and held out: {sorted(set(seen) & set(unseen))}"
        )
    settings = distortions["settings"]
    if settings is not None and (
        not isinstance(settings, dict) or set(settings) != {*seen, *unseen}
    ):
        raise DesignError("distortions.settings must describe exactly the listed types")
    for name, values in (settings or {}).items():
        _distortion(name, values)

    models = sections["models"]
    _names(models, "baselines", "models")
    _names(models, "backbones", "models")
    hashing = _mapping(
        models["perceptual_hash"], frozenset({"input_size", "hash_size"}), "models.perceptual_hash"
    )
    if _positive_int(hashing, "hash_size", "models.perceptual_hash") > _positive_int(
        hashing, "input_size", "models.perceptual_hash"
    ):
        raise DesignError("models.perceptual_hash.hash_size is larger than its input")
    blocks = models["unfrozen_blocks"]
    if (
        not isinstance(blocks, list)
        or not blocks
        or any(type(b) is not int or b < 1 for b in blocks)
    ):
        raise DesignError("models.unfrozen_blocks must list positive integers")
    _fixed(models, {"choice": "simplest_not_clearly_worse"}, "models")
    _networks(models)
    if models["training"] is not None:
        _training(models)

    extras = sections["extras"]
    _positive_int(extras, "grad_cam_clips", "extras")
    options = _names(extras, "outside_test_options", "extras")
    if extras["outside_test"] is not None and extras["outside_test"] not in options:
        raise DesignError(f"extras.outside_test must be one of {list(options)}")
    _outside_test(extras, sampling["clip_seconds"], models["baselines"])

    moments = sections["moment_check"]
    _positive_int(moments, "tolerance_s", "moment_check")
    _fixed(
        moments,
        {"models": [*models["baselines"], "fine_tuned_cnn"], "with_pca": False},
        "moment_check",
    )

    return Design(
        seed=seed,
        split=_split(sections["split"], seed, tuple(films)),
        sampling=sampling,
        distortions=distortions,
        models=models,
        metrics=sections["metrics"],
        evidence=evidence,
        moment_check=moments,
        extras=extras,
    )


def draw_split(films: Iterable[Film], seed: int, rule: Mapping[str, Any]) -> Split:
    """Draw the film split: live action to test, the rest shuffled until it fits."""
    films = tuple(films)
    minutes = {film.id: film.duration_s / 60 for film in films}
    live = [film.id for film in films if film.style == "live_action"]
    drawn = sorted(set(minutes) - set(live))
    n_test = rule["drawn_test_films"]
    n_held = n_test + rule["drawn_validation_films"]
    least = rule["min_minutes"]
    rng = random.Random(seed)
    for _ in range(MAX_DRAWS):
        order = drawn[:]
        rng.shuffle(order)
        test, validation, train = order[:n_test], order[n_test:n_held], order[n_held:]
        if (
            sum(minutes[i] for i in train) >= least["train"]
            and sum(minutes[i] for i in validation) >= least["validation"]
            and sum(minutes[i] for i in test) >= least["drawn_test"]
        ):
            return Split(
                train=tuple(sorted(train)),
                validation=tuple(sorted(validation)),
                test=tuple(sorted(test + live)),
            )
    raise DesignError("no draw reaches the minimum minutes")


def _distortion(name: str, values: Any) -> None:
    where = f"distortions.settings.{name}"
    if name not in _RANGES:
        raise DesignError(f"{where}: unknown distortion type")
    ranges, choices = _RANGES[name], _CHOICES.get(name, {})
    fixed = {"background"} if name == "picture_in_picture" else set()
    obj = _mapping(values, frozenset({*ranges, *choices, *fixed}), where)
    for field, (lowest, highest) in ranges.items():
        kinds = (int,) if field in _WHOLE else (int, float)
        pair = obj[field]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(v) not in kinds for v in pair)
            or not lowest <= pair[0] < pair[1] <= highest
        ):
            raise DesignError(
                f"{where}.{field} must be a rising pair between {lowest} and {highest}"
            )
    for field, allowed in choices.items():
        unknown = set(_names(obj, field, where)) - (allowed or set(obj[field]))
        if unknown:
            raise DesignError(f"{where}.{field} has unknown names {sorted(unknown)}")
    if fixed and obj["background"] != "color_gradient":
        raise DesignError(f"{where}.background must be 'color_gradient'")


def _networks(models: Mapping[str, Any]) -> None:
    where = "models.networks"
    rules = _mapping(models["networks"], _NETWORKS, where)
    _fixed(rules, _NETWORKS_FIXED, where)
    for field in ("input_size", "pca_components"):
        _positive_int(rules, field, where)
    hashes = _mapping(rules["weights_md5"], frozenset(models["backbones"]), f"{where}.weights_md5")
    for name, digest in hashes.items():
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{32}", digest):
            raise DesignError(f"{where}.weights_md5.{name} must be an MD5 in lower case")
    versions = _mapping(rules["versions"], frozenset({"tensorflow", "keras"}), f"{where}.versions")
    for name, version in versions.items():
        if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise DesignError(f"{where}.versions.{name} must be a full version")


def _training(models: Mapping[str, Any]) -> None:
    where = "models.training"
    rules = _mapping(models["training"], _TRAINING, where)
    _fixed(rules, _TRAINING_FIXED, where)
    for field in _TRAINING_WHOLE:
        _positive_int(rules, field, where)
    for field in _TRAINING_SHARES:
        _share(rules, field, where)
    if rules["same_film_gap_s"] <= rules["right_frame_within_s"]:
        raise DesignError(f"{where}.same_film_gap_s must be more than right_frame_within_s")
    blocks = _mapping(rules["last_blocks"], frozenset(models["backbones"]), f"{where}.last_blocks")
    for name, steps in blocks.items():
        if not isinstance(steps, list) or len(steps) != max(models["unfrozen_blocks"]):
            raise DesignError(f"{where}.last_blocks.{name} must list one entry per unfrozen block")
        names = [layer for step in steps if isinstance(step, list) for layer in step]
        if (
            not all(isinstance(step, list) and step for step in steps)
            or not all(isinstance(layer, str) and layer for layer in names)
            or len(set(names)) != len(names)
        ):
            raise DesignError(f"{where}.last_blocks.{name} must hold lists of distinct names")


def _outside_test(extras: Mapping[str, Any], clip_seconds: int, baselines: list[str]) -> None:
    where = "extras.outside_settings"
    if extras["outside_test"] is None and extras["outside_settings"] is None:
        return
    if extras["outside_test"] != OUTSIDE_TEST or extras["outside_settings"] is None:
        raise DesignError(f"{where} must be filled together with outside_test: {OUTSIDE_TEST}")
    rules = _mapping(extras["outside_settings"], _OUTSIDE, where)
    _fixed(rules, _OUTSIDE_FIXED, where)
    for field in ("min_copied_part_s", "catalogue_frames", "download_attempts"):
        _positive_int(rules, field, where)
    margin = _share(rules, "edge_margin_s", where)
    if rules["min_copied_part_s"] < clip_seconds + 2 * margin:
        raise DesignError(f"{where}.min_copied_part_s is too short for a clip and its margins")
    if rules["models"] != [*baselines, "fine_tuned_cnn"]:
        raise DesignError(f"{where}.models must be the baselines and the fine-tuned network")
    digest = rules["ground_truth_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DesignError(f"{where}.ground_truth_sha256 must be a SHA-256 in lower case")


def _split(section: Mapping[str, Any], seed: int, films: tuple[Film, ...]) -> Split:
    _positive_int(section, "drawn_test_films", "split")
    _positive_int(section, "drawn_validation_films", "split")
    least = _mapping(section["min_minutes"], _MIN_MINUTES, "split.min_minutes")
    for name in _MIN_MINUTES:
        _positive_int(least, name, "split.min_minutes")
    listed = Split(
        train=_names(section, "train", "split"),
        validation=_names(section, "validation", "split"),
        test=_names(section, "test", "split"),
    )
    if listed != draw_split(films, seed, section):
        raise DesignError("split: the listed films are not the ones the rule draws")
    return listed


def _fixed(obj: Mapping[str, Any], expected: Mapping[str, Any], where: str) -> None:
    for field, value in expected.items():
        if type(obj[field]) is not type(value) or obj[field] != value:
            raise DesignError(f"{where}.{field} must be {value!r}")


def _mapping(obj: Any, required: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise DesignError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise DesignError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj


def _positive_int(obj: Mapping[str, Any], field: str, where: str) -> int:
    value = obj[field]
    if type(value) is not int or value <= 0:
        raise DesignError(f"{where}.{field} must be a positive integer")
    return value


def _share(obj: Mapping[str, Any], field: str, where: str) -> float:
    value = obj[field]
    if type(value) is not float or not 0 < value < 1:
        raise DesignError(f"{where}.{field} must be a number between 0 and 1")
    return value


def _names(obj: Mapping[str, Any], field: str, where: str) -> tuple[str, ...]:
    value = obj[field]
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(v, str) or not v for v in value)
    ):
        raise DesignError(f"{where}.{field} must be a non-empty list of names")
    if len(set(value)) != len(value):
        raise DesignError(f"{where}.{field} repeats a name")
    return tuple(value)
