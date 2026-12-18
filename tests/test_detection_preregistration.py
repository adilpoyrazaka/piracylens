"""Tests for the copy detection design file and its loader."""

import dataclasses
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

from piracylens.detect.films import load_films
from piracylens.detect.preregistration import (
    DesignError,
    draw_split,
    load_design,
    parse_design,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DESIGN = CONFIGS / "detection_preregistration.yaml"
FILMS = load_films(CONFIGS / "detection_films.yaml").films


def _raw() -> dict:
    return yaml.safe_load(DESIGN.read_text(encoding="utf-8"))


def _filled() -> dict:
    data = _raw()
    data["sampling"]["cuts_file"] = "configs/cuts.yaml"
    return data


def test_repo_split_uses_every_film_once():
    split = load_design(DESIGN, FILMS).split
    listed = split.train + split.validation + split.test
    assert sorted(listed) == sorted(film.id for film in FILMS)
    assert "tears-of-steel" in split.test


def test_split_does_not_depend_on_the_order_of_the_film_list():
    rule = _raw()["split"]
    seed = _raw()["seed"]
    assert draw_split(reversed(FILMS), seed, rule) == draw_split(FILMS, seed, rule)


def test_swapped_films_are_rejected():
    data = _raw()
    split = data["split"]
    split["train"] = sorted([*split["train"][1:], "sintel"])
    split["test"] = sorted([f for f in split["test"] if f != "sintel"] + ["big-buck-bunny"])
    with pytest.raises(DesignError, match="not the ones the rule draws"):
        parse_design(data, FILMS)


def test_impossible_minimum_is_rejected():
    rule = _raw()["split"]
    rule["min_minutes"]["train"] = 90
    with pytest.raises(DesignError, match="no draw reaches"):
        draw_split(FILMS, 1, rule)


def test_every_live_action_film_goes_to_test():
    films = [
        dataclasses.replace(f, style="live_action") if f.id == "the-daily-dweebs" else f
        for f in FILMS
    ]
    split = draw_split(films, 1, _raw()["split"])
    assert {"tears-of-steel", "the-daily-dweebs"} <= set(split.test)


@pytest.mark.parametrize(
    ("section", "slot", "steps"),
    [
        ("sampling", "cuts_file", ("frames", "perceptual_hash", "frozen_cnn", "training")),
        ("distortions", "settings", ("perceptual_hash", "frozen_cnn", "training")),
        ("models", "training", ("training",)),
        ("extras", "outside_test", ("frozen_cnn", "training")),
    ],
)
def test_step_is_refused_while_its_slot_is_empty(section, slot, steps):
    complete = parse_design(_filled(), FILMS)
    data = _filled()
    data[section][slot] = None
    if slot == "outside_test":
        data["extras"]["outside_settings"] = None
    design = parse_design(data, FILMS)
    for step in ("frames", "perceptual_hash", "frozen_cnn", "training"):
        complete.require(step)
        if step in steps:
            with pytest.raises(DesignError, match=f"{section}.{slot}"):
                design.require(step)
        else:
            design.require(step)


@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("sampling", "frames_per_second", 2, "frames_per_second must be 1"),
        ("sampling", "clip_shift_s", 0, "clip_shift_s must be 1"),
        ("sampling", "min_clip_frames", 11, "more than a clip holds"),
        ("sampling", "jpeg_quality", 101, "at most 100"),
        ("sampling", "min_luma_std", 0, "positive integer"),
        ("sampling", "clip_seconds", 7, "whole number of clips"),
        ("sampling", "extra", 1, "unexpected fields"),
        ("distortions", "test_only", ["mirror", "crop"], "both trained and held out"),
        ("distortions", "training", ["crop", "crop"], "repeats a name"),
        ("distortions", "settings", {"crop": {}}, "exactly the listed types"),
        ("models", "backbones", [], "non-empty list"),
        ("models", "unfrozen_blocks", [0], "positive integers"),
        ("models", "loss", "softmax", "models.loss must be"),
        ("models", "perceptual_hash", {"input_size": 32}, "missing fields"),
        ("models", "perceptual_hash", {"input_size": 4, "hash_size": 8}, "larger than its input"),
        ("metrics", "threshold_from", "each_type", "threshold_from must be"),
        ("metrics", "main", "roc_auc", "metrics.main must be"),
        ("metrics", "false_alarm_rate", 5, "between 0 and 1"),
        ("evidence", "confidence", 1.0, "between 0 and 1"),
        ("evidence", "test_reads", True, "positive integer"),
        ("extras", "outside_test", "other", "must be one of"),
    ],
)
def test_invalid_values_are_rejected(section, field, value, message):
    data = _filled()
    data[section][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("queries", "train", "queries must be"),
        ("references", "train", "references must be"),
        ("copied_parts_per_query", 2, "copied_parts_per_query must be"),
        ("copied_parts_per_query", True, "copied_parts_per_query must be"),
        ("own_distortions", True, "own_distortions must be"),
        ("with_pca", 0, "with_pca must be"),
        ("catalogues", ["all_references"], "catalogues must be"),
        ("resampled_unit", "clip", "resampled_unit must be"),
        ("clear_drop", {"catalogue": "all_references"}, "clear_drop must be"),
        ("min_copied_part_s", 10, "too short for a clip"),
        ("edge_margin_s", 0.6, "too short for a clip"),
        ("edge_margin_s", 0, "between 0 and 1"),
        ("catalogue_frames", 0, "positive integer"),
        ("download_attempts", 1.5, "positive integer"),
        ("models", ["fine_tuned_cnn"], "baselines and the fine-tuned"),
        ("ground_truth_sha256", "29CAD4", "SHA-256"),
        ("extra", 1, "unexpected fields"),
    ],
)
def test_invalid_outside_test_rules_are_rejected(field, value, message):
    data = _raw()
    data["extras"]["outside_settings"][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_size", 0, "positive integer"),
        ("pca_components", 25.6, "positive integer"),
        ("picture", "center_crop", "picture must be"),
        ("output", "classes", "output must be"),
        ("vector_length", 1, "vector_length must be"),
        ("pca_whitening", 0, "pca_whitening must be"),
        ("pca_fitted_on", "all_frames", "pca_fitted_on must be"),
        ("frozen_network", "EfficientNetB0", "frozen_network must be"),
        ("weights_md5", {"ResNet50": "0" * 32}, "missing fields"),
        ("weights_md5", {"ResNet50": "0" * 32, "EfficientNetB0": "0" * 31}, "must be an MD5"),
        ("versions", {"tensorflow": "2.21.0"}, "missing fields"),
        ("versions", {"tensorflow": 2.21, "keras": "3.15.1"}, "full version"),
        ("versions", {"tensorflow": "2.21", "keras": "3.15.1"}, "full version"),
        ("extra", 1, "unexpected fields"),
    ],
)
def test_invalid_network_rules_are_rejected(field, value, message):
    data = _raw()
    data["models"]["networks"][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


def test_installed_versions_are_the_ones_of_the_design():
    versions = load_design(DESIGN, FILMS).models["networks"]["versions"]
    assert version("tensorflow-cpu") == versions["tensorflow"]
    assert version("keras") == versions["keras"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("tolerance_s", 0, "positive integer"),
        ("models", ["fine_tuned_cnn"], "models must be"),
        ("with_pca", True, "with_pca must be"),
        ("extra", 1, "unexpected fields"),
    ],
)
def test_invalid_moment_check_is_rejected(field, value, message):
    data = _raw()
    data["moment_check"][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


@pytest.mark.parametrize(
    ("field", "value"),
    [("outside_test", None), ("outside_test", "disc21"), ("outside_settings", None)],
)
def test_outside_test_and_its_rules_come_together(field, value):
    data = _raw()
    data["extras"][field] = value
    with pytest.raises(DesignError, match="filled together"):
        parse_design(data, FILMS)


def test_repo_design_allows_every_step():
    design = load_design(DESIGN, FILMS)
    design.require("perceptual_hash")
    design.require("frozen_cnn")
    design.require("training")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("pairs_per_step", 0, "positive integer"),
        ("rounds", 2.5, "positive integer"),
        ("repeats_of_chosen", -1, "positive integer"),
        ("margin", 0, "between 0 and 1"),
        ("learning_rate", 1, "between 0 and 1"),
        ("collapsed_at_similarity", 1.5, "between 0 and 1"),
        ("wrong_frame", "hardest", "wrong_frame must be"),
        ("distortion", "all_types", "distortion must be"),
        ("batch_normalization", "trained", "batch_normalization must be"),
        ("dropout", 0, "dropout must be"),
        ("optimizer", "sgd", "optimizer must be"),
        ("kept", "best_round", "kept must be"),
        ("same_film_gap_s", 1, "more than right_frame_within_s"),
        ("last_blocks", {"ResNet50": [["a"], ["b"]]}, "missing fields"),
        ("last_blocks", {"ResNet50": [["a"]], "EfficientNetB0": [["a"], ["b"]]}, "one entry per"),
        ("last_blocks", {"ResNet50": [["a"], []], "EfficientNetB0": [["a"], ["b"]]}, "distinct"),
        ("last_blocks", {"ResNet50": [["a"], ["a"]], "EfficientNetB0": [["a"], ["b"]]}, "distinct"),
        ("extra", 1, "unexpected fields"),
    ],
)
def test_invalid_training_rules_are_rejected(field, value, message):
    data = _raw()
    data["models"]["training"][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


def test_the_rule_for_choosing_a_candidate_is_fixed():
    data = _raw()
    data["models"]["choice"] = "highest"
    with pytest.raises(DesignError, match="choice must be"):
        parse_design(data, FILMS)


@pytest.mark.parametrize(
    ("name", "field", "value", "message"),
    [
        ("resize", "scale", [0.33, 0.14], "rising pair"),
        ("resize", "scale", [0.2, 0.2], "rising pair"),
        ("resize", "scale", [0, 0.33], "rising pair"),
        ("resize", "scale", 0.2, "rising pair"),
        ("crop", "kept_share", [0.7, 1.2], "rising pair"),
        ("crop", "kept_share", [0.7, 0.8, 0.9], "rising pair"),
        ("rotation", "degrees", ["5", "15"], "rising pair"),
        ("reencode", "jpeg_quality", [10.5, 40], "rising pair"),
        ("text_overlay", "opacity", [0.6, True], "rising pair"),
        ("text_overlay", "positions", ["top", "left"], "unknown names"),
        ("text_overlay", "phrases", [], "non-empty list"),
        ("picture_in_picture", "background", "catalogue_film", "color_gradient"),
        ("mirror", "degrees", [5, 15], "unexpected fields"),
    ],
)
def test_invalid_distortion_strengths_are_rejected(name, field, value, message):
    data = _raw()
    data["distortions"]["settings"][name][field] = value
    with pytest.raises(DesignError, match=message):
        parse_design(data, FILMS)


def test_missing_strength_and_unknown_type_are_rejected():
    data = _raw()
    del data["distortions"]["settings"]["blur"]["sigma_share_of_width"]
    with pytest.raises(DesignError, match="missing fields"):
        parse_design(data, FILMS)
    data = _raw()
    data["distortions"]["test_only"].append("grayscale")
    data["distortions"]["settings"]["grayscale"] = {}
    with pytest.raises(DesignError, match="unknown distortion type"):
        parse_design(data, FILMS)


@pytest.mark.parametrize(
    ("field", "value"), [("seed", "1"), ("fixed_on", "2026-12-16"), ("change_log", None)]
)
def test_invalid_top_level_values_are_rejected(field, value):
    data = _raw()
    data[field] = value
    with pytest.raises(DesignError, match=field):
        parse_design(data, FILMS)
