"""Tests for the rules of the single reading of the test films."""

import hashlib
from pathlib import Path

import pytest
import yaml

from piracylens.detect.films import load_films
from piracylens.detect.preregistration import load_design
from piracylens.detect.reading_rules import RulesError, load_rules, parse_rules

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULES = CONFIGS / "detection_test_reading.yaml"
DESIGN = CONFIGS / "detection_preregistration.yaml"
FILMS = load_films(CONFIGS / "detection_films.yaml").films
SHA256 = hashlib.sha256(DESIGN.read_bytes()).hexdigest()


def _parse(data: dict):
    return parse_rules(data, FILMS, load_design(DESIGN, FILMS), SHA256)


def _with(path: str, value: object) -> dict:
    data = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    *parents, last = path.split(".")
    section = data
    for name in parents:
        section = section[name]
    section[last] = value
    return data


def test_repo_rules_name_the_compared_networks_and_the_live_action_film():
    rules, design = load_rules(RULES, FILMS, DESIGN)
    assert rules.frozen_network == "ResNet50"
    assert (rules.backbone, rules.unfrozen_blocks, rules.repeat) == ("ResNet50", 1, 0)
    assert rules.live_action_film == "tears-of-steel"
    assert rules.live_action_film in design.split.test
    assert (rules.score_tolerance, rules.decimals_of_gains) == (0.0001, 6)


def test_rules_are_refused_with_another_design_file(tmp_path):
    changed = tmp_path / "design.yaml"
    changed.write_bytes(DESIGN.read_bytes() + b"\n")
    with pytest.raises(RulesError, match="another design file"):
        load_rules(RULES, FILMS, changed)


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.0001, 0.002), "beats_frozen"),
        ((0.0, 0.002), "no_difference_shown"),
        ((-0.001, 0.002), "no_difference_shown"),
        ((-0.002, 0.0), "no_difference_shown"),
        ((-0.002, -0.0001), "worse_than_frozen"),
    ],
)
def test_verdict_needs_the_whole_interval_on_one_side_of_zero(interval, expected):
    rules, _ = load_rules(RULES, FILMS, DESIGN)
    assert rules.verdict(interval) == expected


@pytest.mark.parametrize("interval", [(0.2, 0.1), (float("nan"), 0.1)])
def test_verdict_refuses_what_is_not_an_interval(interval):
    rules, _ = load_rules(RULES, FILMS, DESIGN)
    with pytest.raises(RulesError, match="not an interval"):
        rules.verdict(interval)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("fixed_on", "2026-12-23", "must be a date"),
        ("change_log", None, "must be a list"),
        ("threshold", "set_on_test", "threshold must be"),
        ("verdict.types", "training", "verdict must be"),
        ("verdict.with_pca", True, "verdict must be"),
        ("models.perceptual_hash", "dhash", "perceptual_hash must be"),
        ("models.with_and_without_pca", False, "with_and_without_pca must be"),
        ("models.frozen_network", "VGG16", "not a backbone"),
        ("models.fine_tuned_network.backbone", "VGG16", "not a backbone"),
        ("models.fine_tuned_network.unfrozen_blocks", 3, "not in the design"),
        ("models.fine_tuned_network.unfrozen_blocks", True, "not in the design"),
        ("models.fine_tuned_network.repeat", 1, "repeat must be 0"),
        ("models.fine_tuned_network.repeat", False, "repeat must be 0"),
        ("reported.type_groups", ["all"], "type_groups must be"),
        ("reported.live_action_film", "sintel", "live-action test film"),
        ("validation_check.score_tolerance", 0.1, "between 0 and 0.001"),
        ("validation_check.score_tolerance", 0.0, "between 0 and 0.001"),
        ("reading.after_report_exists", "overwrite", "after_report_exists must be"),
        ("reading.after_scores_exist", "score_again", "after_scores_exist must be"),
        ("reading.decimals_of_gains", 3, "from 4 to 10"),
        ("reading.extra", 1, "unexpected fields"),
    ],
)
def test_changed_rules_are_rejected(path, value, message):
    with pytest.raises(RulesError, match=message):
        _parse(_with(path, value))


def test_missing_section_is_rejected():
    data = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    del data["verdict"]
    with pytest.raises(RulesError, match="missing fields"):
        _parse(data)
