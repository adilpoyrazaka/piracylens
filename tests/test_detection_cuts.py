"""Tests for the cut list and its loader."""

from pathlib import Path

import pytest
import yaml

from piracylens.detect.cuts import Cut, CutListError, kept_seconds, load_cuts, parse_cuts
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import DesignError, load_design

REPO_ROOT = Path(__file__).resolve().parents[1]
CUTS = REPO_ROOT / "configs" / "detection_cuts.yaml"
FILMS = load_films(REPO_ROOT / "configs" / "detection_films.yaml").films


def _raw() -> dict:
    return yaml.safe_load(CUTS.read_text(encoding="utf-8"))


def test_design_points_to_the_cut_list_and_allows_frames_only():
    design = load_design(REPO_ROOT / "configs" / "detection_preregistration.yaml", FILMS)
    assert REPO_ROOT / design.sampling["cuts_file"] == CUTS
    design.require("frames")
    with pytest.raises(DesignError, match="cannot start training"):
        design.require("training")


def test_repo_list_cuts_the_credits_of_every_film():
    cuts = load_cuts(CUTS, FILMS)
    assert set(cuts) == {film.id for film in FILMS}
    assert all(any(c.reason == "credits" for c in film_cuts) for film_cuts in cuts.values())


def test_scenes_after_the_credits_are_kept():
    cuts = load_cuts(CUTS, FILMS)
    assert kept_seconds(cuts["glass-half"], 194)[-4:] == [171, 186, 187, 188]
    assert kept_seconds(cuts["big-buck-bunny"], 635)[-17:-15] == [494, 619]


def test_kept_seconds_excludes_start_and_includes_end():
    cuts = [Cut(0, 2, "title"), Cut(4, 5, "title"), Cut(7, None, "credits")]
    assert kept_seconds(cuts, 10) == [2, 3, 5, 6]
    assert kept_seconds([], 3) == [0, 1, 2]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([{"start": 5, "end": 5, "reason": "title"}], "after start"),
        ([{"start": -1, "end": 5, "reason": "title"}], "whole number"),
        ([{"start": 1.5, "end": 5, "reason": "title"}], "whole number"),
        ([{"start": 0, "end": 5, "reason": "boring"}], "reason must be"),
        ([{"start": 0, "end": 5}], "missing fields"),
        ([{"start": 0, "end": 700, "reason": "credits"}], "beyond the film"),
        ([{"start": 700, "end": None, "reason": "credits"}], "beyond the film"),
        (
            [
                {"start": 0, "end": 9, "reason": "title"},
                {"start": 8, "end": 12, "reason": "title"},
            ],
            "overlaps",
        ),
        (
            [
                {"start": 9, "end": None, "reason": "credits"},
                {"start": 20, "end": 30, "reason": "credits"},
            ],
            "overlaps",
        ),
        ("none", "must be a list"),
    ],
)
def test_invalid_cuts_are_rejected(items, message):
    data = _raw()
    data["cuts"]["big-buck-bunny"] = items
    with pytest.raises(CutListError, match=message):
        parse_cuts(data, FILMS)


def test_missing_film_is_rejected():
    data = _raw()
    del data["cuts"]["spring"]
    with pytest.raises(CutListError, match="spring"):
        parse_cuts(data, FILMS)


def test_check_date_must_be_a_date():
    data = _raw()
    data["checked_on"] = "2026-12-16"
    with pytest.raises(CutListError, match="must be a date"):
        parse_cuts(data, FILMS)
