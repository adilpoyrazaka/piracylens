"""Tests for the detection film list and its loader."""

import copy
from pathlib import Path

import pytest
import yaml

from piracylens.detect.films import FilmListError, load_films, parse_films

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "detection_films.yaml"
_DELETE = object()


def _raw() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_repo_list_accounts_for_every_candidate():
    film_list = load_films(CONFIG)
    assert len(film_list.films) == 12
    assert len(film_list.excluded) == 5


def test_repo_list_keeps_live_action_out_of_the_demo():
    films = load_films(CONFIG).films
    assert [f.id for f in films if f.style == "live_action"] == ["tears-of-steel"]
    assert [f.id for f in films if not f.show_in_demo] == ["tears-of-steel"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("height", 536, "below 720"),
        ("height", True, "positive integer"),
        ("year", "2006", "positive integer"),
        ("id", "Elephants Dream", "invalid format"),
        ("video_id", "cccc3e60", "invalid format"),
        ("style", "cartoon", "style must be"),
        ("license_version", 2.5, "license_version"),
        ("license_version", "BY-ND", "license_version"),
        ("license_url", "http://orange.blender.org/press/", "https address"),
        ("license_url", "https://notblender.org/press/", "https address"),
        ("license_url", "https://blender.org.example.com/", "https address"),
        ("attribution", "", "non-empty"),
        ("attribution", " Blender Foundation", "outer spaces"),
        ("show_in_demo", "no", "true or false"),
        ("attribution", _DELETE, "missing fields"),
        ("license", "CC BY", "unexpected fields"),
    ],
)
def test_invalid_film_field_is_rejected(field, value, message):
    data = _raw()
    if value is _DELETE:
        del data["films"][0][field]
    else:
        data["films"][0][field] = value
    with pytest.raises(FilmListError, match=message):
        parse_films(data)


@pytest.mark.parametrize(
    ("field", "message"),
    [("id", "repeated film id"), ("video_id", "repeated video_id"), ("title", "repeated title")],
)
def test_repeated_values_are_rejected(field, message):
    data = _raw()
    data["films"][1][field] = data["films"][0][field]
    with pytest.raises(FilmListError, match=message):
        parse_films(data)


def test_film_cannot_be_listed_and_excluded():
    data = _raw()
    data["excluded"][0]["title"] = data["films"][0]["title"]
    with pytest.raises(FilmListError, match="repeated title"):
        parse_films(data)


def test_too_few_films_are_rejected():
    data = _raw()
    data["films"] = copy.deepcopy(data["films"][:7])
    with pytest.raises(FilmListError, match="the rule needs 8"):
        parse_films(data)


@pytest.mark.parametrize("value", ["2026-12-16", None])
def test_check_date_must_be_a_date(value):
    data = _raw()
    data["selection"]["checked_on"] = value
    with pytest.raises(FilmListError, match="must be a date"):
        parse_films(data)
