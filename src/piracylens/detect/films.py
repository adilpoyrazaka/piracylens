"""Source films for video copy detection.

The film list fixes which openly licensed films are used, with the license and
the credit line of each, before any film is downloaded. This module loads it
under a strict schema and checks every listed film against the selection rule.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

STYLES = frozenset({"animation", "live_action"})
OFFICIAL_DOMAIN = "blender.org"

_TOP = frozenset({"selection", "films", "excluded"})
_SELECTION = frozenset({"candidate_source", "checked_on", "min_height", "min_films"})
_FILM = frozenset(
    {
        "id",
        "title",
        "year",
        "style",
        "license_version",
        "license_url",
        "attribution",
        "video_id",
        "height",
        "duration_s",
        "approx_mb",
        "show_in_demo",
    }
)
_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_VERSION = re.compile(r"[1-4]\.[05]")


class FilmListError(ValueError):
    """Raised when the film list violates the schema or the selection rule."""


@dataclass(frozen=True)
class Film:
    """One source film, licensed under Creative Commons Attribution."""

    id: str
    title: str
    year: int
    style: str
    license_version: str | None
    license_url: str
    attribution: str
    video_id: str
    height: int
    duration_s: int
    approx_mb: int
    show_in_demo: bool


@dataclass(frozen=True)
class FilmList:
    """Validated film list with the titles the rule left out."""

    candidate_source: str
    checked_on: dt.date
    min_height: int
    min_films: int
    films: tuple[Film, ...]
    excluded: tuple[tuple[str, str], ...]


def load_films(path: str | Path) -> FilmList:
    """Read and validate a film list file."""
    with Path(path).open(encoding="utf-8") as f:
        return parse_films(yaml.safe_load(f))


def parse_films(data: Any) -> FilmList:
    """Validate an already parsed film list."""
    top = _mapping(data, _TOP, "top level")
    selection = _mapping(top["selection"], _SELECTION, "selection")
    checked_on = selection["checked_on"]
    if type(checked_on) is not dt.date:
        raise FilmListError("selection.checked_on must be a date")
    min_height = _positive_int(selection, "min_height", "selection")
    min_films = _positive_int(selection, "min_films", "selection")

    films = tuple(_film(item, f"films[{i}]") for i, item in enumerate(_list(top, "films")))
    excluded = []
    for i, item in enumerate(_list(top, "excluded")):
        where = f"excluded[{i}]"
        entry = _mapping(item, frozenset({"title", "reason"}), where)
        excluded.append((_text(entry, "title", where), _text(entry, "reason", where)))

    for film in films:
        if film.height < min_height:
            raise FilmListError(f"{film.id}: height {film.height} is below {min_height}")
    if len(films) < min_films:
        raise FilmListError(f"{len(films)} films listed, the rule needs {min_films}")
    _unique([film.id for film in films], "film id")
    _unique([film.video_id for film in films], "video_id")
    _unique([film.title for film in films] + [title for title, _ in excluded], "title")

    return FilmList(
        candidate_source=_official_url(selection, "candidate_source", "selection"),
        checked_on=checked_on,
        min_height=min_height,
        min_films=min_films,
        films=films,
        excluded=tuple(excluded),
    )


def _film(item: Any, where: str) -> Film:
    obj = _mapping(item, _FILM, where)
    style = _text(obj, "style", where)
    if style not in STYLES:
        raise FilmListError(f"{where}.style must be one of {sorted(STYLES)}")
    version = obj["license_version"]
    if version is not None and not (isinstance(version, str) and _VERSION.fullmatch(version)):
        raise FilmListError(f"{where}.license_version must be null or a quoted version")
    if not isinstance(obj["show_in_demo"], bool):
        raise FilmListError(f"{where}.show_in_demo must be true or false")
    return Film(
        id=_matching(obj, "id", where, _ID),
        title=_text(obj, "title", where),
        year=_positive_int(obj, "year", where),
        style=style,
        license_version=version,
        license_url=_official_url(obj, "license_url", where),
        attribution=_text(obj, "attribution", where),
        video_id=_matching(obj, "video_id", where, _UUID),
        height=_positive_int(obj, "height", where),
        duration_s=_positive_int(obj, "duration_s", where),
        approx_mb=_positive_int(obj, "approx_mb", where),
        show_in_demo=obj["show_in_demo"],
    )


def _mapping(obj: Any, required: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise FilmListError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise FilmListError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj


def _list(obj: Mapping[str, Any], field: str) -> list[Any]:
    if not isinstance(obj[field], list):
        raise FilmListError(f"{field} must be a list")
    return obj[field]


def _text(obj: Mapping[str, Any], field: str, where: str) -> str:
    value = obj[field]
    if not isinstance(value, str) or not value or value != value.strip():
        raise FilmListError(f"{where}.{field} must be non-empty text without outer spaces")
    return value


def _matching(obj: Mapping[str, Any], field: str, where: str, pattern: re.Pattern[str]) -> str:
    value = _text(obj, field, where)
    if not pattern.fullmatch(value):
        raise FilmListError(f"{where}.{field} has an invalid format: {value!r}")
    return value


def _positive_int(obj: Mapping[str, Any], field: str, where: str) -> int:
    value = obj[field]
    if type(value) is not int or value <= 0:
        raise FilmListError(f"{where}.{field} must be a positive integer")
    return value


def _official_url(obj: Mapping[str, Any], field: str, where: str) -> str:
    value = _text(obj, field, where)
    parts = urlsplit(value)
    host = parts.hostname or ""
    if parts.scheme != "https" or not (
        host == OFFICIAL_DOMAIN or host.endswith("." + OFFICIAL_DOMAIN)
    ):
        raise FilmListError(f"{where}.{field} must be an https address on {OFFICIAL_DOMAIN}")
    return value


def _unique(values: list[str], what: str) -> None:
    repeated = sorted({v for v in values if values.count(v) > 1})
    if repeated:
        raise FilmListError(f"repeated {what}: {repeated}")
