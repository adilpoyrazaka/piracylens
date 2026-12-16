"""Stretches of film left out of the copy detection study.

The cut list names, in whole seconds, the logos, titles and credits that were
found by looking at one picture per second. This module loads it under a strict
schema and lists the seconds of a film that remain.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from piracylens.detect.films import Film

REASONS = frozenset({"opening", "title", "credits"})
_TOP = frozenset({"checked_on", "cuts"})
_CUT = frozenset({"start", "end", "reason"})


class CutListError(ValueError):
    """Raised when the cut list violates the schema or does not fit the films."""


@dataclass(frozen=True)
class Cut:
    """Seconds from start up to, but not including, end; None is the film's end."""

    start: int
    end: int | None
    reason: str


def load_cuts(path: str | Path, films: Iterable[Film]) -> dict[str, tuple[Cut, ...]]:
    """Read and validate a cut list; the result holds every film's cuts in order."""
    with Path(path).open(encoding="utf-8") as f:
        return parse_cuts(yaml.safe_load(f), films)


def parse_cuts(data: Any, films: Iterable[Film]) -> dict[str, tuple[Cut, ...]]:
    """Validate an already parsed cut list."""
    top = _mapping(data, _TOP, "top level")
    if type(top["checked_on"]) is not dt.date:
        raise CutListError("checked_on must be a date")
    films = tuple(films)
    per_film = _mapping(top["cuts"], frozenset(film.id for film in films), "cuts")
    return {film.id: _film_cuts(per_film[film.id], film) for film in films}


def kept_seconds(cuts: Iterable[Cut], seconds: int) -> list[int]:
    """Return the whole seconds in range(seconds) that no cut covers."""
    cuts = tuple(cuts)
    return [
        second
        for second in range(seconds)
        if not any(c.start <= second and (c.end is None or second < c.end) for c in cuts)
    ]


def _film_cuts(items: Any, film: Film) -> tuple[Cut, ...]:
    if not isinstance(items, list):
        raise CutListError(f"{film.id}: cuts must be a list")
    cuts: list[Cut] = []
    free_from = 0
    for i, item in enumerate(items):
        where = f"{film.id}[{i}]"
        obj = _mapping(item, _CUT, where)
        start, end, reason = obj["start"], obj["end"], obj["reason"]
        if type(start) is not int or start < 0:
            raise CutListError(f"{where}.start must be a whole number of seconds")
        if end is not None and (type(end) is not int or end <= start):
            raise CutListError(f"{where}.end must be null or a whole second after start")
        if max(start, end or 0) >= film.duration_s:
            raise CutListError(f"{where} lies beyond the film's {film.duration_s} s")
        if reason not in REASONS:
            raise CutListError(f"{where}.reason must be one of {sorted(REASONS)}")
        if free_from is None or start < free_from:
            raise CutListError(f"{where} overlaps the previous cut or is out of order")
        free_from = end
        cuts.append(Cut(start=start, end=end, reason=reason))
    return tuple(cuts)


def _mapping(obj: Any, required: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise CutListError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise CutListError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj
