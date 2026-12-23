"""Rules of the single reading of the test films.

The rules file was fixed before any test clip was scored. This module loads it
under a strict schema and refuses it if it does not belong to the design file, or
if it names a model or a film the design does not have.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from piracylens.detect.films import Film
from piracylens.detect.preregistration import DESIGN, Design, load_design

RULES = Path("configs/detection_test_reading.yaml")

# Choices the code of the reading relies on; changing one means changing the rules.
FIXED: Mapping[str, Any] = {
    "threshold": "stored_with_validation_result",
    "verdict": {
        "figure": "gain_in_mean_average_precision",
        "first": "fine_tuned_network",
        "second": "frozen_network",
        "types": "all",
        "with_pca": False,
        "interval_above_zero": "beats_frozen",
        "interval_below_zero": "worse_than_frozen",
        "otherwise": "no_difference_shown",
    },
}
_READING_FIXED: Mapping[str, Any] = {
    "saved_first": "clip_scores_of_all_models",
    "after_scores_exist": "report_only",
    "after_report_exists": "refuse",
}
_REPORTED_FIXED: Mapping[str, Any] = {
    "type_groups": ["all", "training", "test_only"],
    "per_type": True,
    "per_film": True,
    "undistorted_reference": True,
    "moment_check": True,
    "gains_over_perceptual_hash": True,
}
_TOP = frozenset(
    {
        "fixed_on",
        "design_sha256",
        "models",
        "reported",
        "validation_check",
        "reading",
        "change_log",
        *FIXED,
    }
)
_MODELS = frozenset(
    {"perceptual_hash", "frozen_network", "fine_tuned_network", "with_and_without_pca"}
)


class RulesError(ValueError):
    """Raised when the rules file violates the schema or does not fit the design."""


@dataclass(frozen=True)
class ReadingRules:
    """Validated rules of the reading."""

    frozen_network: str
    backbone: str
    unfrozen_blocks: int
    repeat: int
    live_action_film: str
    score_tolerance: float
    decimals_of_gains: int

    def verdict(self, interval: tuple[float, float]) -> str:
        """Return what the interval of the deciding gain says, in the words of the rules."""
        low, high = interval
        if not low <= high:
            raise RulesError(f"not an interval: {interval}")
        words = FIXED["verdict"]
        if low > 0:
            return words["interval_above_zero"]
        if high < 0:
            return words["interval_below_zero"]
        return words["otherwise"]


def load_rules(
    path: str | Path, films: Iterable[Film], design_path: str | Path = DESIGN
) -> tuple[ReadingRules, Design]:
    """Read the rules with the design file they belong to."""
    films = tuple(films)
    design = load_design(design_path, films)
    design_sha256 = hashlib.sha256(Path(design_path).read_bytes()).hexdigest()
    with Path(path).open(encoding="utf-8") as f:
        return parse_rules(yaml.safe_load(f), films, design, design_sha256), design


def parse_rules(
    data: Any, films: Iterable[Film], design: Design, design_sha256: str
) -> ReadingRules:
    """Validate an already parsed rules document against the films and the design."""
    top = _mapping(data, _TOP, "top level")
    if type(top["fixed_on"]) is not dt.date:
        raise RulesError("fixed_on must be a date")
    if not isinstance(top["change_log"], list):
        raise RulesError("change_log must be a list")
    if top["design_sha256"] != design_sha256:
        raise RulesError("the rules belong to another design file")
    _fixed(top, FIXED, "top level")

    models = _mapping(top["models"], _MODELS, "models")
    _fixed(models, {"perceptual_hash": "phash", "with_and_without_pca": True}, "models")
    where = "models.fine_tuned_network"
    tuned = _mapping(
        models["fine_tuned_network"], frozenset({"backbone", "unfrozen_blocks", "repeat"}), where
    )
    for name in (models["frozen_network"], tuned["backbone"]):
        if name not in design.models["backbones"]:
            raise RulesError(f"models: {name!r} is not a backbone of the design")
    blocks = tuned["unfrozen_blocks"]
    if type(blocks) is not int or blocks not in design.models["unfrozen_blocks"]:
        raise RulesError(f"{where}.unfrozen_blocks is not in the design")
    # The design tests the first version; the repeats only show the spread.
    if type(tuned["repeat"]) is not int or tuned["repeat"] != 0:
        raise RulesError(f"{where}.repeat must be 0")

    reported = _mapping(
        top["reported"], frozenset({"live_action_film", *_REPORTED_FIXED}), "reported"
    )
    _fixed(reported, _REPORTED_FIXED, "reported")
    live = [
        film.id for film in films if film.style == "live_action" and film.id in design.split.test
    ]
    if live != [reported["live_action_film"]]:
        raise RulesError(f"reported.live_action_film must name the live-action test film {live}")

    check = _mapping(top["validation_check"], frozenset({"score_tolerance"}), "validation_check")
    tolerance = check["score_tolerance"]
    if type(tolerance) is not float or not 0 < tolerance <= 0.001:
        raise RulesError("validation_check.score_tolerance must lie between 0 and 0.001")

    reading = _mapping(top["reading"], frozenset({"decimals_of_gains", *_READING_FIXED}), "reading")
    _fixed(reading, _READING_FIXED, "reading")
    decimals = reading["decimals_of_gains"]
    if type(decimals) is not int or not 4 <= decimals <= 10:
        raise RulesError("reading.decimals_of_gains must be a whole number from 4 to 10")

    return ReadingRules(
        frozen_network=models["frozen_network"],
        backbone=tuned["backbone"],
        unfrozen_blocks=blocks,
        repeat=tuned["repeat"],
        live_action_film=reported["live_action_film"],
        score_tolerance=tolerance,
        decimals_of_gains=decimals,
    )


def _fixed(obj: Mapping[str, Any], expected: Mapping[str, Any], where: str) -> None:
    for name, value in expected.items():
        if obj[name] != value:
            raise RulesError(f"{where}.{name} must be {value!r}")


def _mapping(obj: Any, required: frozenset[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise RulesError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise RulesError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj
