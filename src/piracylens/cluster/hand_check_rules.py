"""Rules of the hand check of the truth.

The rules file was fixed before any pair was drawn. This module loads it under a strict schema
and refuses it if it does not belong to the design file.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration, load_preregistration
from piracylens.cluster.tables import sha256

RULES = Path("configs/cluster_hand_check.yaml")
LABELS = ("same", "different", "cannot_tell")

# Choices the code of the check relies on; changing one means changing the rules.
FIXED: Mapping[str, Mapping[str, Any]] = {
    "draw": {
        "order": "random_site_then_random_partner",
        "same_pairs_from": "all_same_origin_pairs",
        "different_pairs_from": "pairs_joined_by_the_claim_method_or_the_baseline",
        "drawn_first": "same",
        "families": "used_once_over_all_pairs",
    },
    "shown": {
        "choice": "first_in_one_random_order_for_all_sites",
        "listed": "alphabetically",
        "site_names": "hidden",
        "text": "escaped_without_links",
    },
    "labels": {"labellers": ["person", "ai_model"], "method": "by_reading"},
    "blindness": {
        "answers": "hash_printed_only",
        "before_comparison": "hashes_of_both_label_files_exchanged",
    },
    "report": {
        "halves": "separately",
        "agreement": "share_of_decided_labels",
        "interval": "wilson",
        "between_labellers": True,
        "pass_mark": "none",
    },
}
_READ = {"shown": {"min_name_length"}, "labels": set(LABELS), "report": {"confidence"}}


class RulesError(ValueError):
    """Raised when the rules file violates the schema or does not fit the design."""


@dataclass(frozen=True)
class HandCheckRules:
    """Validated rules of the hand check."""

    labellers: tuple[str, ...]
    # What each label means, in the words shown to the labellers.
    meaning: Mapping[str, str]
    min_name_length: int
    confidence: float


def load_rules(
    path: str | Path = RULES, design_path: str | Path = DEFAULT_PATH
) -> tuple[HandCheckRules, Preregistration]:
    """Read the rules with the design file they belong to."""
    design = load_preregistration(design_path)
    with Path(path).open(encoding="utf-8") as f:
        return parse_rules(yaml.safe_load(f), sha256(Path(design_path))), design


def parse_rules(data: Any, design_sha256: str) -> HandCheckRules:
    """Validate an already parsed rules document against the hash of the design file."""
    top = _mapping(data, {"fixed_on", "design_sha256", "change_log", *FIXED}, "top level")
    try:
        dt.date.fromisoformat(top["fixed_on"])
    except (TypeError, ValueError) as exc:
        raise RulesError("fixed_on must be a date in quotes") from exc
    if not isinstance(top["change_log"], list):
        raise RulesError("change_log must be a list")
    if top["design_sha256"] != design_sha256:
        raise RulesError("the rules belong to another design file")
    for section, expected in FIXED.items():
        found = _mapping(top[section], set(expected) | _READ.get(section, set()), section)
        for name, value in expected.items():
            # Compared as text, because 1 == True in Python.
            if json.dumps(found[name], default=repr) != json.dumps(value):
                raise RulesError(f"{section}.{name} must be {value!r}")

    length = top["shown"]["min_name_length"]
    if type(length) is not int or length < 1:
        raise RulesError("shown.min_name_length must be a whole number of at least 1")
    meaning = {label: top["labels"][label] for label in LABELS}
    for label, text in meaning.items():
        if not isinstance(text, str) or not text.strip():
            raise RulesError(f"labels.{label} needs a description")
    confidence = top["report"]["confidence"]
    if type(confidence) is not float or not 0.5 <= confidence < 1:
        raise RulesError("report.confidence must lie between 0.5 and 1")
    return HandCheckRules(
        labellers=tuple(FIXED["labels"]["labellers"]),
        meaning=meaning,
        min_name_length=length,
        confidence=confidence,
    )


def _mapping(obj: Any, required: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise RulesError(f"{where} must be a mapping")
    missing = sorted(required - set(obj))
    extra = sorted(str(k) for k in set(obj) - required)
    if missing or extra:
        raise RulesError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj
