"""Tests for the rules of the hand check."""

import copy
from pathlib import Path

import pytest
import yaml

from piracylens.cluster.hand_check_rules import FIXED, RulesError, load_rules, parse_rules
from piracylens.cluster.tables import sha256

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
RULES = CONFIGS / "cluster_hand_check.yaml"
DESIGN = CONFIGS / "cluster_preregistration.yaml"


@pytest.fixture
def document():
    return yaml.safe_load(RULES.read_text(encoding="utf-8"))


def _parse(document):
    return parse_rules(document, sha256(DESIGN))


def test_the_committed_rules_fit_the_design():
    rules, design = load_rules(RULES, DESIGN)
    assert rules.labellers == ("person", "ai_model")
    assert (rules.min_name_length, rules.confidence) == (4, 0.95)
    assert list(rules.meaning) == ["same", "different", "cannot_tell"]
    assert len(rules.labellers) == 2
    h = design.hand_check
    assert (h.same_pairs, h.different_pairs, h.addresses_shown_per_site) == (50, 50, 20)


def test_rules_for_another_design_are_refused(document):
    with pytest.raises(RulesError, match="another design"):
        parse_rules(document, "0" * 64)


@pytest.mark.parametrize("where", [(s, f) for s, fields in FIXED.items() for f in fields])
def test_a_changed_choice_is_refused(document, where):
    section, field = where
    document[section][field] = 1 if FIXED[section][field] is True else "other"
    with pytest.raises(RulesError, match=f"{section}.{field}"):
        _parse(document)


@pytest.mark.parametrize("section", [None, *FIXED])
def test_missing_and_unknown_fields_are_refused(document, section):
    for change in ("missing", "extra"):
        changed = copy.deepcopy(document)
        part = changed if section is None else changed[section]
        if change == "missing":
            part.pop(next(iter(part)))
        else:
            part["surprise"] = 1
        with pytest.raises(RulesError, match="surprise" if change == "extra" else "missing"):
            _parse(changed)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        (None, "fixed_on", "soon"),
        (None, "fixed_on", None),
        (None, "change_log", None),
        (None, "draw", []),
        ("shown", "min_name_length", 0),
        ("shown", "min_name_length", True),
        ("labels", "same", " "),
        ("labels", "different", None),
        ("report", "confidence", 1.0),
        ("report", "confidence", 95),
    ],
)
def test_bad_values_are_refused(document, section, field, value):
    (document if section is None else document[section])[field] = value
    with pytest.raises(RulesError, match=field):
        _parse(document)
