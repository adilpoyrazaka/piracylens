"""Tests for the pre-registered cluster design file and its loader."""

import copy
import datetime as dt
from pathlib import Path

import pytest
import yaml

from piracylens.cluster import preregistration as pre
from piracylens.cluster.preregistration import (
    Bootstrap,
    DbscanGrid,
    HandCheck,
    KMeansGrid,
    NameBlock,
    PreregistrationError,
    Silence,
    Truth,
    load_preregistration,
    parse_preregistration,
)

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "cluster_preregistration.yaml"
_DROP = object()


@pytest.fixture
def raw():
    with DESIGN.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _edit(doc, path, value):
    doc = copy.deepcopy(doc)
    node = doc
    for key in path[:-1]:
        node = node[key]
    if value is _DROP:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return doc


def test_repo_design_file_holds_the_agreed_rules():
    p = load_preregistration(DESIGN)
    assert (p.window.start, p.window.end) == (dt.date(2021, 1, 1), dt.date(2026, 10, 24))
    assert p.min_requests == 10
    assert p.weights == {"name": 0.5, "activity": 0.2, "owner_groups": 0.2, "ending": 0.1}
    assert p.name == NameBlock(ngrams=(2, 4), min_sites=5, components=200, seed=0)
    assert p.common_endings == 50
    assert p.kmeans == KMeansGrid((1_000, 10_000, 50_000), 20_000, 20, 0)
    assert p.dbscan == DbscanGrid((0.2, 0.3, 0.4, 0.5), 2)
    assert p.truth == Truth(4, 8, (2, 20), 3, 10)
    assert (p.confidence, p.bootstrap) == (0.95, Bootstrap(10_000, 0))
    assert p.hand_check == HandCheck(50, 50, 20, 0)


def test_repo_design_file_holds_the_agreed_lifetime_rules():
    p = load_preregistration(DESIGN)
    assert p.silence == Silence(52 * 7, dt.date(2025, 10, 25))
    assert p.sensitivity_silence == Silence(26 * 7, dt.date(2026, 4, 25))
    c = p.cox
    assert (c.landmark_days, c.common_endings) == (28, 10)
    assert (c.train_arrivals.start, c.train_arrivals.end) == (
        dt.date(2021, 1, 1),
        dt.date(2023, 12, 31),
    )
    assert (c.test_arrivals.start, c.test_arrivals.end) == (
        dt.date(2024, 1, 1),
        dt.date(2025, 10, 25),
    )
    assert c.bootstrap == Bootstrap(1_000, 0)


def test_the_change_of_the_name_block_is_logged(raw):
    (change,) = raw["changes"]
    assert change["date"] == "2026-12-26"
    assert "components raised from 50 to 200" in change["text"]


def test_what_was_known_before_is_recorded():
    p = load_preregistration(DESIGN)
    assert p.known_counts == {
        "domains_in_scope": 943_974,
        "domains_with_min_requests": 426_835,
        "domains_with_3_addresses": 146_663,
        "domains_with_10_addresses": 92_306,
    }
    assert p.known_silences_that_ended == {26: 0.301, 52: 0.177}
    assert p.tables == {
        "scoped_requests": "data/interim/scoped_requests.parquet",
        "scoped_domains": "data/interim/scoped_domains.parquet",
        "all_requests": "data/processed/requests.parquet",
        "all_domains": "data/processed/domains.parquet",
        "addresses": "data/processed/urls_no_action.parquet",
    }


# Written out here, so that a change in the loader alone or in the file alone is noticed.
WORDS = {
    "unit": {
        "site": "registered_name",
        "suffix_list": "tldextract_bundled_with_private_suffixes",
        "without_registered_name": "keep_full_name",
    },
    "inputs": {
        "activity": "share_per_quarter",
        "owner_groups": "share_per_group",
        "empty_name": "unclustered",
        "excluded": ["removal_outcomes", "page_addresses"],
    },
    "baseline": {"rule": "same_name_without_digits_and_ending"},
    "kmeans": {"algorithm": "minibatch"},
    "selection": {
        "score": "centre_silhouette_all_sites",
        "unclustered_or_alone": 0.0,
        "tie_break": "simpler_setting_then_kmeans",
        "uses_truth": False,
    },
    "truth": {
        "different": "no_usable_address_shared",
        "meaning": "shared_origin_or_content_source",
        "readings": 1,
    },
    "score": {"primary": "bcubed_f1_without_self", "averages": "sites_where_defined"},
    "claim": {"gain": "model_f1_minus_baseline_f1", "touching_zero": "no_difference_shown"},
    "checks": {"runs": ["names_only", "without_ru_only_sites"]},
    "hand_check": {
        "labellers": 2,
        "max_pairs_per_family": 1,
        "labels": ["same", "different", "cannot_tell"],
        "used_for": "agreement_only",
    },
    "lifetime": {
        "population": "sites_with_an_in_scope_request_first_reported_in_window",
        "reports_by": "any_owner",
        "curves": ["all", "arrival_year"],
    },
    "cox": {
        "covariates": [
            "log_requests_any_owner",
            "active_weeks",
            "log_in_scope_requests",
            "ru_market_share",
            "name_length",
            "digit_share",
            "has_hyphen",
            "on_platform",
            "ending",
        ],
        "ties": "efron",
        "penalty": "none",
        "metric": "concordance_index",
    },
}


def test_fields_with_one_meaning_are_the_agreed_ones(raw):
    assert {
        (section, field): value
        for section, fields in WORDS.items()
        for field, value in fields.items()
    } == pre._FIXED
    for section, fields in WORDS.items():
        assert {field: raw[section][field] for field in fields} == fields


@pytest.mark.parametrize("path", sorted(pre._FIXED))
def test_fields_with_one_meaning_accept_nothing_else(raw, path):
    with pytest.raises(PreregistrationError, match=rf"{path[0]}\.{path[1]} must be"):
        parse_preregistration(_edit(raw, path, "something_else"))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("truth", "readings"), True),
        (("selection", "uses_truth"), 0),
        (("selection", "unclustered_or_alone"), False),
    ],
)
def test_equal_values_of_another_type_are_rejected(raw, path, value):
    with pytest.raises(PreregistrationError, match=path[1]):
        parse_preregistration(_edit(raw, path, value))


@pytest.mark.parametrize("section", [*pre._READ, "changes"])
def test_missing_or_extra_fields_are_rejected(raw, section):
    with pytest.raises(PreregistrationError, match="missing fields"):
        parse_preregistration(_edit(raw, (section,), _DROP))
    if section != "changes":
        with pytest.raises(PreregistrationError, match="unexpected fields"):
            parse_preregistration(_edit(raw, (section, "typo"), 1))
        with pytest.raises(PreregistrationError, match="must be a mapping"):
            parse_preregistration(_edit(raw, (section,), "text"))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("known_before", "domains_in_scope"), 0, "domains_in_scope"),
        (("known_before", "silences_that_ended"), {26: 0.3, 52: 0.2}, "missing fields"),
        (("known_before", "silences_that_ended", "52"), 18, "between 0 and 1"),
        (("data", "addresses"), "urls.csv", "Parquet"),
        (("data", "all_domains"), None, "Parquet"),
        (("data", "window_start"), dt.date(2021, 1, 1), "quoted ISO date"),
        (("data", "window_start"), "2021-13-01", "not an ISO date"),
        (("data", "window_start"), "2027-01-01", "start is after end"),
        (("data", "data_end"), "2026-10-25", "364 days before"),
        (("population", "min_requests"), 0, "integer >= 1"),
        (("population", "min_requests"), True, "integer >= 1"),
        (("inputs", "weights", "name"), 0.6, "add up to 1"),
        (("inputs", "weights", "name"), 1, "between 0 and 1"),
        (("inputs", "weights", "ending"), _DROP, "missing fields"),
        (("inputs", "name", "ngrams"), [4, 2], "increase"),
        (("inputs", "name", "ngrams"), [2, 3, 4], "smallest value"),
        (("inputs", "name", "min_sites"), 0, "integer >= 1"),
        (("inputs", "name", "components"), 1, "integer >= 2"),
        (("inputs", "name", "seed"), -1, "integer >= 0"),
        (("inputs", "name", "analyzer"), "word", "unexpected fields"),
        (("inputs", "common_endings"), 0, "integer >= 1"),
        (("kmeans", "clusters"), [], "non-empty list"),
        (("kmeans", "clusters"), [1, 1000], "at least 2"),
        (("kmeans", "clusters"), [1000, 1000], "increase"),
        (("kmeans", "clusters"), [1000.0], "positive int"),
        (("kmeans", "batch_size"), 0, "integer >= 1"),
        (("kmeans", "max_iter"), 0, "integer >= 1"),
        (("kmeans", "seed"), -1, "integer >= 0"),
        (("dbscan", "distances"), [0.0, 0.2], "positive float"),
        (("dbscan", "distances"), [0.2, 1.5], "root of 2"),
        (("dbscan", "distances"), [float("nan")], "positive float"),
        (("dbscan", "min_sites"), 1, "integer >= 2"),
        (("truth", "min_digits"), 0, "integer >= 1"),
        (("truth", "min_letters"), 0, "integer >= 1"),
        (("truth", "distinctive_sites"), [1, 20], "smallest value >= 2"),
        (("truth", "min_shared"), 0, "integer >= 1"),
        (("truth", "min_shared"), 11, "larger than"),
        (("truth", "min_addresses"), 0, "integer >= 1"),
        (("claim", "confidence"), 95, "between 0 and 1"),
        (("claim", "confidence"), 1.0, "between 0 and 1"),
        (("claim", "bootstrap", "unit"), "site", "address_family"),
        (("claim", "bootstrap", "resamples"), 999, "integer >= 1000"),
        (("claim", "bootstrap", "seed"), -1, "integer >= 0"),
        (("hand_check", "same_pairs"), 0, "integer >= 1"),
        (("hand_check", "different_pairs"), 0, "integer >= 1"),
        (("hand_check", "addresses_shown_per_site"), 9, "integer >= 10"),
        (("hand_check", "seed"), -1, "integer >= 0"),
        (("lifetime", "silence_days"), 365, "365 days before"),
        (("lifetime", "cutoff"), "2025-10-26", "364 days before"),
        (("lifetime", "sensitivity_cutoff"), "2026-04-26", "182 days before"),
        (("lifetime", "silence_days"), 0, "integer >= 1"),
        (("cox", "landmark_days"), 0, "integer >= 1"),
        (("cox", "landmark_days"), 364, "shorter than the silence"),
        (("cox", "common_endings"), 0, "integer >= 1"),
        (("cox", "train_arrivals", "start"), "2021-01-02", "without a gap"),
        (("cox", "test_arrivals", "start"), "2024-01-02", "without a gap"),
        (("cox", "test_arrivals", "end"), "2025-10-24", "lifetime cutoff"),
        (("cox", "bootstrap", "unit"), "row", "must be 'site'"),
        (("population", "min_requests"), "10", "integer >= 1"),
        (("claim", "confidence"), "0.95", "between 0 and 1"),
        (("claim", "confidence"), 0.0, "between 0 and 1"),
        (("kmeans", "clusters"), 1000, "non-empty list"),
        (("changes",), [{"date": "2026-12-27", "text": 5}], "what changed"),
        (("changes",), {}, "must be a list"),
        (("changes",), [{"date": "2026-12-27", "text": " "}], "what changed"),
        (("changes",), [{"date": "soon", "text": "x"}], "not an ISO date"),
    ],
)
def test_bad_values_are_rejected(raw, path, value, message):
    with pytest.raises(PreregistrationError, match=message):
        parse_preregistration(_edit(raw, path, value))


def test_sensitivity_silence_must_be_shorter(raw):
    doc = _edit(raw, ("lifetime", "sensitivity_silence_days"), 364)
    doc = _edit(doc, ("lifetime", "sensitivity_cutoff"), "2025-10-25")
    with pytest.raises(PreregistrationError, match="shorter one"):
        parse_preregistration(doc)


def test_cutoff_must_lie_in_the_window(raw):
    doc = _edit(raw, ("data", "window_start"), "2025-10-25")
    with pytest.raises(PreregistrationError, match="before the window"):
        parse_preregistration(doc)


def test_a_logged_change_is_accepted(raw):
    parse_preregistration(_edit(raw, ("changes",), [{"date": "2026-12-27", "text": "Typo."}]))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("known_before", "domains_in_scope"), 1),
        (("inputs", "name", "ngrams"), [1, 3]),
        (("kmeans", "clusters"), [2, 10]),
        (("truth", "min_shared"), 10),
    ],
)
def test_smallest_and_largest_allowed_values_are_accepted(raw, path, value):
    parse_preregistration(_edit(raw, path, value))


def test_a_range_may_be_a_single_day():
    day = {"start": "2024-01-01", "end": "2024-01-01"}
    assert pre._days(day, "x").start == dt.date(2024, 1, 1)
