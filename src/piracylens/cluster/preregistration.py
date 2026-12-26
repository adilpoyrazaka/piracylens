"""Pre-registered design of the pirate site families and of the site lifetimes.

The design file fixes the sites, the inputs, the methods, the truth, the score and the rule for
claiming a win before any cluster is made. This module loads it under a strict schema: missing
or unknown fields, numbers out of range, dates that do not fit together and unknown method
names are rejected, so a typo cannot silently change the design.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path("configs/cluster_preregistration.yaml")
BLOCKS = ("name", "activity", "owner_groups", "ending")
TABLES = ("scoped_requests", "scoped_domains", "all_requests", "all_domains", "addresses")
COVARIATES = (
    "log_requests_any_owner",
    "active_weeks",
    "log_in_scope_requests",
    "ru_market_share",
    "name_length",
    "digit_share",
    "has_hyphen",
    "on_platform",
    "ending",
)

# Fields that have one meaning only; the code implements exactly this value.
_FIXED = {
    ("unit", "site"): "registered_name",
    ("unit", "suffix_list"): "tldextract_bundled_with_private_suffixes",
    ("unit", "without_registered_name"): "keep_full_name",
    ("inputs", "activity"): "share_per_quarter",
    ("inputs", "owner_groups"): "share_per_group",
    ("inputs", "empty_name"): "unclustered",
    ("inputs", "excluded"): ["removal_outcomes", "page_addresses"],
    ("baseline", "rule"): "same_name_without_digits_and_ending",
    ("kmeans", "algorithm"): "minibatch",
    ("selection", "score"): "centre_silhouette_all_sites",
    ("selection", "unclustered_or_alone"): 0.0,
    ("selection", "tie_break"): "simpler_setting_then_kmeans",
    ("selection", "uses_truth"): False,
    ("truth", "different"): "no_usable_address_shared",
    ("truth", "meaning"): "shared_origin_or_content_source",
    ("truth", "readings"): 1,
    ("score", "primary"): "bcubed_f1_without_self",
    ("score", "averages"): "sites_where_defined",
    ("claim", "gain"): "model_f1_minus_baseline_f1",
    ("claim", "touching_zero"): "no_difference_shown",
    ("checks", "runs"): ["names_only", "without_ru_only_sites"],
    ("hand_check", "labellers"): 2,
    ("hand_check", "max_pairs_per_family"): 1,
    ("hand_check", "labels"): ["same", "different", "cannot_tell"],
    ("hand_check", "used_for"): "agreement_only",
    ("lifetime", "population"): "sites_with_an_in_scope_request_first_reported_in_window",
    ("lifetime", "reports_by"): "any_owner",
    ("lifetime", "curves"): ["all", "arrival_year"],
    ("cox", "covariates"): list(COVARIATES),
    ("cox", "ties"): "efron",
    ("cox", "penalty"): "none",
    ("cox", "metric"): "concordance_index",
}

# The other fields of each section; their values are read and checked below.
_READ = {
    "known_before": {
        "domains_in_scope",
        "domains_with_min_requests",
        "domains_with_3_addresses",
        "domains_with_10_addresses",
        "silences_that_ended",
    },
    "data": {*TABLES, "window_start", "data_end"},
    "unit": set(),
    "population": {"min_requests"},
    "inputs": {"weights", "name", "common_endings"},
    "baseline": set(),
    "kmeans": {"clusters", "batch_size", "max_iter", "seed"},
    "dbscan": {"distances", "min_sites"},
    "selection": set(),
    "truth": {"min_digits", "min_letters", "distinctive_sites", "min_shared", "min_addresses"},
    "score": set(),
    "claim": {"confidence", "bootstrap"},
    "checks": set(),
    "hand_check": {"same_pairs", "different_pairs", "addresses_shown_per_site", "seed"},
    "lifetime": {
        "silence_days",
        "sensitivity_silence_days",
        "cutoff",
        "sensitivity_cutoff",
    },
    "cox": {
        "landmark_days",
        "common_endings",
        "train_arrivals",
        "test_arrivals",
        "bootstrap",
    },
}


class PreregistrationError(ValueError):
    """Raised when the cluster design file violates the schema."""


@dataclass(frozen=True)
class Days:
    """An inclusive range of days."""

    start: dt.date
    end: dt.date


@dataclass(frozen=True)
class Bootstrap:
    """Resampling for an interval."""

    resamples: int
    seed: int


@dataclass(frozen=True)
class NameBlock:
    """How site names become numbers."""

    ngrams: tuple[int, int]
    min_sites: int
    components: int
    seed: int


@dataclass(frozen=True)
class KMeansGrid:
    """The KMeans settings that are compared."""

    clusters: tuple[int, ...]
    batch_size: int
    max_iter: int
    seed: int


@dataclass(frozen=True)
class DbscanGrid:
    """The DBSCAN settings that are compared."""

    distances: tuple[float, ...]
    min_sites: int


@dataclass(frozen=True)
class Truth:
    """When two sites count as having the same origin."""

    min_digits: int
    min_letters: int
    distinctive_sites: tuple[int, int]
    min_shared: int
    min_addresses: int


@dataclass(frozen=True)
class HandCheck:
    """The pairs that people label to test the rule for the truth."""

    same_pairs: int
    different_pairs: int
    addresses_shown_per_site: int
    seed: int


@dataclass(frozen=True)
class Silence:
    """How long a silence means gone, and the last day on which it can start."""

    days: int
    cutoff: dt.date


@dataclass(frozen=True)
class Cox:
    """The regression of the lifetimes."""

    landmark_days: int
    common_endings: int
    train_arrivals: Days
    test_arrivals: Days
    bootstrap: Bootstrap


@dataclass(frozen=True)
class Preregistration:
    """Validated cluster design."""

    tables: Mapping[str, str]
    window: Days
    known_counts: Mapping[str, int]
    known_silences_that_ended: Mapping[int, float]
    min_requests: int
    weights: Mapping[str, float]
    name: NameBlock
    common_endings: int
    kmeans: KMeansGrid
    dbscan: DbscanGrid
    truth: Truth
    confidence: float
    bootstrap: Bootstrap
    hand_check: HandCheck
    silence: Silence
    sensitivity_silence: Silence
    cox: Cox


def load_preregistration(path: str | Path = DEFAULT_PATH) -> Preregistration:
    """Read and validate the cluster design file."""
    with Path(path).open(encoding="utf-8") as f:
        return parse_preregistration(yaml.safe_load(f))


def parse_preregistration(data: Any) -> Preregistration:
    """Validate an already parsed design document."""
    top = _mapping(data, {*_READ, "changes"}, "top level")
    for section, fields in _READ.items():
        fixed = {field for name, field in _FIXED if name == section}
        _mapping(top[section], fields | fixed, section)
    for (section, field), expected in _FIXED.items():
        value = top[section][field]
        # The type is compared too, because 1 == True in Python.
        if type(value) is not type(expected) or value != expected:
            raise PreregistrationError(f"{section}.{field} must be {expected!r}, got {value!r}")
    _changes(top["changes"])

    source = top["data"]
    for name in TABLES:
        if not isinstance(source[name], str) or not source[name].endswith(".parquet"):
            raise PreregistrationError(f"data.{name} must name a Parquet file")
    window = _days({"start": source["window_start"], "end": source["data_end"]}, "data window")
    counts, silences = _known(top["known_before"])

    min_requests = _int(top["population"]["min_requests"], "population.min_requests", 1)
    weights = _weights(top["inputs"]["weights"])
    name = _name(top["inputs"]["name"])

    kmeans = KMeansGrid(
        clusters=_increasing(top["kmeans"]["clusters"], "kmeans.clusters", int),
        batch_size=_int(top["kmeans"]["batch_size"], "kmeans.batch_size", 1),
        max_iter=_int(top["kmeans"]["max_iter"], "kmeans.max_iter", 1),
        seed=_int(top["kmeans"]["seed"], "kmeans.seed", 0),
    )
    if kmeans.clusters[0] < 2:
        raise PreregistrationError("kmeans.clusters must be at least 2")
    dbscan = DbscanGrid(
        distances=_increasing(top["dbscan"]["distances"], "dbscan.distances", float),
        min_sites=_int(top["dbscan"]["min_sites"], "dbscan.min_sites", 2),
    )
    if dbscan.distances[-1] >= math.sqrt(2):
        raise PreregistrationError("dbscan.distances: unrelated sites are the root of 2 apart")

    t = top["truth"]
    truth = Truth(
        min_digits=_int(t["min_digits"], "truth.min_digits", 1),
        min_letters=_int(t["min_letters"], "truth.min_letters", 1),
        distinctive_sites=_pair(t["distinctive_sites"], "truth.distinctive_sites", 2),
        min_shared=_int(t["min_shared"], "truth.min_shared", 1),
        min_addresses=_int(t["min_addresses"], "truth.min_addresses", 1),
    )
    if truth.min_shared > truth.min_addresses:
        raise PreregistrationError("truth.min_shared is larger than truth.min_addresses")

    h = top["hand_check"]
    hand_check = HandCheck(
        same_pairs=_int(h["same_pairs"], "hand_check.same_pairs", 1),
        different_pairs=_int(h["different_pairs"], "hand_check.different_pairs", 1),
        addresses_shown_per_site=_int(
            h["addresses_shown_per_site"],
            "hand_check.addresses_shown_per_site",
            truth.min_addresses,
        ),
        seed=_int(h["seed"], "hand_check.seed", 0),
    )

    life = top["lifetime"]
    silence = _silence(life["silence_days"], life["cutoff"], window, "lifetime")
    sensitivity = _silence(
        life["sensitivity_silence_days"],
        life["sensitivity_cutoff"],
        window,
        "lifetime.sensitivity",
    )
    if sensitivity.days >= silence.days:
        raise PreregistrationError("lifetime.sensitivity_silence_days must be the shorter one")

    return Preregistration(
        tables={table: source[table] for table in TABLES},
        window=window,
        known_counts=counts,
        known_silences_that_ended=silences,
        min_requests=min_requests,
        weights=weights,
        name=name,
        common_endings=_int(top["inputs"]["common_endings"], "inputs.common_endings", 1),
        kmeans=kmeans,
        dbscan=dbscan,
        truth=truth,
        confidence=_share(top["claim"]["confidence"], "claim.confidence"),
        bootstrap=_bootstrap(top["claim"]["bootstrap"], "address_family", "claim.bootstrap"),
        hand_check=hand_check,
        silence=silence,
        sensitivity_silence=sensitivity,
        cox=_cox(top["cox"], window, silence),
    )


def _known(obj: Any) -> tuple[dict[str, int], dict[int, float]]:
    where = "known_before"
    names = sorted(_READ[where] - {"silences_that_ended"})
    counts = {name: _int(obj[name], f"{where}.{name}", 1) for name in names}
    silences = _mapping(obj["silences_that_ended"], {"26", "52"}, f"{where}.silences_that_ended")
    return counts, {
        int(weeks): _share(share, f"{where}.silences_that_ended.{weeks}")
        for weeks, share in silences.items()
    }


def _weights(obj: Any) -> dict[str, float]:
    where = "inputs.weights"
    w = _mapping(obj, set(BLOCKS), where)
    weights = {block: _share(w[block], f"{where}.{block}") for block in BLOCKS}
    if not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9):
        raise PreregistrationError(f"{where} must add up to 1")
    return weights


def _name(obj: Any) -> NameBlock:
    where = "inputs.name"
    n = _mapping(obj, {"ngrams", "min_sites", "components", "seed"}, where)
    return NameBlock(
        ngrams=_pair(n["ngrams"], f"{where}.ngrams", 1),
        min_sites=_int(n["min_sites"], f"{where}.min_sites", 1),
        components=_int(n["components"], f"{where}.components", 2),
        seed=_int(n["seed"], f"{where}.seed", 0),
    )


def _silence(days: Any, cutoff: Any, window: Days, where: str) -> Silence:
    length = _int(days, f"{where}: silence days", 1)
    last = _date(cutoff, f"{where}: cutoff")
    if last != window.end - dt.timedelta(days=length):
        raise PreregistrationError(f"{where}: cutoff must lie {length} days before the data end")
    if last <= window.start:
        raise PreregistrationError(f"{where}: cutoff lies before the window")
    return Silence(length, last)


def _cox(obj: Any, window: Days, silence: Silence) -> Cox:
    train = _days(obj["train_arrivals"], "cox.train_arrivals")
    test = _days(obj["test_arrivals"], "cox.test_arrivals")
    if train.start != window.start or test.start != train.end + dt.timedelta(days=1):
        raise PreregistrationError("cox: arrivals must run from the window start without a gap")
    if test.end != silence.cutoff:
        raise PreregistrationError("cox.test_arrivals must end on the lifetime cutoff")
    landmark = _int(obj["landmark_days"], "cox.landmark_days", 1)
    if landmark >= silence.days:
        raise PreregistrationError("cox.landmark_days must be shorter than the silence")
    return Cox(
        landmark_days=landmark,
        common_endings=_int(obj["common_endings"], "cox.common_endings", 1),
        train_arrivals=train,
        test_arrivals=test,
        bootstrap=_bootstrap(obj["bootstrap"], "site", "cox.bootstrap"),
    )


def _bootstrap(obj: Any, unit: str, where: str) -> Bootstrap:
    b = _mapping(obj, {"unit", "resamples", "seed"}, where)
    if b["unit"] != unit:
        raise PreregistrationError(f"{where}.unit must be {unit!r}, got {b['unit']!r}")
    return Bootstrap(
        resamples=_int(b["resamples"], f"{where}.resamples", 1000),
        seed=_int(b["seed"], f"{where}.seed", 0),
    )


def _changes(obj: Any) -> None:
    if not isinstance(obj, list):
        raise PreregistrationError("changes must be a list")
    for i, change in enumerate(obj):
        c = _mapping(change, {"date", "text"}, f"changes[{i}]")
        _date(c["date"], f"changes[{i}].date")
        if not isinstance(c["text"], str) or not c["text"].strip():
            raise PreregistrationError(f"changes[{i}].text must say what changed and why")


def _mapping(obj: Any, fields: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, dict):
        raise PreregistrationError(f"{where} must be a mapping")
    missing = sorted(fields - set(obj))
    extra = sorted(str(k) for k in set(obj) - fields)
    if missing or extra:
        raise PreregistrationError(f"{where}: missing fields {missing}, unexpected fields {extra}")
    return obj


def _date(value: Any, name: str) -> dt.date:
    if not isinstance(value, str):
        raise PreregistrationError(f"{name} must be a quoted ISO date, got {value!r}")
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise PreregistrationError(f"{name} is not an ISO date: {value!r}") from exc


def _days(obj: Any, where: str) -> Days:
    d = _mapping(obj, {"start", "end"}, where)
    days = Days(_date(d["start"], f"{where}.start"), _date(d["end"], f"{where}.end"))
    if days.start > days.end:
        raise PreregistrationError(f"{where}: start is after end")
    return days


def _int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PreregistrationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _increasing(value: Any, name: str, kind: type) -> tuple:
    if not isinstance(value, list) or not value:
        raise PreregistrationError(f"{name} must be a non-empty list")
    if any(type(v) is not kind or not v > 0 for v in value):
        raise PreregistrationError(f"{name} must contain positive {kind.__name__} values only")
    if value != sorted(set(value)):
        raise PreregistrationError(f"{name} must increase without duplicates")
    return tuple(value)


def _pair(value: Any, name: str, minimum: int) -> tuple[int, int]:
    pair = _increasing(value, name, int)
    if len(pair) != 2 or pair[0] < minimum:
        raise PreregistrationError(f"{name} must be a smallest value >= {minimum} and a largest")
    return pair


def _share(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, float) or not 0 < value < 1:
        raise PreregistrationError(f"{name} must be a number between 0 and 1, got {value!r}")
    return value
