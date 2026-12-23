"""Tests for the report of the single reading, on made-up scores."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from piracylens.detect.evaluate import ClipTable, all_metrics, gain_interval, intervals
from piracylens.detect.films import load_films
from piracylens.detect.reading_report import (
    DECIDING,
    FROZEN,
    GAINS,
    HASH,
    MODELS,
    TUNED,
    SavedReading,
    build_report,
    print_report,
    type_groups,
)
from piracylens.detect.reading_rules import load_rules
from piracylens.detect.validation import UNDISTORTED

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FILMS = load_films(CONFIGS / "detection_films.yaml").films
LIVE = "tears-of-steel"


@pytest.fixture(scope="module")
def made_up():
    """Noisy scores of every model for clips that spread over several blocks of time."""
    rules, design = load_rules(
        CONFIGS / "detection_test_reading.yaml", FILMS, CONFIGS / "detection_preregistration.yaml"
    )
    design = dataclasses.replace(design, evidence={**design.evidence, "bootstrap_resamples": 20})
    clips = [(film, start) for film in design.split.test for start in range(0, 240, 20)]
    table = ClipTable.build(sorted(film.id for film in FILMS), clips)
    rng = np.random.default_rng(3)
    versions = (UNDISTORTED, *type_groups(design)["all"])

    def noisy(strength):
        scores = rng.normal(0, 1, (len(clips), len(FILMS))).astype(np.float32)
        scores[np.arange(len(clips)), table.own_film] += strength
        return scores

    scores = {
        model: {version: noisy(2 + 0.2 * i) for version in versions}
        for i, model in enumerate(MODELS)
    }
    moments = {
        model: {version: rng.random(len(clips)) for version in versions}
        for model in (HASH, FROZEN, TUNED)
    }
    thresholds = {model: 1.5 + 0.1 * i for i, model in enumerate(MODELS)}
    saved = SavedReading(table, scores, moments, thresholds, dict.fromkeys(MODELS, 1.0))
    return saved, design, rules, build_report(saved, design, rules)


def _only(saved, film):
    rows = np.flatnonzero(np.array(saved.table.film_of_clip) == film)
    clips = [(film, int(start)) for start in saved.table.starts[rows]]
    return rows, ClipTable.build(saved.table.film_ids, clips)


def test_groups_are_the_known_and_the_new_types(made_up):
    _, design, _, _ = made_up
    groups = type_groups(design)
    assert groups["all"] == groups["training"] + groups["test_only"]
    assert (len(groups["training"]), len(groups["test_only"])) == (6, 4)


@pytest.mark.parametrize("film", [None, LIVE])
def test_metrics_equal_those_of_the_shared_scoring(made_up, film):
    saved, design, _, report = made_up
    rows, table = (slice(None), saved.table) if film is None else _only(saved, film)
    for model in MODELS:
        threshold = saved.thresholds[model]
        entry = report["models"][model]
        found = entry if film is None else entry["per_film"][film]
        for group, types in type_groups(design).items():
            scores = {t: saved.scores[model][t][rows] for t in types}
            figures = all_metrics(scores, table.own_film, threshold)
            spans = intervals(scores, table, threshold, design.evidence, design.seed)
            for name, place in (("mean", found["groups"][group]), *found["per_type"].items()):
                if name not in figures:
                    continue
                for field, value in figures[name].items():
                    assert place[field]["value"] == pytest.approx(value, abs=1e-12)
                for field, span in spans[name].items():
                    assert place[field]["interval"] == pytest.approx(span, abs=1e-12)
                    assert span[0] < span[1] or field != "average_precision"


@pytest.mark.parametrize("film", [None, LIVE])
def test_gains_equal_those_of_the_shared_scoring(made_up, film):
    saved, design, _, report = made_up
    rows, table = (slice(None), saved.table) if film is None else _only(saved, film)
    for name, pair in GAINS.items():
        entry = report["gains"][name]
        found = entry if film is None else entry["per_film"][film]
        for group, types in type_groups(design).items():
            first, second = ({t: saved.scores[m][t][rows] for t in types} for m in pair)
            expected = gain_interval(first, second, table, design.evidence, design.seed)
            assert expected["interval"][0] < expected["interval"][1]
            place = found["groups"][group]
            assert place["value"] == pytest.approx(expected["value"], abs=1e-12)
            assert place["interval"] == pytest.approx(expected["interval"], abs=1e-12)


def test_the_verdict_rests_on_all_types_without_pca(made_up):
    saved, design, rules, report = made_up
    types = type_groups(design)["all"]
    first, second = ({t: saved.scores[m][t] for t in types} for m in (TUNED, FROZEN))
    gain = gain_interval(first, second, saved.table, design.evidence, design.seed)
    verdict = report["verdict"]
    assert verdict[DECIDING]["value"] == pytest.approx(gain["value"], abs=1e-12)
    assert verdict[DECIDING]["interval"] == pytest.approx(gain["interval"], abs=1e-12)
    assert verdict["result"] == rules.verdict(tuple(gain["interval"]))


def test_a_model_compared_with_itself_shows_no_difference(made_up):
    saved, design, rules, _ = made_up
    same = dataclasses.replace(saved, scores={**saved.scores, TUNED: saved.scores[FROZEN]})
    verdict = build_report(same, design, rules)["verdict"]
    assert verdict["result"] == "no_difference_shown"
    assert verdict[DECIDING] == {"value": 0, "interval": [0, 0]}


def test_printed_gains_have_the_decimals_of_the_rules(made_up, capsys):
    _, _, rules, report = made_up
    print_report(report, rules.decimals_of_gains)
    printed = capsys.readouterr().out
    entry = report["verdict"][DECIDING]
    low, high = entry["interval"]
    assert f"{entry['value']:+.6f}  [{low:+.6f}, {high:+.6f}]" in printed
    assert f"VERDICT: {report['verdict']['result']}" in printed
