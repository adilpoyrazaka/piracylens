"""Tests for the scoring shared by every copy detection model."""

import numpy as np
import pytest

from piracylens.detect.evaluate import (
    ClipTable,
    all_metrics,
    copy_and_other_scores,
    false_alarm_threshold,
    film_scores,
    gain_interval,
    intervals,
    moment_report,
    report,
    resampled_rows,
    right_moment_share,
    type_metrics,
)

EVIDENCE = {"bootstrap_resamples": 200, "block_seconds": 60, "confidence": 0.95}


def test_film_score_is_the_mean_of_the_best_match_per_frame():
    similarity = np.array([[0.2, 0.9, 0.5], [0.6, 0.4, 0.1]])
    scores = film_scores(similarity, np.array([0, 0, 1]), 2)
    assert scores == pytest.approx([(0.9 + 0.6) / 2, (0.5 + 0.1) / 2])


def test_the_own_film_counts_only_for_the_copy():
    scores = np.array([[0.9, 0.3, 0.4], [0.7, 0.6, 0.1]])
    copies, others = copy_and_other_scores(scores, np.array([0, 1]))
    assert copies.tolist() == [0.9, 0.7]
    assert others.tolist() == [0.4, 0.7]
    assert np.isfinite(scores).all()


def test_threshold_is_the_lowest_one_that_keeps_the_rate():
    scores = np.arange(402) / 402
    threshold = false_alarm_threshold(scores, 0.05)
    assert (scores >= threshold).sum() == 20
    assert (scores >= np.nextafter(threshold, -np.inf)).sum() == 21


def test_threshold_never_flags_more_when_scores_are_tied():
    scores = np.array([0.5] * 30 + [0.9] * 3 + [0.1] * 67)
    threshold = false_alarm_threshold(scores, 0.05)
    assert (scores >= threshold).sum() == 3
    assert threshold > 0.5


def test_metrics_of_a_small_example():
    scores = np.array([[0.9, 0.3], [0.2, 0.8], [0.6, 0.5], [0.1, 0.4]])
    own = np.array([0, 1, 1, 1])
    # Copies 0.9, 0.8, 0.6, 0.4; non-copies 0.3, 0.2, 0.6, 0.1.
    result = type_metrics(scores, own, 0.6)
    assert result["precision_at_1"] == 0.75
    assert result["copies_found"] == 0.75
    assert result["false_alarms"] == 0.25
    assert result["roc_auc"] == pytest.approx(14.5 / 16)
    assert result["average_precision"] == pytest.approx(0.5 + 0.25 * 3 / 4 + 0.25 * 4 / 5)


def test_mean_weighs_every_type_the_same():
    good = np.array([[0.9, 0.1], [0.8, 0.2]])
    bad = np.array([[0.1, 0.9], [0.2, 0.8]])
    result = all_metrics({"a": good, "b": bad, "c": good}, np.array([0, 0]), 0.5)
    assert result["mean"]["precision_at_1"] == pytest.approx(2 / 3)


def _table():
    clips = [("a", s) for s in (0, 10, 59, 60, 130)] + [("b", s) for s in (5, 15, 70)]
    return ClipTable.build(["a", "b", "c"], clips)


def test_resampling_takes_whole_blocks_within_each_film():
    table = _table()
    assert table.own_film.tolist() == [0] * 5 + [1] * 3
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(100):
        rows = resampled_rows(table, 60, rng).tolist()
        assert rows.count(0) == rows.count(1) == rows.count(2)
        assert rows.count(5) == rows.count(6)
        assert rows.count(0) + rows.count(3) + rows.count(4) == 3
        assert rows.count(5) + rows.count(7) == 2
        seen.add(tuple(rows))
    assert len(seen) > 10


def _random_scores(rng, table, types=("x", "y")):
    result = {}
    for name in types:
        scores = rng.uniform(0.4, 0.7, (len(table.starts), 3))
        scores[np.arange(len(scores)), table.own_film] += rng.uniform(0, 0.4, len(scores))
        result[name] = scores
    return result


def test_intervals_are_repeatable_and_hold_the_value():
    clips = [(film, 10 * i) for film in ("a", "b") for i in range(60)]
    table = ClipTable.build(["a", "b", "c"], clips)
    scores = _random_scores(np.random.default_rng(1), table)
    first = intervals(scores, table, 0.7, EVIDENCE, 3)
    assert first == intervals(scores, table, 0.7, EVIDENCE, 3)
    point = all_metrics(scores, table.own_film, 0.7)
    for name in ("x", "y", "mean"):
        for field, (low, high) in first[name].items():
            assert low < point[name][field] < high


def test_report_splits_by_film_and_keeps_the_reference_out_of_the_mean():
    table = _table()
    scores = _random_scores(np.random.default_rng(2), table)
    perfect = np.zeros((8, 3))
    perfect[np.arange(8), table.own_film] = 1
    result = report(scores, perfect, table, 0.7, EVIDENCE, 3)
    assert result["undistorted"]["average_precision"] == 1
    assert set(result["per_type"]) == {"x", "y", "mean"}
    assert {film: r["clips"] for film, r in result["per_film"].items()} == {"a": 5, "b": 3}
    alone = all_metrics({n: s[5:] for n, s in scores.items()}, table.own_film[5:], 0.7)
    assert result["per_film"]["b"]["x"] == alone["x"]


def test_gain_is_paired_on_the_same_clips():
    clips = [(film, 10 * i) for film in ("a", "b") for i in range(30)]
    table = ClipTable.build(["a", "b", "c"], clips)
    good = _random_scores(np.random.default_rng(4), table)
    same = gain_interval(good, good, table, EVIDENCE, 3)
    assert same == {"value": 0, "interval": [0, 0]}
    weak = {name: np.random.default_rng(5).uniform(size=s.shape) for name, s in good.items()}
    better = gain_interval(good, weak, table, EVIDENCE, 3)
    point = [all_metrics(s, table.own_film, 0.5)["mean"]["average_precision"] for s in (good, weak)]
    assert better["value"] == pytest.approx(point[0] - point[1])
    low, high = better["interval"]
    assert 0 < low < better["value"] < high
    with pytest.raises(ValueError, match="different distortion types"):
        gain_interval(good, {"x": good["x"]}, table, EVIDENCE, 3)


def test_right_moment_needs_the_best_frame_near_the_true_instant():
    seconds = np.array([0, 1, 2, 3, 10])
    similarity = np.array(
        [
            [0.1, 0.2, 0.9, 0.3, 0.4],  # second 2 for 0.5: 1.5 s away, right
            [0.1, 0.2, 0.3, 0.9, 0.4],  # second 3 for 0.5: 2.5 s away, wrong
            [0.1, 0.2, 0.9, 0.3, 0.4],  # second 2 for 4.0: exactly 2 s away, right
        ]
    )
    taken_at = np.array([0.5, 0.5, 4.0])
    assert right_moment_share(similarity, seconds, taken_at, 2) == pytest.approx(2 / 3)


def test_equally_similar_frames_count_by_their_share_of_right_ones():
    similarity = np.array([[0.9, 0.9, 0.1, 0.9, 0.9]])
    seconds = np.array([0, 1, 2, 30, 31])
    assert right_moment_share(similarity, seconds, np.array([0.5]), 2) == 0.5


def test_moment_report_averages_types_and_keeps_the_reference_apart():
    table = _table()
    shares = {"x": np.array([1, 1, 1, 1, 1, 0, 0, 0.0]), "y": np.full(8, 0.5)}
    result = moment_report(shares, np.ones(8), table, EVIDENCE, 3)
    assert set(result) == {"x", "y", "mean", "undistorted"}
    assert result["x"]["value"] == 5 / 8
    assert result["x"]["per_film"] == {"a": 1, "b": 0}
    assert result["mean"]["value"] == pytest.approx((5 / 8 + 0.5) / 2)
    assert result["undistorted"] == {
        "value": 1,
        "interval": [1, 1],
        "per_film": {"a": 1, "b": 1},
    }
    low, high = result["x"]["interval"]
    assert low < 5 / 8 < high
