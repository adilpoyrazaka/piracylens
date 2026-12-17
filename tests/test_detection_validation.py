"""Tests for the moment check that every copy detection model shares."""

from types import SimpleNamespace

import numpy as np
import pytest

from piracylens.detect.evaluate import ClipTable
from piracylens.detect.validation import UNDISTORTED, EvaluationError, MomentCheck

DESIGN = SimpleNamespace(
    seed=3,
    moment_check={"tolerance_s": 2},
    evidence={"bootstrap_resamples": 20, "block_seconds": 60, "confidence": 0.95},
)
CLIPS = [
    ("a", {"start": 0, "shift_s": 0.5, "seconds": [0, 1]}),
    ("b", {"start": 10, "shift_s": 0.0, "seconds": [10, 11]}),
]
FILM_OF_FRAME = np.array([0, 0, 0, 1, 1, 1])
SECOND_OF_FRAME = np.array([0, 1, 30, 0, 10, 30])


def _check() -> MomentCheck:
    table = ClipTable.build(["a", "b"], [(film_id, clip["start"]) for film_id, clip in CLIPS])
    return MomentCheck(CLIPS, FILM_OF_FRAME, SECOND_OF_FRAME, table, DESIGN)


def test_only_the_own_film_is_searched_and_the_reference_stays_out_of_the_mean():
    check = _check()
    # The other film holds the most similar frame, at a wrong or an equal second.
    right_a = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.9]] * 2)
    wrong_a = np.array([[0.1, 0.1, 0.5, 0.9, 0.1, 0.1]] * 2)
    right_b = np.array([[0.9, 0.1, 0.1, 0.1, 0.5, 0.1]] * 2)
    for name, versions in (("x", (right_a, right_b)), (UNDISTORTED, (wrong_a, right_b))):
        for clip, similarity in enumerate(versions):
            check.add(name, clip, similarity)
    result = check.result()
    assert result["x"]["value"] == 1
    assert result[UNDISTORTED]["per_film"] == {"a": 0, "b": 1}
    assert result["mean"]["value"] == 1
    assert result["tolerance_s"] == 2


def test_a_missing_clip_is_not_passed_over():
    check = _check()
    for name in ("x", UNDISTORTED):
        check.add(name, 0, np.ones((2, 6)))
    with pytest.raises(EvaluationError, match="missing clips"):
        check.result()
