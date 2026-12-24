"""Tests for the single reading of the outside test, on made-up pictures and scores."""

import json
import shutil

import cv2
import numpy as np
import pytest
from test_detection_fine_tuned import scored  # noqa: F401
from test_detection_frozen_cnn import _thumbnail, study  # noqa: F401
from test_detection_single_reading import _tuned, ready, stored  # noqa: F401

from piracylens.detect import outside_reading as module
from piracylens.detect.download_films import sha256_of
from piracylens.detect.evaluate import type_metrics
from piracylens.detect.reading_report import FROZEN, HASH, TUNED

CLIPS = 12
ON_TEST = {"copies_found": 0.8, "false_alarms": 0.1}


def _picture(ref, second):
    """A picture of coarse coloured blocks that differ by reference and second."""
    rng = np.random.default_rng(1000 * ref + second)
    blocks = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(blocks, (160, 90), interpolation=cv2.INTER_NEAREST)


def _write(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


@pytest.fixture
def outside(ready, tmp_path, monkeypatch):  # noqa: F811
    """Settled clips beside everything the reading of the study's films needs."""
    _folder, design, out = ready
    frames = tmp_path / "outside_frames"
    clips = {}
    for i in range(CLIPS):
        # The names of the references run against those of the queries.
        query, ref = f"Q{i:02d}", f"R{CLIPS - i:02d}"
        numbers, seconds = list(range(5 + i % 3)), list(range(8 + i))
        for n in numbers:
            _write(module.query_path(frames, query, n), _picture(i, n + 1))
        for s in seconds:
            _write(module.reference_path(frames, ref, s), _picture(i, s))
        clips[query] = {"ref_id": ref, "frames": numbers, "reference_seconds": seconds}
    clips["Q50"] = {"ref_id": "R50", "frames": [], "reference_seconds": [], "left_out": "x"}
    (frames / "index.json").write_text(json.dumps({"clips": clips}), encoding="utf-8")
    out.mkdir(exist_ok=True)
    groups = {"all": {name: {"value": value} for name, value in ON_TEST.items()}}
    result = out / module.study.REPORT
    result.write_text(json.dumps({"models": {TUNED: {"groups": groups}}}), encoding="utf-8")
    settings = {**design.extras["outside_settings"], "catalogue_frames": 60}
    object.__setattr__(design, "extras", {**design.extras, "outside_settings": settings})
    details = {"test_reading_sha256": sha256_of(result)}
    monkeypatch.setattr(module, "load_details", lambda *_: details)
    monkeypatch.setattr(module, "load_rules", module.study.load_rules)
    monkeypatch.setattr(module, "INDEX_SHA256", sha256_of(frames / "index.json"))
    monkeypatch.setattr(module, "FRAMES", frames)
    monkeypatch.setattr(module, "OUT_DIR", out)
    # Smaller than the set, so that the parts are put together again.
    monkeypatch.setattr(module, "PART", 50)
    return frames, design, out


def _nothing_was_read(out):
    return not list(out.glob("outside_reading*"))


def test_dry_run_opens_no_outside_picture(outside, monkeypatch, capsys):
    frames, _, out = outside
    monkeypatch.setattr(module, "read_image", None)
    assert module.main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "12 clips with 72 pictures, 12 references with 162" in printed
    assert "none was opened" in printed and "fit together" in printed
    assert _nothing_was_read(out)
    module.query_path(frames, "Q03", 0).unlink()
    assert module.main(["--dry-run"]) == 1
    assert "1 pictures of the settled clips are missing" in capsys.readouterr().err


def test_one_run_finds_the_copies_and_a_second_one_is_refused(outside, capsys):
    _, _, out = outside
    assert module.main([]) == 0
    printed = capsys.readouterr().out
    assert printed.index("validation scores reproduced") < printed.index("clip pictures done")
    assert printed.index("scores of all models saved") < printed.index("VERDICT")
    report = json.loads((out / "outside_reading.json").read_text(encoding="utf-8"))
    assert report["clips"] == CLIPS
    assert 0 < report["matched_references"] < CLIPS
    for part in report["catalogues"].values():
        assert part["models"][FROZEN]["precision_at_1"]["value"] == 1
        assert part["models"][HASH]["precision_at_1"]["value"] == 1
    for name, stem in ((HASH, "phash"), (FROZEN, "frozen_resnet50_without_pca")):
        kept = json.loads((out / f"{stem}_validation.json").read_text(encoding="utf-8"))
        assert report["thresholds"][name] == kept["threshold"]
    with np.load(out / "outside_reading_scores.npz") as data:
        # Copies are the same pictures, so each clip fits its own reference exactly.
        assert np.diag(data[HASH]) == pytest.approx(1)
        assert np.diag(data[FROZEN]) == pytest.approx(1, abs=1e-5)
        assert data[HASH].shape == (CLIPS, CLIPS)
    before = (out / "outside_reading.json").read_bytes()
    for arguments in ([], ["--dry-run"]):
        assert module.main(arguments) == 1
        assert "has been read" in capsys.readouterr().err
    assert (out / "outside_reading.json").read_bytes() == before


def test_changed_validation_scores_stop_before_any_outside_picture(outside, monkeypatch, capsys):
    _, _, out = outside
    path = out / "phash_validation.npz"
    with np.load(path) as data:
        arrays = dict(data)
    arrays["undistorted"][0, 0] += 0.01
    np.savez_compressed(path, **arrays)
    monkeypatch.setattr(module, "read_image", None)
    assert module.main([]) == 1
    assert "no model has seen an outside clip" in capsys.readouterr().err
    assert _nothing_was_read(out)


def test_once_the_scores_exist_only_the_report_is_made(outside, monkeypatch, capsys):
    frames, _, out = outside

    def broken(*_):
        raise OSError("report failed")

    with monkeypatch.context() as patch:
        patch.setattr(module, "build_report", broken)
        assert module.main([]) == 1
    assert "VERDICT" not in capsys.readouterr().out
    monkeypatch.setattr(module.study, "reproduce_validation", None)
    shutil.rmtree(frames / "queries")
    assert module.main(["--dry-run"]) == 0
    assert "would only make the report" in capsys.readouterr().out
    assert module.main([]) == 0
    first = (out / "outside_reading.json").read_bytes()
    (out / "outside_reading.json").unlink()
    assert module.main([]) == 0
    assert (out / "outside_reading.json").read_bytes() == first


def test_other_clips_or_test_results_are_refused(outside, capsys):
    frames, _, out = outside
    result = out / module.study.REPORT
    original = result.read_text(encoding="utf-8")
    result.write_text(original + "\n", encoding="utf-8")
    assert module.main([]) == 1
    assert "not the test result" in capsys.readouterr().err
    result.write_text(original, encoding="utf-8")
    with (frames / "index.json").open("a", encoding="utf-8") as f:
        f.write("\n")
    assert module.main([]) == 1
    assert "not the settled set" in capsys.readouterr().err


def _set(lengths):
    n = len(lengths)
    return module.OutsideSet(
        query_ids=tuple(f"Q{i:03d}" for i in range(n)),
        ref_ids=tuple(f"R{(7 * i) % n:03d}" for i in range(n)),
        clip_frames=((0,),) * n,
        ref_seconds=tuple(tuple(range(length)) for length in lengths),
    )


def test_matched_catalogue_stops_at_the_first_reference_that_fills_it():
    outside_set = _set([10 + i % 5 for i in range(100)])
    lengths = np.array([len(s) for s in outside_set.ref_seconds])
    chosen = module.matched_references(outside_set, 300, 1)
    assert 300 <= lengths[chosen].sum() < 300 + 14
    assert (chosen == module.matched_references(outside_set, 300, 1)).all()
    assert (chosen != module.matched_references(outside_set, 300, 2)).any()
    # Exactly full is full.
    assert module.matched_references(_set([10] * 20), 50, 1).sum() == 5
    with pytest.raises(module.EvaluationError, match="hold only 200 frames"):
        module.matched_references(_set([10] * 20), 201, 1)


def _made_up(design, n=80):
    rng = np.random.default_rng(4)
    scores = {}
    for strength, model in enumerate(module.MODELS, start=1):
        noise = rng.normal(0, 1, (n, n)).astype(np.float32)
        scores[model] = noise + strength * np.eye(n, dtype=np.float32)
    matched = rng.random(n) < 0.3
    return module.SavedScores(scores, matched, dict.fromkeys(module.MODELS, 2.0))


def test_the_matched_catalogue_shows_the_drawn_and_the_own_references(ready):  # noqa: F811
    _, design, _ = ready
    saved = _made_up(design)
    report = module.build_report(saved, ON_TEST, design)
    n = len(saved.matched)
    tuned = {name: part["models"][TUNED] for name, part in report["catalogues"].items()}
    assert tuned["matched"]["false_alarms"] != tuned["all_references"]["false_alarms"]
    # The verdict rests on the matched catalogue.
    assert report["verdict"]["outside"] == {name: tuned["matched"][name] for name in ON_TEST}
    for model in module.MODELS:
        full = saved.scores[model].astype(np.float64)
        copies, others = [], []
        for i in range(n):
            drawn = [j for j in range(n) if saved.matched[j] and j != i]
            others.append(full[i, drawn].max())
            copies.append(max(others[-1], full[i, i]))
        found = report["catalogues"]["matched"]["models"][model]
        assert found["copies_found"]["value"] == np.mean(np.array(copies) >= 2.0)
        assert found["false_alarms"]["value"] == np.mean(np.array(others) >= 2.0)
        expected = type_metrics(full, np.arange(n), 2.0)
        found = report["catalogues"]["all_references"]["models"][model]
        assert {f: found[f]["value"] for f in module.FIELDS} == pytest.approx(expected)
        for field in module.FIELDS:
            low, high = found[field]["interval"]
            assert low < high and low <= found[field]["value"] <= high


def test_intervals_and_gains_rest_on_the_same_resampled_clips(ready):  # noqa: F811
    _, design, _ = ready
    saved = _made_up(design)
    report = module.build_report(saved, ON_TEST, design)
    n = len(saved.matched)
    rng = np.random.default_rng(design.seed)
    gains = []
    for _ in range(design.evidence["bootstrap_resamples"]):
        rows = rng.integers(0, n, size=n)
        pair = [
            type_metrics(saved.scores[m][rows], rows, 0.0)["average_precision"]
            for m in (TUNED, FROZEN)
        ]
        gains.append(pair[0] - pair[1])
    entry = report["catalogues"]["all_references"]["fine_tuned_over_frozen_network"]
    assert entry["interval"] == pytest.approx(list(np.quantile(gains, [0.025, 0.975])))
    assert entry["value"] > 0


@pytest.mark.parametrize(
    ("found", "alarms", "result"),
    [
        ([0.5, 0.79], [0.0, 0.2], "clear_drop"),
        ([0.5, 0.80], [0.0, 0.2], "no_clear_drop"),
        ([0.7, 0.95], [0.11, 0.2], "clear_drop"),
        ([0.7, 0.95], [0.10, 0.2], "no_clear_drop"),
        ([0.9, 0.95], [0.0, 0.05], "no_clear_drop"),
    ],
)
def test_a_drop_is_clear_when_a_whole_interval_is_on_the_worse_side(found, alarms, result):
    tuned = {
        "copies_found": {"value": 0, "interval": found},
        "false_alarms": {"value": 0, "interval": alarms},
    }
    assert module.judge(tuned, ON_TEST)["result"] == result
