"""Tests for the single reading of the test films, on made-up frames and networks."""

import json
import shutil

import numpy as np
import pytest
from test_detection_fine_tuned import scored  # noqa: F401
from test_detection_frozen_cnn import _first_colour, _thumbnail, study  # noqa: F401

from piracylens.detect import fine_tuned, frozen_cnn, perceptual_hash
from piracylens.detect import single_reading as module
from piracylens.detect.films import load_films
from piracylens.detect.reading_report import DECIDING, FROZEN, HASH, MODELS, PCA, TUNED
from piracylens.detect.reading_rules import load_rules


def _tuned(pictures):
    """A stand-in between the two frozen ones: every colour, but at 2 by 2 pixels."""
    grid = _thumbnail(pictures).reshape(len(pictures), 8, 8, 3)
    return grid.reshape(len(pictures), 2, 4, 2, 4, 3).mean(axis=(2, 4)).reshape(len(pictures), -1)


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    """A folder for the validation results, which are the same for every test."""
    return tmp_path_factory.mktemp("stored") / "out"


@pytest.fixture
def ready(scored, stored, monkeypatch):  # noqa: F811
    """Everything the reading needs, up to and including the stored validation results."""
    folder, design, _ = scored
    small = {**design.models["networks"], "pca_components": 10}
    object.__setattr__(design, "models", {**design.models, "networks": small})
    object.__setattr__(design, "evidence", {**design.evidence, "bootstrap_resamples": 15})
    stand_ins = {"EfficientNetB0": _first_colour, "ResNet50": _thumbnail}
    monkeypatch.setattr(fine_tuned, "load_trained", lambda *_: _tuned)
    out = folder / "out"
    if stored.exists():
        shutil.copytree(stored, out)
    else:
        assert perceptual_hash.main([]) == 0
        assert frozen_cnn.main([]) == 0
        assert fine_tuned.main([]) == 0
        shutil.copytree(out, stored)
    for file, key, value in (
        ("frozen_cnn_validation.json", "frozen_network", "ResNet50"),
        ("fine_tuned_validation.json", "chosen", "resnet50_1_unfrozen_repeat_0"),
    ):
        _change(out / file, key, value)
    rules, _ = load_rules(module.RULES, load_films(module.FILMS).films)
    monkeypatch.setattr(module, "load_rules", lambda *_: (rules, design))
    monkeypatch.setattr(module, "FRAMES", frozen_cnn.FRAMES)
    monkeypatch.setattr(module, "MANIFEST", frozen_cnn.MANIFEST)
    monkeypatch.setattr(module, "OUT_DIR", out)
    monkeypatch.setattr(module, "load_frozen", lambda name, _: stand_ins[name])
    monkeypatch.setattr(module, "load_trained", lambda *_: _tuned)
    return folder, design, out


def _change(path, key, value):
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, key: value}), encoding="utf-8")


def _hide_test_clips(folder, design):
    for film_id in design.split.test:
        shutil.rmtree(folder / "frames" / "clips" / film_id)


def _nothing_was_read(out):
    return not list(out.glob("test_reading*"))


def test_dry_run_opens_no_test_clip_and_writes_nothing(ready, capsys):
    folder, design, out = ready
    _hide_test_clips(folder, design)
    capsys.readouterr()
    assert module.main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "no test clip was opened" in printed
    assert "VERDICT" not in printed
    # 4 test films with clips of 10 and 7 frames, undistorted and in ten types.
    assert "748 test pictures from 8 clips" in printed
    assert _nothing_was_read(out)


def test_one_run_gives_the_verdict_and_a_second_one_is_refused(ready, capsys):
    _, design, out = ready
    capsys.readouterr()
    assert module.main([]) == 0
    printed = capsys.readouterr().out
    assert printed.index("validation scores reproduced") < printed.index("test clips prepared")
    assert printed.index("scores of all models saved") < printed.index("VERDICT")
    report = json.loads((out / "test_reading.json").read_text(encoding="utf-8"))
    assert report["clips"] == 8
    verdict = report["verdict"]
    low, high = verdict[DECIDING]["interval"]
    expected = "beats_frozen" if low > 0 else "worse_than_frozen" if high < 0 else None
    assert verdict["result"] == (expected or "no_difference_shown")
    assert verdict[DECIDING] == report["gains"][DECIDING]["groups"]["all"]
    assert f"{verdict[DECIDING]['value']:+.6f}  [{low:+.6f}, {high:+.6f}]" in printed
    assert set(report["models"]) == set(MODELS)
    types = {*design.distortions["training"], *design.distortions["test_only"]}
    for model in report["models"].values():
        assert set(model["per_type"]) == types
        assert set(model["per_film"]) == set(design.split.test)
        assert model["undistorted"]["precision_at_1"] == 1
        for film, part in model["per_film"].items():
            has_interval = "interval" in part["groups"]["all"]["average_precision"]
            assert has_interval == (film == "tears-of-steel")
    for model in (HASH, FROZEN, TUNED):
        assert report["right_moment"][model]["all"]["undistorted"]["value"] == 1
    assert set(report["right_moment"]) == {"tolerance_s", HASH, FROZEN, TUNED}

    before = (out / "test_reading.json").read_bytes()
    for arguments in ([], ["--dry-run"]):
        assert module.main(arguments) == 1
        assert "have been read" in capsys.readouterr().err
    assert (out / "test_reading.json").read_bytes() == before


def test_every_model_keeps_its_stored_validation_threshold(ready):
    _, _, out = ready
    assert module.main([]) == 0
    models = json.loads((out / "test_reading.json").read_text(encoding="utf-8"))["models"]
    tuned = "fine_tuned_resnet50_1_unfrozen_repeat_0"
    for model, stem in (
        (HASH, "phash"),
        (FROZEN, "frozen_resnet50_without_pca"),
        (FROZEN + PCA, "frozen_resnet50_with_pca"),
        (TUNED, f"{tuned}_without_pca"),
        (TUNED + PCA, f"{tuned}_with_pca"),
    ):
        stored = json.loads((out / f"{stem}_validation.json").read_text(encoding="utf-8"))
        assert models[model]["threshold"] == stored["threshold"]


def test_stored_scores_that_do_not_come_out_stop_before_any_test_clip(ready, capsys):
    folder, design, out = ready
    _hide_test_clips(folder, design)
    path = out / "fine_tuned_resnet50_1_unfrozen_repeat_0_with_pca_validation.npz"
    with np.load(path) as data:
        arrays = dict(data)
    original = arrays["undistorted"].copy()
    arrays["undistorted"][0, 0] = original[0, 0] + 0.0002
    np.savez_compressed(path, **arrays)
    assert module.main([]) == 1
    assert "not reproduced; no test clip was opened" in capsys.readouterr().err
    assert _nothing_was_read(out)

    # Within the tolerance the check passes, and only then the missing clips are noticed.
    arrays["undistorted"][0, 0] = original[0, 0] + 0.00005
    np.savez_compressed(path, **arrays)
    assert module.main([]) == 1
    assert "is missing or cannot be read" in capsys.readouterr().err
    assert _nothing_was_read(out)


def test_scores_that_are_not_numbers_do_not_pass_the_check(ready, monkeypatch, capsys):
    _, _, out = ready
    monkeypatch.setattr(module, "largest_difference", lambda *_: float("nan"))
    assert module.main([]) == 1
    assert "not reproduced" in capsys.readouterr().err
    assert _nothing_was_read(out)


@pytest.mark.parametrize(
    ("file", "key", "value", "message"),
    [
        ("phash_validation.json", "threshold", 0.5, "does not fit its scores"),
        ("frozen_cnn_validation.json", "frozen_network", "EfficientNetB0", "the rules name"),
        ("fine_tuned_validation.json", "chosen", "resnet50_2_unfrozen_repeat_0", "the rules name"),
    ],
)
def test_other_validation_results_are_refused(ready, capsys, file, key, value, message):
    _, _, out = ready
    _change(out / file, key, value)
    for arguments in (["--dry-run"], []):
        assert module.main(arguments) == 1
        assert message in capsys.readouterr().err
    assert _nothing_was_read(out)


def test_a_run_that_breaks_off_before_the_scores_are_saved_starts_again(ready, monkeypatch, capsys):
    _, _, out = ready
    capsys.readouterr()

    def interrupted(*_):
        raise OSError("disk gone")

    with monkeypatch.context() as patch:
        patch.setattr(module, "find_moments", interrupted)
        assert module.main([]) == 1
    printed = capsys.readouterr().out
    assert "VERDICT" not in printed and "gain" not in printed
    assert _nothing_was_read(out)
    assert module.main([]) == 0


def test_once_the_scores_exist_only_the_report_is_made(ready, monkeypatch, capsys):
    folder, _, out = ready

    def broken(*_):
        raise OSError("report failed")

    with monkeypatch.context() as patch:
        patch.setattr(module, "build_report", broken)
        assert module.main([]) == 1
    scores = (out / "test_reading_scores.npz").read_bytes()
    assert not (out / "test_reading.json").exists()

    def forbidden(*_):
        raise AssertionError("a model was loaded again")

    monkeypatch.setattr(module, "load_frozen", forbidden)
    monkeypatch.setattr(module, "load_trained", forbidden)
    shutil.rmtree(folder / "frames")
    capsys.readouterr()
    assert module.main(["--dry-run"]) == 0
    assert not (out / "test_reading.json").exists()
    assert module.main([]) == 0
    assert "only the report is made" in capsys.readouterr().out
    first = (out / "test_reading.json").read_bytes()
    assert (out / "test_reading_scores.npz").read_bytes() == scores
    (out / "test_reading.json").unlink()
    assert module.main([]) == 0
    assert (out / "test_reading.json").read_bytes() == first


def test_scores_of_another_design_file_are_refused(ready, monkeypatch, capsys):
    _, _, out = ready
    assert module.main([]) == 0
    (out / "test_reading.json").unlink()
    monkeypatch.setattr(module, "_sha256", lambda _: "0" * 64)
    assert module.main([]) == 1
    assert "another design file" in capsys.readouterr().err
