"""Tests for the perceptual hash baseline, on small generated pictures."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import perceptual_hash as module
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.perceptual_hash import equal_bits, perceptual_hash
from piracylens.detect.preregistration import load_design

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


def _picture(seed: int) -> np.ndarray:
    coarse = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(coarse, (160, 90), interpolation=cv2.INTER_CUBIC)


def test_hash_has_half_of_its_bits_set_and_survives_small_changes():
    picture = _picture(1)
    bits = perceptual_hash(picture, 32, 8)
    assert bits.shape == (64,) and bits.sum() == 32
    half = cv2.resize(picture, (80, 45), interpolation=cv2.INTER_AREA)
    darker = cv2.convertScaleAbs(picture, alpha=0.8)
    for changed in (half, darker):
        assert (bits == perceptual_hash(changed, 32, 8)).mean() > 0.9
    others = [(bits == perceptual_hash(_picture(s), 32, 8)).mean() for s in range(2, 30)]
    assert np.mean(others) < 0.65


def test_hash_reads_rows_and_columns_in_order():
    # One slow wave from left to right: the strongest bit is the first row's second.
    x = np.arange(32)
    wave = 128 + 100 * np.cos(np.pi * (x + 0.5) / 32)
    picture = np.repeat(np.tile(wave, (32, 1))[:, :, None], 3, axis=2).astype(np.uint8)
    bits = perceptual_hash(picture, 32, 8).reshape(8, 8)
    assert bits[0, 1]
    assert not perceptual_hash(255 - picture, 32, 8).reshape(8, 8)[0, 1]


def test_equal_bits_counts_every_pair():
    a = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
    b = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=bool)
    assert equal_bits(a, b).tolist() == [[1, 0, 0.5], [0.5, 0.5, 0.5]]


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Frames for the repo's film list: every second of every film its own picture."""
    films = load_films(CONFIGS / "detection_films.yaml").films
    design = load_design(CONFIGS / "detection_preregistration.yaml", films)
    folder = tmp_path / "frames"
    entries, manifest = {}, {}
    for number, film in enumerate(films):
        seconds = list(range(21))
        for second in seconds:
            path = catalogue_path(folder, film.id, second)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), _picture(1000 * number + second))
        clips = []
        for start in (0, 10):
            part = list(range(start, start + 10))
            for second in part:
                path = clip_path(folder, film.id, start, second)
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(catalogue_path(folder, film.id, second), path)
            clips.append({"start": start, "shift_s": 0.0, "seconds": part})
        entries[film.id] = {"sha256": film.id, "catalogue": seconds, "clips": clips}
        manifest[film.id] = {"sha256": film.id}
    index = {"seed": design.seed, "sampling": dict(design.sampling), "films": entries}
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(module, "FRAMES", folder)
    monkeypatch.setattr(module, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "out")
    return tmp_path, design


def test_command_scores_validation_clips_only(study, capsys):
    folder, design = study
    for film_id in design.split.test + design.split.train:
        shutil.rmtree(folder / "frames" / "clips" / film_id)
    assert module.main(["--dry-run"]) == 0
    assert not (folder / "out").exists()
    assert "threshold" not in capsys.readouterr().out

    assert module.main([]) == 0
    result = json.loads((folder / "out" / "phash_validation.json").read_text(encoding="utf-8"))
    assert (result["clips"], result["non_copies"]) == (4, 24)
    assert result["non_copies_flagged"] <= 1
    assert set(result["per_type"]) == {*design.distortions["training"], "mean"}
    assert set(result["per_film"]) == set(design.split.validation)
    # Undistorted clips are exact copies of catalogue frames here.
    assert result["undistorted"]["precision_at_1"] == 1
    moments = result["right_moment"]
    assert set(moments) == {"tolerance_s", "undistorted", *design.distortions["training"], "mean"}
    assert moments["undistorted"]["value"] == 1
    assert 0.5 < moments["reencode"]["value"] <= 1
    with np.load(folder / "out" / "phash_validation.npz") as saved:
        assert saved["undistorted"].shape == (4, 12)
        own = [saved["film_ids"].tolist().index(f) for f in saved["film_of_clip"]]
        assert saved["undistorted"][range(4), own].tolist() == [1, 1, 1, 1]
        assert not set(design.distortions["test_only"]) & set(saved.files)


def test_frames_of_another_design_or_film_are_rejected(study, capsys):
    folder, _ = study
    path = folder / "frames" / "index.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    for change, message in (
        ({"seed": 1}, "other sampling rules"),
        ({"sampling": {**original["sampling"], "jpeg_quality": 90}}, "other sampling rules"),
        ({"films": {**original["films"], "sintel": {"sha256": "x"}}}, "other film files"),
    ):
        path.write_text(json.dumps({**original, **change}), encoding="utf-8")
        assert module.main([]) == 1
        assert message in capsys.readouterr().err
    path.unlink()
    assert module.main([]) == 1
    assert "extract the frames first" in capsys.readouterr().err
    assert not (folder / "out").exists()
