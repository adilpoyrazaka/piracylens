"""Tests for the frozen network baseline, with a stand-in for the networks."""

import dataclasses
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import frozen_cnn as module
from piracylens.detect import perceptual_hash
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import load_design

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


def _picture(seed: int) -> np.ndarray:
    coarse = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return cv2.resize(coarse, (160, 90), interpolation=cv2.INTER_CUBIC)


def _thumbnail(pictures: np.ndarray) -> np.ndarray:
    """A stand-in network: the picture itself, at 8 by 8 pixels."""
    small = [cv2.resize(p, (8, 8), interpolation=cv2.INTER_AREA) for p in pictures]
    return np.array(small, dtype=np.float32).reshape(len(pictures), -1) - 127


def _first_colour(pictures: np.ndarray) -> np.ndarray:
    """A weaker stand-in, which sees one colour only."""
    return _thumbnail(pictures)[:, ::3]


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Frames for the repo's film list, stored perceptual hash scores, a short PCA."""
    films = load_films(CONFIGS / "detection_films.yaml").films
    design = load_design(CONFIGS / "detection_preregistration.yaml", films)
    design = dataclasses.replace(
        design,
        models={**design.models, "networks": {**design.models["networks"], "pca_components": 20}},
        evidence={**design.evidence, "bootstrap_resamples": 50},
    )
    folder = tmp_path / "frames"
    entries, manifest = {}, {}
    for number, film in enumerate(films):
        for second in range(21):
            path = catalogue_path(folder, film.id, second)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), _picture(1000 * number + second))
        clips = []
        # The second clip has fewer frames, so that the rows of the clips differ in length.
        for start, count in ((0, 10), (10, 7)):
            part = list(range(start, start + count))
            for second in part:
                path = clip_path(folder, film.id, start, second)
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(catalogue_path(folder, film.id, second), path)
            clips.append({"start": start, "shift_s": 0.0, "seconds": part})
        entries[film.id] = {"sha256": film.id, "catalogue": list(range(21)), "clips": clips}
        manifest[film.id] = {"sha256": film.id}
    index = {"seed": design.seed, "sampling": dict(design.sampling), "films": entries}
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.chdir(REPO_ROOT)
    for target in (module, perceptual_hash):
        monkeypatch.setattr(target, "FRAMES", folder)
        monkeypatch.setattr(target, "MANIFEST", tmp_path / "manifest.json")
        monkeypatch.setattr(target, "OUT_DIR", tmp_path / "out")
        monkeypatch.setattr(target, "load_design", lambda *_: design)
    stand_ins = {"EfficientNetB0": _first_colour, "ResNet50": _thumbnail}
    monkeypatch.setattr(module, "load_frozen", lambda name, _: stand_ins[name])
    return tmp_path, design, stand_ins


def test_command_scores_both_networks_on_validation_clips_only(study, capsys):
    folder, design, _ = study
    for film_id in design.split.test + design.split.train:
        shutil.rmtree(folder / "frames" / "clips" / film_id)
    assert module.main(["--dry-run"]) == 0
    assert not (folder / "out").exists()
    assert "threshold" not in capsys.readouterr().out

    assert module.main([]) == 1
    assert "run that model first" in capsys.readouterr().err
    assert perceptual_hash.main([]) == 0
    assert module.main([]) == 0

    out = folder / "out"
    summary = json.loads((out / "frozen_cnn_validation.json").read_text(encoding="utf-8"))
    best = {
        name: entry["without_pca"]["average_precision"]
        for name, entry in summary["networks"].items()
    }
    assert summary["frozen_network"] == max(best, key=best.get)
    assert {n: e["vector_size"] for n, e in summary["networks"].items()} == {
        "EfficientNetB0": 64,
        "ResNet50": 192,
    }
    for backbone in ("efficientnetb0", "resnet50"):
        for label in ("without_pca", "with_pca"):
            stem = f"frozen_{backbone}_{label}_validation"
            result = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
            assert (result["clips"], result["non_copies"]) == (4, 24)
            assert result["non_copies_flagged"] <= 1
            assert set(result["per_type"]) == {*design.distortions["training"], "mean"}
            assert result["undistorted"]["precision_at_1"] == 1
            assert ("right_moment" in result) == (label == "without_pca")
            if label == "without_pca":
                assert result["right_moment"]["undistorted"]["value"] == 1
                assert result["right_moment"]["reencode"]["value"] > 0.5
            with np.load(out / f"{stem}.npz") as saved:
                own = [saved["film_ids"].tolist().index(f) for f in saved["film_of_clip"]]
                # Undistorted clips are exact copies of catalogue frames here.
                assert saved["undistorted"][range(4), own] == pytest.approx([1] * 4, abs=1e-5)


def test_pca_sees_catalogue_frames_of_training_films_only(study, monkeypatch):
    _, design, stand_ins = study
    seen = []
    original = module.fit_pca
    monkeypatch.setattr(module, "fit_pca", lambda v, rules: (seen.append(v), original(v, rules))[1])
    assert perceptual_hash.main([]) == 0
    assert module.main([]) == 0
    folder = module.FRAMES
    pictures = np.array(
        [
            module.prepare(module.read_image(catalogue_path(folder, film_id, second)), 224)
            for film_id in sorted(design.split.train)
            for second in range(21)
        ]
    )
    for vectors, network in zip(seen, stand_ins.values(), strict=True):
        assert vectors == pytest.approx(module.embed(network, pictures), abs=1e-5)


def test_every_clip_is_scored_on_its_own_frames(study):
    folder, design, _ = study
    assert perceptual_hash.main([]) == 0
    assert module.main([]) == 0

    def vectors(paths):
        return module.embed(
            _thumbnail, np.array([module.prepare(module.read_image(p), 224) for p in paths])
        )

    films = sorted(design.split.train + design.split.validation + design.split.test)
    catalogue = vectors([catalogue_path(module.FRAMES, f, s) for f in films for s in range(21)])
    expected = []
    for film_id in design.split.validation:
        for start, count in ((0, 10), (10, 7)):
            seconds = range(start, start + count)
            clip = vectors([clip_path(module.FRAMES, film_id, start, s) for s in seconds])
            best = (clip @ catalogue.T).reshape(count, len(films), 21).max(axis=2)
            expected.append(best.mean(axis=0))
    with np.load(folder / "out" / "frozen_resnet50_without_pca_validation.npz") as saved:
        assert saved["undistorted"] == pytest.approx(np.array(expected), abs=1e-5)


def test_moment_check_uses_the_instant_each_frame_was_taken(study):
    folder, design, _ = study
    path = module.FRAMES / "index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    # Two whole seconds off is still right, anything above is not.
    first, second = design.split.validation
    for film_id, shift in ((first, 2.0), (second, 2.5)):
        for clip in index["films"][film_id]["clips"]:
            clip["shift_s"] = shift
    path.write_text(json.dumps(index), encoding="utf-8")
    assert perceptual_hash.main([]) == 0
    assert module.main([]) == 0
    for stem in ("phash", "frozen_resnet50_without_pca"):
        text = (folder / "out" / f"{stem}_validation.json").read_text(encoding="utf-8")
        per_film = json.loads(text)["right_moment"]["undistorted"]["per_film"]
        assert per_film == {first: 1, second: 0}


def test_a_tie_goes_to_the_first_backbone(study, monkeypatch):
    folder, _, _ = study
    monkeypatch.setattr(module, "load_frozen", lambda name, _: _thumbnail)
    assert perceptual_hash.main([]) == 0
    assert module.main([]) == 0
    summary = json.loads((folder / "out" / "frozen_cnn_validation.json").read_text("utf-8"))
    assert summary["frozen_network"] == "EfficientNetB0"


def test_stored_scores_of_other_clips_are_rejected(study, capsys):
    folder, _, _ = study
    assert perceptual_hash.main([]) == 0
    path = folder / "out" / "phash_validation.npz"
    with np.load(path) as saved:
        content = dict(saved)
    content["starts"] = content["starts"] + 1
    np.savez(path, **content)
    assert module.main([]) == 1
    assert "other clips" in capsys.readouterr().err
