"""Tests for scoring the fine-tuned networks, with stand-ins for the networks."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_detection_frozen_cnn import _first_colour, _thumbnail, study  # noqa: F401

from piracylens.detect import fine_tuned as module
from piracylens.detect import frozen_cnn, perceptual_hash
from piracylens.detect.networks import NetworkError, build_backbone, prepare_colours

REPO_ROOT = Path(__file__).resolve().parents[1]


def _blurred(pictures):
    """A stand-in that sees the picture at 4 by 4 pixels only."""
    return (
        _thumbnail(pictures).reshape(len(pictures), 8, 8, 3)[:, ::2, ::2].reshape(len(pictures), -1)
    )


STAND_INS = {
    ("EfficientNetB0", 1): _first_colour,
    ("ResNet50", 1): _thumbnail,
    ("EfficientNetB0", 2): _blurred,
    ("ResNet50", 2): _thumbnail,
}


@pytest.fixture
def scored(study, monkeypatch):  # noqa: F811
    """The baselines scored, and stand-ins for the trained networks."""
    folder, design, _ = study
    for target in (module,):
        monkeypatch.setattr(target, "FRAMES", frozen_cnn.FRAMES)
        monkeypatch.setattr(target, "MANIFEST", frozen_cnn.MANIFEST)
        monkeypatch.setattr(target, "OUT_DIR", folder / "out")
        monkeypatch.setattr(target, "load_design", lambda *_: design)
    loaded = []

    def load(backbone, blocks, repeat, _):
        loaded.append((backbone, blocks, repeat))
        return STAND_INS[(backbone, blocks)]

    monkeypatch.setattr(module, "load_trained", load)
    return folder, design, loaded


def test_candidates_go_from_the_simplest_up(scored):
    _, design, _ = scored
    assert module.candidates(design) == [
        ("EfficientNetB0", 1),
        ("ResNet50", 1),
        ("EfficientNetB0", 2),
        ("ResNet50", 2),
    ]
    assert module.model_name("ResNet50", 2, 1) == "resnet50_2_unfrozen_repeat_1"


def test_all_four_are_scored_on_validation_clips_only_before_the_choice(scored, capsys):
    folder, design, loaded = scored
    for film_id in design.split.test + design.split.train:
        shutil.rmtree(folder / "frames" / "clips" / film_id)
    assert module.main(["--dry-run"]) == 0
    assert not (folder / "out").exists()
    assert "threshold" not in capsys.readouterr().out

    assert module.main([]) == 1
    assert "run that model first" in capsys.readouterr().err
    assert perceptual_hash.main([]) == 0
    assert frozen_cnn.main([]) == 0
    assert module.main([]) == 0
    assert loaded[-4:] == [(*c, 0) for c in module.candidates(design)]

    out = folder / "out"
    summary = json.loads((out / "fine_tuned_validation.json").read_text(encoding="utf-8"))
    assert summary["chosen"] in summary["candidates"]
    assert (
        summary["frozen_network"]
        == json.loads((out / "frozen_cnn_validation.json").read_text(encoding="utf-8"))[
            "frozen_network"
        ]
    )
    for entry in summary["candidates"].values():
        assert set(entry["gains"]) == {
            "over_perceptual_hash",
            "over_frozen_network",
            "over_own_frozen_backbone",
        }
        for label in ("without_pca", "with_pca"):
            result = json.loads((out / entry[label]["file"]).read_text(encoding="utf-8"))
            assert (result["clips"], result["non_copies"]) == (4, 24)
            assert ("right_moment" in result) == (label == "without_pca")
            assert ("gains" in result) == (label == "without_pca")
            assert (out / entry[label]["file"].replace(".json", ".npz")).exists()
    # The stand-in of ResNet50-2 is the frozen ResNet50 stand-in, so it gains nothing.
    same = summary["candidates"]["resnet50_2_unfrozen_repeat_0"]["gains"][
        "over_own_frozen_backbone"
    ]
    assert same["value"] == 0 and same["interval"] == [0, 0]


def test_the_scores_match_the_frozen_scoring(scored):
    folder, _, _ = scored
    assert perceptual_hash.main([]) == 0
    assert frozen_cnn.main([]) == 0
    assert module.main([]) == 0
    out = folder / "out"
    with (
        np.load(out / "frozen_resnet50_with_pca_validation.npz") as frozen,
        np.load(out / "fine_tuned_resnet50_1_unfrozen_repeat_0_with_pca_validation.npz") as tuned,
    ):
        assert set(frozen) == set(tuned)
        for key in frozen:
            assert np.array_equal(frozen[key], tuned[key])


def _gains(table):
    return lambda best, other: {"value": 0.0, "interval": table[other]}


def test_the_simplest_not_clearly_worse_candidate_is_chosen():
    order = [("E", 1), ("R", 1), ("E", 2), ("R", 2)]
    ap = {("E", 1): 0.95, ("R", 1): 0.97, ("E", 2): 0.96, ("R", 2): 0.99}
    # The simplest is clearly worse, the second is not.
    intervals = {("E", 1): [0.01, 0.05], ("R", 1): [0.0, 0.03], ("E", 2): [-0.01, 0.02]}
    chosen, steps = module.choose(order, ap, _gains(intervals))
    assert chosen == ("R", 1)
    assert steps["best"] == "r_2_unfrozen_repeat_0"
    assert [s["clearly_worse"] for s in steps["steps"].values()] == [True, False]
    # All simpler ones clearly worse: the best itself.
    clearly = {c: [0.001, 0.01] for c in order}
    assert module.choose(order, ap, _gains(clearly))[0] == ("R", 2)
    # A tie for the best goes to the simpler candidate.
    tied = {**ap, ("E", 1): 0.99}
    assert module.choose(order, tied, _gains(clearly))[0] == ("E", 1)


def test_repeats_need_the_choice_and_score_the_chosen_ones_repeats(scored, capsys):
    folder, design, loaded = scored
    assert module.main(["--repeats"]) == 1
    assert "score the candidates first" in capsys.readouterr().err
    assert perceptual_hash.main([]) == 0
    assert frozen_cnn.main([]) == 0
    assert module.main([]) == 0
    chosen = json.loads((folder / "out" / "fine_tuned_validation.json").read_text("utf-8"))
    loaded.clear()
    assert module.main(["--repeats"]) == 0
    backbone, blocks = next(
        c for c in module.candidates(design) if module.model_name(*c, 0) == chosen["chosen"]
    )
    assert loaded == [(backbone, blocks, 1), (backbone, blocks, 2)]
    repeats = json.loads((folder / "out" / "fine_tuned_repeats_validation.json").read_text("utf-8"))
    assert repeats["chosen"] == chosen["chosen"]
    assert set(repeats["repeats"]) == {module.model_name(backbone, blocks, r) for r in (1, 2)}
    # The candidates' summary and choice are left as they were.
    again = json.loads((folder / "out" / "fine_tuned_validation.json").read_text("utf-8"))
    assert again == chosen


def test_a_trained_network_is_loaded_only_if_it_is_the_recorded_file(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(module, "MODELS", tmp_path)
    design = module.load_design(module.DESIGN, module.load_films(module.FILMS).films)
    model, _ = build_backbone("EfficientNetB0", 32, None)
    name = module.model_name("EfficientNetB0", 1, 0)
    path = tmp_path / f"{name}.keras"
    with pytest.raises(NetworkError, match="train it first"):
        module.load_trained("EfficientNetB0", 1, 0, design)
    model.save(path)
    record = {
        "backbone": "EfficientNetB0",
        "unfrozen_blocks": 1,
        "repeat": 0,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "design_sha256": hashlib.sha256(Path(module.DESIGN).read_bytes()).hexdigest(),
    }

    def write(**changes):
        (tmp_path / f"{name}.json").write_text(json.dumps({**record, **changes}))

    write()
    pictures = np.random.default_rng(1).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    network = module.load_trained("EfficientNetB0", 1, 0, design)
    expected = model.predict_on_batch(prepare_colours("EfficientNetB0", pictures))
    assert network(pictures) == pytest.approx(expected, abs=1e-5)

    for changes, message in (
        ({"sha256": "0" * 64}, "has the hash"),
        ({"design_sha256": "0" * 64}, "another design file"),
        ({"unfrozen_blocks": 2}, "another network"),
    ):
        write(**changes)
        with pytest.raises(NetworkError, match=message):
            module.load_trained("EfficientNetB0", 1, 0, design)
