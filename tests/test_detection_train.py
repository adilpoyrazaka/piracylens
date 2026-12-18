"""Tests for the training of the networks, on small pictures and without a download."""

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import train as module
from piracylens.detect import training_pairs
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.networks import build_backbone
from piracylens.detect.preregistration import load_design
from piracylens.detect.training_pairs import (
    Pair,
    drawn_distortion,
    find_pairs,
    round_order,
    wrong_frames,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
FILMS = load_films(CONFIGS / "detection_films.yaml").films
DESIGN = load_design(CONFIGS / "detection_preregistration.yaml", FILMS)
RULES = DESIGN.models["training"]


def _index(catalogue, clips):
    return {film_id: {"catalogue": catalogue, "clips": clips} for film_id in DESIGN.split.train}


def test_right_frame_is_the_nearest_within_the_limit():
    clips = [
        {"start": 0, "shift_s": 0.6, "seconds": [0, 1, 4]},
        {"start": 10, "shift_s": 0.5, "seconds": [10]},
    ]
    pairs, without = find_pairs(_index([0, 1, 2, 10, 11], clips), DESIGN)
    # 0.6 is nearest to 1, 1.6 to 2; 4.6 has none within a second; 10.5 is a tie.
    assert [p.right_second for p in pairs[:3]] == [1, 2, 10]
    assert pairs[0].taken_at == 0.6
    assert len(pairs) == 18 and without == 6
    assert {p.film_id for p in pairs} == set(DESIGN.split.train)


def test_wrong_frames_are_other_films_or_far_enough_in_time():
    pairs = [
        Pair("a", 0, 0, 0.5, 0),
        Pair("a", 0, 10, 10.5, 10),
        Pair("a", 0, 11, 11.0, 11),
        Pair("b", 0, 0, 0.5, 0),
    ]
    assert wrong_frames(pairs, 10).tolist() == [
        [False, False, True, True],  # 10 is 9.5 s from 0.5; 11 is 10.5 s away
        [True, False, False, True],
        [True, False, False, True],
        [True, True, True, False],
    ]


def test_draws_depend_on_round_and_repeat_and_use_training_types_only():
    pairs = [Pair("spring", 0, s, s + 0.5, s) for s in range(300)]
    first = [drawn_distortion(p, DESIGN, 0, 0) for p in pairs]
    assert first == [drawn_distortion(p, DESIGN, 0, 0) for p in pairs]
    assert first != [drawn_distortion(p, DESIGN, 0, 1) for p in pairs]
    assert first != [drawn_distortion(p, DESIGN, 1, 0) for p in pairs]
    names = [name for name, _ in first]
    assert set(names) == set(DESIGN.distortions["training"])
    assert min(names.count(n) for n in set(names)) > 25
    low, high = DESIGN.distortions["settings"]["crop"]["kept_share"]
    shares = [p["kept_share"] for n, p in first if n == "crop"]
    assert low <= min(shares) < max(shares) <= high

    order = round_order(50, 1, 0, 0)
    assert sorted(order) == list(range(50)) and order == round_order(50, 1, 0, 0)
    assert order != round_order(50, 1, 0, 1) and order != round_order(50, 1, 1, 0)


def _with_similarities(rows):
    """Vectors whose products are the given rows: unit right frames on the axes."""
    rows = np.array(rows, dtype=np.float32)
    return rows, np.eye(rows.shape[1], dtype=np.float32)


def test_loss_uses_the_most_similar_semi_hard_frame():
    distorted, right = _with_similarities(
        [
            [0.80, 0.75, 0.72, 0.90],  # 0.75 counts; 0.90 is more similar than the right one
            [0.30, 0.80, 0.69, 0.20],  # nothing within the margin
            [0.50, 0.79, 0.80, 0.75],  # 0.79 is not a wrong frame, 0.75 is
            [0.10, 0.10, 0.10, 0.80],
        ]
    )
    wrong = ~np.eye(4, dtype=bool)
    wrong[2, 1] = False
    loss, share = module.triplet_loss(distorted, right, wrong, 0.1)
    assert float(loss) == pytest.approx(0.05, abs=1e-6)
    assert float(share) == 0.5
    loss, share = module.triplet_loss(distorted[1:2], right[1:2], wrong[:1, :1], 0.1)
    assert (float(loss), float(share)) == (0, 0)


@pytest.mark.parametrize(
    ("name", "sizes"),
    [("EfficientNetB0", (1_118_000, 1_697_000)), ("ResNet50", (4_459_520, 8_919_040))],
)
def test_only_the_last_blocks_are_trained(name, sizes):
    for blocks, expected in zip((1, 2), sizes, strict=True):
        model, _ = build_backbone(name, 64, None)
        layers = module.unfreeze(model, RULES["last_blocks"][name], blocks)
        allowed = tuple(p for step in RULES["last_blocks"][name][:blocks] for p in step)
        assert all(layer.startswith(allowed) for layer in layers)
        assert not any("bn" in layer for layer in layers)
        size = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        assert size == pytest.approx(expected, rel=0.02)
    with pytest.raises(module.TrainingError, match="no layers found"):
        module.unfreeze(model, [["block99"]], 1)


def test_a_step_moves_the_trained_layers_and_nothing_else():
    model, _ = build_backbone("ResNet50", 64, None)
    module.unfreeze(model, RULES["last_blocks"]["ResNet50"], 1)
    # Wrong frames count with any similarity below the right one here.
    step = module.build_step(model, {**RULES, "margin": 0.99, "learning_rate": 0.001})
    numbers = np.random.default_rng(0).normal(size=(8, 64, 64, 3)).astype(np.float32) * 50
    before = {w.path: w.numpy().copy() for w in model.weights}
    _, share = step(numbers, ~np.eye(4, dtype=bool))
    assert float(share) > 0
    moved = {w.path for w in model.weights if not np.array_equal(before[w.path], w.numpy())}
    assert moved == {w.path for w in model.trainable_weights}


def test_a_step_computes_vectors_as_in_use_without_dropout():
    import keras

    inputs = keras.Input((4,))
    x = keras.layers.Dropout(0.5)(keras.layers.Dense(16, activation="relu")(inputs))
    model = keras.Model(inputs, keras.layers.Dense(8)(x))
    numbers = np.random.default_rng(2).normal(size=(12, 4)).astype(np.float32)
    vectors = model.predict_on_batch(numbers)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    wrong = ~np.eye(6, dtype=bool)
    expected = module.triplet_loss(vectors[:6], vectors[6:], wrong, 0.9)
    loss, share = module.build_step(model, {**RULES, "margin": 0.9})(numbers, wrong)
    assert float(share) > 0
    assert float(loss) == pytest.approx(float(expected[0]), abs=1e-5)


def test_collapse_is_measured_between_films():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    films = np.array(["a", "a", "b", "b"])
    assert module.similarity_between_films(vectors, films) == pytest.approx(0.3)


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Frames of the training films only, a small network, two short rounds."""
    import keras

    def small_network(name, rules):
        keras.utils.set_random_seed(1)
        inputs = keras.Input((32, 32, 3))
        x = keras.layers.Rescaling(1 / 127.5, offset=-1, name="stem_scale")(inputs)
        x = keras.layers.Conv2D(8, 3, strides=2, name="stem_conv")(x)
        x = keras.layers.Conv2D(8, 3, strides=2, name="conv5_block2_conv")(x)
        x = keras.layers.BatchNormalization(name="conv5_block3_bn")(x)
        x = keras.layers.Conv2D(16, 3, name="conv5_block3_conv")(x)
        model = keras.Model(inputs, keras.layers.GlobalAveragePooling2D()(x))
        return model, lambda p: model.predict_on_batch(p.astype(np.float32))

    training = {**RULES, "rounds": 2, "pairs_per_step": 16, "margin": 0.9, "learning_rate": 0.01}
    design = dataclasses.replace(
        DESIGN,
        models={
            **DESIGN.models,
            "networks": {**DESIGN.models["networks"], "input_size": 32},
            "training": training,
        },
    )
    folder = tmp_path / "frames"
    entries, manifest = {}, {}
    for number, film in enumerate(FILMS):
        clips = [{"start": 0, "shift_s": 0.25, "seconds": list(range(10))}]
        entries[film.id] = {"sha256": film.id, "catalogue": list(range(10)), "clips": clips}
        manifest[film.id] = {"sha256": film.id}
        if film.id not in design.split.train:
            continue
        for second in range(10):
            rng = np.random.default_rng(100 * number + second)
            coarse = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
            picture = cv2.resize(coarse, (160, 90), interpolation=cv2.INTER_CUBIC)
            for path in (
                catalogue_path(folder, film.id, second),
                clip_path(folder, film.id, 0, second),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), picture)
    index = {"seed": design.seed, "sampling": dict(design.sampling), "films": entries}
    (folder / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(module, "FRAMES", folder)
    monkeypatch.setattr(module, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "models")
    monkeypatch.setattr(module, "PICTURES", tmp_path / "pictures")
    monkeypatch.setattr(module, "load_design", lambda *_: design)
    monkeypatch.setattr(module, "load_pretrained", small_network)
    return tmp_path, design


ARGS = ["--backbone", "ResNet50", "--blocks", "1"]


def test_training_reads_training_films_only_and_saves_a_usable_network(study, capsys):
    import keras

    folder, _ = study
    assert module.main(ARGS) == 0
    name = "resnet50_1_unfrozen_repeat_0"
    record = json.loads((folder / "models" / f"{name}.json").read_text(encoding="utf-8"))
    path = folder / "models" / f"{name}.keras"
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["layers_trained"] == ["conv5_block3_conv"]
    assert (record["pairs"], len(record["rounds"])) == (60, 2)
    assert record["rounds"][0]["pairs_counted"] > 0
    assert keras.saving.load_model(path, compile=False).output_shape == (None, 16)

    capsys.readouterr()
    assert module.main(ARGS) == 1
    assert "never overwritten" in capsys.readouterr().err


def test_training_repeats_exactly_and_reuses_its_pictures(study, monkeypatch):
    folder, _ = study
    assert module.main(ARGS) == 0
    first = json.loads((folder / "models/resnet50_1_unfrozen_repeat_0.json").read_text("utf-8"))
    shutil.rmtree(folder / "models")
    with monkeypatch.context() as patch:
        patch.setattr(training_pairs, "distorted_picture", None)  # would fail if called
        assert module.main(ARGS) == 0
    again = json.loads((folder / "models/resnet50_1_unfrozen_repeat_0.json").read_text("utf-8"))
    assert again["rounds"] == first["rounds"]
    assert module.main([*ARGS, "--repeat", "1"]) == 0
    other = json.loads((folder / "models/resnet50_1_unfrozen_repeat_1.json").read_text("utf-8"))
    assert other["rounds"] != first["rounds"]


def test_every_step_gets_matching_pictures_and_wrong_frames(study, monkeypatch):
    _, design = study
    seen = []
    monkeypatch.setattr(
        module, "build_step", lambda *_: lambda *given: (seen.append(given), (0.1, 1.0))[1]
    )
    assert module.main(ARGS) == 0
    films = json.loads((module.FRAMES / "index.json").read_text("utf-8"))["films"]
    pairs, _ = find_pairs(films, design)
    assert len(seen) == 2 * 3
    for number in range(2):
        order = round_order(len(pairs), design.seed, 0, number)
        for i in range(3):
            step = [pairs[r] for r in order[16 * i : 16 * (i + 1)]]
            made = [
                training_pairs.distorted_picture(p, design, module.FRAMES, 0, number) for p in step
            ]
            both = np.concatenate(
                [made, training_pairs.right_pictures(step, design, module.FRAMES)]
            )
            numbers, wrong = seen[3 * number + i]
            assert np.array_equal(numbers, module.prepare_colours("ResNet50", both))
            assert np.array_equal(wrong, wrong_frames(step, 10))


def _fails(*_):
    raise OSError("broken off")


def test_stored_pictures_are_the_distorted_frames_of_their_round(study, monkeypatch):
    folder, design = study
    pairs, _ = find_pairs(
        json.loads((module.FRAMES / "index.json").read_text("utf-8"))["films"], design
    )
    stored = training_pairs.stored_pictures(pairs, design, module.FRAMES, folder / "pictures", 0)
    assert stored.shape == (2, 60, 32, 32, 3)
    for number, i in ((0, 3), (1, 3), (1, 59)):
        expected = training_pairs.distorted_picture(pairs[i], design, module.FRAMES, 0, number)
        assert np.array_equal(stored[number, i], expected)
    kept = np.array(stored)
    del stored

    # A file made for other rules is replaced, and a broken-off one is made again.
    note = folder / "pictures" / "pictures_0.json"
    note.write_text("{}", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(training_pairs, "distorted_picture", _fails)
        with pytest.raises(OSError, match="broken off"):
            training_pairs.stored_pictures(pairs, design, module.FRAMES, folder / "pictures", 0)
    again = training_pairs.stored_pictures(pairs, design, module.FRAMES, folder / "pictures", 0)
    assert np.array_equal(again, kept)


def test_technical_failures_save_nothing(study, monkeypatch, capsys):
    folder, _ = study
    with monkeypatch.context() as patch:
        patch.setattr(module, "build_step", lambda *_: lambda *_: (float("nan"), 0.0))
        assert module.main(ARGS) == 1
    assert "not finite" in capsys.readouterr().err
    monkeypatch.setattr(module, "similarity_between_films", lambda *_: 0.95)
    assert module.main(ARGS) == 1
    assert "collapsed" in capsys.readouterr().err
    assert not (folder / "models").exists()


def test_dry_run_times_every_candidate_and_saves_nothing(study, monkeypatch, capsys):
    folder, design = study
    blocks = {"EfficientNetB0": RULES["last_blocks"]["ResNet50"]}
    blocks["ResNet50"] = blocks["EfficientNetB0"]
    training = {**design.models["training"], "last_blocks": blocks}
    patched = dataclasses.replace(design, models={**design.models, "training": training})
    monkeypatch.setattr(module, "load_design", lambda *_: patched)
    assert module.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("loss finite True") == 4
    assert not (folder / "models").exists() and not (folder / "pictures").exists()


@pytest.mark.parametrize(
    "args",
    [[], ["--backbone", "ResNet50", "--blocks", "3"], ["--backbone", "VGG16", "--blocks", "1"]],
)
def test_unknown_candidates_are_refused(args):
    with pytest.raises(SystemExit):
        module.main(args)
    with pytest.raises(SystemExit):
        module.main([*ARGS, "--repeat", "3"])
