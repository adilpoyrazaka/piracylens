"""Tests for the heat maps, with untrained networks on made-up frames."""

import json
from collections import Counter

import cv2
import numpy as np
import pytest
import yaml
from test_detection_frozen_cnn import study  # noqa: F401

from piracylens.detect import frozen_cnn
from piracylens.detect import grad_cam as module
from piracylens.detect.films import load_films
from piracylens.detect.networks import NetworkError, build_backbone, prepare_colours, to_unit_length
from piracylens.detect.reading_rules import RulesError, load_rules
from piracylens.detect.validation import EvaluationError

TYPES = ("a", "b", "c")
CLIPS = [("f", {"start": 10 * i, "seconds": list(range(10 * i, 10 * i + 9))}) for i in range(12)]


@pytest.fixture(scope="module")
def network():
    """An untrained ResNet50 for small pictures."""
    return build_backbone("ResNet50", 64, None)[0]


def test_every_type_gets_equally_many_different_clips():
    drawn = module.draw(CLIPS, TYPES, 6, 1)
    assert Counter(d.type_name for d in drawn) == {"a": 2, "b": 2, "c": 2}
    assert len({d.start for d in drawn}) == 6
    assert all(d.second == d.start + 4 for d in drawn)
    assert drawn == module.draw(CLIPS, TYPES, 6, 1)
    assert drawn != module.draw(CLIPS, TYPES, 6, 2)
    # As many clips as there are: each one exactly once.
    assert len({d.start for d in module.draw(CLIPS, TYPES, 12, 1)}) == 12
    with pytest.raises(EvaluationError, match="shared equally"):
        module.draw(CLIPS, TYPES, 7, 1)


def test_the_map_is_the_gradient_map_and_adds_up_to_the_similarity(network):
    import tensorflow as tf

    rng = np.random.default_rng(5)
    pictures = rng.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    features, vectors = module.features_and_vectors(network, "ResNet50", pictures)
    expected = to_unit_length(network.predict_on_batch(prepare_colours("ResNet50", pictures)))
    assert vectors == pytest.approx(expected, abs=1e-5)
    catalogue = to_unit_length(np.abs(rng.normal(size=(7, features.shape[-1]))))
    for part, vector in zip(features, vectors, strict=True):
        found = module.explain(part, catalogue)
        assert found.frame == int(np.argmax(catalogue @ vector))
        assert found.similarity == pytest.approx(float(catalogue[found.frame] @ vector), abs=1e-5)
        assert found.cells.sum() == pytest.approx(found.similarity, abs=1e-5)
        # The usual recipe: average the gradient per channel, then weigh the channels.
        layer = tf.constant(part)
        with tf.GradientTape() as tape:
            tape.watch(layer)
            product = tf.reduce_sum(tf.reduce_mean(layer, axis=(0, 1)) * catalogue[found.frame])
        weights = tf.reduce_mean(tape.gradient(product, layer), axis=(0, 1)).numpy()
        usual = (part * weights).sum(axis=-1)
        length = np.linalg.norm(part.mean(axis=(0, 1)))
        assert found.cells == pytest.approx(usual / length, abs=1e-6)


def test_heat_lies_where_the_matching_features_are():
    features = np.zeros((7, 7, 4), dtype=np.float32)
    features[..., 0] = 1
    features[2, 5] = [0, 9, 0, 0]
    catalogue = np.eye(4, dtype=np.float32)[[2, 1]]
    found = module.explain(features, catalogue)
    assert found.frame == 1
    assert np.unravel_index(found.cells.argmax(), (7, 7)) == (2, 5)
    assert np.count_nonzero(found.cells) == 1
    with pytest.raises(NetworkError, match="empty"):
        module.explain(np.zeros((7, 7, 4)), catalogue)


def test_overlay_uses_the_given_scale_and_keeps_the_place():
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    cells = np.zeros((7, 7))
    cells[0, 6] = 1.0
    strong, weak = module.overlay(image, cells, 1.0), module.overlay(image, cells, 4.0)
    assert strong[0, -1].sum() > weak[0, -1].sum() > strong[-1, 0].sum()


@pytest.mark.parametrize(
    ("section", "value"),
    [("clips", {}), ("networks", []), ("map", {"layer": "x"}), ("fixed_on", "x"), ("extra", 1)],
)
def test_other_rules_are_refused(tmp_path, section, value):
    data = yaml.safe_load(module.RULES.read_text(encoding="utf-8"))
    module.check_rules(module.RULES)
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({**data, section: value}), encoding="utf-8")
    with pytest.raises(RulesError):
        module.check_rules(path)


def test_command_explains_the_drawn_clips_after_the_reading_only(
    study,  # noqa: F811
    network,
    monkeypatch,
    capsys,
):
    folder, design, _ = study
    networks = {**design.models["networks"], "input_size": 64}
    object.__setattr__(design, "models", {**design.models, "networks": networks})
    object.__setattr__(design, "extras", {**design.extras, "grad_cam_clips": 5})
    rules, _ = load_rules(module.READING_RULES, load_films(module.FILMS).films)
    monkeypatch.setattr(module, "load_rules", lambda *_: (rules, design))
    # Five types for the eight made-up clips.
    types = ("reencode", "blur", "mirror", "picture_in_picture", "screen_recording")
    monkeypatch.setattr(module, "type_groups", lambda _: {"all": types})
    monkeypatch.setattr(module, "FRAMES", frozen_cnn.FRAMES)
    monkeypatch.setattr(module, "MANIFEST", frozen_cnn.MANIFEST)
    monkeypatch.setattr(module, "OUT_DIR", folder / "out")
    monkeypatch.setattr(module, "READING", folder / "reading.json")
    monkeypatch.setattr(module, "load_pretrained", lambda *_: (network, None))
    monkeypatch.setattr(module, "load_trained_model", lambda *_: network)
    assert module.main([]) == 1
    assert "read the test films first" in capsys.readouterr().err
    assert not (folder / "out").exists()

    (folder / "reading.json").write_text("{}", encoding="utf-8")
    assert module.main([]) == 0
    result = json.loads((folder / "out" / "grad_cam.json").read_text(encoding="utf-8"))
    assert [p["type_name"] for p in result["pictures"]] == list(types)
    for picture in result["pictures"]:
        assert picture["film_id"] in design.split.test
        assert set(picture["networks"]) == {module.FROZEN, module.TUNED}
        for entry in picture["networks"].values():
            assert np.sum(entry["cells"]) == pytest.approx(entry["similarity"], abs=1e-4)
    sheet = cv2.imread(str(folder / "out" / "grad_cam_sheet_1.png"))
    assert sheet.shape == (5 * (180 + module.CAPTION), 5 * 320, 3)
