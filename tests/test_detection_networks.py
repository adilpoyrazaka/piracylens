"""Tests for the image networks, with random weights or stand-ins, never a download."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import networks
from piracylens.detect.films import load_films
from piracylens.detect.networks import (
    NetworkError,
    build_backbone,
    check_versions,
    check_weights,
    embed,
    fit_pca,
    prepare,
    shorten,
    to_unit_length,
)
from piracylens.detect.preregistration import load_design

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DESIGN = load_design(
    CONFIGS / "detection_preregistration.yaml", load_films(CONFIGS / "detection_films.yaml").films
)
RULES = DESIGN.models["networks"]


def test_preparation_keeps_the_whole_frame_and_swaps_the_colours():
    wide = np.zeros((100, 240, 3), dtype=np.uint8)
    wide[:, :24] = (255, 0, 0)  # blue at the far left
    wide[:, -24:] = (0, 0, 255)  # red at the far right
    small = prepare(wide, 50)
    assert small.shape == (50, 50, 3) and small.dtype == np.uint8
    assert small[25, 2].tolist() == [0, 0, 255]
    assert small[25, 47].tolist() == [255, 0, 0]


@pytest.mark.parametrize(("name", "size"), [("EfficientNetB0", 1280), ("ResNet50", 2048)])
def test_backbone_prepares_colours_as_keras_does(name, size):
    model, network = build_backbone(name, 64, None)
    pictures = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    before = pictures.copy()
    vectors = network(pictures)
    assert vectors.shape == (3, size)
    assert (pictures == before).all()
    assert not model.trainable_weights
    expected = pictures.astype(np.float32)
    if name == "ResNet50":  # blue-green-red, minus the mean colour of ImageNet
        expected = expected[..., ::-1] - np.array([103.939, 116.779, 123.68], dtype=np.float32)
    assert vectors == pytest.approx(model.predict_on_batch(expected), rel=1e-4, abs=1e-5)


def test_embedding_keeps_the_order_across_batches():
    pictures = np.arange(150, dtype=np.uint8).reshape(-1, 1, 1, 1)

    def network(batch):
        assert len(batch) <= networks.BATCH
        return np.hstack([batch.reshape(-1, 1), np.ones((len(batch), 1))]).astype(np.float32)

    vectors = embed(network, pictures)
    assert np.linalg.norm(vectors, axis=1) == pytest.approx(1)
    assert vectors[:, 0] / vectors[:, 1] == pytest.approx(np.arange(150), rel=1e-4)


@pytest.mark.parametrize("bad", [0.0, np.nan, np.inf])
def test_empty_or_invalid_vectors_are_rejected(bad):
    with pytest.raises(NetworkError, match="empty or invalid"):
        to_unit_length(np.array([[1.0, 2.0], [bad, bad]]))


def test_pca_shortens_to_unit_vectors_without_whitening():
    rng = np.random.default_rng(1)
    training = to_unit_length(rng.normal(size=(50, 8)) * np.arange(8, 0, -1) + 1)
    pca = fit_pca(training, {**RULES, "pca_components": 3})
    others = to_unit_length(rng.normal(size=(5, 8)))
    short = shorten(pca, others)
    expected = (others - training.mean(axis=0)) @ pca.components_.T
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert short == pytest.approx(expected, abs=1e-5)


def test_weights_must_have_the_hash_of_the_design(tmp_path):
    path = tmp_path / "weights.h5"
    with pytest.raises(NetworkError, match="missing"):
        check_weights(path, "0" * 32)
    path.write_bytes(b"weights")
    check_weights(path, hashlib.md5(b"weights").hexdigest())
    with pytest.raises(NetworkError, match="the design lists"):
        check_weights(path, "0" * 32)


def test_other_library_versions_are_rejected():
    check_versions(RULES)
    with pytest.raises(NetworkError, match="installed versions"):
        check_versions({"versions": {**RULES["versions"], "keras": "3.0.0"}})


def test_frozen_network_uses_imagenet_weights_and_checks_them(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setenv("KERAS_HOME", str(tmp_path))
    monkeypatch.setattr(
        networks, "build_backbone", lambda *args: (asked.append(args), (None, "network"))[1]
    )
    with pytest.raises(NetworkError, match="missing"):
        networks.load_frozen("ResNet50", RULES)
    assert asked == [("ResNet50", 224, "imagenet")]
    path = tmp_path / "models" / networks.WEIGHT_FILES["ResNet50"]
    path.parent.mkdir()
    path.write_bytes(b"weights")
    digest = {"ResNet50": hashlib.md5(b"weights").hexdigest()}
    assert networks.load_frozen("ResNet50", {**RULES, "weights_md5": digest}) == "network"
    other = {**RULES, "weights_md5": digest, "versions": {"tensorflow": "2.0.0", "keras": "3.0.0"}}
    with pytest.raises(NetworkError, match="installed versions"):
        networks.load_frozen("ResNet50", other)


def test_a_failed_download_is_reported_in_one_line(monkeypatch):
    def fail(*_):
        raise Exception("URL fetch failure")  # noqa: TRY002 (as Keras does)

    monkeypatch.setattr(networks, "build_backbone", fail)
    with pytest.raises(NetworkError, match="ResNet50 could not be loaded: URL fetch failure"):
        networks.load_frozen("ResNet50", RULES)


def test_hashes_and_file_names_are_the_ones_keras_checks():
    from keras.src.applications import efficientnet, resnet

    assert RULES["weights_md5"] == {
        "EfficientNetB0": efficientnet.WEIGHTS_HASHES["b0"][1],
        "ResNet50": resnet.WEIGHTS_HASHES["resnet50"][1],
    }
    assert set(networks.WEIGHT_FILES) == set(DESIGN.models["backbones"])


def test_jpeg_copy_of_a_picture_is_prepared_almost_alike():
    coarse = np.random.default_rng(3).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    picture = cv2.resize(coarse, (320, 180), interpolation=cv2.INTER_CUBIC)
    copy = cv2.imdecode(cv2.imencode(".jpg", picture)[1], cv2.IMREAD_COLOR)
    difference = prepare(picture, 64).astype(int) - prepare(copy, 64)
    assert np.abs(difference).mean() < 4
