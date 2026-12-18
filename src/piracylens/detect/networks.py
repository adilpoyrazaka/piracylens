"""Image networks of the copy detection study, used in the same way frozen or trained.

A network turns a picture into a vector: the whole frame is shrunk to a square,
its colours are prepared as the backbone expects them, and the last picture
features are averaged over the frame. Vectors are scaled to length one, so their
product is the cosine similarity.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sklearn.decomposition import PCA

BATCH = 64

# The weight files without the class layer, under the names Keras stores them.
WEIGHT_FILES: Mapping[str, str] = {
    "EfficientNetB0": "efficientnetb0_notop.h5",
    "ResNet50": "resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5",
}

Network = Callable[[np.ndarray], np.ndarray]


class NetworkError(RuntimeError):
    """Raised when a network is not the one the design describes."""


def prepare(image: np.ndarray, input_size: int) -> np.ndarray:
    """Shrink a whole frame to a square and turn it from blue-green-red to red-green-blue."""
    small = cv2.resize(image, (input_size, input_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def prepare_colours(name: str, pictures: np.ndarray) -> np.ndarray:
    """Turn prepared pictures into the numbers a backbone expects."""
    from keras import applications

    modules = {"EfficientNetB0": applications.efficientnet, "ResNet50": applications.resnet50}
    # A copy, because the preparation of some backbones changes its input.
    return modules[name].preprocess_input(np.array(pictures, dtype=np.float32))


def build_backbone(name: str, input_size: int, weights: str | None) -> tuple[Any, Network]:
    """Return the Keras model of a backbone and the function that applies it to pictures."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from keras import applications

    model = getattr(applications, name)(
        weights=weights,
        include_top=False,
        pooling="avg",
        input_shape=(input_size, input_size, 3),
    )
    model.trainable = False

    def apply(pictures: np.ndarray) -> np.ndarray:
        return model.predict_on_batch(prepare_colours(name, pictures))

    return model, apply


def check_versions(rules: Mapping[str, Any]) -> None:
    """Stop unless TensorFlow and Keras are the versions of the design."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras
    import tensorflow as tf

    found = {"tensorflow": tf.__version__, "keras": keras.__version__}
    if found != dict(rules["versions"]):
        raise NetworkError(f"installed versions {found}, the design needs {rules['versions']}")


def check_weights(path: Path, expected_md5: str) -> None:
    """Stop unless the weight file is the one of the design."""
    if not path.exists():
        raise NetworkError(f"{path} is missing, so the weights in use cannot be checked")
    found = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    if found != expected_md5:
        raise NetworkError(f"{path.name} has the hash {found}, the design lists {expected_md5}")


def load_pretrained(name: str, rules: Mapping[str, Any]) -> tuple[Any, Network]:
    """Return a backbone with its ImageNet weights, downloaded by Keras on first use."""
    check_versions(rules)
    try:
        model, network = build_backbone(name, rules["input_size"], "imagenet")
    except Exception as error:  # Keras raises a bare Exception when a download fails.
        raise NetworkError(f"the weights of {name} could not be loaded: {error}") from error
    folder = Path(os.environ.get("KERAS_HOME") or Path.home() / ".keras") / "models"
    check_weights(folder / WEIGHT_FILES[name], rules["weights_md5"][name])
    return model, network


def load_frozen(name: str, rules: Mapping[str, Any]) -> Network:
    """Return the function that applies a backbone with its ImageNet weights."""
    return load_pretrained(name, rules)[1]


def to_unit_length(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length one."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise NetworkError("a picture gave an empty or invalid vector")
    return (vectors / lengths).astype(np.float32)


def embed(network: Network, pictures: np.ndarray) -> np.ndarray:
    """Return one vector of length one per prepared picture."""
    parts = [network(pictures[i : i + BATCH]) for i in range(0, len(pictures), BATCH)]
    return to_unit_length(np.concatenate(parts))


def fit_pca(training_vectors: np.ndarray, rules: Mapping[str, Any]) -> PCA:
    """Fit the shortening on vectors of training frames."""
    pca = PCA(
        n_components=rules["pca_components"],
        whiten=rules["pca_whitening"],
        svd_solver="full",
    )
    return pca.fit(training_vectors)


def shorten(pca: PCA, vectors: np.ndarray) -> np.ndarray:
    """Apply the shortening and scale the result to length one again."""
    return to_unit_length(pca.transform(vectors))
