"""Distortions that turn a clip of a film into a disguised copy.

The strength of a distortion is drawn once per clip and type from the ranges in
the design file and then applied to every frame of the clip. The draw depends
only on the seed, the type, the film and the clip's first second, so every model
is scored on the same copies, in whatever order the clips are processed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from typing import Any

import cv2
import numpy as np

Params = Mapping[str, Any]

# Blue, green, red, as OpenCV stores pictures.
_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0), "red": (0, 0, 255), "green": (0, 255, 0)}
_MARGIN = 0.05
_WIDEST_TEXT = 0.95


def draw_params(name: str, settings: Params, seed: int, film_id: str, start: int) -> dict[str, Any]:
    """Draw the strength of one distortion type for one clip."""
    digest = hashlib.sha256(f"{seed}:distortion:{name}:{film_id}:{start}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))

    def between(field: str) -> float:
        return float(rng.uniform(*settings[field]))

    def one_of(field: str) -> str:
        return settings[field][int(rng.integers(len(settings[field])))]

    if name == "reencode":
        low, high = settings["jpeg_quality"]
        return {"jpeg_quality": int(rng.integers(low, high + 1))}
    if name == "resize":
        return {"scale": between("scale")}
    if name == "crop":
        return {
            "kept_share": between("kept_share"),
            "left": float(rng.random()),
            "top": float(rng.random()),
        }
    if name == "brightness_contrast":
        return {"contrast": between("contrast"), "brightness": between("brightness")}
    if name == "blur":
        return {"sigma_share_of_width": between("sigma_share_of_width")}
    if name == "text_overlay":
        return {
            "height_share": between("height_share"),
            "opacity": between("opacity"),
            "position": one_of("positions"),
            "color": one_of("colors"),
            "phrase": one_of("phrases"),
        }
    if name == "mirror":
        return {}
    if name == "rotation":
        return {"degrees": between("degrees") * (1 if rng.random() < 0.5 else -1)}
    if name == "picture_in_picture":
        return {
            "scale": between("scale"),
            "position": one_of("positions"),
            "top_color": rng.integers(0, 256, 3).tolist(),
            "bottom_color": rng.integers(0, 256, 3).tolist(),
        }
    if name == "screen_recording":
        shift = between("corner_shift")
        return {
            "corner_shifts": (shift * rng.uniform(0.5, 1, (4, 2))).tolist(),
            "sigma_share_of_width": between("sigma_share_of_width"),
            "gamma": between("gamma"),
        }
    raise ValueError(f"unknown distortion type {name!r}")


def distort(name: str, image: np.ndarray, params: Params) -> np.ndarray:
    """Return the distorted picture; the input is left unchanged."""
    return _APPLY[name](image, params)


def _reencode(image: np.ndarray, params: Params) -> np.ndarray:
    options = [cv2.IMWRITE_JPEG_QUALITY, params["jpeg_quality"]]
    return cv2.imdecode(cv2.imencode(".jpg", image, options)[1], cv2.IMREAD_COLOR)


def _resize(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    small = _scaled(image, params["scale"])
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _crop(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    new_height = round(height * params["kept_share"])
    new_width = round(width * params["kept_share"])
    top = round((height - new_height) * params["top"])
    left = round((width - new_width) * params["left"])
    return image[top : top + new_height, left : left + new_width].copy()


def _brightness_contrast(image: np.ndarray, params: Params) -> np.ndarray:
    levels = (np.arange(256) - 128) * params["contrast"] + 128 + 255 * params["brightness"]
    return cv2.LUT(image, np.clip(np.rint(levels), 0, 255).astype(np.uint8))


def _blur(image: np.ndarray, params: Params) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), params["sigma_share_of_width"] * image.shape[1])


def _text_overlay(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    letters = _letters(params["phrase"])
    scale = params["height_share"] * height / letters.shape[0]
    scale = min(scale, _WIDEST_TEXT * width / letters.shape[1])
    size = (round(letters.shape[1] * scale), round(letters.shape[0] * scale))
    letters = cv2.resize(letters, size, interpolation=cv2.INTER_AREA)
    left = (width - size[0]) // 2
    top = {
        "top": round(_MARGIN * height),
        "center": (height - size[1]) // 2,
        "bottom": height - round(_MARGIN * height) - size[1],
    }[params["position"]]
    result = image.copy()
    area = result[top : top + size[1], left : left + size[0]]
    weight = (letters.astype(np.float32) / 255 * params["opacity"])[:, :, None]
    color = np.array(_COLORS[params["color"]], dtype=np.float32)
    area[:] = np.rint(area * (1 - weight) + color * weight).astype(np.uint8)
    return result


def _mirror(image: np.ndarray, params: Params) -> np.ndarray:
    return cv2.flip(image, 1)


def _rotation(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), params["degrees"], 1)
    return cv2.warpAffine(image, matrix, (width, height))


def _picture_in_picture(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    small = _scaled(image, params["scale"])
    share = np.linspace(0, 1, height)[:, None, None]
    top_color, bottom_color = np.array(params["top_color"]), np.array(params["bottom_color"])
    rows = np.rint(top_color * (1 - share) + bottom_color * share).astype(np.uint8)
    result = np.repeat(rows, width, axis=1)
    free_height, free_width = height - small.shape[0], width - small.shape[1]
    top, left = {
        "top_left": (0, 0),
        "top_right": (0, free_width),
        "bottom_left": (free_height, 0),
        "bottom_right": (free_height, free_width),
        "center": (free_height // 2, free_width // 2),
    }[params["position"]]
    result[top : top + small.shape[0], left : left + small.shape[1]] = small
    return result


def _screen_recording(image: np.ndarray, params: Params) -> np.ndarray:
    height, width = image.shape[:2]
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    inward = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    moved = corners + inward * np.array(params["corner_shifts"]) * [width, height]
    matrix = cv2.getPerspectiveTransform(corners, moved.astype(np.float32))
    result = _blur(cv2.warpPerspective(image, matrix, (width, height)), params)
    levels = 255 * (np.arange(256) / 255) ** params["gamma"]
    return cv2.LUT(result, np.rint(levels).astype(np.uint8))


def _scaled(image: np.ndarray, scale: float) -> np.ndarray:
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _letters(phrase: str) -> np.ndarray:
    """Return the phrase in white on black, cut to the height and width of its letters."""
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 6, 16
    (width, height), base = cv2.getTextSize(phrase, font, scale, thickness)
    canvas = np.zeros((2 * (height + base), width + 2 * height), dtype=np.uint8)
    cv2.putText(canvas, phrase, (height, height + base), font, scale, 255, thickness, cv2.LINE_AA)
    rows, columns = np.flatnonzero(canvas.any(axis=1)), np.flatnonzero(canvas.any(axis=0))
    return canvas[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]


_APPLY: Mapping[str, Callable[[np.ndarray, Params], np.ndarray]] = {
    "reencode": _reencode,
    "resize": _resize,
    "crop": _crop,
    "brightness_contrast": _brightness_contrast,
    "blur": _blur,
    "text_overlay": _text_overlay,
    "mirror": _mirror,
    "rotation": _rotation,
    "picture_in_picture": _picture_in_picture,
    "screen_recording": _screen_recording,
}
