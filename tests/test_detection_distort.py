"""Tests for the distortions."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from piracylens.detect.distort import distort, draw_params

DESIGN = Path(__file__).resolve().parents[1] / "configs" / "detection_preregistration.yaml"
SETTINGS = yaml.safe_load(DESIGN.read_text(encoding="utf-8"))["distortions"]["settings"]
HEIGHT, WIDTH = 180, 320


@pytest.fixture
def image():
    """A smooth picture that is different in every corner."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    channels = [60 + 120 * x / WIDTH, 60 + 120 * y / HEIGHT, 90 + 60 * np.sin(x / 20)]
    return np.stack(channels, axis=2).astype(np.uint8)


def _many(name, count=400):
    return [draw_params(name, SETTINGS[name], 1, "film", start) for start in range(count)]


@pytest.mark.parametrize("name", SETTINGS)
def test_every_type_returns_a_changed_picture_and_keeps_the_input(name, image):
    before = image.copy()
    params = draw_params(name, SETTINGS[name], 1, "film", 0)
    result = distort(name, image, params)
    assert result.dtype == np.uint8 and result.shape[2] == 3
    if name != "crop":
        assert result.shape == image.shape
        assert not np.array_equal(result, image)
    assert np.array_equal(image, before)
    assert np.array_equal(result, distort(name, image, params))


def test_draws_depend_on_seed_type_film_and_start_only():
    def draw(seed=1, film="film", start=0):
        return draw_params("crop", SETTINGS["crop"], seed, film, start)

    assert draw() == draw()
    assert draw() != draw(seed=2)
    assert draw() != draw(film="other")
    assert draw() != draw(start=10)
    blur = draw_params("blur", {"sigma_share_of_width": [0.0, 1.0]}, 1, "film", 0)
    scale = draw_params("resize", {"scale": [0.0, 1.0]}, 1, "film", 0)
    assert blur["sigma_share_of_width"] != scale["scale"]


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("resize", "scale"),
        ("crop", "kept_share"),
        ("brightness_contrast", "contrast"),
        ("brightness_contrast", "brightness"),
        ("blur", "sigma_share_of_width"),
        ("text_overlay", "height_share"),
        ("text_overlay", "opacity"),
        ("picture_in_picture", "scale"),
        ("screen_recording", "gamma"),
        ("screen_recording", "sigma_share_of_width"),
    ],
)
def test_draws_fill_the_range(name, field):
    low, high = SETTINGS[name][field]
    values = [params[field] for params in _many(name)]
    assert low <= min(values) < low + 0.05 * (high - low)
    assert high - 0.05 * (high - low) < max(values) <= high


def test_whole_numbers_choices_and_directions_are_all_used():
    assert {p["jpeg_quality"] for p in _many("reencode", 1000)} == set(range(10, 41))
    text = _many("text_overlay")
    assert {p["position"] for p in text} == set(SETTINGS["text_overlay"]["positions"])
    assert {p["color"] for p in text} == set(SETTINGS["text_overlay"]["colors"])
    assert {p["phrase"] for p in text} == set(SETTINGS["text_overlay"]["phrases"])
    places = {p["position"] for p in _many("picture_in_picture")}
    assert places == set(SETTINGS["picture_in_picture"]["positions"])
    degrees = np.array([p["degrees"] for p in _many("rotation")])
    assert ((np.abs(degrees) >= 5) & (np.abs(degrees) <= 15)).all()
    assert 0.4 < (degrees > 0).mean() < 0.6


def test_corner_shifts_lie_between_half_and_all_of_the_drawn_shift():
    shifts = np.array([p["corner_shifts"] for p in _many("screen_recording")])
    assert shifts.shape == (400, 4, 2)
    assert shifts.min() >= 0.02 and 0.11 < shifts.max() <= 0.12
    assert (shifts.max(axis=(1, 2)) <= 2 * shifts.min(axis=(1, 2))).all()


def test_unknown_type_is_rejected():
    with pytest.raises(ValueError, match="unknown distortion"):
        draw_params("grayscale", {}, 1, "film", 0)


def test_crop_keeps_the_asked_share_at_the_asked_place(image):
    result = distort("crop", image, {"kept_share": 0.7, "left": 1.0, "top": 0.0})
    assert np.array_equal(result, image[:126, WIDTH - 224 :])


def test_mirror_swaps_left_and_right(image):
    assert np.array_equal(distort("mirror", image, {}), image[:, ::-1])


def test_brightness_and_contrast_work_around_mid_grey():
    row = np.array([[[28, 128, 228]]], dtype=np.uint8)
    assert distort("brightness_contrast", row, {"contrast": 0.7, "brightness": 0}).tolist() == [
        [[58, 128, 198]]
    ]
    assert distort("brightness_contrast", row, {"contrast": 1.3, "brightness": 0.2}).tolist() == [
        [[49, 179, 255]]
    ]


def test_resize_loses_fine_detail():
    stripes = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    stripes[:, ::2] = 255
    assert distort("resize", stripes, {"scale": 0.25}).std() < 5


def test_blur_width_follows_the_picture_width():
    for width in (320, 640):
        line = np.zeros((20, width, 3), dtype=np.uint8)
        line[:, width // 2 :] = 255
        row = distort("blur", line, {"sigma_share_of_width": 0.01})[10, :, 0].astype(float)
        # The slope at an edge blurred with sigma is 255 / (sigma * sqrt(2 pi)).
        assert 255 / np.diff(row).max() / np.sqrt(2 * np.pi) == pytest.approx(0.01 * width, rel=0.1)


@pytest.mark.parametrize("position", ["top", "center", "bottom"])
@pytest.mark.parametrize("share", [0.05, 0.12])
def test_text_has_the_asked_height_and_place(position, share):
    black = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for phrase in SETTINGS["text_overlay"]["phrases"]:
        params = {
            "height_share": share,
            "opacity": 1.0,
            "position": position,
            "color": "red",
            "phrase": phrase,
        }
        result = distort("text_overlay", black, params)
        assert result[:, :, :2].max() == 0 and result[:, :, 2].max() == 255
        rows = np.flatnonzero(result[:, :, 2].any(axis=1))
        columns = np.flatnonzero(result[:, :, 2].any(axis=0))
        height, width = rows[-1] - rows[0] + 1, columns[-1] - columns[0] + 1
        # A long line is made smaller, so that it fits 95% of the picture's width.
        assert abs(height - share * 1080) <= 2 or (
            height < share * 1080 and abs(width - 0.95 * 1920) <= 3
        )
        assert width <= 0.95 * 1920 + 3
        assert abs(columns[0] + columns[-1] - 1919) <= 4
        assert {"top": rows[0], "center": rows.mean(), "bottom": rows[-1]}[position] == (
            pytest.approx({"top": 54, "center": 540, "bottom": 1025}[position], abs=3)
        )


def test_text_opacity_mixes_color_and_picture():
    black = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    params = {"height_share": 0.12, "position": "center", "color": "white", "phrase": "HHH"}
    assert distort("text_overlay", black, {**params, "opacity": 0.6}).max() == 153


def test_rotation_turns_around_the_center_and_opens_black_corners():
    white = np.full((HEIGHT, WIDTH, 3), 255, dtype=np.uint8)
    result = distort("rotation", white, {"degrees": 10})
    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert result[y, x].max() == 0
    assert result[HEIGHT // 2, WIDTH // 2].min() == 255


def test_picture_in_picture_shows_the_small_picture_on_the_gradient(image):
    params = {
        "scale": 0.5,
        "position": "bottom_right",
        "top_color": [10, 20, 30],
        "bottom_color": [110, 120, 130],
    }
    result = distort("picture_in_picture", image, params)
    small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    assert np.array_equal(result[90:, 160:], small)
    assert result[0, 0].tolist() == [10, 20, 30] and result[-1, 0].tolist() == [110, 120, 130]


def test_screen_recording_moves_each_corner_by_its_own_shift():
    white = np.full((200, 400, 3), 255, dtype=np.uint8)
    params = {
        "corner_shifts": [[0.05, 0.05], [0.1, 0.1], [0.05, 0.05], [0.1, 0.1]],
        "sigma_share_of_width": 0.0005,
        "gamma": 1.0,
    }
    result = distort("screen_recording", white, params)[:, :, 0]
    # Corners in the order top left, top right, bottom right, bottom left.
    for x, y, dx, dy in ((20, 10, 1, 1), (360, 20, -1, 1), (380, 190, -1, -1), (40, 180, 1, -1)):
        assert result[y + 5 * dy, x + 5 * dx] > 200
        # Black beside the corner, to the side and above or below it.
        assert result[y + 15 * dy, x - 8 * dx] < 50
        assert result[y - 8 * dy, x + 15 * dx] < 50


def test_gamma_darkens_above_one():
    grey = np.full((200, 400, 3), 128, dtype=np.uint8)
    params = {"corner_shifts": [[0.02, 0.02]] * 4, "sigma_share_of_width": 0.002}
    dark = distort("screen_recording", grey, {**params, "gamma": 1.5})[100, 200, 0]
    light = distort("screen_recording", grey, {**params, "gamma": 0.7})[100, 200, 0]
    assert dark < 128 < light
