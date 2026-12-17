"""Tests for the frame extraction, on a small video whose frames carry their number."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import extract_frames
from piracylens.detect.cuts import Cut, load_cuts
from piracylens.detect.download_films import load_manifest
from piracylens.detect.extract_frames import (
    ExtractionError,
    catalogue_path,
    clip_path,
    clip_shift,
    extract_film,
    frame_index,
    is_flat,
    plan_film,
)
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import load_design

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
FPS = 10
BITS = 10
SAMPLING = {"min_luma_std": 8, "min_clip_frames": 3, "jpeg_quality": 95}


def _numbered(number: int) -> np.ndarray:
    """Draw a number as black and white squares, with one white square always there."""
    image = np.zeros((48, 16 * (BITS + 1), 3), dtype=np.uint8)
    image[:, -16:] = 255
    for bit in range(BITS):
        if number >> bit & 1:
            image[:, 16 * bit : 16 * (bit + 1)] = 255
    return image


def _number(path: Path) -> int:
    row = cv2.imread(str(path))[24, 8::16, 0]
    return sum(1 << bit for bit in range(BITS) if row[bit] > 127)


def _video(path: Path, seconds: int, flat: range = range(0)) -> Path:
    size = (16 * (BITS + 1), 48)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, size)
    for i in range(seconds * FPS):
        writer.write(np.full((48, size[0], 3), 90, np.uint8) if i // FPS in flat else _numbered(i))
    writer.release()
    return path


def _plan(cuts, seconds, clip_seconds=5):
    return plan_film("film", cuts, seconds * FPS, FPS, 7, clip_seconds)


def test_clips_start_after_a_cut_and_leave_the_last_second_before_it():
    cuts = [Cut(0, 2, "title"), Cut(12, 14, "credits")]
    plan = _plan(cuts, 25)
    assert plan.catalogue == (*range(2, 12), *range(14, 25))
    # Ten kept seconds hold one clip of five, because the tenth is left out.
    assert [clip.start for clip in plan.clips] == [2, 14, 19]
    assert plan.clips[0].seconds == (2, 3, 4, 5, 6)


def test_a_clip_never_reaches_the_end_of_the_film():
    assert [clip.start for clip in _plan([], 10).clips] == [0]
    assert [clip.start for clip in _plan([], 11).clips] == [0, 5]


def test_shift_is_fixed_by_seed_film_and_start():
    shift = clip_shift(1, "film", 10)
    assert shift == clip_shift(1, "film", 10)
    others = {clip_shift(2, "film", 10), clip_shift(1, "other", 10), clip_shift(1, "film", 20)}
    assert len(others | {shift}) == 4
    many = [clip_shift(1, "film", start) for start in range(2000)]
    assert 0 <= min(many) < 0.01 and 0.99 < max(many) < 1
    assert abs(np.mean(many) - 0.5) < 0.02


def test_frame_index_is_the_frame_on_screen():
    assert frame_index(3, 0, 24.0) == 72
    assert frame_index(3, 0.49, 24.0) == 83
    assert frame_index(3, 0.9999, 24.0) == 95


def test_the_planned_frames_are_the_ones_written(tmp_path):
    video = _video(tmp_path / "film.mp4", 13)
    plan = _plan([Cut(0, 2, "title")], 13)
    left, size = extract_film(video, "film", plan, FPS, SAMPLING, tmp_path)
    assert left == plan
    for second in plan.catalogue:
        assert _number(catalogue_path(tmp_path, "film", second)) == second * FPS
    for clip in plan.clips:
        for second in clip.seconds:
            expected = int((second + clip.shift_s) * FPS)
            assert _number(clip_path(tmp_path, "film", clip.start, second)) == expected
    files = list(tmp_path.rglob("*.jpg"))
    assert len(files) == len(plan.catalogue) + sum(len(c.seconds) for c in plan.clips)
    assert size == sum(f.stat().st_size for f in files)


def test_flat_frames_go_and_clips_need_enough_frames(tmp_path):
    # Seconds 0-1 leave three of five frames, seconds 5-7 only two.
    video = _video(tmp_path / "film.mp4", 11, flat=[0, 1, 5, 6, 7])
    left, size = extract_film(video, "film", _plan([], 11), FPS, SAMPLING, tmp_path)
    assert left.catalogue == (2, 3, 4, 8, 9, 10)
    assert [(clip.start, clip.seconds) for clip in left.clips] == [(0, (2, 3, 4))]
    files = list(tmp_path.rglob("*.jpg"))
    assert len(files) == 9
    assert size == sum(f.stat().st_size for f in files)
    assert not (tmp_path / "clips" / "film" / "0005").exists()


def test_flatness_uses_the_brightness_spread():
    step = np.full((10, 10, 3), 100, np.uint8)
    step[:5] += 14
    assert is_flat(step, 8)
    step[:5] += 4
    assert not is_flat(step, 8)


def test_short_film_is_rejected(tmp_path):
    video = _video(tmp_path / "film.mp4", 6)
    with pytest.raises(ExtractionError, match="ends before frame"):
        extract_film(video, "film", _plan([], 11), FPS, SAMPLING, tmp_path)


def test_repo_plan_gives_the_expected_clips():
    films = load_films(CONFIGS / "detection_films.yaml").films
    design = load_design(CONFIGS / "detection_preregistration.yaml", films)
    cuts = load_cuts(CONFIGS / "detection_cuts.yaml", films)
    manifest = load_manifest(CONFIGS / "detection_films_manifest.json")
    counts = {}
    for name in ("train", "validation", "test"):
        plans = [
            plan_film(i, cuts[i], manifest[i]["frames"], manifest[i]["fps"], design.seed, 10)
            for i in getattr(design.split, name)
        ]
        counts[name] = (sum(len(p.catalogue) for p in plans), sum(len(p.clips) for p in plans))
    assert counts == {"train": (2264, 221), "validation": (681, 67), "test": (1633, 159)}


@pytest.fixture
def study(tmp_path, monkeypatch):
    """The repo's film list and design, with small numbered videos as the films."""
    films = load_films(CONFIGS / "detection_films.yaml").films
    folder = tmp_path / "films"
    folder.mkdir()
    entries, cuts = {}, {}
    for film in films:
        video = _video(folder / f"{film.id}.mp4", 23)
        entries[film.id] = {
            "frames": 23 * FPS,
            "fps": float(FPS),
            "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        }
        cuts[film.id] = (Cut(0, 2, "title"),)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries), encoding="utf-8")
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(extract_frames, "MANIFEST", manifest)
    monkeypatch.setattr(extract_frames, "FILM_DIR", folder)
    monkeypatch.setattr(extract_frames, "OUT_DIR", tmp_path / "out" / "frames")
    monkeypatch.setattr(extract_frames, "load_cuts", lambda path, films: cuts)
    return tmp_path


def test_command_writes_the_folder_once(study, capsys):
    out = study / "out" / "frames"
    assert extract_frames.main(["--dry-run"]) == 0
    assert not out.exists()
    assert extract_frames.main([]) == 0
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    sintel = index["films"]["sintel"]
    assert sintel["set"] == "test"
    assert sintel["catalogue"] == list(range(2, 23))
    assert [clip["start"] for clip in sintel["clips"]] == [2, 12]
    assert not out.with_name("frames.tmp").exists()
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}
    assert extract_frames.main([]) == 1
    assert "exists already" in capsys.readouterr().err
    assert before == {p: p.stat().st_mtime_ns for p in out.rglob("*") if p.is_file()}


def test_changed_film_stops_before_anything_is_written(study, capsys):
    (study / "films" / "sintel.mp4").write_bytes(b"other")
    assert extract_frames.main([]) == 1
    assert "differs from the manifest" in capsys.readouterr().err
    assert not (study / "out").exists()
