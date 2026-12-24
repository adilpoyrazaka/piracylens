"""Tests for the frames of the outside test, on made-up videos."""

import csv
import dataclasses
import json
import shutil

import cv2
import numpy as np
import pytest
import yaml

from piracylens.detect import outside_frames as module
from piracylens.detect.download_films import probe, sha256_of
from piracylens.detect.films import load_films
from piracylens.detect.outside_videos import FIELDS, CopiedPart
from piracylens.detect.preregistration import load_design
from piracylens.detect.reading_rules import RulesError

FPS = 10


def _video(path, seconds, flat_from=None):
    """Write a video whose brightness of the left half tells the second."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for i in range(seconds * FPS):
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        if flat_from is None or i < flat_from * FPS:
            image[:, :32] = 25 + 7 * (i // FPS)
        writer.write(image)
    writer.release()


def _second(path):
    return round((float(cv2.imread(str(path))[:, 4:28].mean()) - 25) / 7)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three queries with their references and a record that describes them."""
    folder = tmp_path / "vsc22"
    videos = folder / "videos"
    videos.mkdir(parents=True)
    for name, seconds, flat_from in (
        ("Q1", 30, None),
        ("Q2", 30, 2),  # flat from second 2, so its clip has too few frames
        ("Q3", 30, None),
        ("R1", 20, 15),  # flat at the end
        ("R2", 15, None),
        ("R3", 12, 0),  # flat throughout
    ):
        _video(videos / f"{name}.mp4", seconds, flat_from)
    truth = folder / "truth.csv"
    with truth.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for i in (1, 2, 3):
            writer.writerow([f"Q{i}", f"R{i}", 4, 28, 0, 12])
    record = {
        path.stem: {
            "failed_attempts": 0,
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
            **dataclasses.asdict(probe(path)),
        }
        for path in videos.iterdir()
    }
    (folder / module.RECORD).write_text(json.dumps(record), encoding="utf-8")
    design = load_design(module.DESIGN, load_films(module.FILMS).films)
    settings = {
        **design.extras["outside_settings"],
        "ground_truth_sha256": sha256_of(truth),
    }
    design = dataclasses.replace(design, extras={**design.extras, "outside_settings": settings})
    details = {**module.load_details(module.RULES, module.DESIGN)}
    details["videos_sha256"] = sha256_of(folder / module.RECORD)
    monkeypatch.setattr(module, "VIDEO_DIR", folder)
    monkeypatch.setattr(module, "OUT_DIR", tmp_path / "frames")
    monkeypatch.setattr(module, "load_design", lambda *_: design)
    monkeypatch.setattr(module, "load_details", lambda *_: details)
    return tmp_path / "frames", folder, design


def test_starts_keep_the_margins_and_spread_over_the_part():
    parts = [CopiedPart(f"Q{i}", "R", 5.0, 25.0, 0, 20) for i in range(400)]
    starts = np.array([module.clip_start(p, 1, 10, 0.5) for p in parts])
    assert starts.min() >= 5.5 and starts.max() <= 14.5
    assert starts.min() < 5.8 and starts.max() > 14.2
    assert abs(starts.mean() - 10) < 0.4
    assert module.clip_start(parts[0], 1, 10, 0.5) == starts[0]
    assert module.clip_start(parts[0], 2, 10, 0.5) != starts[0]
    exact = CopiedPart("Q", "R", 3.0, 14.0, 0, 11)
    assert module.clip_start(exact, 1, 10, 0.5) == 3.5
    with pytest.raises(module.ExtractionError, match="too short"):
        module.clip_start(CopiedPart("Q", "R", 3.0, 13.9, 0, 11), 1, 10, 0.5)


def test_dry_run_opens_no_video(world, capsys):
    out, folder, _ = world
    shutil.rmtree(folder / "videos")
    assert module.main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "3 clips with 30 frames; 3 references with 47 frames" in printed
    assert not out.exists()


def test_frames_are_those_on_screen_and_unusable_clips_are_left_out(world, capsys):
    out, _, _ = world
    assert module.main([]) == 0
    printed = capsys.readouterr().out
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    clip = index["clips"]["Q1"]
    assert clip["frames"] == list(range(10)) and "left_out" not in clip
    assert 4.5 <= clip["start_s"] <= 17.5
    for number in clip["frames"]:
        shown = _second(module.query_path(out, "Q1", number))
        assert shown == int(clip["start_s"] + number)
    # The flat end of the reference is dropped; every other whole second is there.
    assert clip["reference_seconds"] == list(range(15))
    assert [_second(module.reference_path(out, "R1", s)) for s in range(15)] == list(range(15))
    assert index["clips"]["Q2"]["left_out"] == "0 clip frames left"
    assert index["clips"]["Q3"]["left_out"] == "no reference frame left"
    assert "1 of 3 clips can be used, 10 clip frames and 15 reference frames" in printed
    assert "0 videos off by more than 0.5 s" in printed
    assert {path.name for path in (out / "queries").iterdir()} == {"Q1"}
    assert {path.name for path in (out / "references").iterdir()} == {"R1"}
    assert f"index sha256 {sha256_of(out / 'index.json')}" in printed

    assert module.main([]) == 1
    assert "the clips are settled" in capsys.readouterr().err


def test_two_runs_give_the_same_index(world):
    out, _, _ = world
    assert module.main([]) == 0
    first = (out / "index.json").read_bytes()
    shutil.rmtree(out)
    assert module.main([]) == 0
    assert (out / "index.json").read_bytes() == first


def test_a_video_that_ends_early_gives_what_can_be_read(world, tmp_path):
    _, folder, design = world
    paths = [tmp_path / "x" / f"{i}.jpg" for i in range(12)]
    found = module.extract(
        folder / "videos" / "R2.mp4", [8 + i for i in range(12)], FPS, paths, design.sampling
    )
    assert (found.kept, found.flat, found.unreadable) == (tuple(range(7)), 0, 5)
    # A wrong frame rate shows as frames that are off their planned instant.
    found = module.extract(folder / "videos" / "R2.mp4", [6], 2 * FPS, paths, design.sampling)
    assert found.off_by_s == pytest.approx(6, abs=0.2)


def test_changed_videos_or_records_stop_the_run(world, capsys):
    out, folder, _ = world
    with (folder / "videos" / "Q1.mp4").open("ab") as f:
        f.write(b"x")
    assert module.main([]) == 1
    assert "differs from the record" in capsys.readouterr().err
    assert not out.exists()
    (folder / module.RECORD).write_text("{}", encoding="utf-8")
    assert module.main([]) == 1
    assert "not the record named by the rules" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("frames", {}),
        ("order", "models_first"),
        ("resampled", "blocks"),
        ("verdict", {"touching": "clear_drop"}),
        ("fixed_on", "today"),
        ("design_sha256", "0" * 64),
        ("extra", 1),
    ],
)
def test_other_details_are_refused(tmp_path, name, value):
    data = yaml.safe_load(module.RULES.read_text(encoding="utf-8"))
    assert set(module.load_details(module.RULES, module.DESIGN)) == set(module.HASHES)
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({**data, name: value}), encoding="utf-8")
    with pytest.raises(RulesError):
        module.load_details(path, module.DESIGN)
