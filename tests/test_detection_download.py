"""Tests for the film downloader, without any network access."""

import dataclasses
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from piracylens.detect import download_films
from piracylens.detect.download_films import (
    DownloadError,
    Probe,
    check_probe,
    download_film,
    find_remote,
    load_manifest,
    probe,
    save_manifest,
)
from piracylens.detect.films import load_films

REPO_ROOT = Path(__file__).resolve().parents[1]
URL = "https://video.blender.org/download/web-videos/film-48.mp4"


@pytest.fixture(scope="module")
def clip(tmp_path_factory) -> bytes:
    """A three second, 64 x 48 test video."""
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def film():
    base = load_films(REPO_ROOT / "configs" / "detection_films.yaml").films[0]
    return dataclasses.replace(base, height=48, duration_s=3, approx_mb=1)


def _file(size: int, height: int = 48, url: str = URL) -> dict:
    return {"resolution": {"id": height}, "size": size, "fileDownloadUrl": url}


def _site(body: bytes, **video):
    """Return an opener that serves the film description and the file body."""
    answer = {"downloadEnabled": True, "files": [_file(len(body))], **video}
    calls = []

    def opener(url: str):
        calls.append(url)
        return io.BytesIO(json.dumps(answer).encode() if "/api/" in url else body)

    opener.calls = calls
    return opener


def test_download_writes_the_file_and_describes_it(film, clip, tmp_path):
    action, entry = download_film(film, tmp_path, None, _site(clip))
    assert action == "downloaded"
    assert (tmp_path / f"{film.id}.mp4").read_bytes() == clip
    assert entry["sha256"] == hashlib.sha256(clip).hexdigest()
    assert (entry["width"], entry["height"], entry["frames"]) == (64, 48, 30)
    assert entry["bytes"] == len(clip)


def test_recorded_file_is_kept_without_network(film, clip, tmp_path):
    _, entry = download_film(film, tmp_path, None, _site(clip))
    opener = _site(clip)
    assert download_film(film, tmp_path, entry, opener) == ("kept", entry)
    assert opener.calls == []


def test_missing_recorded_file_is_restored(film, clip, tmp_path):
    _, entry = download_film(film, tmp_path, None, _site(clip))
    (tmp_path / f"{film.id}.mp4").unlink()
    assert download_film(film, tmp_path, entry, _site(clip)) == ("restored", entry)


def test_changed_local_file_is_rejected(film, clip, tmp_path):
    _, entry = download_film(film, tmp_path, None, _site(clip))
    (tmp_path / f"{film.id}.mp4").write_bytes(b"other")
    with pytest.raises(DownloadError, match="local file differs"):
        download_film(film, tmp_path, entry, _site(clip))


def test_changed_remote_file_is_rejected(film, clip, tmp_path):
    entry = {"video_id": film.video_id, "sha256": "0" * 64}
    with pytest.raises(DownloadError, match="site's file differs"):
        download_film(film, tmp_path, entry, _site(clip))
    assert list(tmp_path.iterdir()) == []


def test_manifest_of_another_video_is_rejected(film, clip, tmp_path):
    with pytest.raises(DownloadError, match="another video"):
        download_film(film, tmp_path, {"video_id": "x", "sha256": "0"}, _site(clip))


@pytest.mark.parametrize(
    ("change", "message"),
    [({"height": 50}, "no file at height"), ({"duration_s": 9}, "duration 3.0 s")],
)
def test_file_that_does_not_match_the_list_leaves_nothing(film, clip, tmp_path, change, message):
    with pytest.raises(DownloadError, match=message):
        download_film(dataclasses.replace(film, **change), tmp_path, None, _site(clip))
    assert list(tmp_path.iterdir()) == []


def test_truncated_and_unreadable_files_leave_nothing(film, clip, tmp_path):
    with pytest.raises(DownloadError, match="the site reports"):
        download_film(film, tmp_path, None, _site(clip, files=[_file(len(clip) + 1)]))
    with pytest.raises(DownloadError, match="not a readable video"):
        download_film(film, tmp_path, None, _site(b"not a video"))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("video", "message"),
    [
        ({"downloadEnabled": False}, "does not allow"),
        ({"files": [_file(9, url="https://example.com/film.mp4")]}, "unexpected download address"),
        ({"files": [_file(9, url="https://notblender.org/f.mp4")]}, "unexpected download address"),
        ({"files": [_file(5_000_000)]}, "now offers 5.0 MB"),
        ({"files": []}, "no file at height"),
    ],
)
def test_unexpected_site_answers_are_rejected(film, video, message):
    with pytest.raises(DownloadError, match=message):
        find_remote(film, _site(b"", **video))


def test_playlist_file_is_used_when_there_is_no_plain_file(film):
    playlists = [{"files": [_file(7, height=24), _file(8)]}]
    assert find_remote(film, _site(b"", files=[], streamingPlaylists=playlists)).size == 8


def test_height_is_read_from_the_file_itself(film, clip, tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(clip)
    assert probe(path).height == 48
    with pytest.raises(DownloadError, match="height 40, listed 48"):
        check_probe(film, Probe(width=64, height=40, fps=10, frames=30))


def test_video_whose_frames_do_not_decode_is_rejected(tmp_path, monkeypatch):
    class Capture:
        def __init__(self, path):
            pass

        def read(self):
            return False, None

        def get(self, what):
            return 48

        def release(self):
            pass

    monkeypatch.setattr(download_films.cv2, "VideoCapture", Capture)
    with pytest.raises(DownloadError, match="not a readable video"):
        probe(tmp_path / "broken.mp4")


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    assert load_manifest(path) == {}
    save_manifest(path, {"b": {"bytes": 1}, "a": {"bytes": 2}})
    assert load_manifest(path) == {"a": {"bytes": 2}, "b": {"bytes": 1}}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_command_downloads_once_and_then_keeps(film, clip, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    listed = type("Listed", (), {"films": (film,)})()
    monkeypatch.setattr(download_films, "load_films", lambda path: listed)
    opener = _site(clip)
    monkeypatch.setattr(download_films, "open_url", opener)

    assert download_films.main(["--dry-run"]) == 0
    assert not download_films.OUT_DIR.exists()
    assert download_films.main([]) == 0
    calls = len(opener.calls)
    assert download_films.main([]) == 0
    assert len(opener.calls) == calls
    out = capsys.readouterr().out
    assert f"{film.id}: downloaded" in out
    assert f"{film.id}: kept" in out


def test_repo_manifest_matches_the_film_list():
    films = load_films(REPO_ROOT / "configs" / "detection_films.yaml").films
    entries = load_manifest(REPO_ROOT / "configs" / "detection_films_manifest.json")
    assert set(entries) == {film.id for film in films}
    for film in films:
        entry = entries[film.id]
        assert entry["video_id"] == film.video_id
        assert len(bytes.fromhex(entry["sha256"])) == 32
        assert entry["url"].startswith(f"{download_films.SITE}/download/")
        assert abs(entry["bytes"] / 1e6 - film.approx_mb) <= download_films.SIZE_TOLERANCE_MB
        check_probe(film, Probe(**{k: entry[k] for k in ("width", "height", "fps", "frames")}))
    assert len({entry["sha256"] for entry in entries.values()}) == len(entries)


def test_readme_credits_every_film():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for film in load_films(REPO_ROOT / "configs" / "detection_films.yaml").films:
        credit = film.attribution.replace("|", "\\|")
        version = f" {film.license_version}" if film.license_version else ""
        row = f"| {film.title} ({film.year}) | [CC BY{version}]({film.license_url}) | {credit} |"
        assert row in readme
