"""Tests for the download of the outside test's videos, without a network."""

import csv
import dataclasses
import hashlib
import io
import json
import threading
import urllib.error

import cv2
import numpy as np
import pytest

from piracylens.detect import outside_videos as module
from piracylens.detect.download_films import DownloadError
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import load_design

RULES = {"copied_parts_per_query": 1, "min_copied_part_s": 11}
ROWS = [
    ("Q1", "R1", 0, 11),  # exactly long enough
    ("Q2", "R1", 5, 15.9),  # too short
    ("Q3", "R2", 0, 30),  # two copied parts
    ("Q3", "R3", 30, 60),
    ("Q4", "R4", 2, 40),
    ("Q5", "R5", 0, 20),
]


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """The bytes of a small readable video."""
    path = tmp_path_factory.mktemp("video") / "v.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(12):
        writer.write(np.full((48, 64, 3), 20 * i, dtype=np.uint8))
    writer.release()
    return path.read_bytes()


class Response(io.BytesIO):
    def __init__(self, data, announced=None):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data) if announced is None else announced)}


class Server:
    """A stand-in: answers by file name and counts what is asked for."""

    def __init__(self, data):
        self.data, self.broken, self.down, self.asked = data, {}, False, []
        self._lock = threading.Lock()

    def __call__(self, url, method="GET"):
        name = url.rpartition("/")[2]
        with self._lock:
            self.asked.append((name, method))
            if self.down:
                raise urllib.error.URLError("no network")
            if name in self.broken and method == "GET":
                answer = self.broken[name].pop(0) if self.broken[name] else "404"
                if answer == "404":
                    raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
                if answer == "short":
                    return Response(self.data[:-5], announced=len(self.data))
                if answer == "garbage":
                    return Response(b"no video at all")
        return Response(self.data)

    def fetched(self, name):
        return self.asked.count((name, "GET"))


@pytest.fixture
def world(tmp_path, monkeypatch, video):
    """The ground truth, the address list and a server; the design points at them."""
    folder = tmp_path / "vsc22"
    folder.mkdir()
    truth = folder / "x__ground_truth.csv"
    with truth.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(module.FIELDS)
        for query, ref, start, end in ROWS:
            writer.writerow([query, ref, start, end, 0, end - start])
    (folder / "other.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    ids = [f"queries/Q{i}" for i in range(1, 6)] + [f"references/R{i}" for i in range(1, 6)]
    lines = [f"{module.BASE}{name}.mp4" for name in ids]
    (folder / "vsc_url_list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    design = load_design(module.DESIGN, load_films(module.FILMS).films)
    settings = {
        **design.extras["outside_settings"],
        "ground_truth_sha256": hashlib.sha256(truth.read_bytes()).hexdigest(),
    }
    design = dataclasses.replace(design, extras={**design.extras, "outside_settings": settings})
    server = Server(video)
    monkeypatch.setattr(module, "OUT_DIR", folder)
    monkeypatch.setattr(module, "load_design", lambda *_: design)
    monkeypatch.setattr(module, "open_url", server)
    monkeypatch.setattr(module, "PAUSE_S", 0)
    return folder, server


def _record(folder):
    return json.loads((folder / module.RECORD).read_text(encoding="utf-8"))


def test_queries_with_one_long_enough_part_are_chosen(world):
    folder, _ = world
    parts = module.choose_parts(folder / "x__ground_truth.csv", RULES)
    assert [(p.query_id, p.ref_id) for p in parts] == [("Q1", "R1"), ("Q4", "R4"), ("Q5", "R5")]
    assert (parts[1].query_start, parts[1].query_end) == (2, 40)


def test_nothing_is_asked_for_before_the_license_is_accepted(world, capsys):
    folder, server = world
    assert module.main([]) == 1
    assert "read the license agreement first" in capsys.readouterr().err
    assert server.asked == [] and not (folder / "videos").exists()


def test_dry_run_asks_for_sizes_only(world, capsys):
    folder, server = world
    assert module.main(["--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert "3 queries with 3 references are used" in printed
    assert "folders: queries 3, references 3" in printed
    assert {method for _, method in server.asked} == {"HEAD"}
    assert not (folder / "videos").exists() and not (folder / module.RECORD).exists()


def test_the_chosen_videos_are_fetched_once(world, capsys, video):
    folder, server = world
    assert module.main(["--license-accepted"]) == 0
    assert "3 of 3 clips can be used" in capsys.readouterr().out
    names = {path.name for path in (folder / "videos").iterdir()}
    assert names == {"Q1.mp4", "Q4.mp4", "Q5.mp4", "R1.mp4", "R4.mp4", "R5.mp4"}
    entry = _record(folder)["Q1"]
    assert entry["sha256"] == hashlib.sha256(video).hexdigest()
    assert (entry["frames"], entry["fps"], entry["failed_attempts"]) == (12, 10, 0)
    asked, before = len(server.asked), (folder / module.RECORD).read_bytes()
    assert module.main(["--license-accepted"]) == 0
    assert len(server.asked) == asked
    assert (folder / module.RECORD).read_bytes() == before


def test_a_video_is_left_out_with_its_clip_after_three_attempts(world, capsys):
    folder, server = world
    server.broken = {"R4.mp4": ["404", "short", "garbage"], "Q5.mp4": ["short", "garbage", "ok"]}
    assert module.main(["--license-accepted"]) == 0
    printed = capsys.readouterr().out
    assert "left out: R4" in printed and "2 of 3 clips can be used" in printed
    assert server.fetched("R4.mp4") == 3
    record = _record(folder)
    assert record["R4"]["failed_attempts"] == 3 and "left_out" in record["R4"]
    assert record["Q5"]["failed_attempts"] == 2 and "left_out" not in record["Q5"]
    assert not list((folder / "videos").glob("*.part.mp4"))
    assert not (folder / "videos" / "R4.mp4").exists()
    # It stays left out: a later run does not try again.
    assert module.main(["--license-accepted"]) == 0
    assert server.fetched("R4.mp4") == 3


def test_a_lost_network_stops_the_run_and_costs_no_attempt(world, capsys):
    folder, server = world
    server.down = True
    assert module.main(["--license-accepted"]) == 1
    assert "server cannot be reached" in capsys.readouterr().err
    assert _record(folder) == {}
    server.down = False
    assert module.main(["--license-accepted"]) == 0
    assert all(entry["failed_attempts"] == 0 for entry in _record(folder).values())


def test_a_changed_local_video_stops_the_run(world, capsys):
    folder, _ = world
    assert module.main(["--license-accepted"]) == 0
    (folder / "videos" / "Q1.mp4").write_bytes(b"x")
    assert module.main(["--license-accepted"]) == 1
    assert "differs from the record" in capsys.readouterr().err


def test_another_ground_truth_or_address_list_is_refused(world, capsys):
    folder, server = world
    addresses = folder / "vsc_url_list.txt"
    original = addresses.read_text(encoding="utf-8")
    for text, message in (
        (original + f"{module.BASE}elsewhere/Q1.mp4\n", "not listed exactly once"),
        (original.replace("queries/Q1.mp4", "queries/Q9.mp4"), "not listed exactly once"),
        (original.replace(f"{module.BASE}queries/Q1", "https://x.example/Q1"), "outside the"),
    ):
        addresses.write_text(text, encoding="utf-8")
        assert module.main(["--license-accepted"]) == 1
        assert message in capsys.readouterr().err
    (folder / "x__ground_truth.csv").write_text("changed", encoding="utf-8")
    assert module.main(["--license-accepted"]) == 1
    assert "hash of the design" in capsys.readouterr().err
    assert server.asked == []


def test_only_addresses_of_the_dataset_are_opened():
    with pytest.raises(DownloadError, match="outside the dataset"):
        module.open_url("https://example.org/v.mp4")
