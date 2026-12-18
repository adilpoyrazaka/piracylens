"""Tests for packing the training frames, on a few small files."""

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from piracylens.detect import pack_frames as module
from piracylens.detect.extract_frames import catalogue_path, clip_path
from piracylens.detect.films import load_films
from piracylens.detect.preregistration import load_design

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
DESIGN = load_design(
    CONFIGS / "detection_preregistration.yaml",
    load_films(CONFIGS / "detection_films.yaml").films,
)
FRAMES = Path("frames")
ALL_FILMS = [*DESIGN.split.train, *DESIGN.split.validation, *DESIGN.split.test]


def _frames(folder):
    """Write two catalogue frames and one clip of two frames for every film."""
    films = {}
    (folder / FRAMES).mkdir()
    (folder / FRAMES / "index.json").write_text("{}")
    for film_id in ALL_FILMS:
        films[film_id] = {"catalogue": [0, 1], "clips": [{"start": 5, "seconds": [5, 6]}]}
        paths = [catalogue_path(FRAMES, film_id, s) for s in (0, 1)]
        paths += [clip_path(FRAMES, film_id, 5, s) for s in (5, 6)]
        for path in paths:
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_bytes(f"{path}".encode())
    return films


def test_only_listed_frames_of_training_films_are_packed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    films = _frames(tmp_path)
    extra = catalogue_path(FRAMES, DESIGN.split.train[0], 9)
    extra.write_bytes(b"not in the index")
    files = module.training_files(films, DESIGN, FRAMES)
    assert files[0] == FRAMES / "index.json"
    assert len(files) == 1 + 4 * len(DESIGN.split.train)
    assert extra not in files
    held_out = set(DESIGN.split.validation) | set(DESIGN.split.test)
    assert not any(part in held_out for path in files for part in path.parts)


def test_a_missing_frame_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    films = _frames(tmp_path)
    clip_path(FRAMES, DESIGN.split.train[-1], 5, 6).unlink()
    with pytest.raises(module.PackError, match="1 listed files are missing"):
        module.training_files(films, DESIGN, FRAMES)


def test_the_pack_is_reproducible_and_its_hashes_match(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = module.training_files(_frames(tmp_path), DESIGN, FRAMES)
    first = module.write_pack(files, Path("first.tar"))
    second = module.write_pack(files, Path("second.tar"))
    assert first == second == hashlib.sha256(Path("first.tar").read_bytes()).hexdigest()
    assert not Path("first.tar.part").exists()
    with tarfile.open("first.tar") as tar:
        names = tar.getnames()
        sums = tar.extractfile(module.SUMS).read().decode().splitlines()
        assert {i.mtime for i in tar} == {0} and {i.uname for i in tar} == {""}
    assert names == [p.as_posix() for p in files] + [module.SUMS]
    for line in sums:
        digest, name = line.split("  ")
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    with pytest.raises(module.PackError, match="never overwritten"):
        module.write_pack(files, Path("first.tar"))


def test_a_path_outside_the_repo_is_refused(tmp_path):
    with pytest.raises(module.PackError, match="not a path inside"):
        module.write_pack([tmp_path / "a.jpg"], tmp_path / "out.tar")


def test_a_damaged_read_back_leaves_no_pack(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    files = module.training_files(_frames(tmp_path), DESIGN, FRAMES)
    real = tarfile.TarFile.extractfile

    def damaged(self, member):
        return io.BytesIO(b"changed") if member.name.endswith(".jpg") else real(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", damaged)
    with pytest.raises(module.PackError, match="did not read back intact"):
        module.write_pack(files, Path("out.tar"))
    assert list(tmp_path.glob("out.tar*")) == []


def test_without_extracted_frames_the_command_stops(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(module, "FRAMES", tmp_path / "none")
    assert module.main([str(tmp_path / "out.tar")]) == 1
    assert "STOP:" in capsys.readouterr().err
    assert not (tmp_path / "out.tar").exists()
