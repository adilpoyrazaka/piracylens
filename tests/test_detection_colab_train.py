"""Tests for training on a GPU machine from a pack, with a stand-in for the training."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from piracylens.detect import colab_train as module
from piracylens.detect.extract_frames import catalogue_path
from piracylens.detect.pack_frames import SUMS, write_pack

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS = ["--run", "ResNet50", "1", "1", "--run", "ResNet50", "1", "2"]


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A pack on a 'drive', an empty machine to unpack it on, and a stand-in training."""
    monkeypatch.setattr(module, "DESIGN", REPO_ROOT / "configs/detection_preregistration.yaml")
    monkeypatch.setattr(module, "FILMS", REPO_ROOT / "configs/detection_films.yaml")
    source, machine = tmp_path / "source", tmp_path / "machine"
    source.mkdir()
    machine.mkdir()
    monkeypatch.chdir(source)
    files = [module.FRAMES / "index.json"]
    files[0].parent.mkdir(parents=True)
    files[0].write_text("{}")
    for second in range(3):
        path = catalogue_path(module.FRAMES, "spring", second)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([second]) * 100)
        files.append(path)
    drive = tmp_path / "drive"
    drive.mkdir()
    digest = write_pack(files, drive / "pack.tar")
    monkeypatch.chdir(machine)

    trained = []

    def stand_in(run):
        trained.append(run)
        name = module.model_name(*run)
        module.MODELS.mkdir(parents=True, exist_ok=True)
        network = f"network {name}".encode()
        (module.MODELS / f"{name}.keras").write_bytes(network)
        record = {"sha256": hashlib.sha256(network).hexdigest()}
        (module.MODELS / f"{name}.json").write_text(json.dumps(record))
        return 0

    monkeypatch.setattr(module, "train", stand_in)
    args = [
        "--pack",
        str(drive / "pack.tar"),
        "--pack-sha256",
        digest,
        "--save",
        str(drive / "models"),
    ]
    return drive, args, trained


def test_frames_are_unpacked_checked_and_networks_copied_once(machine, capsys):
    drive, args, trained = machine
    assert module.main(args + RUNS) == 0
    out = capsys.readouterr().out
    assert "4 frames unpacked and intact" in out and "ALL RUNS DONE" in out
    assert trained == [("ResNet50", 1, 1), ("ResNet50", 1, 2)]
    assert not module.LOCAL_PACK.exists()
    for repeat in (1, 2):
        name = module.model_name("ResNet50", 1, repeat)
        assert (drive / "models" / f"{name}.keras").read_bytes() == f"network {name}".encode()
        assert not list((drive / "models").glob("*.part"))

    trained.clear()
    assert module.main(args + RUNS) == 0
    out = capsys.readouterr().out
    assert "frames already unpacked and intact" in out
    assert out.count("already on the drive and intact, skipped") == 2
    assert trained == []


def test_a_pack_with_another_hash_is_not_unpacked(machine, capsys):
    _, args, trained = machine
    args[3] = "0" * 64
    assert module.main(args + RUNS) == 1
    assert "the pack has the hash" in capsys.readouterr().err
    assert not module.FRAMES.exists() and not module.LOCAL_PACK.exists()
    assert trained == []


def _tar(path, members):
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_file_without_its_listed_hash_stops(machine, capsys):
    drive, args, _ = machine
    index = (module.FRAMES / "index.json").as_posix()
    listing = f"{'0' * 64}  {index}\n".encode()
    args[3] = _tar(drive / "pack.tar", {index: b"{}", SUMS: listing})
    assert module.main(args + RUNS) == 1
    assert "does not have the hash" in capsys.readouterr().err


def test_a_member_outside_the_folder_is_refused(machine, capsys, tmp_path):
    drive, args, _ = machine
    args[3] = _tar(drive / "pack.tar", {"../outside.txt": b"x"})
    assert module.main(args + RUNS) == 1
    assert "STOP:" in capsys.readouterr().err
    assert not (tmp_path / "outside.txt").exists()


def test_a_failed_training_stops_before_the_next_run(machine, capsys, monkeypatch):
    drive, args, trained = machine
    monkeypatch.setattr(module, "train", lambda run: trained.append(run) or 1)
    assert module.main(args + RUNS) == 1
    assert "nothing of it was copied" in capsys.readouterr().err
    assert trained == [("ResNet50", 1, 1)]
    assert not (drive / "models").exists()


def test_runs_outside_the_design_are_refused_before_anything(machine, capsys):
    _, args, trained = machine
    for run in (["ResNet50", "3", "0"], ["ResNet50", "1", "3"], ["VGG16", "1", "0"]):
        assert module.main([*args, "--run", *run]) == 1
        assert "is not a run of the design file" in capsys.readouterr().err
    assert not module.FRAMES.exists() and trained == []


def test_a_damaged_network_on_the_drive_is_not_taken_as_done(machine, capsys):
    drive, args, trained = machine
    assert module.main(args + RUNS) == 0
    name = module.model_name("ResNet50", 1, 1)
    (drive / "models" / f"{name}.keras").write_bytes(b"damaged")
    trained.clear()
    assert module.main(args + RUNS) == 1
    assert "remove both by hand" in capsys.readouterr().err
    assert trained == []


def test_only_tensorflow_noise_is_filtered():
    noise = [
        "WARNING: All log messages before absl::InitializeLog() is called\n",
        "I0000 00:00:1797594316.931188  139127 port.cc:153] oneDNN custom operations\n",
        "W0000 00:00:1797578795.675591 gpu_bfc_allocator.cc:47] Overriding\n",
        "WARNING:tensorflow:5 out of the last 7 calls triggered tf.function retracing.\n",
    ]
    kept = [
        "round  1: loss 0.0561, pairs counted 13.0%, 37 s\n",
        "STOP: the vectors have collapsed; nothing was saved\n",
        "pictures of round 3 of 20 made\n",
    ]
    assert all(module.NOISE.search(line) for line in noise)
    assert not any(module.NOISE.search(line) for line in kept)
