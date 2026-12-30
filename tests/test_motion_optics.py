"""Verify the packaged Optics add-on without training, desktop input or network."""

from __future__ import annotations

import io
import json
import os
import runpy
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from integrations.motion.periphery import load, sensor, stage
from scripts import motion_periphery_zip as package


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("optics")
    blob = package.bundle()
    with ZipFile(io.BytesIO(blob)) as z:
        required = set(package.models()) | {
            "sensor.py",
            "stage.py",
            "view.py",
            "load.py",
            "GUIDE.txt",
            "Shiro-Optics.cmd",
        }
        assert set(z.namelist()) == {package.TARGET + "/" + p for p in required}
        assert z.testzip() is None
        z.extractall(folder)
    return folder / package.TARGET


def movie(path, count=17, hz=40):
    writer = cv2.VideoWriter(
        str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), hz, (128, 72)
    )
    assert writer.isOpened()
    try:
        for i in range(count):
            writer.write(np.full((72, 128, 3), i * 10, dtype=np.uint8))
    finally:
        writer.release()


def test_runtime_matches_source(extracted):
    env = runpy.run_path(str(extracted / "sensor.py"))
    a = env["Sensor"](extracted)
    b = sensor.Sensor(extracted)
    room = stage.Room(48128, True)
    for i in range(32):
        rgb = room.render(i, (i * 0.43, i * 0.072), 1, True)
        first = a.update(rgb)
        second = b.update(rgb)
        assert first.valid == second.valid
        np.testing.assert_array_equal(first.center, second.center)
        for key in ("actual", "forecast"):
            x, y = getattr(first, key), getattr(second, key)
            assert x.score == y.score and x.keys == y.keys
            if x.turn is None or y.turn is None:
                assert x.turn is y.turn
            else:
                np.testing.assert_array_equal(x.turn, y.turn)
    assert len(a.history) == 12
    assert a.update(rgb).reason == "repeat" and not a.history
    assert a.update(np.zeros_like(rgb)).reason == "cut"
    assert not a.history
    with pytest.raises(ValueError):
        a.update(rgb[0])
    assert a.last is None


def test_hash_validation(extracted, tmp_path):
    for name, blob in package.models().items():
        (tmp_path / name).write_bytes(blob)
    model = next(tmp_path.glob("*.bin"))
    model.write_bytes(model.read_bytes()[:-1])
    with pytest.raises(ValueError, match="веса"):
        sensor.Sensor(tmp_path)


def test_select_hide_duplicate_halt(extracted):
    controller = stage.Pursuit(
        stage.Room(65483, True), sensor.Sensor(extracted), "fused"
    )
    observations = []
    for i in range(90):
        if i in (30, 60):
            controller.select(1 - controller.goal)
            assert controller.previous is None
            assert not controller.command.any()
        if i == 80:
            controller.stop()
        controller.tick(
            blocked=controller.goal if i == 40 else -1,
            duplicate=controller.goal if i == 50 else -1,
        )
        if i in (40, 50) or i >= 80:
            assert not controller.command.any()
        if i in (41, 51):
            assert controller.visible is not None
        observations.append(controller.error < 2)
    assert sum(observations[:80]) > 49


def test_mjpeg_reader_controls_cadence(tmp_path):
    p = tmp_path / "tiny.avi"
    movie(p)
    reader = load.Movie(p)
    assert reader.backend == "CV_MJPEG"
    assert reader.interval == 0.05
    frames = []
    while (image := reader.next()) is not None:
        frames.append(float(image.mean()))
    np.testing.assert_allclose(frames, np.arange(0, 170, 20), atol=2)
    assert reader.reader is None
    q = tmp_path / "Стенд с ромбами.avi"
    p.rename(q)
    other = load.MotionJPEG(q)
    try:
        assert (other.width, other.height, other.fps) == (128, 72, 40)
        for i in range(17):
            ok, im = other.read()
            assert ok and abs(float(im.mean()) - i * 10) < 2
        assert not other.read()[0]
    finally:
        other.release()
    q.unlink()


def test_broken_input_does_not_start_decoder(tmp_path):
    for name in (
        "https://example.org/m.avi",
        "//server/m.avi",
        r"\\server\m.avi",
        "rtsp://localhost/recording.mp4",
        "C:/motion.avi:x",
    ):
        with pytest.raises(ValueError, match="локальный"):
            load.Movie(name)
    path = tmp_path / "truncated.avi"
    movie(path)
    original = path.read_bytes()
    path.write_bytes(original[:-43])
    with pytest.raises(ValueError):
        load.MotionJPEG(path)
    assert load.jpeg_shape(b"\xff\xd8\xff\xe0\x00\x00" + bytes(28)) is None
    with pytest.raises(ValueError):
        list(load.chunks(io.BytesIO(b"movi\xff\xff\xff\x7f"), 8))


def test_isolated_check(extracted, tmp_path):
    avi = tmp_path / "local.avi"
    movie(avi, hz=20)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(extracted / "view.py"), "--check", str(avi)],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=45,
        check=True,
        env={**os.environ, "OPENCV_VIDEOIO_PRIORITY_FFMPEG": "0"},
    )
    lines = result.stdout.strip().splitlines()
    assert lines[0].startswith("3D ") and lines[0].endswith("60 OK")
    summary = json.loads(lines[-1])
    assert summary["frames"] == 17 and summary["backend"] == "CV_MJPEG"
    assert summary["valid"] == 0
