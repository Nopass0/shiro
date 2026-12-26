"""Synthetic-only tests. No personal samples, device access or network required."""

from __future__ import annotations

import base64
import json
import multiprocessing
import os
import secrets
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from shira import people

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "runs" / "people" / "models"


def _raw(person, take):
    return base64.b64encode(bytes((person, take))).decode("ascii")


def _request(person=0, mode="face", key=None):
    fields = {"name": f"Участник {person}"} if key is None else {"id": key}
    return {
        "op": "enroll",
        "mode": mode,
        "consent": True,
        **fields,
        "samples": [_raw(person, i) for i in range(3)],
    }


def _check(person=0, mode="face"):
    return {"op": "recognize", "mode": mode, "samples": [_raw(person, 3)]}


class _Synthetic(people.People):
    def _embed(self, mode, sample, profiles=None):
        person, take = sample
        if person == 98:
            raise people._Reject("multiple_faces" if mode == "face" else "speech")
        dim = people.DIMENSIONS[mode]
        out = np.zeros(dim, np.float32)
        out[person] = 1
        out[64 + take] = 0.10
        return people._unit(out, dim)


def _open(path=None):
    engine = _Synthetic(MODELS, path)
    assert engine.handle({"op": "enable"})["enabled"]
    return engine


def test_default_no_devices_no_files_no_profiles(tmp_path):
    root = tmp_path / "profile"
    engine = people.People(tmp_path, root)
    assert engine.handle({"op": "status"}) == {
        "ok": True,
        "count": 0,
        "enabled": False,
        "status": "disabled",
    }
    assert engine.handle({"op": "list"})["profiles"] == []
    for req in (_check(), _request(), _request(mode="voice")):
        assert engine.handle(req)["error"] == "disabled"
    assert engine.handle({"op": "disable"})["ok"]
    assert engine.handle({"op": "clear"})["ok"]
    assert not root.exists() and not engine._engines


@pytest.mark.parametrize("consent", [None, False, 0, 1, "true", [], {}])
def test_fresh_consent_for_both_modalities(consent):
    engine = _open()
    assert engine.handle({**_request(), "consent": consent})["error"] == "consent"
    profile = engine.handle(_request())
    assert (
        engine.handle(
            {**_request(mode="voice", key=profile["id"]), "consent": consent}
        )["error"]
        == "consent"
    )
    assert engine.handle({"op": "list"})["profiles"][0]["modes"] == ["face"]


@pytest.mark.parametrize(
    "name", ["", None, "—", "А" * 49, "А\nБ", "А\u202eБ", "А\t", "...", "\0"]
)
def test_names_are_bounded_and_unambiguous(name):
    engine = _open()
    assert engine.handle({**_request(), "name": name})["error"] == "name"
    assert not engine.handle({"op": "list"})["count"]


def test_whole_lifecycle_and_disclosure():
    engine = _open()
    first = engine.handle(_request())
    assert first["status"] == "enrolled" and first["modes"] == ["face"]
    key = first["id"]
    assert len(key) == 32
    assert engine.handle(_check())["id"] == key
    assert engine.handle(_check(mode="voice"))["status"] == "unknown"
    second = engine.handle(_request(mode="voice", key=key))
    assert second["id"] == key and second["count"] == 1
    assert second["modes"] == ["face", "voice"]
    assert engine.handle(_check(mode="voice"))["id"] == key
    assert engine.handle(_request(mode="voice", key=key))["error"] == "existing"
    other = engine.handle(_request(1))
    assert other["count"] == 2
    for probe in (_check(2), _check(98), _check(98, "voice"), _check(1, "voice")):
        response = engine.handle(probe)
        assert response["status"] == "unknown"
        assert not ({"id", "name", "profiles", "score", "modes"} & response.keys())
    assert engine.handle({"op": "disable"})["count"] == 2
    assert engine.handle(_check())["error"] == "disabled"
    assert engine.handle({"op": "delete", "id": key})["count"] == 1
    status = engine.handle({"op": "list"})
    assert not status["enabled"] and status["profiles"] == [
        {"id": other["id"], "name": "Участник 1", "modes": ["face"]}
    ]
    assert engine.handle({"op": "enable"})["count"] == 1
    assert engine.handle(_check(1))["id"] == other["id"]
    assert engine.handle(_check())["status"] == "unknown"
    assert engine.handle({"op": "clear"})["status"] == "cleared"
    assert engine.handle({"op": "list"})["profiles"] == []
    assert engine.handle(_check(1))["error"] == "disabled"


def test_enrollment_rejects_duplicates_conflicts_and_mismatches():
    engine = _open()
    first = engine.handle(_request())
    assert (
        engine.handle({**_request(1), "name": " участник 0 "})["error"]
        == "duplicate_name"
    )
    assert (
        engine.handle({**_request(), "name": "Другое имя"})["error"]
        == "duplicate_profile"
    )
    assert engine.handle(_request(key="b" * 32))["error"] == "missing"
    assert (
        engine.handle({**_request(key=first["id"]), "name": "Новое"})["error"] == "name"
    )
    assert (
        engine.handle({**_request(1), "samples": [_raw(1, 0)] * 3})["error"]
        == "samples"
    )
    req = _request(1)
    req["samples"][2] = _raw(2, 3)
    assert engine.handle(req)["error"] == "inconsistent"
    assert engine.handle({"op": "list"})["count"] == 1


def test_capacity_and_existing_id_extension():
    engine = _open()
    ids = [engine.handle(_request(i))["id"] for i in range(people.MAX_PROFILES)]
    assert engine.handle(_request(32))["error"] == "limit"
    assert engine.handle(_request(0, "voice", ids[0]))["status"] == "enrolled"
    assert engine.handle(_check(0, "voice"))["id"] == ids[0]


def test_ambiguity_beats_a_high_score():
    x = np.eye(128, dtype=np.float32)[0]
    y = np.eye(128, dtype=np.float32)[1]
    profiles = {
        "first": {"vectors": {"face": x}},
        "next": {"vectors": {"face": people._unit(x + 0.20 * y, 128)}},
    }
    assert people._candidate(profiles, "face", x) is None
    assert people._candidate(profiles, "face", y) is None
    assert people._candidate(profiles, "face", x * 0.64) is None
    del profiles["next"]
    assert people._candidate(profiles, "face", x) == "first"


@pytest.mark.parametrize(
    "req",
    [
        None,
        [],
        {},
        {"op": []},
        {"op": "bad"},
        {"op": "delete", "id": 1},
        {**_check(), "mode": {}},
        {**_check(), "mode": "all"},
        {**_check(), "samples": None},
        {**_check(), "samples": [None]},
        {**_check(), "samples": ["%"]},
        {**_check(), "samples": ["A" * (people.MAX_IMAGE * 2)]},
        {**_request(), "samples": []},
    ],
)
def test_malformed_requests_do_not_expose_state(req):
    engine = _open()
    engine.handle(_request())
    response = engine.handle(req)
    assert not response["ok"] and response["status"] == "error"
    assert not ({"id", "name", "profiles"} & response.keys())
    assert engine.handle({"op": "list"})["count"] == 1


def test_dimensions_before_decode():
    def png(w, h):
        return b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">II", w, h) + bytes(9)

    assert people._dimensions(png(960, 1280)) == (960, 1280)
    jpeg = b"\xff\xd8\xff\xe0\x00\x04XY\xff\xc2\x00\x08\x08\x01\xe0\x02\x80\x03"
    assert people._dimensions(jpeg) == (640, 480)
    for data in (
        png(1, 1),
        png(1281, 960),
        png(2**31, 96),
        png(1000, 1000),
        b"GIF89",
        b"\xff\xd8" + b"\xff" * 64,
        jpeg[:-1],
        b"\xff\xd8\xff\x01" + bytes(70),
    ):
        with pytest.raises(people._Reject) as info:
            people._dimensions(data)
        assert info.value.code == "image"


@pytest.mark.parametrize("n", [0, 63999, 64001, people.MAX_VOICE + 2])
def test_pcm_length(n):
    with pytest.raises(people._Reject) as info:
        people._speech_features(bytes(n))
    assert info.value.code == "audio"


def test_silence_clipping_tone_and_noise():
    axis = np.arange(64000) / 16000
    noise = np.random.default_rng(88).normal(0, 4000, len(axis))
    tone = np.sin(2 * np.pi * 440 * axis) * 4000
    envelope = (np.sin(2 * np.pi * 3 * axis) + 1) * 0.5
    for value in (
        tone * 0,
        tone * 0 + 32767,
        tone,
        tone * envelope,
        noise,
        noise * envelope,
    ):
        with pytest.raises(people._Reject) as info:
            people._speech_features(value.astype("<i2").tobytes())
        assert info.value.code == "speech"


def test_model_hash_and_lazy_load(tmp_path):
    folder = tmp_path / "people"
    folder.mkdir()
    (folder / "yunet.onnx").write_bytes(b"invalid")
    with pytest.raises(people._Reject) as info:
        people._model(folder, "yunet.onnx")
    assert info.value.code == "model"
    engine = people.People(tmp_path, None)
    assert engine.handle({"op": "enable"})["ok"]
    assert engine.handle(_check())["status"] == "unknown"
    assert not engine._engines
    assert engine.handle(_request())["error"] == "model"
    assert engine.handle({"op": "status"})["count"] == 0


def test_only_centroids_in_payload_and_reject_corruption():
    engine = _open()
    key = engine.handle(_request())["id"]
    engine.handle(_request(0, "voice", key))
    serialized = people._pack(*engine._store.load())
    doc = json.loads(serialized)
    assert set(doc) == {"version", "enabled", "profiles"}
    row = doc["profiles"][key]
    assert set(row) == {"name", "vectors"}
    assert {k: len(base64.b64decode(v)) for k, v in row["vectors"].items()} == {
        "face": 512,
        "voice": 768,
    }
    enabled, profiles = people._unpack(serialized)
    assert enabled and list(profiles) == [key]
    for data in (b"oops", b"{}", b"null", b"[]", b"[] " * 660):
        with pytest.raises(people._Reject):
            people._unpack(data)
    row["vectors"]["voice"] = base64.b64encode(bytes(768)).decode()
    with pytest.raises(people._Reject):
        people._unpack(json.dumps(doc).encode())


@pytest.mark.skipif(os.name == "nt", reason="Non-Windows protection failure")
def test_persistence_never_falls_back_to_plaintext(tmp_path):
    engine = people.People(MODELS, tmp_path)
    assert engine.handle({"op": "enable"})["error"] == "protection"
    assert not list(tmp_path.glob("*.dpapi*"))
    assert engine.handle(_request())["error"] == "disabled"


def _opaque_test_store(monkeypatch):
    # The test directory sees disposable handles only. No reversible fallback
    # exists in production. Windows gets a separate real DPAPI process test.
    values = {}

    def fake(data, *, protect):
        if protect:
            key = secrets.token_bytes(32)
            values[key] = data
            return key
        if data not in values:
            raise people._Reject("protection")
        return values[data]

    monkeypatch.setattr(people, "_dpapi", fake)


def test_atomic_failure_and_independent_instances(monkeypatch, tmp_path):
    _opaque_test_store(monkeypatch)
    a = _open(tmp_path)
    b = _Synthetic(MODELS, tmp_path)
    key = a.handle(_request())["id"]
    path = tmp_path / "people.dpapi"
    stage = tmp_path / "people.dpapi.new"
    before = path.read_bytes()
    assert b.handle(_check())["id"] == key

    def fail(*args):
        raise OSError

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        assert b.handle({"op": "delete", "id": key})["error"] == "storage"
        assert path.read_bytes() == before and not stage.exists()
    stage.write_bytes(before)
    assert a.handle({"op": "disable"})["ok"] and not stage.exists()
    assert b.handle(_check())["error"] == "disabled"
    path.write_bytes(b"interrupted")
    assert a.handle({"op": "enable"})["error"] == "protection"
    assert b.handle({"op": "clear"})["status"] == "cleared"
    assert [p.name for p in tmp_path.iterdir()] == ["people.lock"]


def test_coordinated_concurrent_updates(monkeypatch, tmp_path):
    _opaque_test_store(monkeypatch)
    first = _open(tmp_path)
    second = _Synthetic(MODELS, tmp_path)

    def write(i):
        return (first if i % 2 else second).handle(_request(i))

    with ThreadPoolExecutor(max_workers=2) as pool:
        added = list(pool.map(write, range(10)))
    assert all(item["status"] == "enrolled" for item in added)
    assert first.handle({"op": "list"})["count"] == 10
    assert second.handle({"op": "delete", "id": added[2]["id"]})["count"] == 9
    assert first.handle(_check(2))["status"] == "unknown"


def _win_writer(root, start):
    engine = _Synthetic(MODELS, root)
    for n in range(start, start + 4):
        time.sleep(0.01)
        assert engine.handle(_request(n))["status"] == "enrolled"


@pytest.mark.skipif(os.name != "nt", reason="Requires Windows per-user DPAPI")
def test_windows_two_process_dpapi(tmp_path):
    first = _open(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=_win_writer, args=(tmp_path, n)) for n in (0, 4)]
    for child in children:
        child.start()
    for child in children:
        child.join(timeout=30)
        assert child.exitcode == 0
    profiles = first.handle({"op": "list"})["profiles"]
    assert len(profiles) == 8
    binary = (tmp_path / "people.dpapi").read_bytes()
    assert all(
        p["name"].encode() not in binary and p["id"].encode() not in binary
        for p in profiles
    )
    assert first.handle({"op": "disable"})["count"] == 8
    assert first.handle({"op": "delete", "id": profiles[0]["id"]})["count"] == 7
    assert first.handle({"op": "clear"})["count"] == 0
    assert [p.name for p in tmp_path.iterdir()] == ["people.lock"]
