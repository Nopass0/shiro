"""No game, connection or profile. Check the Lab, its model and replay protocol."""

from __future__ import annotations

import io
import json
import shutil
import struct
import subprocess
from zipfile import ZipFile

import numpy as np
import pytest

from bench import motion_anchor_studio as studio
from bench import motion_anchor_video as video
from scripts import motion_anchor as mod
from scripts import motion_anchor_zip as bundle
from scripts.motion_fresh import sha


def test_model_and_blind_check_are_the_same():
    locked = json.loads(bundle.FREEZE.read_bytes())
    for file, digest in locked["hashes"].items():
        p = mod.REPO / file
        raw = p.read_bytes()
        assert sha(raw if p == mod.BLOB else raw.replace(b"\r\n", b"\n")) == digest
    weights = mod.BLOB.read_bytes()
    assert weights[:4] == b"SHA1"
    assert len(weights) == 4 + 4 * (2 * 32 + 32 * 20 + 20 + 20 + 1)
    assert np.isfinite(np.frombuffer(weights[4:], ">f4")).all()
    assert len({r["episode"] for r in locked["vpt"]["rows"]}) == 4
    assert max(r["bytes"] for r in locked["vpt"]["rows"]) <= video.LIMIT


def test_no_reacquisition_and_stale_hint():
    good = [(1, 1.0, 0.0)] * 5
    wait = [(2, 0.0, 0.0)] * 2
    end = [(3, 0.0, 0.0)] * 33
    z = video.sequence(good + wait + end)
    assert z["frames"] == 40 and z["fresh_output"] == 5 and z["wait"] == 2
    with pytest.raises(ValueError, match="resumed"):
        video.sequence(good + end + good[:2])
    with pytest.raises(ValueError, match="Hint"):
        video.sequence(good + wait + end[:-1] + [(3, 1.0, 0.0)])


def test_integer_trace_detects_an_unexpected_movement():
    value = studio.ROW.pack(*([-1] * studio.N), *([0] * 11), 1.0, 1.0)
    raw = value * len(studio.RUNS)
    result = studio.unpack(raw, 1)
    assert result["summary"]["blank"]["turns"] == 0
    forged = bytearray(raw)
    ptr = studio.RUNS.index("blank") * studio.ROW.size + 4 * (studio.N + 9)
    struct.pack_into(">i", forged, ptr, 1)
    alt = studio.unpack(forged, 1)
    assert alt["integer_states_sha256"] != result["integer_states_sha256"]
    assert alt["summary"]["blank"]["unsafe_turn"] == 1
    with pytest.raises(RuntimeError):
        studio.unpack(raw[:-1], 1)


def test_wrong_program_rejected():
    with pytest.raises(ValueError, match="measured"):
        bundle.package(b"wrong", b"lab")
    with pytest.raises(ValueError, match="measured"):
        bundle.package(b"lab", b"wrong")
    checked = bundle.checker()
    assert (
        bundle.KNOWN in checked and bundle.LABEL in checked and "Packed v3.1" in checked
    )
    assert "Для v3.1 используй" not in checked


def test_original_warp_has_known_polarity():
    rng = np.random.default_rng(71)
    rgb = rng.integers(0, 256, (360, 640, 3), dtype="u1")
    ref = video.small(rgb)
    kind, out, x, y = video.controlled(rgb, ref, 2, rng)
    assert kind == "sweep" and out.shape == ref.shape
    assert 3 <= np.hypot(x, y) <= 13
    assert not np.array_equal(ref, out)
    _, twins, _, _ = video.controlled(rgb, ref, 4, rng)
    cx, cy = video.CX, video.CY
    assert np.array_equal(
        twins[cy - 10 : cy + 11, cx - 23 : cx - 2],
        twins[cy - 10 : cy + 11, cx + 3 : cx + 24],
    )


@pytest.mark.skipif(not shutil.which("java"), reason="Java 21 required")
def test_lab_and_mod_bytecode_jdk21(tmp_path):
    sdk = mod.REPO / "runs/mc/extended/sdk-clean"
    if not sdk.is_dir() or not mod.fresh.BASE.exists():
        pytest.skip("Requires signed Fabric API cache and local fixture")
    version = subprocess.run(
        ["java", "-version"], capture_output=True, text=True, check=True
    )
    if 'version "21.' not in version.stderr:
        pytest.skip("Requires Java 21")
    game = tmp_path / "game"
    lab = tmp_path / "lab"
    game.mkdir()
    lab.mkdir()
    jar, cp = mod.compile_at(game, sdk)
    mod.verify(game, cp)
    release = studio.program(lab)
    with ZipFile(jar) as z:
        assert not any(x.startswith("net/") for x in z.namelist())
        assert "shiro/anchor.bin" in z.namelist()
        assert all(not p.endswith("Controller.class") for p in z.namelist())
    data = bundle.package(jar.read_bytes(), release.read_bytes())
    with ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        assert all(name.startswith(bundle.FOLDER + "/") for name in names)
        assert sum(name.endswith(".jar") for name in names) == 2
        assert not any(name.endswith(".exe") for name in names)
        for line in z.read(bundle.FOLDER + "/SHA256SUMS").decode("ascii").splitlines():
            checksum, path = line.split("  ", 1)
            assert checksum == sha(z.read(bundle.FOLDER + "/" + path))
