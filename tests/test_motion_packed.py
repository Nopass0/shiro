from __future__ import annotations

import io
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from bench import motion_packed as bench
from scripts import motion_packed as build
from scripts import motion_packed_zip as package


def test_inputs_are_pinned_and_generated_locally(tmp_path):
    original = build.CONTROLLER.read_text("utf8")
    controller, drift, kernel = build.sources(tmp_path)
    new = controller.read_text("utf8")
    assert kernel == build.PACKED
    assert controller.parent == drift.parent == tmp_path
    assert new.count("=Packed.pack(") == len(build.MATRICES) == 8
    assert "return Packed.sad(a,b,p,q,W)" in new and "Packed.linear" in new
    # Read-only diagnostic methods must not expose mutable state.
    assert new.count(".clone()") == original.count(".clone()") >= 3
    assert "model.copyDrift(history,CURRENT)" in drift.read_text("utf8")
    assert build.CONTROLLER.read_text("utf8") == original
    with pytest.raises(ValueError):
        build.pinned(controller, "0" * 64)
    with pytest.raises(ValueError):
        build.splice("ababa", "a", "b", "changed")


def test_timing_accounting():
    n = bench.CYCLE * bench.ROUNDS
    raw = struct.pack(f">QQ{n + 3}q", 1, 2, n * 8000, 5000 * n, 64 * n, *([5000] * n))
    checks, reads, clocks = bench.read(raw)
    assert checks == (1, 2)
    assert bench.latency(reads) == {
        "n": n,
        "p50_p95_p99_max_us": [5.0] * 4,
        "over_50ms": 0,
        "mean_us": 5.0,
    }
    assert clocks == {
        "wall_mean_us": 8,
        "calling_thread_cpu_us": 5,
        "calling_thread_bytes": 64,
    }
    assert bench.latency([1, 50_000_000, 50_000_001])["over_50ms"] == 1
    with pytest.raises(ValueError):
        bench.read(raw[:16] + struct.pack(">q", 0) + raw[24:])
    with pytest.raises(struct.error):
        bench.read(raw[:-1])
    with pytest.raises(ValueError):
        bench.digest(b"CHECK 3199 " + b"f" * 64)
    with pytest.raises(ValueError):
        bench.digest(b"CHECK 3200 " + b"x" * 64)


@pytest.mark.skipif(not shutil.which("java"), reason="JDK 21 required")
def test_cpu_implementation_matches_all_features_and_decisions(tmp_path):
    cp = bench.standalone(tmp_path)
    for mode in bench.MODES:
        assert len(bench.check(cp, mode)) == 64


def test_mod_has_no_changes_to_actuation_or_weights(tmp_path):
    sdk = Path(os.getenv("SHIRO_FABRIC_SDK", "runs/fabric-sdk"))
    if not build.fresh.BASE.is_file() or not shutil.which("java") or not sdk.is_dir():
        pytest.skip("supply a Timing build and the pinned SDK")
    old, new = build.compile_at(tmp_path, sdk)
    build.verify(tmp_path, new, False)
    with ZipFile(old[0]) as a, ZipFile(new[0]) as b:
        assert set(b.namelist()) == set(a.namelist()) | {build.KERNEL}
        changed = {p for p in a.namelist() if a.read(p) != b.read(p)}
        assert changed == {"fabric.mod.json"} | {
            build.PREFIX + name + ".class" for name in build.REPLACE
        }
        assert a.read("shiro/motion.bin") == bench.MODEL.read_bytes()
        assert a.read("shiro/drift.bin") == bench.DRIFT.read_bytes()
    archive = package.package(new[0])
    assert archive == package.package(new[0])
    mods = tmp_path / "Пример" / "mods"
    mods.mkdir(parents=True)
    script = tmp_path / "ShiroMotionCheck.py"
    with ZipFile(io.BytesIO(archive)) as z:
        base = package.DIRECTORY + "/"
        expected = {
            "START.txt",
            "ShiroMotionCheck.py",
            "ShiroMotionCheck.cmd",
            "SHA256SUMS",
            build.JAR,
        }
        assert set(z.namelist()) == {base + name for name in expected}
        for line in z.read(base + "SHA256SUMS").decode("ascii").splitlines():
            digest, name = line.split("  ")
            assert package.sha(z.read(base + name)) == digest
        instructions = z.read(base + "START.txt").decode("utf-8-sig")
        for word in (
            "Ctrl+Shift+Esc",
            "ОСТАНОВИТЬ ПРОБУ",
            "ВОЗВРАТ К v3",
            "200 мс",
            package.KNOWN,
            build.JAR,
        ):
            assert word in instructions
        script.write_bytes(z.read(base + script.name))
        addon = mods / build.JAR
        addon.write_bytes(z.read(base + build.JAR))

    def inspect():
        run = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", script, mods],
            encoding="utf8",
            check=False,
            capture_output=True,
            timeout=15,
        )
        assert run.returncode == 2  # Deliberately no Fabric API.
        return run.stdout

    assert "[OK] Shiro Motion Packed v3.1" in inspect()
    (mods / build.drift.JAR).write_bytes(old[0].read_bytes())
    assert "Найдено версий Shiro Motion" in inspect()
    addon.unlink()
    assert "[?] Здесь другая версия" in inspect()


def test_release_locked_to_compared_outputs(tmp_path):
    package.verified()
    wrong = tmp_path / "wrong.jar"
    wrong.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="Expected the verified"):
        package.package(wrong)
