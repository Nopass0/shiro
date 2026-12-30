"""Package only the locked Drift candidate, check it without game files."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import motion_drift as java
from scripts import motion_drift_zip as zipmod
from scripts.motion_fresh import BASE, sha


def test_only_verified_drift_is_eligible(tmp_path):
    zipmod.verified()
    raw = zipmod.checker()
    assert zipmod.KNOWN in raw and "Drift v3" in raw and zipmod.v2.KNOWN in raw
    path = tmp_path / "wrong.jar"
    path.write_bytes(b"bad data")
    with pytest.raises(ValueError, match="Expected the tested"):
        zipmod.package(path)


def test_drift_checker_recognizes_artifact_and_refuses_duplicates(tmp_path):
    sdk = Path(os.getenv("SHIRO_FABRIC_SDK", "runs/fabric-sdk"))
    if not BASE.is_file() or not shutil.which("java") or not sdk.is_dir():
        pytest.skip("supply a Timing build and the pinned SDK")
    jar, cp = java.compile_at(tmp_path, sdk)
    java.verify(tmp_path, cp, False)
    assert sha(jar.read_bytes()) == zipmod.KNOWN
    raw = zipmod.package(jar)
    assert raw == zipmod.package(jar)
    mods = tmp_path / "Моды на пробу" / "mods"
    mods.mkdir(parents=True)
    script = tmp_path / "ShiroMotionCheck.py"
    base = zipmod.DIRECTORY + "/"
    with ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist()) == {
            base + name
            for name in (
                "START.txt",
                "SHA256SUMS",
                "ShiroMotionCheck.cmd",
                script.name,
                java.JAR,
            )
        }
        guide = z.read(base + "START.txt").decode("utf-8-sig")
        assert java.JAR in guide and "200 мс" in guide and zipmod.KNOWN in guide
        assert zipmod.v2.NAME not in guide
        for row in z.read(base + "SHA256SUMS").decode("ascii").splitlines():
            signature, name = row.split("  ")
            assert sha(z.read(base + name)) == signature
        script.write_bytes(z.read(base + script.name))
        (mods / "первый.jar").write_bytes(z.read(base + java.JAR))

    def check():
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-X", "utf8", script, mods],
            check=False,
            capture_output=True,
            encoding="utf-8",
            timeout=15,
        )
        assert result.returncode == 2  # intentionally no game or Fabric API
        return result.stdout

    assert "[OK] Shiro Motion Drift v3" in check()
    (mods / "второй.jar").write_bytes(jar.read_bytes())
    assert "Найдено версий Shiro Motion" in check()
