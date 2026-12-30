"""Read-only checker, deterministic Fresh bundle, no automatic game installation."""

import io
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.motion_fresh import BASE, EXTRA, compile_at, sha
from scripts.motion_fresh_zip import DIRECTORY, JAR, KNOWN, checker, package


def test_checker_and_start_are_revision_specific(tmp_path):
    raw = checker()
    assert KNOWN in raw and "Fresh v2" in raw
    file = tmp_path / "any.jar"
    file.write_bytes(b"not a jar")
    with pytest.raises(ValueError):
        package(file)


def test_release_is_reproducible_and_only_adds_the_entrypoint(tmp_path):
    sdk = Path(os.getenv("SHIRO_FABRIC_SDK", "runs/fabric-sdk"))
    if not BASE.is_file() or not shutil.which("java") or not sdk.is_dir():
        pytest.skip("supply a Timing build and pinned SDK under runs/fabric-sdk")
    jar, _ = compile_at(tmp_path, sdk, False, False)
    check_zip(jar)


def check_zip(jar):
    assert sha(jar.read_bytes()) == KNOWN
    with ZipFile(BASE) as old, ZipFile(jar) as new:
        assert set(new.namelist()) == set(old.namelist()) | EXTRA
        for member in old.namelist():
            if member != "fabric.mod.json":
                assert old.read(member) == new.read(member)
    bundle = package(jar)
    assert package(jar) == bundle
    with ZipFile(io.BytesIO(bundle)) as z:
        assert set(z.namelist()) == {
            DIRECTORY + "/" + name
            for name in (
                "START.txt",
                "SHA256SUMS",
                "ShiroMotionCheck.cmd",
                "ShiroMotionCheck.py",
                JAR,
            )
        }
        assert z.read(DIRECTORY + "/" + JAR) == jar.read_bytes()
        text = z.read(DIRECTORY + "/START.txt").decode("utf-8-sig")
        assert JAR in text and "200 мс" in text and KNOWN in text
        for line in z.read(DIRECTORY + "/SHA256SUMS").decode("ascii").splitlines():
            signature, name = line.split("  ")
            assert signature == sha(z.read(DIRECTORY + "/" + name))
