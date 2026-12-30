"""Offline metadata, version, duplicate and artifact checks for Shiro Motion."""

import hashlib
import io
import json
from zipfile import ZipFile

import pytest

from integrations.motion.check import ShiroMotionCheck as verify
from scripts import motion_check_zip as bundle


def make_jar(identifier="shiro_motion", version="0.2.0"):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        z.writestr(
            "fabric.mod.json", json.dumps({"id": identifier, "version": version})
        )
    return stream.getvalue()


@pytest.fixture
def instance(tmp_path, monkeypatch):
    root = tmp_path / "Игра и моды"
    mods = root / "mods"
    mods.mkdir(parents=True)
    motion = make_jar()
    api = make_jar("fabric-api", "0.116.6+1.21.1")
    (mods / "different-name.jar").write_bytes(motion)
    (mods / "api.jar").write_bytes(api)
    monkeypatch.setitem(verify.VARIANTS, hashlib.sha256(motion).hexdigest(), "Timing")
    monkeypatch.setattr(verify, "TIMING", hashlib.sha256(motion).hexdigest())
    monkeypatch.setattr(verify, "API", hashlib.sha256(api).hexdigest())
    profile = root / "versions" / "fixture" / "fixture.json"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        json.dumps(
            {
                "inheritsFrom": "1.21.1",
                "mainClass": "net.fabricmc.loader.impl.launch.knot.KnotClient",
                "libraries": [
                    {"name": "net.fabricmc:fabric-loader:0.16.14"},
                    {"name": "net.fabricmc:intermediary:1.21.1"},
                ],
            }
        )
    )
    java = root / "jvm"
    (java / "bin").mkdir(parents=True)
    (java / "bin" / "javaw.exe").write_bytes(b"must not be launched")
    (java / "release").write_bytes(b'JAVA_VERSION="21.0.7"\r\nOS_NAME="Windows"\r\n')
    return mods, profile, java


def snapshot(p):
    return {file: file.read_bytes() for file in p.rglob("*") if file.is_file()}


def test_quick_and_detailed_paths_are_local_and_read_only(instance):
    mods, profile, java = instance
    before = snapshot(mods.parent)
    for args in (
        (mods, profile, java),
        (mods.parent, profile.parent, java / "bin" / "javaw.exe"),
    ):
        code, messages = verify.inspect(*args)
        assert code == 0 and all(n == 0 for n, _ in messages)
        assert all("Игра и моды" not in text for _, text in messages)
    status, msg = verify.inspect(mods)
    assert status == 1 and [x for x, _ in msg].count(1) == 2
    assert snapshot(mods.parent) == before


@pytest.mark.parametrize(
    "failure",
    (
        "duplicate",
        "api-duplicate",
        "missing",
        "api-game",
        "api-hash",
        "api-version",
        "jar-id",
        "motion-hash",
        "bad-json",
        "not-zip",
        "wrong-extension",
        "oversized",
    ),
)
def test_refuse_duplicate_damaged_or_incompatible_mods(instance, failure):
    mods, profile, java = instance
    api = mods / "api.jar"
    motion = mods / "different-name.jar"
    if failure == "duplicate":
        (mods / "renamed.jar").write_bytes(motion.read_bytes())
    elif failure == "api-duplicate":
        (mods / "second.jar").write_bytes(api.read_bytes())
    elif failure == "missing":
        api.unlink()
    elif failure == "api-game":
        api.write_bytes(make_jar("fabric-api", "0.116.6+1.21.3"))
    elif failure == "api-version":
        api.write_bytes(make_jar("fabric-api", "0.116.5+1.21.1"))
    elif failure == "jar-id":
        motion.write_bytes(make_jar("other"))
    elif failure == "wrong-extension":
        motion.rename(mods / "CAPS.JAR")
    elif failure == "bad-json":
        with ZipFile(motion, "w") as z:
            z.writestr(
                "fabric.mod.json", '{"id":"shiro_motion","id":"fake","version":"1"}'
            )
    elif failure == "not-zip":
        api.write_bytes(b"damaged")
    elif failure == "oversized":
        with api.open("wb") as f:
            f.truncate(16 * verify.MIB + 1)
    else:
        with ZipFile(api if failure == "api-hash" else motion, "a") as z:
            z.writestr("fake", "incompatible")
    assert verify.inspect(mods, profile, java)[0] == 2


@pytest.mark.parametrize(
    ("change", "replacement"),
    [
        ("1.21.1", "1.21.5"),
        ("0.16.14", "0.16.13"),
        ("intermediary:1.21.1", "intermediary:1.21.5"),
        ("KnotClient", "other"),
        ("fabric-loader", "forge"),
    ],
)
def test_reject_wrong_profile(instance, change, replacement):
    mods, profile, java = instance
    profile.write_text(profile.read_text().replace(change, replacement))
    assert verify.inspect(mods, profile, java)[0] == 2


def test_extra_mod_unverified_or_old_java_and_loader(instance):
    mods, profile, java = instance
    (mods / "extra.jar").write_bytes(make_jar("other"))
    assert verify.inspect(mods, profile, java)[0] == 1
    (mods / "extra.jar").unlink()
    (mods / "api.jar").write_bytes(make_jar("fabric-api", "0.116.9+1.21.1"))
    assert verify.inspect(mods, profile, java)[0] == 1
    (java / "release").write_bytes(b'JAVA_VERSION="17.0.4"\n')
    assert verify.inspect(mods, profile, java)[0] == 2


def test_reject_external_links_and_duplicate_manifest(instance, tmp_path):
    mods, profile, java = instance
    with (
        ZipFile(mods / "api.jar", "a") as z,
        pytest.warns(UserWarning, match="Duplicate"),
    ):
        z.writestr("fabric.mod.json", b"{}")
    assert verify.inspect(mods, profile, java)[0] == 2
    candidate = tmp_path / "external.jar"
    candidate.write_bytes(make_jar("fabric-api", "0.116.6+1.21.1"))
    (mods / "api.jar").unlink()
    try:
        (mods / "api.jar").symlink_to(candidate)
    except OSError:
        pytest.skip("links unavailable on this host")
    assert verify.inspect(mods, profile, java)[0] == 2


def test_only_the_tested_jar_is_distributed(tmp_path, monkeypatch):
    root = tmp_path / "release"
    dest = root / "build"
    dest.mkdir(parents=True)
    mod = make_jar()
    (dest / bundle.NAME).write_bytes(mod)
    (dest / "unrelated.jar").write_bytes(b"no")
    with pytest.raises(ValueError, match="tested"):
        bundle.package(tmp_path / "untrusted.zip", root)
    (root / "check").mkdir()
    for item in bundle.FILES:
        (root / "check" / item).write_bytes((bundle.ROOT / "check" / item).read_bytes())
    monkeypatch.setattr(bundle, "TIMING", hashlib.sha256(mod).hexdigest())
    output = tmp_path / "Shiro-Motion.zip"
    x = bundle.package(output, root)
    assert x == bundle.package(tmp_path / "again.zip", root)
    with pytest.raises(FileExistsError):
        bundle.package(output, root)
    with ZipFile(output) as z:
        assert set(z.namelist()) == {
            "Shiro-Motion/" + n for n in (*bundle.FILES, bundle.NAME, "SHA256SUMS")
        }
        assert b"\r\n" in z.read("Shiro-Motion/ShiroMotionCheck.cmd")
        assert b"-I -S -B" in z.read("Shiro-Motion/ShiroMotionCheck.cmd")
        assert z.read("Shiro-Motion/START.txt").decode("utf-8-sig").startswith("Ши")
