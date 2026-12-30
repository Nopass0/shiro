"""Assemble an isolated, opt-in variant on the pinned Timing release. Never install."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from integrations.motion.check.ShiroMotionCheck import TIMING, metadata
from scripts import minecraft as fabric
from scripts import motion
from scripts.motion_check_zip import NAME

ROOT = motion.ROOT
SOURCE = ROOT / "fresh" / "FreshMotion.java"
BASE = ROOT / "build" / NAME
JAR = "shiro-motion-1.21.1-fresh.jar"
ENTRY = motion.PACKAGE + ".FreshMotion"
EXTRA = {
    motion.PACKAGE_PATH + "/FreshMotion" + suffix + ".class"
    for suffix in ("", "$Capture")
}
TESTS = ("Replay", "Bridge", "Offscreen", "FreshPixels")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_zip(contents, prefix="", jar=False):
    out = io.BytesIO()
    with ZipFile(out, "w") as z:
        for name, data in sorted(contents.items()):
            info = ZipInfo(prefix + name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3 if jar else 0
            info.external_attr = 0o100644 << 16 if jar else 32
            z.writestr(info, data, compress_type=ZIP_DEFLATED if jar else ZIP_STORED)
    blob = out.getvalue()
    with ZipFile(io.BytesIO(blob)) as z:
        if z.testzip() or sorted(z.namelist()) != sorted(prefix + k for k in contents):
            raise ValueError("bad inventory")
        if any(z.read(prefix + k) != v for k, v in contents.items()):
            raise ValueError("corrupted file")
    return blob


def jar_bytes(path, classes):
    base = path.read_bytes()
    if sha(base) != TIMING:
        raise ValueError("Build the pinned Timing JAR first")
    with ZipFile(io.BytesIO(base)) as z:
        contents = {name: z.read(name) for name in z.namelist()}
    meta = metadata(base)
    if meta["id"] != "shiro_motion" or meta["entrypoints"] != {
        "client": [motion.PACKAGE + ".ShiroMotion"]
    }:
        raise ValueError("entry point")
    meta.update(
        {
            "name": "Shiro Motion · Fresh (test)",
            "version": "0.2.1-fresh.1",
            "entrypoints": {"client": [ENTRY]},
            "description": "Opt-in local movement trial. Exact repeated RGB releases all motion. No network play.",
        }
    )
    contents["fabric.mod.json"] = (
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for rel in EXTRA:
        if rel in contents:
            raise ValueError("Unexpected duplicate class")
        contents[rel] = (classes / rel).read_bytes()
    result = write_zip(contents, jar=True)
    if metadata(result) != meta:
        raise ValueError("metadata roundtrip")
    return result


def compile_at(root, sdk, fetch, egl, scenario=None):
    """Compile against checked signatures. Runtime sources are separate from test doubles."""
    if sha(BASE.read_bytes()) != TIMING:
        raise ValueError("Expected original Timing JAR")
    classes = root / "classes"
    classes.mkdir()
    *deps, yarn = fabric.sdk_files(sdk, fetch)
    deps.extend(motion.lwjgl(sdk, fetch, egl))
    tests = TESTS if egl else TESTS[:2]
    paths = [
        SOURCE,
        *motion.headers(yarn, root / "headers"),
        *(motion.TESTS / (t + ".java") for t in tests),
    ]
    if scenario is not None:
        if not egl:
            raise ValueError("scenario needs EGL")
        paths.append(scenario)
    fabric.compile_sources(paths, classes, [BASE, *deps])
    jar = root / JAR
    jar.write_bytes(jar_bytes(BASE, classes))
    # Remove the unpackaged copy so the JVM cannot accidentally use it in tests.
    for rel in EXTRA:
        (classes / rel).unlink()
    return jar, [jar, classes, *deps]


def java_command(root, cp, cls, *args, egl=False):
    env = os.environ.copy()
    if egl:
        for key in ("DISPLAY", "WAYLAND_DISPLAY"):
            env.pop(key, None)
        env.update(
            EGL_PLATFORM="surfaceless",
            LIBGL_ALWAYS_SOFTWARE="1",
            LP_NUM_THREADS="1",
            MESA_SHADER_CACHE_DISABLE="true",
        )
    cmd = fabric.java_cmd() + [
        "-Xverify:all",
        "-XX:-UseSuperWord",
        "-XX:UseAVX=0",
        f"-Djava.io.tmpdir={root}",
        f"-Dorg.lwjgl.system.SharedLibraryExtractPath={root / 'natives'}",
        "-cp",
        os.pathsep.join(map(str, cp)),
        motion.PACKAGE + "." + cls,
        *map(str, args),
    ]
    return cmd, env


def invoke(root, cp, cls, *args, egl=False):
    cmd, env = java_command(root, cp, cls, *args, egl=egl)
    subprocess.run(cmd, check=True, env=env)


def build(root, sdk, fetch, egl):
    jar, cp = compile_at(root, sdk, fetch, egl)
    for name in ("Replay", "Bridge"):
        invoke(root, cp, name)
    if egl:
        invoke(root, cp, "FreshPixels", egl=True)
    return jar.read_bytes()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument(
        "--gl", action="store_true", help="Run Mesa and LWJGL checks on headless Linux"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("use a fresh path")
    with tempfile.TemporaryDirectory() as root:
        jar = build(Path(root), a.sdk_dir, a.fetch_sdk, a.gl)
    with a.output.open("xb") as stream:
        stream.write(jar)
    print(a.output, sha(jar))


if __name__ == "__main__":
    main()
