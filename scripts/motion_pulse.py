"""Build an isolated opt-in Pulse candidate. Never install or launch a game."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import minecraft as fabric
from scripts import motion
from scripts import motion_fresh as fresh

ROOT = motion.ROOT
WEIGHTS = ROOT.parents[1] / "models" / "motion" / "pulse.bin"
FRESH = "e50a3322f4b535987f3bb0d57a48d7acecf0aaa2b035bcf83e165fa705af7261"
TEST_HASH = "b72351afd84130b5150746fc21d340a82adc7952301e1d316be16091c49b02fa"
JAR = "shiro-motion-1.21.1-pulse.jar"
ENTRY = motion.PACKAGE + ".PulseMotion"
EXTRA = {
    motion.PACKAGE_PATH + "/" + cls + ".class"
    for cls in ("Pulse", "PulseMotion", "PulseMotion$Capture")
}
SOURCES = [ROOT / "pulse" / file for file in ("Pulse.java", "PulseMotion.java")]


def jar_bytes(classes):
    base = fresh.BASE.read_bytes()
    if fresh.sha(base) != fresh.TIMING:
        raise ValueError("build pinned Timing JAR first")
    with ZipFile(io.BytesIO(base)) as z:
        contents = {name: z.read(name) for name in z.namelist()}
    meta = metadata(base)
    meta.update(
        name="Shiro Motion · Pulse (test)",
        version="0.2.1-pulse.1",
        entrypoints={"client": [ENTRY]},
        description="Local movement trial. Correct W and jump on fresh images at low refresh rates. No network play.",
    )
    contents["fabric.mod.json"] = (
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for rel in EXTRA:
        if rel in contents:
            raise ValueError("duplicate class")
        contents[rel] = (classes / rel).read_bytes()
    contents["shiro/pulse.bin"] = WEIGHTS.read_bytes()
    result = fresh.write_zip(contents, jar=True)
    if metadata(result) != meta:
        raise ValueError("entry point")
    return result


def compile_at(root, sdk, fetch=False, egl=False, scenarios=()):
    """Link against the exact Fresh and Timing builds. No game classes in the JAR."""
    frozen, cp = fresh.compile_at(root, sdk, fetch, egl)
    if fresh.sha(frozen.read_bytes()) != FRESH:
        raise ValueError("Fresh JAR changed")
    classes = cp[1]
    paths = SOURCES.copy()
    if egl:
        # Exercise both variants against identical frame failures and input tests.
        source = (motion.TESTS / "FreshPixels.java").read_text("utf-8")
        if fresh.sha(source.encode()) != TEST_HASH:
            raise ValueError("review updated Fresh tests first")
        same = root / "PulsePixels.java"
        same.write_text(
            source.replace("FreshMotion", "PulseMotion")
            .replace("FreshPixels", "PulsePixels")
            .replace("Fresh pixels", "Pulse pixels")
            .replace(
                "!g.worker.learned(),",
                "!g.worker.learned() && g.capture.personalized(),",
            )
            .replace(
                "!worker.active() && !worker.watching()",
                "!capture.personalized() && !worker.active() && !worker.watching()",
            ),
            "utf-8",
        )
        paths.extend([same, *scenarios])
    elif scenarios:
        raise ValueError("replay requires GL")
    fabric.compile_sources(paths, classes, cp)
    jar = root / JAR
    jar.write_bytes(jar_bytes(classes))
    for name in EXTRA:
        (classes / name).unlink()
    return jar, [jar, *cp]


def verify(root, cp, egl):
    # Smoke tests must work without Fresh in the target profile.
    only = [cp[0], *cp[2:]]
    for name in ("Replay", "Bridge"):
        fresh.invoke(root, only, name)
    if egl:
        fresh.invoke(root, only, "PulsePixels", egl=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--gl", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh path")
    with TemporaryDirectory() as temp:
        root = Path(temp)
        jar, cp = compile_at(root, a.sdk_dir, a.fetch_sdk, a.gl)
        verify(root, cp, a.gl)
        data = jar.read_bytes()
    with a.output.open("xb") as out:
        out.write(data)
    print(a.output, fresh.sha(data))


if __name__ == "__main__":
    main()
