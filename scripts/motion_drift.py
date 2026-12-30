"""Assemble an opt-in, isolated camera-calibration candidate. No installation."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import minecraft, motion
from scripts import motion_fresh as fresh
from scripts import motion_pulse as previous

ROOT = motion.ROOT
SOURCE = ROOT / "drift/Drift.java"
WEIGHTS = ROOT.parents[1] / "models/motion/drift.bin"
REPORT = ROOT.parents[1] / "reports/motion-drift-dev.json"
FRESH_SOURCE = "c039a3b1878cb22f69daf42b9a93f732f260176e077944bc2cab7d3289ecf5f7"
JAR = "shiro-motion-1.21.1-drift.jar"
ENTRY = motion.PACKAGE + ".DriftMotion"
EXTRA = {
    motion.PACKAGE_PATH + "/" + name + ".class"
    for name in ("Drift", "DriftMotion", "DriftMotion$Capture")
}


def adapter(root):
    # Keep every gate unchanged, including the one-use lesson and expiry
    # on the fourth repeated image. A demonstration bypasses the correction.
    code = fresh.SOURCE.read_text("utf-8")
    if fresh.sha(code.encode()) != FRESH_SOURCE:
        raise ValueError("Review the Fresh capture code")
    for before, after in (
        (
            "private Controller model;",
            "private Controller model;\n        private Drift drift;",
        ),
        (
            "model = Controller.load();",
            "model = Controller.load(); drift = Drift.load();",
        ),
        (
            "                    return RELEASE;",
            "                    drift.repeat();\n                    return RELEASE;",
        ),
        (
            "                return model.tick(rgb);",
            "                return drift.fresh(model, model.tick(rgb));",
        ),
        (
            "            if (model != null) model.reset();",
            "            if (model != null) model.reset();\n            if (drift != null) drift.clear();",
        ),
        (
            "boolean cleared() {",
            "boolean cleared() {\n            if (drift != null && !drift.cleared()) return false;",
        ),
    ):
        if code.count(before) != 1:
            raise ValueError("Fresh signature")
        code = code.replace(before, after)
    target = root / "DriftMotion.java"
    target.write_text(code.replace("FreshMotion", "DriftMotion"), "utf8")
    return target


def archive(classes):
    raw = fresh.BASE.read_bytes()
    model = WEIGHTS.read_bytes()
    info = json.loads(REPORT.read_bytes())
    if (
        fresh.sha(raw) != fresh.TIMING
        or fresh.sha(model) != info["weights"]
        or not info["jvm_compatible"]
        or len(model) != 16108
        or model[:4] != b"SHD1"
    ):
        raise ValueError("Unexpected controller or weights")
    with ZipFile(io.BytesIO(raw)) as z:
        data = {name: z.read(name) for name in z.namelist()}
    meta = metadata(raw)
    meta.update(
        name="Shiro Motion · Drift (test)",
        version="0.2.1-drift.1",
        entrypoints={"client": [ENTRY]},
        description="Local movement trial. Bounded two-axis camera correction. No network play.",
    )
    data["fabric.mod.json"] = (
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for name in EXTRA:
        if name in data:
            raise ValueError("Duplicate class")
        data[name] = (classes / name).read_bytes()
    data["shiro/drift.bin"] = model
    out = fresh.write_zip(data, jar=True)
    if metadata(out) != meta:
        raise ValueError("Wrong entry point")
    return out


def compile_at(root, sdk, fetch=False, egl=False, scenarios=()):
    base, cp = fresh.compile_at(root, sdk, fetch, egl)
    if fresh.sha(base.read_bytes()) != previous.FRESH:
        raise ValueError("Fresh artifact changed")
    paths = [SOURCE, adapter(root)]
    if egl:
        src = (motion.TESTS / "FreshPixels.java").read_text("utf-8")
        if fresh.sha(src.encode()) != previous.TEST_HASH:
            raise ValueError("Review the Fresh test suite")
        probe = root / "DriftPixels.java"
        probe.write_text(src.replace("Fresh", "Drift"), encoding="utf-8")
        paths.extend([probe, *scenarios])
    elif scenarios:
        raise ValueError("Scenario needs EGL")
    classes = cp[1]
    minecraft.compile_sources(paths, classes, cp)
    target = root / JAR
    target.write_bytes(archive(classes))
    for name in EXTRA:
        (classes / name).unlink()
    return target, [target, *cp]


def verify(root, cp, egl):
    # Verify without either earlier mod available.
    standalone = [cp[0], *cp[2:]]
    for task in ("Replay", "Bridge"):
        fresh.invoke(root, standalone, task)
    if egl:
        fresh.invoke(root, standalone, "DriftPixels", egl=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--gl", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh path")
    with TemporaryDirectory() as work:
        root = Path(work)
        jar, cp = compile_at(root, args.sdk_dir, args.fetch_sdk, args.gl)
        verify(root, cp, args.gl)
        data = jar.read_bytes()
    with args.output.open("xb") as f:
        f.write(data)
    print(args.output, fresh.sha(data))


if __name__ == "__main__":
    main()
