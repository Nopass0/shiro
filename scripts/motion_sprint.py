"""Assemble a test-only Drift variant with a one-demonstration sprint filter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import minecraft, motion
from scripts import motion_drift as drift
from scripts import motion_drift_zip as v3
from scripts import motion_fresh as fresh

ROOT = motion.ROOT
SOURCE = ROOT / "sprint/SprintGate.java"
CONTROLLER = motion.SRC / "Controller.java"
DEV = ROOT.parents[1] / "reports/motion-sprint-dev.json"
JAR = "shiro-motion-1.21.1-sprint.jar"
ENTRY = motion.PACKAGE + ".SprintMotion"
PREFIX = motion.PACKAGE_PATH + "/"
LESSON = PREFIX + "Controller$Lesson.class"
EXTRA = {
    PREFIX + name + ".class"
    for name in (
        "SprintGate",
        "SprintGate$History",
        "SprintMotion",
        "SprintMotion$Capture",
    )
}


def bind(text, edits):
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError("Review the source change")
        text = text.replace(before, after)
    return text


def sources(root):
    """Generate one observer on a validated lesson. Base classes remain pinned."""
    before = CONTROLLER.read_text("utf-8")
    if (
        fresh.sha(before.encode())
        != "f817db4efaced097d68e28b4c62f0df19ee77bc2a5ec3c30bbd647e3b30b8e90"
    ):
        raise ValueError("Review the controller")
    controller = bind(
        before,
        (
            (
                "private boolean joint;",
                "private boolean joint;\n        final SprintGate.History gait=new SprintGate.History();",
            ),
            (
                "if (++frames==1) return;",
                "gait.observe(keys,sigmoid(raw[5]),frames==0);\n            if (++frames==1) return;",
            ),
            (
                "Arrays.fill(residual,0f);",
                "gait.clear();\n            Arrays.fill(residual,0f);",
            ),
        ),
    )
    target = root / "Controller.java"
    target.write_text(controller, "utf-8")
    old = drift.adapter(root).read_text("utf8")
    new = bind(
        old,
        (
            (
                "private Drift drift;",
                "private Drift drift;\n        private final SprintGate pace=new SprintGate();",
            ),
            (
                "return drift.fresh(model, model.tick(rgb));",
                "return pace.screen(model, drift.fresh(model, model.tick(rgb)));",
            ),
            ("model.useLesson(demo);", "model.useLesson(demo); pace.arm(demo);"),
            (
                "if (drift != null) drift.clear();",
                "if (drift != null) drift.clear();\n            pace.clear();",
            ),
            (
                "if (drift != null && !drift.cleared()) return false;",
                "if (!pace.cleared() || (drift != null && !drift.cleared())) return false;",
            ),
        ),
    )
    bridge = root / "SprintMotion.java"
    bridge.write_text(new.replace("DriftMotion", "SprintMotion"), "utf8")
    report = DEV.read_text("utf-8")
    if (
        fresh.sha(report.encode())
        != "949933fee6eb08c66d5c7800e8416caae4df9ed0aa692bfb93aef4169f7f5135"
    ):
        raise ValueError("Changed calibration")
    code = SOURCE.read_text("utf8")
    for name, value in zip(
        ("BASE", "FORWARD", "RELAX"), json.loads(report)["compiled"], strict=True
    ):
        if f"float {name}={value}f;" not in code:
            raise ValueError("Parameter mismatch")
    return [target, bridge, SOURCE]


def archive(base, classes):
    v3.verified()
    if fresh.sha(base.read_bytes()) != v3.KNOWN:
        raise ValueError("Expected pinned Drift")
    with ZipFile(base) as jar:
        data = {key: jar.read(key) for key in jar.namelist()}
    meta = metadata(base.read_bytes())
    meta.update(
        name="Shiro Motion · Sprint (test)",
        version="0.2.1-sprint.1",
        entrypoints={"client": [ENTRY]},
        description="Local eight-second lesson. May suppress sprint, never add it. No network play.",
    )
    data["fabric.mod.json"] = (
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for rel in EXTRA:
        if rel in data:
            raise ValueError("duplicate class")
        data[rel] = (classes / rel).read_bytes()
    if LESSON not in data:
        raise ValueError("missing lesson")
    data[LESSON] = (classes / LESSON).read_bytes()
    out = fresh.write_zip(data, jar=True)
    if metadata(out) != meta:
        raise ValueError("Metadata")
    return out


def compile_at(root, sdk, fetch=False, egl=False, scenarios=()):
    base, cp = drift.compile_at(root, sdk, fetch, egl)
    classes = cp[2]
    paths = sources(root)
    if egl:
        before = (root / "DriftPixels.java").read_text("utf8")
        probe = root / "SprintPixels.java"
        probe.write_text(before.replace("Drift", "Sprint"), "utf8")
        paths.extend([probe, Path("bench/SprintTest.java"), *scenarios])
    elif scenarios:
        raise ValueError("Expected EGL")
    minecraft.compile_sources(paths, classes, cp)
    target = root / JAR
    target.write_bytes(archive(base, classes))
    for key in EXTRA:
        (classes / key).unlink()
    for path in (classes / motion.PACKAGE_PATH).glob("Controller*.class"):
        path.unlink()
    return target, [target, classes, *cp[3:]]


def verify(root, cp, egl):
    for name in ("Replay", "Bridge"):
        fresh.invoke(root, cp, name)
    if egl:
        for name in ("SprintPixels", "SprintTest"):
            fresh.invoke(root, cp, name, egl=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--gl", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output")
    with TemporaryDirectory() as d:
        root = Path(d)
        jar, cp = compile_at(root, args.sdk_dir, args.fetch_sdk, args.gl)
        verify(root, cp, args.gl)
        raw = jar.read_bytes()
    with args.output.open("xb") as f:
        f.write(raw)
    print(args.output, fresh.sha(raw))


if __name__ == "__main__":
    main()
