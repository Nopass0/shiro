"""Construct a standalone experimental Impulse JAR without touching a game profile."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import minecraft
from scripts import motion_pulse as prior

fresh = prior.fresh
ROOT = prior.ROOT
JAVA = ROOT / "impulse" / "Impulse.java"
WEIGHTS = ROOT.parents[1] / "models/motion/impulse.bin"
REPORT = ROOT.parents[1] / "reports/motion-impulse-dev.json"
PULSE = "6f40ac7d768f920221f089be56a867cf46f64c976d3850beb68b69af71d0b724"
INPUTS = [
    "1966af1b17ece048c07dc3ec08a13fbd2b00b4f15a8695ef0e593e72aa758082",
    "19c029a49eed19e60f5de40084087fb492ea2ad41326b2a223769d76cfc81536",
]
ENTRY = prior.motion.PACKAGE + ".ImpulseMotion"
EXTRA = {
    prior.motion.PACKAGE_PATH + "/" + cls + ".class"
    for cls in ("Impulse", "ImpulsePulse", "ImpulseMotion", "ImpulseMotion$Capture")
}
JAR = "shiro-motion-1.21.1-impulse.jar"


def patch(source, marker, replacement):
    if source.count(marker) != 1:
        raise ValueError("Review the frozen adapter")
    return source.replace(marker, replacement)


def specialize(root):
    # Preserve the already benchmarked Pulse sources. Reuse their exact filters,
    # controller hooks and cleanup, injecting just the extra jump veto.
    source, capture = (p.read_text("utf-8") for p in prior.SOURCES)
    if [fresh.sha(s.encode()) for s in (source, capture)] != INPUTS:
        raise ValueError("Pulse source changed")
    edits = (
        (
            "final class Pulse {",
            "final class Pulse {\n    private final Impulse veto = Impulse.load();",
        ),
        (
            "private void record(int observed) {",
            "private void record(int observed) {\n        veto.record();",
        ),
        (
            "if (walk == d.forward() && leap == d.jump()) return d;",
            "if (leap) leap = veto.keep(history, p, walk);\n        if (walk == d.forward() && leap == d.jump()) return d;",
        ),
        ("void clear() {", "void clear() {\n        veto.clear();"),
        (
            "boolean cleared() {",
            "boolean cleared() {\n        if (!veto.cleared()) return false;",
        ),
    )
    for old, new in edits:
        source = patch(source, old, new)
    # Resource names in lower case stay intact. Renaming the Java classes lets
    # the replay invoke pristine Pulse and this variant in the same VM.
    source = source.replace("Pulse", "ImpulsePulse")
    capture = capture.replace("Pulse", "ImpulsePulse").replace(
        "ImpulsePulseMotion", "ImpulseMotion"
    )
    paths = []
    for name, code in (("ImpulsePulse", source), ("ImpulseMotion", capture)):
        p = root / (name + ".java")
        p.write_text(code, encoding="utf-8")
        paths.append(p)
    return [JAVA, *paths]


def archive(classes):
    # The executable is separate. Its dependencies exclude historical Pulse
    # classes and all test doubles. The first controller is still pinned Timing.
    base = fresh.BASE.read_bytes()
    cfg = json.loads(REPORT.read_bytes())
    if (
        fresh.sha(base) != fresh.TIMING
        or fresh.sha(WEIGHTS.read_bytes()) != cfg["sha256"]
        or fresh.sha(prior.WEIGHTS.read_bytes()) != cfg["pulse"]
    ):
        raise ValueError("Unexpected model or original artifact")
    with ZipFile(io.BytesIO(base)) as z:
        files = {path: z.read(path) for path in z.namelist()}
    info = metadata(base)
    info.update(
        name="Shiro Motion · Impulse (research)",
        version="0.2.1-impulse.1",
        entrypoints={"client": [ENTRY]},
        description="Isolated movement trial. Optionally suppress weak sparse jump requests. No network play.",
    )
    files["fabric.mod.json"] = (
        json.dumps(info, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for name in EXTRA:
        if name in files:
            raise ValueError("Duplicate class")
        files[name] = (classes / name).read_bytes()
    files["shiro/pulse.bin"] = prior.WEIGHTS.read_bytes()
    files["shiro/impulse.bin"] = WEIGHTS.read_bytes()
    raw = fresh.write_zip(files, jar=True)
    if metadata(raw) != info:
        raise ValueError("Metadata mismatch")
    return raw


def compile_at(root, sdk, fetch=False, egl=False, scenarios=()):
    pulse, cp = prior.compile_at(root, sdk, fetch, egl)
    if fresh.sha(pulse.read_bytes()) != PULSE:
        raise ValueError("Pulse artifact changed")
    classes = cp[2]
    paths = specialize(root)
    if egl:
        pixel = root / "ImpulsePixels.java"
        code = (root / "PulsePixels.java").read_text("utf-8")
        code = code.replace("Pulse", "Impulse")
        pixel.write_text(code, encoding="utf-8")
        paths.extend([pixel, *scenarios])
    elif scenarios:
        raise ValueError("Use GL for the paired replay")
    minecraft.compile_sources(paths, classes, cp)
    jar = root / JAR
    jar.write_bytes(archive(classes))
    for name in EXTRA:
        (classes / name).unlink()
    return jar, [jar, *cp]


def verify(root, cp, egl):
    standalone = [cp[0], *cp[3:]]
    for task in ("Replay", "Bridge"):
        fresh.invoke(root, standalone, task)
    if egl:
        fresh.invoke(root, standalone, "ImpulsePixels", egl=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--gl", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("Choose a new output path outside any profile")
    with TemporaryDirectory() as d:
        work = Path(d)
        jar, cp = compile_at(work, opts.sdk_dir, opts.fetch_sdk, opts.gl)
        verify(work, cp, opts.gl)
        raw = jar.read_bytes()
    with opts.output.open("xb") as out:
        out.write(raw)
    print(opts.output, fresh.sha(raw))
