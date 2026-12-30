"""Build an isolated Java 21 Drift variant, changing CPU kernels only."""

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

PACKED = motion.ROOT / "packed/Packed.java"
CONTROLLER = motion.SRC / "Controller.java"
REPO = motion.ROOT.parents[1]
JAR = "shiro-motion-1.21.1-packed.jar"
PREFIX = motion.PACKAGE_PATH + "/"
OLD = {
    "Controller",
    "Controller$Decision",
    "Controller$Lesson",
    "Controller$Timing",
    "Drift",
}
REPLACE = {"Controller", "Controller$Timing", "Drift"}
KERNEL = PREFIX + "Packed.class"

MATRICES = (
    ("ew", "D*e", "e", "D"),
    ("iw", "3*h*e", "3*h", "e"),
    ("hw", "3*h*h", "3*h", "h"),
    ("pw", "h*AUX", "AUX", "h"),
    ("mw", "intermediate.length*OUT", "OUT", "intermediate.length"),
    ("aw", "N_IN*N_H", "N_H", "N_IN"),
    ("bw", "N_H*N_H", "N_H", "N_H"),
    ("cw", "N_H*N_OUT", "N_OUT", "N_H"),
)

# Allow Drift to copy exactly the 35 required values without returning a
# reference to live mutable model storage. Debug accessors still return copies.
COPY = """
    void copyDrift(float[] history, int current) {
        System.arraycopy(logits,0,history,0,7);
        System.arraycopy(logits,24,history,7,15);
        System.arraycopy(prediction,0,history,22,7);
        System.arraycopy(prediction,9,history,current+6,2);
        System.arraycopy(feature,240,history,current+8,4);
    }

"""


def pinned(path, digest):
    result = path.read_text("utf8")
    if fresh.sha(result.encode()) != digest:
        raise ValueError(f"Recheck {path.name} before replacing kernels")
    return result


def splice(text, left, right, replacement):
    if text.count(left) != 1 or text.count(right) != 1:
        raise ValueError("Unexpected code in frozen model")
    a = text.index(left)
    b = text.index(right, a + len(left))
    return text[:a] + replacement + text[b:]


def sources(root):
    source = pinned(
        CONTROLLER,
        "f817db4efaced097d68e28b4c62f0df19ee77bc2a5ec3c30bbd647e3b30b8e90",
    )
    old = pinned(
        drift.SOURCE,
        "1ca4c0a1c382fac5a9a06eeafcb1222f175fe790b0fb786e7ea38fadbbf82ecd",
    )
    for key, size, rows, cols in MATRICES:
        fragment = f"{key}=values(in,{size})"
        if source.count(fragment) != 1:
            raise ValueError(f"Missing weight matrix {key}")
        source = source.replace(
            fragment, f"{key}=Packed.pack(values(in,{size}),{rows},{cols})"
        )
    source = splice(
        source,
        "    private static int sad(",
        "    private static float offset(",
        """    private static int sad(byte[] a,byte[] b,int p,int q) {
        return Packed.sad(a,b,p,q,W);
    }
""",
    )
    source = splice(
        source,
        "    private static void linear(",
        "    private static float sigmoid(",
        """    private static void linear(float[] in,float[] out,float[] weights,float[] bias) {
        Packed.linear(in,out,weights,bias);
    }
"""
        + COPY,
    )
    old = splice(
        old,
        "        var logits=model.scores();",
        "        history[29]=proposal.forward()",
        "        model.copyDrift(history,CURRENT);\n",
    )
    old = splice(
        old,
        "        System.arraycopy(plan,9,history,CURRENT+6,2);",
        "        for (int i=0; i<4; i++) history[CURRENT+12+i]",
        "",
    )
    controller = root / "Controller.java"
    correction = root / "Drift.java"
    controller.write_text(source, encoding="utf8", newline="\n")
    correction.write_text(old, encoding="utf8", newline="\n")
    return [controller, correction, PACKED]


def archive(base, classes):
    v3.verified()
    if fresh.sha(base.read_bytes()) != v3.KNOWN:
        raise ValueError("Expected the tested Drift v3 JAR")
    with ZipFile(base) as jar:
        data = {key: jar.read(key) for key in jar.namelist()}
    meta = metadata(base.read_bytes())
    meta.update(name="Shiro Motion · Packed (test)", version="0.2.1-packed.1")
    data["fabric.mod.json"] = (
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    ).encode()
    for name in sorted(OLD):
        member = PREFIX + name + ".class"
        value = (classes / member).read_bytes()
        if member not in data or (name not in REPLACE and data[member] != value):
            raise ValueError(f"Unexpected class {name}")
        data[member] = value
    if KERNEL in data:
        raise ValueError("Unexpected compiled Packed class")
    data[KERNEL] = (classes / KERNEL).read_bytes()
    result = fresh.write_zip(data, jar=True)
    if metadata(result) != meta:
        raise ValueError("JAR metadata mismatch")
    return result


def compile_at(root, sdk, fetch=False, egl=False, scenarios=()):
    base, cp = drift.compile_at(root, sdk, fetch, egl)
    classes = cp[2]
    inputs = [*sources(root), REPO / "bench/PackedCheck.java", *scenarios]
    minecraft.compile_sources(inputs, classes, cp)
    target = root / JAR
    target.write_bytes(archive(base, classes))
    for name in OLD | {"Packed"}:
        (classes / PREFIX / (name + ".class")).unlink()
    # Each test process gets a single JAR and no shadow classes.
    return [base, *cp[2:]], [target, *cp[2:]]


def verify(root, cp, egl):
    for test in ("PackedCheck", "Replay", "Bridge"):
        fresh.invoke(root, cp, test)
    if egl:
        fresh.invoke(root, cp, "DriftPixels", egl=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-dir", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--gl", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output path")
    with TemporaryDirectory() as d:
        root = Path(d)
        _, cp = compile_at(root, args.sdk_dir, args.fetch_sdk, args.gl)
        verify(root, cp, args.gl)
        raw = cp[0].read_bytes()
    with args.output.open("xb") as f:
        f.write(raw)
    print(args.output, fresh.sha(raw))


if __name__ == "__main__":
    main()
