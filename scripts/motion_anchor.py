"""Build the read-only Fabric exercise from four classes, without motion control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from integrations.motion.check.ShiroMotionCheck import metadata
from scripts import minecraft, motion
from scripts import motion_fresh as fresh
from scripts.motion_fresh import sha, write_zip

SRC = motion.ROOT / "anchor"
REPO = motion.ROOT.parents[1]
BLOB = REPO / "models/motion/anchor.bin"
JAR = "shiro-motion-1.21.1-bookmark.jar"
MAIN = motion.PACKAGE + ".BookmarkMod"
BASE = motion.SRC / "GamePixels.java"
PIXELS = "2268d7a5ef1cdfa61a05ab77c468143bc131cd8367e3cecdbca77505d57dd5cb"
CLASSES = (
    "Anchor",
    "GamePixels",
    "Bookmark",
    "Bookmark$State",
    "BookmarkMod",
    "BookmarkMod$Capture",
    "BookmarkMod$Source",
    "BookmarkMod$1",
)
BLOCKED = (
    "method_23481",
    "method_36457",
    "method_36456",
    "org/lwjgl/glfw",
    "Controller",
    "TickKeys",
    "Trial",
    "ShiroMotion",
    "java/net/",
    "java/nio/file/",
    "ProcessBuilder",
)


def metadata_bytes(v):
    return (json.dumps(v, ensure_ascii=False, indent=2) + "\n").encode("utf8")


def unchanged_pixels(folder):
    raw = BASE.read_text("utf8")
    if sha(raw.encode()) != PIXELS:
        raise ValueError("Review the GL source before updating")
    text = raw.replace("Controller.WIDTH", "Anchor.W").replace(
        "Controller.HEIGHT", "Anchor.H"
    )
    target = folder / "GamePixels.java"
    target.write_text(text, encoding="utf8", newline="\n")
    return target


def build(classes):
    meta = json.loads((motion.RES / "fabric.mod.json").read_bytes())
    meta.update(
        name="Shiro · Camera bookmark",
        version="0.3.0-bookmark.1",
        description="Read-only visual hint in a private creative world. No movement controls.",
        entrypoints={"client": [MAIN]},
    )
    files = {
        "fabric.mod.json": metadata_bytes(meta),
        "shiro/anchor.bin": BLOB.read_bytes(),
    }
    for key, action, group in [
        ("ru_ru", "Поставить или снять метку на 4 секунды", "Ши́ро · Метка"),
        ("en_us", "Mark or clear a view for four seconds", "Shiro · Camera bookmark"),
    ]:
        files[f"assets/shiro_motion/lang/{key}.json"] = metadata_bytes(
            {"key.shiro_motion.bookmark": action, "category.shiro_motion": group}
        )
    for name in CLASSES:
        rel = motion.PACKAGE_PATH + "/" + name + ".class"
        code = (classes / rel).read_bytes()
        if any(fragment.encode() in code for fragment in BLOCKED):
            raise ValueError("Unexpected capability in " + name)
        files[rel] = code
    blob = write_zip(files, jar=True)
    if metadata(blob) != meta:
        raise ValueError("Invalid bookmark")
    return blob


def compile_at(work, sdk, fetch=False, gl=False):
    *deps, yarn = minecraft.sdk_files(sdk, fetch)
    deps.extend(motion.lwjgl(sdk, fetch, gl))
    classes = work / "classes"
    classes.mkdir()
    headers = motion.headers(yarn, work / "headers")
    source = [SRC / f"{s}.java" for s in ["Anchor", "Bookmark", "BookmarkMod"]]
    source.append(unchanged_pixels(work))
    # Production compile has no controller, actuator, firmware, Swing or VPT.
    minecraft.compile_sources([*headers, *source], classes, deps)
    inventory = {p.stem for p in (classes / motion.PACKAGE_PATH).glob("*.class")}
    if inventory != set(CLASSES):
        raise ValueError("Review new class inventory", inventory)
    jar = work / JAR
    jar.write_bytes(build(classes))
    for name in CLASSES:
        (classes / motion.PACKAGE_PATH / (name + ".class")).unlink()
    return jar, [jar, classes, *deps]


def verify(work, cp, egl=False):
    classes = cp[1]
    tests = [
        motion.TESTS / "Bridge.java",
        SRC / "Studio.java",
        REPO / "bench/AnchorCheck.java",
    ]
    if egl:
        tests.extend(
            [
                motion.TESTS / "Offscreen.java",
                motion.TESTS / "FreshPixels.java",
                fresh.SOURCE,
                REPO / "bench/AnchorPixels.java",
            ]
        )
    # The original bridge fixtures use the earlier test JAR; it follows the
    # student JAR on the classpath. Only fixtures access extra game methods.
    if sha(fresh.BASE.read_bytes()) != fresh.TIMING:
        raise ValueError("Unexpected fixture")
    combined = [*cp, fresh.BASE]
    minecraft.compile_sources(tests, classes, combined)
    fresh.invoke(work, combined, "AnchorCheck")
    if egl:
        fresh.invoke(work, combined, "AnchorPixels", egl=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk-dir", type=Path, required=True)
    ap.add_argument("--fetch-sdk", action="store_true")
    ap.add_argument("--gl", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        jar, cp = compile_at(root, args.sdk_dir, args.fetch_sdk, args.gl)
        verify(root, cp, args.gl)
        blob = jar.read_bytes()
    with args.output.open("xb") as out:
        out.write(blob)
    print("sha256", sha(blob))


if __name__ == "__main__":
    main()
