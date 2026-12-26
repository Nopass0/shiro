"""Build or replay Shiro Trail without a game installation.

The compiler reads Fabric's public APIs and temporary type signatures made from
Yarn metadata. Only first-party classes and the mod's own JSON go into the jar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1] / "integrations" / "minecraft"
SOURCE = ROOT / "src" / "dev" / "shiro" / "trail"
TESTS = ROOT / "tests"
MAVEN = "https://maven.fabricmc.net/net/fabricmc/"
# SHA-256 values checked against the corresponding HTTPS .sha256 files.
# Fabric API module versions come from the 0.116.6+1.21.1 aggregate POM.
SDK = (
    (
        "fabric-loader/0.16.14/fabric-loader-0.16.14.jar",
        "9ed7b7f4197153ad97d71b4b9cd9148989e8f0c600934b035ce45f3ef003efc0",
    ),
    (
        "fabric-api/fabric-api-base/0.4.42+6573ed8c19/fabric-api-base-0.4.42+6573ed8c19.jar",
        "1545568e9d0cc22df4e9e37938e69cac5690bfaf8120e05b44d9f3b0e2efb800",
    ),
    (
        "fabric-api/fabric-lifecycle-events-v1/2.6.0+0865547519/fabric-lifecycle-events-v1-2.6.0+0865547519.jar",
        "e08712317c3040d5f7d6fe094a15a23df670947d9386b511f9ed9fdffc9b6704",
    ),
    (
        "fabric-api/fabric-key-binding-api-v1/1.0.47+0af3f5a719/fabric-key-binding-api-v1-1.0.47+0af3f5a719.jar",
        "5218ac2c932f58580b2c849814c8b4512398ae8a439efa128e4e5cd19096c465",
    ),
    (
        "yarn/1.21.1+build.3/yarn-1.21.1+build.3-v2.jar",
        "4ec570889585cb958b7d3c9dd94ce4064b16ab797dffec152bc8486c59a4010b",
    ),
)


class DirectOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Unexpected Maven redirect")


def sdk_files(directory: Path, fetch: bool) -> list[Path]:
    paths = []
    for key, digest in SDK:
        path = directory / key.rsplit("/", 1)[1]
        if path.exists():
            data = path.read_bytes()
        elif fetch:
            with build_opener(DirectOnly).open(MAVEN + key, timeout=30) as request:
                data = request.read(4 * 1024 * 1024)
        else:
            raise ValueError(
                f"Missing {path.name}. Run build --fetch-sdk once or provide --sdk-dir."
            )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        paths.append(path)
    return paths


# Named selectors used by the small Fabric bridge. An inherited public method
# is declared directly on the receiver in the temporary compiler classpath.
API = {
    "MinecraftClient": (
        "player",
        "world",
        "options",
        "currentScreen",
        "getServer",
        "isInSingleplayer",
        "getCurrentServerEntry",
        "isWindowFocused",
        "isPaused",
    ),
    "IntegratedServer": (
        "MinecraftServer.isRemote",
        "MinecraftServer.getServerPort",
        "MinecraftServer.getPlayerManager",
    ),
    "PlayerManager": ("getCurrentPlayerCount",),
    "GameOptions": (
        "forwardKey",
        "backKey",
        "leftKey",
        "rightKey",
        "jumpKey",
        "sneakKey",
        "sprintKey",
        "attackKey",
        "useKey",
    ),
    "KeyBinding": (
        "<init>(Ljava/lang/String;ILjava/lang/String;)V",
        "isPressed",
        "setPressed",
        "wasPressed",
    ),
    "ClientPlayerEntity": (
        "PlayerEntity.isCreative",
        "PlayerEntity.getAbilities",
        "PlayerEntity.sendMessage",
        "Entity.getVelocity",
        "Entity.getX",
        "Entity.getY",
        "Entity.getZ",
        "Entity.getYaw()F",
        "Entity.isAlive",
        "Entity.isOnGround",
        "Entity.hasVehicle",
        "Entity.isSprinting",
        "Entity.isSneaking",
    ),
    "Vec3d": ("x", "z"),
    "PlayerAbilities": ("flying",),
    "ClientWorld": ("BlockView.getBlockState",),
    "BlockPos": ("ofFloored(DDD)Lnet/minecraft/class_2338;",),
    "BlockState": (
        "AbstractBlock$AbstractBlockState.isAir()Z",
        "AbstractBlock$AbstractBlockState.isOf(Lnet/minecraft/class_2248;)Z",
    ),
    "Blocks": ("LIME_CONCRETE", "GOLD_BLOCK", "WHITE_CONCRETE"),
    "Text": ("literal",),
    "MutableText": (),
    "Identifier": (),
}


def type_names(desc: str, referenced: set[str]) -> list[str]:
    primitives = {"Z": "boolean", "D": "double", "I": "int", "F": "float", "V": "void"}
    types = []
    while desc:
        if desc.startswith("L"):
            full, desc = desc[1:].split(";", 1)
            if full == "java/lang/String":
                types.append("String")
            elif re.fullmatch(r"net/minecraft/class_[0-9]+", full):
                name = full.split("/")[-1]
                referenced.add(name)
                types.append(name)
            else:
                raise ValueError(f"Unexpected reference {full}")
        else:
            types.append(primitives[desc[0]])
            desc = desc[1:]
    return types


def headers(yarn: Path, directory: Path) -> list[Path]:
    """Read public names and descriptors. No temporary types enter the mod."""
    classes = {}
    signatures = defaultdict(list)
    owners = set(API) | {
        s.split(".", 1)[0] for members in API.values() for s in members if "." in s
    }
    current = ""
    with ZipFile(yarn) as z, z.open("mappings/mappings.tiny") as mapping:
        if mapping.readline().strip() != b"tiny\t2\t0\tintermediary\tnamed":
            raise ValueError("Unexpected Yarn namespace")
        for line in mapping:
            if line.startswith(b"c\t"):
                _, inter, named = line.decode().rstrip().split("\t")
                current = named.split("/")[-1]
                if current in owners:
                    if current in classes:
                        raise ValueError(f"Ambiguous Yarn class name {current}")
                    classes[current] = inter.rsplit("/", 1)[-1]
            elif current in owners and line.startswith((b"\tm\t", b"\tf\t")):
                _, kind, desc, inter, named = line.decode().rstrip().split("\t")
                signatures[current, named].append((kind, inter, desc))

    declarations = {}
    refs = set()
    for receiver, members in API.items():
        cls = classes[receiver]
        head = "interface" if receiver == "Text" else "class"
        parents = f" implements {classes['Text']}" if receiver == "MutableText" else ""
        lines = [f"package net.minecraft; public {head} {cls}{parents} {{"]
        for selector in members:
            owner, _, select = selector.rpartition(".")
            name, sep, params = select.partition("(")
            choices = [
                sig
                for sig in signatures[owner or receiver, name]
                if not sep or sig[2] == sep + params
            ]
            if len(choices) != 1:
                raise ValueError(f"Unresolved declaration {receiver} {selector}")
            kind, inter, desc = choices[0]
            static = "static " if receiver in ("Blocks", "BlockPos", "Text") else ""
            if kind == "f":
                lines.append(f"public {static}{type_names(desc, refs)[0]} {inter};")
                continue
            args, result = desc[1:].split(")")
            returns = type_names(result, refs)[0]
            params = ", ".join(
                f"{typ} p{i}" for i, typ in enumerate(type_names(args, refs))
            )
            if name == "<init>":
                # Only a test double invokes the key's superclass constructor.
                lines.append(f"public {cls}({params}) {{}}")
            else:
                lines.append(
                    f"public {static}{returns} {inter}({params}) {{ throw new UnsupportedOperationException(); }}"
                )
        lines.append("}")
        declarations[cls] = "\n".join(lines)
    for cls in refs - declarations.keys():
        declarations[cls] = f"package net.minecraft; public class {cls} {{}}"
    directory.mkdir()
    files = []
    for cls, source in sorted(declarations.items()):
        dest = directory / f"{cls}.java"
        dest.write_text(source, encoding="utf-8")
        files.append(dest)
    return files


def java_cmd() -> list[str]:
    exe = shutil.which("java")
    if not exe:
        raise ValueError("OpenJDK 21 is required. Put its bin directory on PATH.")
    return [exe, "-Xmx192m", "-XX:ActiveProcessorCount=1", "-Dfile.encoding=UTF-8"]


def compile_sources(paths: list[Path], classes: Path, jars: list[Path]) -> None:
    javac = java_cmd() + ["-m", "jdk.compiler/com.sun.tools.javac.Main"]
    version = subprocess.check_output(
        javac + ["-version"], text=True, stderr=subprocess.STDOUT
    )
    # A modular runtime can include jdk.compiler but omit the cross-release ct.sym.
    target = (
        ["-source", "21", "-target", "21"]
        if "javac 21" in version
        else ["--release", "21"]
    )
    args = [*target, "-g:none", "-encoding", "UTF-8", "-proc:none", "-d", str(classes)]
    if jars:
        args.extend(["-classpath", os.pathsep.join(map(str, jars))])
    subprocess.run(javac + args + list(map(str, paths)), check=True)


def package(classes: Path, destination: Path) -> None:
    entries = {}
    for f in (classes / "dev" / "shiro" / "trail").glob("*.class"):
        if re.fullmatch(r"(?:ShiroTrail|Trail)(?:\$[A-Za-z0-9_]+)*\.class", f.name):
            entries[f.relative_to(classes).as_posix()] = f.read_bytes()
    resources = ROOT / "resources"
    for f in resources.rglob("*.json"):
        json.loads(f.read_bytes())
        entries[f.relative_to(resources).as_posix()] = f.read_bytes()
    metadata = json.loads(entries["fabric.mod.json"])
    entry = metadata["entrypoints"]["client"][0].replace(".", "/") + ".class"
    if metadata["environment"] != "client" or entry not in entries:
        raise ValueError("Invalid client-only entrypoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w") as z:
        for path, data in sorted(entries.items()):
            info = ZipInfo(path, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    print(
        f"{destination}\nSHA-256 {hashlib.sha256(destination.read_bytes()).hexdigest()}"
    )


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["test", "build"])
    cli.add_argument("--sdk-dir", type=Path, default=ROOT / ".cache")
    cli.add_argument(
        "--fetch-sdk",
        action="store_true",
        help="Fetch only missing pinned Fabric SDK jars over HTTPS",
    )
    args = cli.parse_args()
    build = args.action == "build"
    if args.fetch_sdk and not build:
        cli.error("test is offline. --fetch-sdk applies only to build")
    with tempfile.TemporaryDirectory(prefix="shiro-trail-") as tmp:
        root = Path(tmp)
        classes = root / "classes"
        classes.mkdir()
        sources = [SOURCE / "Trail.java", TESTS / "Replay.java"]
        jars = []
        if build:
            *jars, yarn = sdk_files(args.sdk_dir.resolve(), args.fetch_sdk)
            sources += [
                SOURCE / "ShiroTrail.java",
                TESTS / "BridgeKeys.java",
            ] + headers(yarn, root / "headers")
        compile_sources(sources, classes, jars)
        classpath = os.pathsep.join(map(str, [classes, *jars]))
        replay = java_cmd() + [
            "-Xverify:all",
            "-cp",
            classpath,
            "dev.shiro.trail.Replay",
            str(TESTS / "replays.txt"),
        ]
        subprocess.run(replay + (["check-entrypoint"] if build else []), check=True)
        if build:
            subprocess.run(
                java_cmd()
                + ["-Xverify:all", "-cp", classpath, "dev.shiro.trail.BridgeKeys"],
                check=True,
            )
            package(classes, ROOT / "build" / "shiro-trail-1.21.1.jar")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
