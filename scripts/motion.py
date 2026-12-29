"""Build and exercise Shiro Motion without installing or downloading the game."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.request import build_opener
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from . import minecraft as fabric
else:
    import minecraft as fabric


ROOT = Path(__file__).resolve().parents[1] / "integrations" / "motion"
PACKAGE = "dev.shiro.motion"
PACKAGE_PATH = PACKAGE.replace(".", "/")
SRC = ROOT / "src" / PACKAGE_PATH
TESTS = ROOT / "tests"
RES = ROOT / "resources"
MOD = "shiro-motion-1.21.1.jar"
RUNTIME = ("Controller", "Trial", "GamePixels", "TickKeys", "ShiroMotion")
RESOURCES = (
    "fabric.mod.json",
    "assets/shiro_motion/lang/en_us.json",
    "assets/shiro_motion/lang/ru_ru.json",
    "META-INF/LICENSE-VPT.txt",
    "shiro/motion.bin",
)
VPT_NOTICE_SHA256 = "9c071f0592c0ef341a43277f4ba5f0412c9e9813657d56e53ea61009fda4715d"

# Maven Central SHA-256 sidecars. Only Java interfaces are used in the build.
# The second set is exclusively for the optional, headless Linux regression.
MAVEN = "https://repo.maven.apache.org/maven2/org/lwjgl/"
LWJGL = {
    "lwjgl-3.3.3.jar": "dc9c7b2d48e8396d68895f8902ffa01e46253de44dfe927533ff09457ebfeec4",
    "lwjgl-opengl-3.3.3.jar": "5062da750e5f7ec89e27e8b67b7d40fa8c4b16890159e35f828116ce6c8eca1e",
    "lwjgl-glfw-3.3.3.jar": "bedc757fd2b1b255146db26b74b9cbd1fcf5644b89b47b104fa721c741604259",
}
EGL = {
    "lwjgl-egl-3.3.3.jar": "c8911dc6724538cc14e54c85ff3c6d9c2b7ea64eaa1abddd0fe91d7e7807aa03",
    "lwjgl-3.3.3-natives-linux.jar": "e663738c519a06f6d659882fa8e4e09af7f10e921929ee5cc54a7587f62ed4c9",
    "lwjgl-opengl-3.3.3-natives-linux.jar": "d823a92c6a2810b5112da304dcc6abcd4cb102706f74f7e934a223cea2051250",
}


def lwjgl(directory: Path, fetch: bool, egl: bool) -> list[Path]:
    required = LWJGL | (EGL if egl else {})
    paths = []
    for name, digest in required.items():
        path = directory / name
        if not path.is_file() and fetch:
            jar = name.split("-3.", 1)[0]
            url = f"{MAVEN}{jar}/3.3.3/{name}"
            with build_opener(fabric.DirectOnly).open(url, timeout=25) as response:
                data = response.read(4 * 1024 * 1024)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"LWJGL checksum failed for {name}")
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        if not path.is_file():
            raise ValueError(f"Missing {name}. Supply --sdk-dir or use --fetch-sdk.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"LWJGL checksum failed for {name}")
        paths.append(path)
    return paths


# Yarn selectors. Inherited methods are declared on their actual call receiver
# in the temporary compiler signatures. These types are never copied to the jar.
API = {
    "MinecraftClient": (
        "player",
        "world",
        "mouse",
        "options",
        "currentScreen",
        "getOverlay",
        "getServer",
        "getCurrentServerEntry",
        "isInSingleplayer",
        "isWindowFocused",
        "isPaused",
        "getWindow",
        "getCameraEntity",
        "getFramebuffer",
    ),
    "IntegratedServer": (
        "MinecraftServer.isRemote",
        "MinecraftServer.getServerPort",
        "MinecraftServer.getPlayerManager",
    ),
    "PlayerManager": ("getCurrentPlayerCount",),
    "GameOptions": (
        "allKeys",
        "forwardKey",
        "backKey",
        "leftKey",
        "rightKey",
        "jumpKey",
        "sprintKey",
        "sneakKey",
        "getSneakToggled",
        "getSprintToggled",
        "getPerspective",
    ),
    "SimpleOption": ("getValue",),
    "Perspective": ("isFirstPerson",),
    "Window": ("getHandle", "getFramebufferWidth", "getFramebufferHeight"),
    "Mouse": ("getX", "getY", "isCursorLocked"),
    "Framebuffer": (
        "fbo",
        "viewportWidth",
        "viewportHeight",
        "textureWidth",
        "textureHeight",
        "getColorAttachment",
    ),
    "KeyBinding": (
        "<init>(Ljava/lang/String;ILjava/lang/String;)V",
        "isPressed",
        "setPressed",
        "wasPressed",
        "equals(Lnet/minecraft/class_304;)Z",
    ),
    "InputUtil$Key": ("getCode", "getCategory"),
    "InputUtil$Type": ("KEYSYM", "MOUSE"),
    "ClientPlayerEntity": (
        "PlayerEntity.getAbilities",
        "PlayerEntity.isCreative",
        "PlayerEntity.sendMessage",
        "Entity.isAlive",
        "Entity.hasVehicle",
        "Entity.isOnGround",
        "Entity.isInLava",
        "Entity.isTouchingWater",
        "Entity.getPitch()F",
        "Entity.getYaw()F",
        "Entity.setPitch",
        "Entity.setYaw",
        "LivingEntity.isFallFlying",
        "LivingEntity.isUsingItem",
        "LivingEntity.isSleeping",
    ),
    "PlayerAbilities": ("flying",),
    "Text": ("literal",),
    "MutableText": (),
    "Entity": (),
}


def signatures(yarn: Path) -> tuple[dict, dict]:
    owners = set(API) | {
        s.split(".", 1)[0] for members in API.values() for s in members if "." in s
    }
    classes, declarations = {}, defaultdict(list)
    current = None
    with ZipFile(yarn) as z, z.open("mappings/mappings.tiny") as file:
        if file.readline().strip() != b"tiny\t2\t0\tintermediary\tnamed":
            raise ValueError("Expected intermediary Yarn mappings")
        for row in file:
            if row.startswith(b"c\t"):
                _, inter, named = row.decode().strip().split("\t")
                current = named.rsplit("/", 1)[1]
                if current in owners:
                    if current in classes:
                        raise ValueError(f"Ambiguous class {current}")
                    classes[current] = inter.rsplit("/", 1)[1]
            elif current in owners and row.startswith((b"\tm\t", b"\tf\t")):
                kind, desc, inter, named = row.decode().strip().split("\t")
                declarations[current, named].append((kind, inter, desc))
    if set(classes) != owners:
        raise ValueError(f"Missing Yarn classes {owners - classes.keys()}")
    selected = defaultdict(list)
    for receiver, members in API.items():
        for selector in members:
            owner, _, name = selector.rpartition(".")
            name, sep, suffix = name.partition("(")
            choices = [
                row
                for row in declarations[owner or receiver, name]
                if not sep or row[2] == sep + suffix
            ]
            if len(choices) != 1:
                raise ValueError(f"Unresolved API {receiver}.{selector}")
            selected[receiver].append(choices[0])
    return classes, selected


def types(desc: str, refs: set[str]) -> list[str]:
    tokens = re.findall(r"\[*(?:L[^;]+;|[VIFDZJ])", desc)
    if "".join(tokens) != desc:
        raise ValueError(f"Unexpected JVM descriptor {desc}")
    result = []
    for token in tokens:
        value = token.lstrip("[")
        if value in ("Ljava/lang/Object;", "Ljava/lang/String;"):
            name = value.rsplit("/", 1)[1][:-1]
        elif value.startswith("Lnet/minecraft/"):
            name = value.rsplit("/", 1)[1][:-1]
            if not re.fullmatch(r"class_[0-9]+(?:\$class_[0-9]+)*", name):
                raise ValueError(f"Unexpected JVM type {name}")
            refs.add(name)
        else:
            name = {
                "V": "void",
                "I": "int",
                "F": "float",
                "D": "double",
                "Z": "boolean",
                "J": "long",
            }[value]
        result.append(name + "[]" * (len(token) - len(value)))
    return result


def headers(yarn: Path, folder: Path) -> list[Path]:
    names, members = signatures(yarn)
    refs, definitions = set(), {}
    parents = {
        "MutableText": " implements " + names["Text"],
        "ClientPlayerEntity": " extends " + names["Entity"],
    }
    for owner in API:
        cls = names[owner]
        head = "interface" if owner == "Text" else "class"
        body = [
            f"package net.minecraft; public {head} {cls}{parents.get(owner, '')} {{"
        ]
        for kind, name, desc in members[owner]:
            if kind == "f":
                static = "static " if owner == "InputUtil$Type" else ""
                body.append(f"public {static}{types(desc, refs)[0]} {name};")
                continue
            args, result = desc[1:].split(")")
            args = ", ".join(f"{t} x{i}" for i, t in enumerate(types(args, refs)))
            result = types(result, refs)[0]
            if name == "<init>":
                body.append(f"public {cls}({args}) {{}}")
            elif owner == "Text":
                body.append(
                    f"public static {result} {name}({args}) {{ return new {result}(); }}"
                )
            else:
                body.append(
                    f"public {result} {name}({args}) {{ throw new UnsupportedOperationException(); }}"
                )
        definitions[cls] = "\n".join(body + ["}"])
    for cls in refs - definitions.keys():
        definitions[cls] = f"package net.minecraft; public class {cls} {{}}"
    folder.mkdir()
    result = []
    for name, text in sorted(definitions.items()):
        path = folder / f"{name}.java"
        path.write_text(text, encoding="utf-8")
        result.append(path)
    print("Yarn signatures verified", sum(map(len, members.values())), flush=True)
    return result


def archive(classes: Path, snapshot: dict[str, bytes], path: Path) -> None:
    entries = dict(snapshot)
    notice = entries["META-INF/LICENSE-VPT.txt"].replace(b"\r\n", b"\n")
    if hashlib.sha256(notice).hexdigest() != VPT_NOTICE_SHA256:
        raise ValueError("Missing or modified VPT attribution")
    entries["META-INF/LICENSE-VPT.txt"] = notice
    for item in (classes / PACKAGE_PATH).glob("*.class"):
        base = item.stem.split("$", 1)[0]
        if base in RUNTIME:
            entries[f"{PACKAGE_PATH}/{item.name}"] = item.read_bytes()
    for name in RUNTIME:
        if f"{PACKAGE_PATH}/{name}.class" not in entries:
            raise ValueError(f"Missing runtime class {name}")
    for file, raw in entries.items():
        if file.endswith(".json"):
            json.loads(raw)
    meta = json.loads(entries["fabric.mod.json"])
    if (
        meta["environment"] != "client"
        or meta["entrypoints"] != {"client": [PACKAGE + ".ShiroMotion"]}
        or meta["depends"]["minecraft"] != "=1.21.1"
    ):
        raise ValueError("Unexpected Fabric metadata")
    with ZipFile(path, "x") as z:
        for name, raw in sorted(entries.items()):
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, raw, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(entries) or z.testzip() is not None:
            raise ValueError("JAR inventory or CRC failure")


def policy_files(preset: str) -> tuple[str, dict[str, Path]]:
    files = {name: RES / name for name in RESOURCES}
    if preset == "base":
        return MOD, files
    if preset in ("timing", "timing_alternate"):
        key = "shiro/motion.bin"
        files[key] = ROOT.parents[1] / "models" / "motion" / f"{preset}.bin"
        report = json.loads(
            (ROOT.parents[1] / "reports" / "motion_reaction_dev.json").read_bytes()
        )
        tag = "primary" if preset == "timing" else "other_optimizer"
        selected = report["selected"][tag]
        if (
            hashlib.sha256(files[key].read_bytes()).hexdigest()
            != report["candidates"][selected]["binary"]
        ):
            raise ValueError("Timing policy checksum mismatch")
        return MOD.replace(".jar", f"-{preset}.jar"), files
    if preset not in ("quiet", "control"):
        raise ValueError("Unknown movement policy")
    key = "shiro/motion.bin"
    files[key] = ROOT.parents[1] / "models" / "motion" / f"{preset}.bin"
    report = json.loads(
        (ROOT.parents[1] / "reports" / "motion_refine_test.json").read_bytes()
    )
    expected = report["models"]["joint" if preset == "quiet" else preset]["binary"]
    if hashlib.sha256(files[key].read_bytes()).hexdigest() != expected:
        raise ValueError("Movement policy checksum mismatch")
    return MOD.replace(".jar", f"-{preset}.jar"), files


def execute(root: Path, args: argparse.Namespace) -> None:
    classes = root / "classes"
    classes.mkdir()
    cache = args.sdk_dir.resolve()
    build = args.action == "build"
    egl = args.action == "gl"
    if egl and not sys.platform.startswith("linux"):
        raise ValueError("The surfaceless EGL test requires Linux x86-64 and Mesa")
    jars, tests, sources = [], ["Replay"], []
    if build or egl:
        *jars, yarn = fabric.sdk_files(cache, args.fetch_sdk)
        sources += headers(yarn, root / "headers")
        jars.extend(lwjgl(cache, args.fetch_sdk, egl))
        tests = ["Offscreen"] if egl else ["Replay", "Bridge"]
    names = RUNTIME if build or egl else ("Controller", "Trial")
    app = [SRC / f"{name}.java" for name in names]
    sources.extend(app)
    sources.extend(TESTS / f"{name}.java" for name in tests)
    original = {source: source.read_bytes() for source in app}
    module, resources = policy_files(args.preset)
    data = {name: path.read_bytes() for name, path in resources.items()}
    weights = classes / "shiro" / "motion.bin"
    weights.parent.mkdir()
    weights.write_bytes(data["shiro/motion.bin"])
    fabric.compile_sources(sources, classes, jars)
    cp = [classes, *jars]
    jar = root / module
    if build:
        archive(classes, data, jar)
        cp.insert(0, jar)  # Exercise the actual distribution first on the classpath.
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
    java = fabric.java_cmd() + [
        "-Xverify:all",
        f"-Djava.io.tmpdir={root}",
        f"-Dorg.lwjgl.system.SharedLibraryExtractPath={root / 'natives'}",
        "-cp",
    ]
    for name in tests:
        cmd = java + [os.pathsep.join(map(str, cp)), f"{PACKAGE}.{name}"]
        subprocess.run(cmd, env=env, check=True)
    if not build:
        return
    # Shadow only the model resource in a separate VM. The packaged mod
    # must survive a broken model without registering its controls.
    invalid = root / "invalid" / "shiro" / "motion.bin"
    invalid.parent.mkdir(parents=True)
    invalid.write_bytes(b"broken")
    cmd = java + [
        os.pathsep.join(map(str, [root / "invalid", *cp])),
        f"{PACKAGE}.Bridge",
        "bad-weights",
    ]
    check = subprocess.run(cmd, check=False, env=env, stderr=subprocess.PIPE, text=True)
    if check.returncode or "Trials are disabled." not in check.stderr:
        raise ValueError("Controller startup error was not isolated. " + check.stderr)
    if any(source.read_bytes() != raw for source, raw in original.items()) or any(
        resources[name].read_bytes() != raw for name, raw in data.items()
    ):
        raise ValueError(
            "Runtime sources or weights changed during build. Please rerun."
        )
    out = ROOT / "build" / module
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = jar.read_bytes()
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        path = Path(stage) / module
        path.write_bytes(raw)
        path.replace(out)
    print("Weights SHA-256", hashlib.sha256(data["shiro/motion.bin"]).hexdigest())
    print(out)
    print("SHA-256", hashlib.sha256(raw).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("test", "build", "gl"))
    parser.add_argument(
        "--preset",
        choices=("base", "quiet", "control", "timing", "timing_alternate"),
        default="base",
    )
    parser.add_argument("--sdk-dir", type=Path, default=ROOT / ".cache")
    parser.add_argument(
        "--fetch-sdk",
        action="store_true",
        help="Fetch missing pinned SDK jars only. Not used during test.",
    )
    args = parser.parse_args()
    if args.action == "test" and args.fetch_sdk:
        parser.error("test is offline. Use --fetch-sdk only with build or gl.")
    with tempfile.TemporaryDirectory(prefix="shiro-motion-") as temp:
        execute(Path(temp), args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
