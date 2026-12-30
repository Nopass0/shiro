"""Read only the version-pinned packet schema and the two narrow simulator APIs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

PREFIX = "package/minecraft-data/data/"
DATA = ("attributes", "blocks", "effects", "enchantments", "protocol", "version")
PROTOCOL = (
    "src/transforms/serializer.js",
    "src/states.js",
    "src/datatypes/compiler-minecraft.js",
    "src/datatypes/minecraft.js",
    "src/datatypes/lpVec3.js",
)
PHYSICS = (
    "index.js",
    "lib/aabb.js",
    "lib/attribute.js",
    "lib/features.json",
    "lib/math.js",
)
SCRIPT = Path(__file__).resolve().parent
REGISTRY = {
    "minecraft-protocol": (
        "1.68.0",
        "atAGg/fhIVqyK6voWvED5QA+4ah65PNwpoDnkHawWhVzQbwFii77KcF6OpsU/Xlbi0o9GpihHiPdORSxXEA+Ug==",
    ),
    "prismarine-physics": (
        "1.11.1",
        "GO9Pqqg5Khs0YxvPqRXYi3Ep3/OoxnL3RtfMknrgddY0ogpT91bTna6HDTQXVeBinfCB3WU9vXaFoTND/3xqyA==",
    ),
    "minecraft-data": (
        "3.120.0",
        "YIh9ph3LAbeo6LZrQPgVTI63ouN+Rh/qN7LD9GaOLMVILFX2TLUHCAZLIiPdpTV0WCRimOTTl1NvRRf2MlpyBQ==",
    ),
}
BIND = """'use strict'
const d = require('./mini.json')
function version (v) { return v === d.version.minecraftVersion ? d : null }
version.versionsByMinecraftVersion = { pc: { [d.version.minecraftVersion]: d.version } }
module.exports = version
"""


def read_tar(path: Path, names: list[str]) -> dict[str, bytes]:
    """No general extractall; no archive-derived paths or symlinks are written."""
    selected = {}
    with tarfile.open(path, "r|gz") as archive:
        for item in archive:
            if item.name in names:
                if not item.isfile() or item.size > 12 << 20 or item.name in selected:
                    raise ValueError("Bad module")
                selected[item.name] = archive.extractfile(item).read()
                if len(selected) == len(names):
                    break
    if selected.keys() != set(names):
        raise ValueError("Missing module")
    return selected


def prune(path: Path):
    """Minimal in-process view of pc 1.21.1. The version has no separate effects list."""
    names = {
        f"{PREFIX}pc/{'1.20.5' if key == 'effects' else '1.21.1'}/{key}.json": key
        for key in DATA
    }
    names[PREFIX + "dataPaths.json"] = "index"
    selected = read_tar(path, list(names))
    index = json.loads(selected.pop(PREFIX + "dataPaths.json"))["pc"]["1.21.1"]
    out = {}
    for name, raw in selected.items():
        key = names[name]
        if name != f"{PREFIX}{index[key]}/{key}.json":
            raise ValueError("Schema changed")
        data = json.loads(raw)
        if key in {"protocol", "version"}:
            out[key] = data
        else:
            out[key + "ByName"] = {
                row["name"]: {k: row.get(k) for k in ("name", "id", "resource")}
                for row in data
            }
    if (
        out["version"]["version"] != 767
        or out["version"]["minecraftVersion"] != "1.21.1"
    ):
        raise ValueError("Wrong wire format")
    return json.dumps(out, separators=(",", ":"), sort_keys=True)


def fetch(name: str, target: Path):
    version, digest = REGISTRY[name]
    url = f"https://registry.npmjs.org/{name}/-/{name}-{version}.tgz"
    check = hashlib.sha512()
    with requests.get(
        url, timeout=(20, 90), allow_redirects=False, stream=True
    ) as response:
        if response.status_code != 200:
            raise ValueError(f"Failed to download {name}")
        with target.open("xb") as file:
            for block in response.iter_content(65536):
                if file.tell() + len(block) > 32 << 20:
                    raise ValueError("Package too large")
                file.write(block)
                check.update(block)
    if check.digest() != base64.b64decode(digest, validate=True):
        raise ValueError(f"Checksum mismatch for {name}")


def setup(root: Path):
    """Install into a disposable directory. Keep node and npm off the game profile."""
    deps = root / "deps"
    deps.mkdir()
    for file in ("package.json", "package-lock.json"):
        shutil.copyfile(SCRIPT / file, deps / file)
    shutil.copyfile(SCRIPT / "world.cjs", root / "world.cjs")
    version = subprocess.check_output(
        ["node", "-p", "process.versions.node"], text=True
    ).strip()
    if int(version.split(".")[0]) < 24:
        raise ValueError("Use Node.js 24+")
    with TemporaryDirectory(dir=root) as download:
        subprocess.run(
            [
                "npm",
                "ci",
                "--ignore-scripts",
                "--no-fund",
                "--no-audit",
                "--progress=false",
                "--registry=https://registry.npmjs.org",
                f"--cache={download}",
            ],
            cwd=deps,
            check=True,
            timeout=180,
        )
        for name, files in (
            ("minecraft-protocol", PROTOCOL),
            ("prismarine-physics", PHYSICS),
        ):
            path = Path(download) / f"{name}.tgz"
            fetch(name, path)
            selected = read_tar(path, ["package/" + s for s in files])
            for filename in files:
                output = root / name / filename
                output.parent.mkdir(exist_ok=True, parents=True)
                output.write_bytes(selected["package/" + filename])
        path = Path(download) / "minecraft-data.tgz"
        fetch("minecraft-data", path)
        mini = deps / "node_modules/minecraft-data"
        mini.mkdir()
        (mini / "index.js").write_text(BIND, encoding="utf8")
        (mini / "mini.json").write_text(prune(path), encoding="utf8")
    # Only a serializer/deserializer and a physics function are ever imported.
    subprocess.run(
        ["node", "--permission", f"--allow-fs-read={root}", "world.cjs", "--audit"],
        check=True,
        cwd=root,
        env={**os.environ, "NODE_PATH": str(deps / "node_modules")},
        timeout=40,
    )
    return version
