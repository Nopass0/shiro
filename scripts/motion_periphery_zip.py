"""Build a portable, local-only viewer from the exact optical primitives under evaluation."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from bench import motion_periphery as flow
from bench import motion_periphery_eval as held
from bench import motion_periphery_fit as fit
from scripts.motion_fresh import sha, write_zip

ROOT = held.ROOT / "integrations/motion/periphery"
ORDER = ("alignment", "norm", "median", "inverse", "lag", "areas", "apply")
TARGET = "Shiro-Optics"
KEYS = ("fwd", "back", "left", "right", "jump", "sprint", "sneak")


def original(path, defs, constants):
    found = []
    tree = ast.parse(path.read_text("utf8"))
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in defs
            or isinstance(node, ast.Assign)
            and any(
                q.id in constants
                for name in node.targets
                for q in ast.walk(name)
                if isinstance(q, ast.Name)
            )
        ):
            found.append(node)
    tree.body = found
    return ast.unparse(tree).replace("eye.GRID", "GRID") + "\n"


def runtime():
    # The package needs no training, download or JVM dependencies. Restrict
    # generated code to pure calculations, not imported training modules.
    mod = original(
        Path(flow.__file__), ORDER, {"OPT", "X", "Y", "GRID", "WIDTH", "HEIGHT", "META"}
    )
    math = original(
        fit.READER,
        ORDER,
        {"F", "R", "RX", "RY", "MID", "KEEP", "GROUPS", "HIDDEN", "CLASSES", "MAGIC"},
    )
    src = (ROOT / "sensor.py").read_text("utf8")
    start = src.index("from bench.")
    end = src.index("HERE =")
    result = src[:start] + mod + math + src[end:]
    if "eye." in result or "from bench." in result:
        raise ValueError("Unexpected runtime dependency")
    compile(result, "sensor.py", "exec")
    return result.encode("utf8")


def models():
    files = {}
    index = {}
    for mode in held.STUDIES:
        policy, blob, t = held.verify(mode)
        name = held.files(mode)[1].name
        files[name] = blob
        index[mode] = {
            "name": name,
            "length": policy["length"],
            "confidence": policy["confidence"],
            "sha256": sha(blob),
            "hidden": held.choose.width(policy["model"]),
            "thresholds": [t[c] for c in KEYS],
        }
    files["optics.json"] = json.dumps(index, indent=2).encode()
    return files


def bundle():
    if held.protocol() != json.loads(held.FROZEN.read_bytes()):
        raise ValueError("Trial source changed")
    files = {"sensor.py": runtime(), **models()}
    for name in ["stage.py", "load.py", "view.py", "GUIDE.txt", "Shiro-Optics.cmd"]:
        u = (ROOT / name).read_text("utf8")
        if name.endswith((".cmd", ".txt")):
            u = u.replace("\n", "\r\n")
        files[name] = u.encode("utf8")
    return write_zip(files, TARGET + "/")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    out = p.parse_args().output
    data = bundle()
    out.write_bytes(data)
    out.with_suffix(out.suffix + ".sha256").write_text(
        f"{sha(data)}  {out.name}\n", "ascii"
    )
    print(len(data), sha(data))


if __name__ == "__main__":
    main()
