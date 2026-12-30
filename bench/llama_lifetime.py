"""Check Windows load, decode and unload of the pinned CPU engine in separate processes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from shira import llama

CASES = (
    "load",
    "first",
    "restore",
    "unpacked",
    "no-map",
    "one-thread",
    "no-spr",
    "no-avx512",
    "x64",
    "no-pack-no-spr",
)


def isolated(mode, root, dest):
    """Copy only locally installed engine binaries into a fresh private directory."""
    dest.mkdir(parents=True)
    for part in (root / "llama").iterdir():
        if not part.name.endswith(".dll"):
            continue
        if part.name.startswith("ggml-cpu-"):
            name = part.stem[9:]
            if mode in {"no-spr", "no-pack-no-spr"} and name == "sapphirerapids":
                continue
            if mode == "x64" and name != "x64":
                continue
            if mode == "no-avx512" and name not in {
                "x64",
                "sse42",
                "ivybridge",
                "sandybridge",
                "piledriver",
                "haswell",
                "alderlake",
            }:
                continue
        shutil.copyfile(part, dest / part.name)


class Parameters:
    def __init__(self, api, mode):
        self.api = api
        self.mode = mode

    def __getattr__(self, item):
        return getattr(self.api, item)

    def llama_model_default_params(self):
        p = self.api.llama_model_default_params()
        if self.mode in {"unpacked", "no-pack-no-spr"}:
            p.use_extra_bufts = False
        return p

    def llama_model_load_from_file(self, path, p):
        if self.mode == "no-map":
            p.load_mode = 0
        print("params", p.use_extra_bufts, p.load_mode, flush=True)
        return self.api.llama_model_load_from_file(path, p)


def probe(root, mode):
    from shira.dialogue import Dialogue

    tmp = os.environ["TEMP"]
    if sys.platform != "win32":
        raise OSError("Windows CPU trial only")
    if not tmp:
        raise ValueError("TEMP directory required")
    engine = Path(tempfile.mkdtemp(dir=tmp)) / "llama"
    isolated(mode, root, engine)
    proxy = Parameters(llama.api(engine), mode)
    with patch.object(llama, "api", lambda _: proxy):
        if mode == "load":
            bot = llama.Controller(root, threads=3, backend="cpu", snapshots=0)
            print("loaded", flush=True)
        else:
            bot = Dialogue(
                root,
                threads=1 if mode == "one-thread" else 3,
                backend="cpu",
                verify=None,
            )
            for q in (
                "почему небо голубое",
                "как лучше проходить повороты",
                "как понять что я иду слишком быстро",
            ):
                line = bot.generate(
                    q, length=32 if mode != "x64" else 4, cancel=lambda: False
                )
                assert line and np.isfinite(bot.trace["total_ms"])
                print(
                    "decoded",
                    bot.trace["cached"],
                    bot.trace["tokens"],
                    bot.trace["total_ms"],
                    flush=True,
                )
                if mode in {"first", "x64"}:
                    break
        bot.close()
        print("released", flush=True)
    # Windows keeps loaded DLLs locked; this diagnostic runs in a child.
    # Cleanup is performed in the parent after the child process ends.


def run(dest, modes):
    if sys.platform != "win32":
        raise OSError("Windows CPU trial only")
    rows = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        with tempfile.TemporaryDirectory() as tmp:
            start = time.monotonic()
            env = dict(os.environ, SHIRA_LLAMA_LOG="1", TEMP=tmp, TMP=tmp)
            result = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    "-B",
                    "-u",
                    "-m",
                    "bench.llama_lifetime",
                    "--probe",
                    mode,
                ],
                check=False,
                capture_output=True,
                env=env,
                timeout=120,
            )
            out = result.stdout.decode("utf8", "replace").splitlines()
            logs = result.stderr.decode("utf8", "replace").splitlines()
            lines = [
                t.replace("\\", "/").rsplit("/", 1)[-1][:170]
                for t in logs
                if any(
                    k in t
                    for k in (
                        "loaded CPU backend",
                        "CPU_REPACK",
                        "AMX",
                        "fatal exception",
                        "in close",
                        "repack buffer",
                    )
                )
            ]
            record = {
                "mode": mode,
                "status": result.returncode,
                "elapsed": round(time.monotonic() - start, 3),
                "out": out[-6:],
                "library": lines[:9],
            }
            rows.append(record)
            print(record, flush=True)
            if result.returncode and not lines:
                print("diagnostic", logs[-6:], flush=True)
            dest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
    if any(row["status"] or "released" not in row["out"] for row in rows):
        raise RuntimeError("One or more Windows dialogue lifetimes failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", choices=CASES)
    p.add_argument("--modes", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--out", type=Path, default=Path("staging/report/lifetimes.json"))
    args = p.parse_args()
    if args.probe:
        probe(Path(".local/gguf"), args.probe)
    else:
        run(args.out, args.modes)
