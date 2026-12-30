"""Pair the frozen RGB test client with Prismarine physics, entirely in memory."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.motion_course import sha
from bench.prism.layout import HERE, scenario
from bench.prism.registry import REGISTRY, setup
from scripts.motion_drift import compile_at
from scripts.motion_fresh import java_command

BASE = Path("models/motion/course.bin")
MOTOR = Path("models/motion/prism.bin")
DRIFT = "457590e111084fed5788296fee148c7a390021c45bd677da7dcfb86ca40a3bd5"
RATES = ("20", "10", "mixed", "5")
FAULTS = ("frozen", "blank", "focus", "mouse", "clock")
MODES = ("drift", "gates", "pace", "learn")
MAPS = 32
FIRST = 1_536_931
Attachment = tuple[int, int, str, str]


def jobs(part: str) -> Iterator[Attachment]:
    if part in {"first", "second"}:
        first, count = (801013, 170) if part == "first" else (801287, 170)
        for seed in range(first, first + count):
            yield seed, seed % 2, "5", "teach"
    elif part == "dev":
        for seed in range(941281, 941293):
            for rate in RATES:
                for mode in ("pace", "gates", "learn"):
                    yield seed, seed % 2, rate, mode
                if rate == "5":
                    yield seed, seed % 2, rate, "press"
    elif part == "test":
        for seed in range(FIRST, FIRST + MAPS):
            for start in (0, 1):
                for rate in RATES:
                    for mode in MODES:
                        yield seed, start, rate, mode
                yield seed, start, "5", "press"
                for mode in ("run", "periodic", "teacher"):
                    yield seed, start, "20", mode
            # All three cameras must abandon a loss of control. Include still
            # starts; a zero-motion stop before the fault is counted separately.
            for fault in FAULTS:
                for mode in ("drift", "pace", "learn"):
                    yield seed, seed % 2, fault, mode
    else:
        raise ValueError(part)


class Course:
    """Compile once per experiment. Producer and consumer cannot share labels."""

    def __init__(self, root: Path, sdk: Path, fetch_sdk: bool):
        self.root = root
        self.modules = root / "modules"
        self.modules.mkdir()
        self.node = setup(self.modules)
        sources = [
            scenario(root),
            Path("bench/CourseBrain.java"),
            Path("bench/CoursePace.java"),
            HERE / "PrismMotor.java",
            HERE / "PrismLearn.java",
            HERE / "PrismCourse.java",
        ]
        self.jar, self.cp = compile_at(root, sdk, fetch_sdk, True, sources)
        if sha(self.jar) != DRIFT:
            raise ValueError("Unrecognized Drift Java archive")
        self.sources = {
            p.name: sha(p)
            for p in [*sources, BASE, HERE / "package-lock.json", HERE / "world.cjs"]
        }

    def run(
        self, out: Path, cases: list[Attachment], motor: Path | None, capture=False
    ):
        if capture and len(cases) != 1:
            raise ValueError("Capture exactly one replay")
        if not cases or len(cases) != len(set(cases)):
            raise ValueError("Missing or repeated case")
        if any(
            mode == "teach" and not 801000 <= seed < 802000
            for seed, start, rate, mode in cases
        ):
            raise ValueError("No labels outside training")
        out.mkdir()
        lines = [" ".join(map(str, c)) + (" capture" if capture else "") for c in cases]
        (out / "jobs.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
        cmd, env = java_command(
            self.root,
            self.cp,
            "PrismCourse",
            self.modules,
            out,
            BASE.resolve(),
            egl=True,
        )
        if motor is not None:
            cmd.append(str(motor.resolve()))
        env["NODE_PATH"] = str(self.modules / "deps/node_modules")
        env.pop("NODE_OPTIONS", None)
        env.pop("NODE_COMPILE_CACHE", None)
        info = {
            "jars": {"drift": sha(self.jar), "fresh": sha(self.cp[1])},
            "sources": self.sources,
            "node": self.node,
            "npm": {k: v[0] for k, v in REGISTRY.items()},
            "adapter": None if motor is None else sha(motor),
            "cases": len(cases),
        }
        (out / "config.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf8"
        )
        subprocess.run(cmd, env=env, check=True, timeout=max(350, len(cases) * 6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "dev", "test", "replay"])
    p.add_argument("--sdk", type=Path, required=True)
    p.add_argument("--fetch-sdk", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--motor", type=Path, default=MOTOR)
    p.add_argument(
        "--record",
        type=str,
        help="One case from the sealed list, e.g. 1536931,1,5,learn",
    )
    opts = p.parse_args()
    root = opts.output.resolve()
    if root.exists():
        p.error("Choose a fresh output directory")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as scratch:
        fixture = Course(Path(scratch), opts.sdk.resolve(), opts.fetch_sdk)
        if opts.stage == "fit":
            from bench.prism.fit import write_record

            root.mkdir()
            folders = []
            prev = None
            for stage in ("first", "second"):
                folder = root / stage
                fixture.run(folder, list(jobs(stage)), prev)
                folders.append(folder)
                prev = root / (stage + ".bin")
                print(json.dumps(write_record(folders, prev)), flush=True)
        elif opts.stage == "replay":
            allowed = {",".join(map(str, c)): c for c in jobs("test")}
            if opts.record not in allowed:
                p.error("Replay requires one held case")
            fixture.run(root, [allowed[opts.record]], opts.motor, capture=True)
        else:
            fixture.run(root, list(jobs(opts.stage)), opts.motor)


if __name__ == "__main__":
    main()
