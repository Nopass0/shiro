"""Compare the portable sparse gate policy on all clear-viewport JVM trials."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

if __package__:
    from . import course_parity as earlier
else:
    import course_parity as earlier

ROOT = earlier.ROOT
REPORT = ROOT / "reports/motion-stride-held.json"
LOCK = ROOT / "reports/motion-stride-freeze.json"
WEIGHTS = ROOT / "models/motion/stride.bin"
BASE = ROOT / "models/motion/course.bin"
# Derived from only the 1,440 unoccluded records per group in the original Java CSVs.
SIGNED = {
    "ordinary": "ce12e747428d77bce50f6105f74ca460b95d56baef69e69e2d927f229770ecd8",
    "perspective": "c8464a4563b097fcd8d20b5e004490a5fef8e115bacf3dfc9214c92d3057e9dc",
}


def parse_java(source: bytes):
    reader = csv.reader(io.StringIO(source.decode("ascii")))
    header = next(reader)
    if header != ["overlay", "held", "held_motion", "hud_changed", *earlier.HEADER]:
        raise ValueError("Unexpected columns in the source experiment")
    selected = [earlier.HEADER, *[row[4:] for row in reader if row[0] == "clear"]]
    plain = io.StringIO()
    csv.writer(plain).writerows(selected)
    return earlier.parse(plain.getvalue().encode("ascii"))


def compare(executable: Path, source=None, cached=None):
    protocol = json.loads(LOCK.read_bytes())
    report = json.loads(REPORT.read_bytes())
    if earlier.digest(LOCK.read_bytes().replace(b"\r\n", b"\n")) != report["lock"]:
        raise ValueError("Report does not match the stride study")
    if earlier.digest(WEIGHTS.read_bytes()) != protocol["stride"]:
        raise ValueError("Wrong stride network")
    if (
        earlier.digest(BASE.read_bytes())
        != json.loads(earlier.LOCK.read_bytes())["sha256"]["models/motion/course.bin"]
    ):
        raise ValueError("Wrong base network")
    result = {"stride": protocol["stride"], "lock": report["lock"]}
    for terrain, expected in SIGNED.items():
        first, last = protocol["new_maps"][terrain]
        if cached is None:
            raw = subprocess.run(
                [
                    str(executable.resolve(strict=True)),
                    str(first),
                    str(last - first + 1),
                    "stride",
                ],
                check=True,
                timeout=540,
                stdout=subprocess.PIPE,
            ).stdout
        else:
            raw = (cached / (terrain + ".csv")).read_bytes()
        rows = earlier.parse(raw)
        digest = earlier.canonical(rows)
        if digest != expected:
            raise ValueError(
                f"{terrain} differs from the unoccluded study, got {digest}, expected {expected}"
            )
        origin = report[terrain]["csv"]
        data = {"trials": len(rows), "canonical_sha256": digest, "source_csv": origin}
        if source:
            java = (source / terrain / "runs.csv").read_bytes()
            original = parse_java(java)
            if (
                earlier.digest(java) != origin
                or earlier.canonical(original) != expected
            ):
                raise ValueError(f"{terrain} differs from the locked reference")
            error = max(
                abs(float(r[20]) - float(original[k][20])) for k, r in rows.items()
            )
            if error > 1e-12:
                raise ValueError("Position drift")
            data["max_abs_progress_error"] = error
        result[terrain] = data
        print(f"{terrain} matched {len(rows)} Java trajectories")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("program", type=Path)
    p.add_argument("--java", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    summary = compare(args.program, args.java)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
