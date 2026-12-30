"""Check all 2,880 trajectory summaries against the original held Java replay.

Run with Python 3.11+. Requires only the standard library. Never reads user data.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "reports/motion-pace-freeze.json"
BASELINE = ROOT / "reports/motion-pace-held.json"
# From the exact Java files listed by csv_sha256 in motion-pace-held.json.
# Sorting removes the randomized A/B run order. Counters remain integers.
CANONICAL = {
    "ordinary": "da5a14e146552443834050f8494635f1c794fd1edc0fc06ce535af65f6d30307",
    "perspective": "f2ade3d7566f5026bd6ce5b45e64ab131b1a0348e6fad9e8f3c44ff460c9ac2e",
}
HEADER = ("seed,start,stream,policy,ticks,finish,gates,contacts,blocked,leaps,"
          "turning_leaps,triples,actions,equal,equal_actions,dropped,before,after,"
          "stop,disarmed,progress,forward,jump,first,post_frozen").split(",")


def digest(source):
    return hashlib.sha256(source).hexdigest()


def parse(source):
    rows = csv.reader(io.StringIO(source.decode("ascii")))
    if next(rows, None) != HEADER:
        raise ValueError("Unexpected fields in rollouts")
    result = {}
    for row in rows:
        key = tuple(row[:4])
        if len(row) != len(HEADER) or key in result:
            raise ValueError(f"Invalid or duplicate row {key}")
        if not math.isfinite(float(row[20])):
            raise ValueError(f"Invalid progress {key}")
        result[key] = row
    if len(result) != 1440:
        raise ValueError(f"Expected 1440 unique summaries, got {len(result)}")
    return result


def canonical(rows):
    def record(row):
        return ",".join(row[:20] + [f"{float(row[20]):.10f}"] + row[21:]) + "\n"
    return digest("".join(record(rows[k]) for k in sorted(rows)).encode("ascii"))


def compare(exe, java=None, reader=None):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    held = json.loads(BASELINE.read_text(encoding="utf-8"))
    model = "models/motion/course.bin"
    if digest(LOCK.read_bytes().replace(b"\r\n", b"\n")) != held["locked"] or digest((ROOT / model).read_bytes()) != lock["sha256"][model]:
        raise ValueError("The evaluation or learned weights have changed")
    report = {"java_baseline": digest(BASELINE.read_bytes().replace(b"\r\n", b"\n")), "model": lock["sha256"][model]}
    for name, expected in CANONICAL.items():
        first, last = lock["new_maps"][name]
        if reader is None:
            output = subprocess.run([str(exe.resolve(strict=True)), str(first), str(last - first + 1)],
                                    check=True, timeout=540, stdout=subprocess.PIPE).stdout
        else:
            output = reader(name)
        rows = parse(output)
        signature = canonical(rows)
        if signature != expected:
            raise ValueError(f"{name}: mismatch against Java, got {signature}, expected {expected}")
        values = {"trials": len(rows), "sha256_sorted_progress_10_decimals": signature,
                  "java_original_csv": held[name]["csv_sha256"]}
        if java:
            ref = (java / name / "runs.csv").read_bytes()
            if digest(ref) != held[name]["csv_sha256"]:
                raise ValueError(f"{name}: unexpected Java source")
            original = parse(ref)
            if original.keys() != rows.keys() or canonical(original) != expected:
                raise ValueError(f"{name}: Java pairing failed")
            errors = [abs(float(r[20]) - float(original[k][20])) for k, r in rows.items()]
            values["max_abs_progress_error"] = max(errors)
            if max(errors) > 1e-12:
                raise ValueError(f"{name}: progress differs")
        report[name] = values
        print(f"{name}: {len(rows)} matching trajectories")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--java", type=Path, help="Original locked Java replay directory, optional")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = compare(args.executable, args.java)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
