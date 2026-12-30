"""Merge frozen stage results from windows_help_fit and windows_help_path."""

import argparse
import hashlib
import json
from pathlib import Path


def load(src, name):
    return json.loads((src / (name + ".json")).read_text("utf8"))


def compile_results(src, dest):
    result = {
        "model_sha256": hashlib.sha256(
            (src / "windows_help.npz").read_bytes()
        ).hexdigest(),
        "fit": load(src, "fit"),
        "protocol": "Russian authored prompts. Test and transfer were used for feature design. Check was run once before the final exclusions. Replays include those changes.",
        "first_worker_check": load(src, "check-path"),
        "replays": {
            name: {
                "standalone": load(src, name),
                "worker": load(src, name + "-shipped"),
            }
            for name in ("test", "transfer", "check")
        },
    }
    dest.write_text(json.dumps(result, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    compile_results(args.src, args.dest)
