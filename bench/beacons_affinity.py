"""Compare all recorded calls, including overruns and failed assertions."""

import argparse
import json
from pathlib import Path

from bench.beacons_report import audio


def summarize(folder):
    results = {}
    for profile, seats in (
        ("play", 3),
        ("replay3", 3),
        ("replay", 2),
        ("alone", 1),
        ("opt3", 3),
        ("opt2", 2),
        ("opt1", 1),
        ("opt2b", 2),
        ("opt3b", 3),
        ("opt2c", 2),
    ):
        experiment = folder / profile
        if not experiment.is_dir():
            continue
        runs = {}
        for mode in ("mixed", "slow"):
            label = mode if profile == "play" else f"{profile}-{mode}"
            case = experiment / mode
            log = folder / f"log-{label}"
            if not log.exists():
                raise RuntimeError(f"Missing log for {label}")
            passed = "test result: ok. 1 passed" in log.read_text()
            if not (case / "result.json").is_file():
                runs[mode] = {"passed": False, "result_missing": True}
                continue
            report = audio(case)
            data = json.loads((case / "result.json").read_text())
            assert report["worker_threads"]["processor_limit"] == seats
            row = {
                k: report[k]
                for k in (
                    "last_hits",
                    "last_errors",
                    "ticks",
                    "changes",
                    "jumps",
                    "confirmed_forward_turn",
                    "confirmed_takeoff_turn",
                    "post_stop",
                    "stale_action",
                    "halted_ms",
                    "audio_warning",
                    "stopped_before_request",
                )
            }
            for k in (
                "lost_capture",
                "lost_transport",
                "lost_output",
                "stop_from_onset_ms",
            ):
                row[k] = report.get(k)
            row["passed"] = passed
            row["backlog_blocks"] = data["audio"]["max_backlog"]
            row["replies_ms"] = [
                t.get("reply_from_offset_ms") for t in report["turns"][:-1]
            ]
            row["apply_ms"] = [
                t.get("apply_from_offset_ms")
                for t in report["turns"][:-1]
                if t.get("apply_goal") is not None
            ]
            row["votes"] = [t["votes"] for t in report["turns"]]
            for k in (
                "callback_late_ms",
                "motor_delta_ms",
                "choice_wall_us",
                "max_ui_draw_ms",
            ):
                row[k] = report[k]
            snapshots = []
            for phase in ("before", "after"):
                f = folder / f"{profile}-{mode}.{phase}"
                if f.exists():
                    snapshots.append(
                        {
                            k: int(v)
                            for k, v in (l.split() for l in f.read_text().splitlines())
                        }
                    )
            if len(snapshots) == 2:
                row["cgroup_total"] = {
                    k: snapshots[1][k] - snapshots[0][k]
                    for k in ("nr_periods", "nr_throttled", "throttled_usec")
                }
            runs[mode] = row
        results[profile] = {
            "logical_cpu": seats,
            "optimized_chase": profile.startswith("opt"),
            "runs": runs,
        }
    if not results:
        raise ValueError("No trials found")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("path", type=Path)
    ns = ap.parse_args()
    out = summarize(ns.source)
    ns.path.write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
