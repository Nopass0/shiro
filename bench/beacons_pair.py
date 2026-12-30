"""Run the same Windows client test with a frozen, mirrored scheduling order.

No desktop/microphone access, external files, account credentials or elevation.
Use only in the manually dispatched staging lab. Persist summaries even on
a failed test, and fail the check if a result is missing or invalid.
"""

import argparse
import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.beacons_report import audio, quant

STYLES = ("plain", "priority", "both")
ORDER = (
    ("mixed", STYLES),
    ("slow", STYLES[::-1]),
    ("slow", STYLES),
    ("mixed", STYLES[::-1]),
)
CLOCK = tuple(
    (mode, ("plain", "clock") if styles[0] == "plain" else ("clock", "plain"))
    for mode, styles in ORDER
)
ENDPOINT = tuple(
    (mode, ("off", "on") if styles[0] == "plain" else ("on", "off"))
    for mode, styles in ORDER
)
EXPECTED = {
    "mixed": [108, 103, 109, 104],
    "slow": [None, 104, 110],
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(folder, style):
    raw = json.loads((folder / "result.json").read_text(encoding="utf8"))
    rate = folder.name
    assert raw["probe"] == style and rate in EXPECTED
    assert raw["speaker"]["processor_limit"] == 2
    assert raw["packet_priority"] == int(style in {"priority", "both"})
    ticks = np.asarray(raw["packet_delay_us"])
    assert ticks.ndim == 2 and ticks.shape[1] == 3 and 200 < len(ticks) <= 600
    assert np.all(ticks >= 0) and np.all(np.diff(ticks[:, 0]) > 0)
    active, windows = raw["load"]
    assert active and windows
    report = audio(folder)
    time_index = raw["columns"].index("ready_ms")
    delta = np.diff([x[time_index] for x in raw["motion"]])
    assert len(delta)
    firsts = report["turns"][:-1]
    row = {
        "case": rate,
        "mode": style,
        "load_windows": windows,
        "work_chunks": active,
        "packets": len(ticks),
        "missing_inside": int(ticks[-1, 0] - ticks[0, 0] + 1 - len(ticks)),
        "packet_queue_us": quant(ticks[:, 1]),
        "packet_service_us": quant(ticks[:, 2]),
        "motor_deviation_ms": quant(np.abs(delta - 50)),
        "motor_late_10ms": int((delta > 60).sum()),
        "motor_late_25ms": int((delta > 75).sum()),
        "speech_correct": all(
            t["votes"] == [expected]
            for t, expected in zip(firsts, EXPECTED[rate], strict=True)
        ),
        "choice_ms": [
            t.get("apply_from_offset_ms")
            for t in firsts
            if t.get("apply_goal") is not None
        ],
        "reply_ms": [t.get("reply_from_offset_ms") for t in firsts],
        "stop_ms": report.get("stop_from_onset_ms"),
        "stop_end_ms": report.get("stop_from_offset_ms"),
        "early_stops": raw.get("summary", {}).get("early_stop_count", 0),
    }
    for name in (
        "callback_late_ms",
        "last_hits",
        "last_errors",
        "confirmed_forward_turn",
        "confirmed_takeoff_turn",
        "lost_capture",
        "lost_transport",
        "lost_output",
        "stale_action",
        "post_stop",
        "audio_warning",
    ):
        row[name] = report[name]
    return row


def compare(rows, clock_only=False):
    # For a production change require at least a 15% p95 gain in three
    # of four matched pairs, and no appreciable safety or speech regression.
    pairs = []
    checks = (
        ("plain", "priority", "packet_queue_us"),
        ("priority", "both", "motor_deviation_ms"),
    )
    if clock_only:
        checks = (("plain", "clock", "motor_deviation_ms"),)
    for old, new, metric in checks:
        wins = 0
        guarded = True
        audit = []
        for block in range(4):
            a, b = (
                {r["mode"]: r for r in rows if r["block"] == block}[k]
                for k in (old, new)
            )
            assert a["case"] == b["case"] == ORDER[block][0]
            win = a[metric]["95"] > 0 and b[metric]["95"] <= 0.85 * a[metric]["95"]
            stable = (
                a["ok"]
                and b["ok"]
                and b["stop_ms"] <= a["stop_ms"] + 150
                and b["callback_late_ms"]["95"]
                <= max(2, a["callback_late_ms"]["95"] + 1)
                and b["last_hits"] + 1 >= a["last_hits"]
                and b["last_errors"] <= a["last_errors"]
                and b["load_windows"] >= 0.94 * a["load_windows"]
            )
            wins += int(win)
            guarded = guarded and stable
            audit.append({"block": block, "metric_win": win, "stable": stable})
        pairs.append(
            {
                "old": old,
                "candidate": new,
                "metric": metric,
                "p95_wins": wins,
                "safe_pairs": guarded,
                "meets_gate": guarded and wins >= 3,
                "checks": audit,
            }
        )
    return pairs


def endpoints(rows):
    """Same baseline timer + input. Allow fewer points after an earlier halt."""
    checks = []
    for block, (case, _) in enumerate(ENDPOINT):
        pair = {r["endpoint"]: r for r in rows if r["block"] == block}
        a, b = pair["off"], pair["on"]
        assert a["case"] == b["case"] == case and a["mode"] == b["mode"] == "plain"
        diff = None
        if a["stop_ms"] is not None and b["stop_ms"] is not None:
            diff = round(a["stop_ms"] - b["stop_ms"], 1)
        stable = bool(
            a["ok"]
            and b["ok"]
            and not a["early_stops"]
            and b["early_stops"] <= 1
            and diff is not None
            and diff >= -50
            and b["last_errors"] <= a["last_errors"]
            and b["callback_late_ms"]["95"] <= max(3, a["callback_late_ms"]["95"] + 1)
            and b["load_windows"] >= 0.94 * a["load_windows"]
        )
        checks.append(
            {
                "block": block,
                "case": case,
                "stable": stable,
                "saved_ms": diff,
                "win": bool(diff is not None and diff >= 100 and b["early_stops"] == 1),
            }
        )
    return {
        "checks": checks,
        "meets_gate": all(c["stable"] for c in checks)
        and sum(c["win"] for c in checks) >= 3,
    }


def run(exe, base, out, clock_only=False, endpoint=False):
    assert os.name == "nt" and exe.is_file() and not out.exists()
    out.parent.mkdir(exist_ok=True, parents=True)
    run_info = {"binary": digest(exe), "mic": {}, "rows": []}
    rows = run_info["rows"]
    for mode in EXPECTED:
        pin = json.loads((base / f"{mode}.json").read_text(encoding="utf8"))["hash"]
        assert pin == digest(base / f"{mode}.pcm")
        run_info["mic"][mode] = pin
    order = ENDPOINT if endpoint else CLOCK if clock_only else ORDER
    for block, (mode, styles) in enumerate(order):
        for keycode in styles:
            style = "plain" if endpoint else keycode
            path = base / mode
            # The reference run is already in staging. Never count stale data.
            for key in ("result.json", "session.wav"):
                (path / key).unlink(missing_ok=True)
            config = {
                **os.environ,
                "SHIRO_LAB_PLAYBACK": "1",
                "SHIRO_BEACON_CASE": mode,
                "SHIRO_BEACON_INPUTS": str(base),
                "SHIRO_BEACON_IMAGES": "0",
                "SHIRO_BEACON_PROBE": style,
            }
            if endpoint:
                config["SHIRO_BEACON_ENDPOINT"] = keycode
            result = subprocess.run(
                [
                    str(exe),
                    "beacon_voice_live",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ],
                env=config,
                timeout=100,
                check=False,
            )
            row = measure(path, style)
            if endpoint:
                row["endpoint"] = keycode
            row["block"] = block
            row["ok"] = bool(
                result.returncode == 0
                and row["speech_correct"]
                and row["confirmed_forward_turn"]
                and not row["audio_warning"]
                and not any(
                    row[k]
                    for k in (
                        "missing_inside",
                        "lost_capture",
                        "lost_transport",
                        "lost_output",
                        "stale_action",
                        "post_stop",
                    )
                )
                and row["stop_ms"] is not None
                and None not in row["reply_ms"]
            )
            rows.append(row)
            out.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf8")
            print("beacons", block, mode, style, "pass", row["ok"], flush=True)
    run_info["comparison"] = endpoints(rows) if endpoint else compare(rows, clock_only)
    out.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf8")
    if not all(r["ok"] for r in rows):
        raise RuntimeError("voice or movement checks failed under load")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exe", type=Path)
    p.add_argument("out", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--clock-only", action="store_true")
    group.add_argument("--endpoint", action="store_true")
    args = p.parse_args()
    run(args.exe, Path("runs/beacon-audio"), args.out, args.clock_only, args.endpoint)
