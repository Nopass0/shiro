"""Reconstruct both beacons test traces in order. Only original software UI
frames, microphone and playout are used, with test labels outside the client.
"""

import itertools
import json
import subprocess
import tempfile
from argparse import ArgumentParser
from bisect import bisect_right
from pathlib import Path

from bench.beacons_report import audio

HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1184
PlayResY: 956
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Left,DejaVu Sans,25,&H00EEEAE5,&H00EEEAE5,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,22,22,11,1
Style: Right,DejaVu Sans,24,&H00F2C692,&H00F2C692,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,9,22,22,12,1
Style: Bottom,DejaVu Sans,27,&H00C7F18C,&H00C7F18C,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,1,22,22,19,1
Style: Summary,DejaVu Sans,25,&H00A8D9FF,&H00A8D9FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,3,22,22,20,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def stamp(ms):
    t = round(ms / 10)
    assert 0 <= t < 6000
    return f"0:00:{t // 100:02}.{t % 100:02}"


def event(start, end, style, text):
    assert not any(c in text for c in "\n\r{}\\")
    return f"Dialogue: 0,{stamp(start)},{stamp(end)},{style},,0,0,0,,{text}\n"


def collect(source, label):
    frames = []
    script = HEADER
    base = 0
    for case, rate in (("mixed", "5–20 Гц"), ("slow", "5 Гц")):
        folder = source / case
        overlaps = []
        report = audio(folder, overlaps=overlaps)
        assert report["stale_action"] == report["post_stop"] == 0
        d = json.loads((folder / "result.json").read_text(encoding="utf8"))
        cues = folder / "input.json"
        if not cues.exists():
            cues = folder.with_suffix(".json")
        tests = json.loads(cues.read_text(encoding="utf8"))["items"]
        paths = sorted(folder.glob("f[0-9][0-9][0-9][0-9][0-9][0-9].png"))
        stamps = [int(p.stem[1:]) for p in paths]
        assert stamps and stamps[0] == 0 and d["length_ms"] - stamps[-1] < 300
        # 25 Hz sample-and-hold. Frame timestamps reflect starts of UI passes.
        start = base
        end = start + d["length_ms"]
        while len(frames) * 40 < end:
            i = bisect_right(stamps, len(frames) * 40 - start) - 1
            frames.append(paths[i])
        script += event(
            start, end, "Left", f"Маяки     /     {label}     /     камера {rate}"
        )
        script += event(start, end, "Right", "Синтетический микрофон  ·  Ши́ро на CPU")
        script += event(
            start, start + tests[0]["onset_ms"] - 90, "Bottom", "Новый заезд"
        )
        for i, cue in enumerate(tests):
            t0 = start + cue["onset_ms"] - 90
            t1 = start + cue["offset_ms"] + 500
            if i == len(tests) - 1:
                t1 = start + report["halted_ms"]
            script += event(t0, t1, "Bottom", f"Вход    «{cue['text']}»")
            if i < len(d["heard"]):
                _, done, _raw, vote = d["heard"][i]
                if vote is None:
                    script += event(
                        start + done,
                        start + tests[i + 1]["onset_ms"] - 120,
                        "Bottom",
                        "Не команда. Цель не меняется.",
                    )
                elif 100 <= vote < 106:
                    row = report["turns"][i]
                    assert "apply_goal" in row
                    ms = round(row["apply_from_offset_ms"])
                    script += event(
                        start + cue["offset_ms"] + ms,
                        start + tests[i + 1]["onset_ms"] - 120,
                        "Bottom",
                        f"Цель принята через {ms} мс после фразы",
                    )
        stop = round(report["stop_from_onset_ms"])
        script += event(
            start + report["halted_ms"],
            end,
            "Bottom",
            f"Стоп через {stop} мс от начала слова",
        )
        hits = report["last_hits"]
        errs = report["last_errors"]
        n = report["confirmed_forward_turn"]
        # The count advances only when a non-silent, actually dispatched
        # playout callback and a moving turn coincide. Keep it cumulative.
        changes = [0] + [t for t, _ in overlaps] + [report["halted_ms"]]
        for tick, (a, b) in enumerate(itertools.pairwise(changes)):
            script += event(
                start + a,
                start + b,
                "Summary",
                f"Речь + W + поворот    × {tick}",
            )
        script += event(
            start + report["halted_ms"],
            end,
            "Summary",
            f"Цели  {hits}   ·   Ошибки  {errs}   ·   Совпадения  {n}",
        )
        base = end
    return script, frames


def render(source, path, label):
    script, frames = collect(source, label)
    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "timing.ass").write_text(script, encoding="utf8")
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-n",
            "-threads",
            "1",
            "-filter_complex_threads",
            "1",
            "-f",
            "image2pipe",
            "-framerate",
            "25",
            "-vcodec",
            "png",
            "-i",
            "-",
            "-i",
            str((source / "mixed" / "session.wav").resolve()),
            "-i",
            str((source / "slow" / "session.wav").resolve()),
            "-filter_complex",
            (
                "[0:v]pad=1184:956:0:48:color=0x161F32,ass=timing.ass[v];"
                "[1:a][2:a]concat=n=2:v=0:a=1,pan=mono|c0=0.94*c0+0.78*c1,alimiter=limit=0.90:latency=1:level=0[a]"
            ),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "112k",
            str(path.resolve()),
        ]
        with subprocess.Popen(cmd, cwd=folder, stdin=subprocess.PIPE) as p:
            for frame in frames:
                p.stdin.write(frame.read_bytes())
            p.stdin.close()
            if p.wait():
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("path", type=Path)
    ap.add_argument("--label", required=True)
    ns = ap.parse_args()
    render(ns.source, ns.path, ns.label)
