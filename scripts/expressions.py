"""Cut approved vocal gestures from the private studio takes. No voice IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TAKES = {
    "feel1": {
        2: "ponder",
        3: "ack",
        4: "trick",
        5: "delight",
        6: "cheer",
        7: "mumble",
        9: "surprise",
        10: "relief",
        11: "works",
        12: "laugh",
        13: "hmm",
        14: "support",
        15: "oops",
        16: "retry",
        17: "tired",
        18: "whisper",
        19: "aha",
        20: "giggle",
        21: "call",
        22: "here",
    },
    "shirolive": {
        9: "hello",
        2: "name",
        7: "link",
        12: "greeting",
        4: "start",
        13: "meet",
        10: "present",
        11: "stress",
    },
    "shiro": {
        5: "warm",
        6: "invite",
        7: "see",
        8: "aha_full",
        9: "show",
        11: "guess",
        12: "steady",
        13: "ready",
        14: "wonder",
        15: "right",
        16: "idea",
        17: "break",
        18: "think",
        19: "continue",
        21: "win",
        22: "welcome",
    },
    "tones": {
        0: "found_neutral",
        1: "found_fun",
        3: "found_hush",
        4: "scream",
        5: "cliff",
        6: "effort",
        7: "groan",
        8: "grunt",
        9: "tut",
        10: "tsk",
        11: "trill",
        12: "gasp",
        13: "burst",
        14: "shy",
        15: "serious",
        16: "secret",
        17: "joking",
        18: "yawn",
        19: "ahem",
        20: "sniff",
        21: "puff",
        22: "count",
        23: "go",
        24: "quiet",
    },
    "foley": {
        0: "whistle",
        2: "swoop",
        4: "sigh",
        7: "clicks",
        10: "pops",
        11: "breathe",
        12: "whistle_low",
    },
}
LEVELS = {
    "scream": -20,
    "go": -18,
    "cliff": -18,
    "found_hush": -23,
    "count": -23,
    "quiet": -23,
    "gasp": -21,
    "tut": -27,
    "trill": -22,
    "sniff": -23,
    "puff": -24,
    "whisper": -22,
    "tired": -22,
    "mumble": -22,
    "sigh": -21,
    "cheer": -16,
    "call": -16,
    "whistle": -25,
    "whistle_low": -24,
    "swoop": -24,
    "clicks": -28,
    "pops": -24,
}


def render(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, table in TAKES.items():
        x, sr = sf.read(folder / (name + ".wav"), always_2d=True)
        x = resample_poly(x.mean(1), 24000, sr)
        lines = json.loads((folder / (name + ".json")).read_text(encoding="utf8"))
        for index, key in table.items():
            row = lines[index]
            a, b = (
                round(24000 * (row["start"] - 0.21)),
                round(24000 * (row["end"] + 0.26)),
            )
            if key in {"trill", "gasp", "sniff", "tut", "ahem"}:
                left, right = {
                    "trill": (30.86, 32.3),
                    "gasp": (32.76, 33.7),
                    "sniff": (56.0, 56.9),
                    "tut": (25.5, 26.56),
                    "ahem": (53.4, 54.6),
                }[key]
                a, b = round(left * 24000), round(right * 24000)
            wave = x[a:b].copy()
            bins = (wave[: len(wave) // 240 * 240].reshape(-1, 240) ** 2).mean(1) ** 0.5
            voiced = np.flatnonzero(bins > max(bins.max() * 0.009, 0.0001))
            if len(voiced) == 0:
                raise ValueError(key)
            y = wave[
                max(0, (int(voiced[0]) - 4) * 240) : (int(voiced[-1]) + 11) * 240
            ].copy()
            active = bins[bins > bins.max() * 0.10]
            y *= min(
                12.0,
                0.87 / max(0.0001, np.max(abs(y))),
                10 ** (LEVELS.get(key, -19) / 20) / np.sqrt(np.mean(active**2)),
            )
            y[:140] *= np.linspace(0.0, 1.0, 140)
            y[-480:] *= np.linspace(1.0, 0.0, 480)
            print(key, round(len(y) / 24000, 3), round(abs(y).max(), 3))
            sf.write(out / (key + ".wav"), y, 24000, "PCM_16")
    y, sr = sf.read(out / "laugh.wav")
    y = y[: int(0.81 * sr)].copy()
    y[-780:] *= np.linspace(1.0, 0.0, 780)
    sf.write(out / "chuckle.wav", y, sr, "PCM_16")


def montage(src, keys, dst):
    audio = []
    for key in keys:
        y, sr = sf.read(src / (key + ".wav"))
        assert sr == 24000 and y.ndim == 1
        audio.extend([y, np.zeros(7100)])
    sf.write(dst, np.concatenate(audio), 24000, "PCM_16")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("assets/voice"))
    a = p.parse_args()
    render(a.folder, a.out)
