"""Test suppression of spurious double «я» at the head of a live sentence.

Each adjustment lives on the predicted grapheme clock. The quiet side voice
can form in a region labeled as a blank and spread across the next letter.
No post-hoc trimming, copying or playback of samples is involved.
"""

from __future__ import annotations

import argparse
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import find_peaks

from bench import voice_groups as audit
from bench.voice_pickup_board import SIGNATURE, board
from shira import mel_stream as ms
from shira.mel_links import noise_order
from shira.vocos import HOP

MODES = dict.fromkeys(
    ("plain", "same", "bounded", "guard"), ("expressive", False, False, "expressive")
)
PAIRS = tuple(("plain", k) for k in list(MODES)[1:])
RIVALS = dict.fromkeys(("stop", "more"), (r"^я ", ("я я ", "и я ", "а я ", "", "е я ")))
HEAD = re.compile(r"^я [пбтдкг][а-яё]+")
OLD = ms.initial_fricative


def correct(text, d, rate, mode):
    if not HEAD.match(text.replace("+", "")) or len(d) < 6:
        return d
    scale = rate / 1.09
    cut = round((18 if mode == "guard" else 16) * scale)
    a, b, c = d[:3]
    if a + b < cut or c < round(10 * scale):
        return d
    extra = a + b + c
    a, b = round(11 * scale), 1
    if mode in ("same", "guard"):
        c = extra - a - b
        if c > round(31 * scale):
            return d
    else:
        c = min(c, round(17 * scale))
        if (a + b + c - extra) % 2:
            c += 1
    if min(a, b, c) < 1:
        return d
    out = d.copy()
    out[:3] = a, b, c
    return out


@contextmanager
def experiment(voice, mode):
    def apply(text, d, rate):
        settings = voice.synth.settings
        d = OLD(text, d, rate)
        if (
            settings.get("marked")
            or settings.get("entering")
            or settings.get("following")
            or settings.get("cue")
            or settings.get("explicit")
            or settings.get("links") is not None
            or tuple(
                ms.mel_groups.locate(
                    text.replace("+", ""), ms.letters(text)[1], narrow=True
                )
            )
        ):
            return d
        out = correct(text, d, rate, mode)
        if out is not d:
            voice.synth._noise_order = noise_order(d, out)
        return out

    with patch.object(ms, "initial_fricative", apply):
        yield


def attack(y, clock):
    """Relative level and valley over the start only, without ASR thresholds."""
    power = np.mean(np.square(y.reshape(-1, HOP).astype("f")), axis=1)
    x = 10 * np.log10(np.maximum(1e-9, power / max(1.0, np.percentile(power, 93))))
    a = x[: min(len(x), clock + 4)]
    peaks = (
        find_peaks(
            np.r_[-45.0, a, -45.0],
            height=-20,
            prominence=5,
            distance=6,
        )[0]
        - 1
    )
    lo, hi = 0.0, 0.0
    if len(peaks) >= 2:
        i, j = peaks[:2]
        lo = float(min(a[i], a[j]) - np.min(a[i:j]))
        hi = float(a[j] - a[i])
    return {
        "head_frames": int(clock),
        "early_db": float(max(x[4:11])),
        "valley_db": round(lo, 3),
        "gap_db": round(hi, 3),
        "double": int(lo >= 6 and hi > 1.5),
    }


def count(rows):
    stats = {
        "units": len(rows),
        "gaps": sum(r["double"] for r in rows),
        "first_word_errors": sum(r["front"] for r in rows),
        "errors": sum(r["error_sum"] for r in rows),
    }
    return stats


def run(a, *, integrated=False):
    if integrated:
        from bench.voice_anchors import RIVALS as rivals
        from bench.voice_contacts_live_board import SIGNATURE as expected
        from bench.voice_contacts_live_board import board as chosen

        modes = {k: MODES["plain"] for k in ("plain", "installed")}
        pairs = (("plain", "installed"),)
        candidate = "installed"
        categories = ("head", "together")
        controls = {
            "ending": rivals["tap"],
            "beam": rivals["tap"],
            "velar": rivals["kz"],
            "head": RIVALS["stop"],
            "together": RIVALS["stop"],
        }

        @contextmanager
        def scope(voice, mode):
            with patch.object(voice, "contacts", True):
                yield
    else:
        chosen, expected = board, SIGNATURE
        scope, modes, pairs, controls = experiment, MODES, PAIRS, RIVALS
        candidate = "guard"
        categories = ("stop", "more")
    prompts = list(chosen())
    render = audit.render
    report = audit.report

    def traced(voice, group, style, text, rate):
        positions = []
        old = ms.stretch

        def clocks(d):
            positions.append(int(d[:2].sum()))
            return old(d)

        with patch.object(ms, "stretch", clocks):
            y, info = render(voice, group, style, text, rate)
        return y, {**info, **attack(y, positions[0])}

    def checked(data, **kw):
        rows = data["records"]
        for arm in rows.values():
            for i, (group, _, text, _) in enumerate(prompts):
                row = arm[i]
                if (
                    group in ("other", "protected")
                    and row["hash"] != rows["plain"][i]["hash"]
                ):
                    raise ValueError("changed negative control")
                head = audit.clean(text.replace("\u0301", "")).split()[:1]
                row["front"] = sum(
                    row[k].split()[:1] != head for k in ("hyp", "hyp_220")
                )
        result = report(data, **kw)
        result["heads"] = {}
        for key in categories:
            ids = [i for i, (g, *_) in enumerate(prompts) if g == key]
            changed = [
                i for i in ids if rows["plain"][i]["hash"] != rows[candidate][i]["hash"]
            ]
            result["heads"][key] = {
                name: {mode: count([r[i] for i in subset]) for mode, r in rows.items()}
                for name, subset in (("all", ids), (candidate, changed))
            }
        return result

    with (
        patch.dict(audit.RIVALS, controls),
        patch.object(audit, "render", traced),
        patch.object(audit, "report", checked),
    ):
        audit.run(
            a,
            prompts=prompts,
            expected=expected,
            modes=modes,
            pairs=pairs,
            scope=scope,
            tint=True,
            fingerprint={"pickup": list(modes)},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--integrated", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out is None:
        a.out = Path(
            "reports/voice_contacts_live.json"
            if a.integrated
            else "reports/voice_pickup.json"
        )
    run(a, integrated=a.integrated)


if __name__ == "__main__":
    main()
