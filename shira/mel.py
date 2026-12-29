"""Russian student speech. CPU-only preprocessing shared by training and runtime."""

from __future__ import annotations

import itertools

import numpy as np

from shira.pronounce import SYMBOLS, VOWELS

PERFORMANCES = ("joy", "curious", "playful", "serious", "calm", "annoyed")


def delivery_code(kind, intensity=1.0):
    x = np.zeros(6, np.float32)
    if kind in PERFORMANCES:
        x[PERFORMANCES.index(kind)] = np.float32(3.0 * intensity)
    return x


def letters(stress, dur=None):
    """Keep the stress mark on its vowel instead of making an empty phone."""
    text = stress.replace("+", "")
    n = len(text)
    ids = np.empty(n, np.int64)
    hints = np.zeros((n, 12), np.float32)
    j = 0
    for i, c in enumerate(stress):
        if c == "+":
            continue
        strong = c == "ё" or (i and stress[i - 1] == "+")
        ids[j] = SYMBOLS[c] + (40 if strong else 0)
        hints[j, :4] = c.isalpha(), c in VOWELS, bool(strong), c in ".,?!:"
        j += 1
    if not n or not hints[:, 0].any():
        raise ValueError("no Russian letters")
    idx = np.arange(n)
    for k, order in enumerate((slice(None), slice(None, None, -1))):
        h = hints[order]
        edge = np.where(h[:, 0] == 0, idx, -1)
        stop = np.where(h[:, 3] == 1, idx, -1)
        h[:, 4 + k] = np.minimum(idx - np.maximum.accumulate(edge), 10) / 6
        h[:, 6 + k] = np.exp(-(idx - np.maximum.accumulate(stop)) / 7)
    hints[:, 8] = idx / max(n - 1, 1)
    hints[:, 9] = min(n, 100) / 50
    hints[:, 10] = text[-1] == "?"
    hints[:, 11] = text[-1] == "!"
    if dur is None:
        return ids, hints
    d = np.asarray(dur)[[c != "+" for c in stress]]
    if d.sum() != np.sum(dur):
        raise ValueError("spoken stress marker")
    return ids, hints, d


def style_target(mel, hints):
    """Phrase-level low harmonic, spread, log level and phone-rate proxies."""
    bass = mel[:, 5:16]
    voiced = bass.max(1) > 0.5
    if voiced.sum() < 8:
        return np.zeros(4, np.float32)
    peaks = bass.argmax(1)[voiced] + 5
    speed = (len(mel) - min(hints[:, 3].sum() * 11, len(mel) * 0.25)) / max(
        1, hints[:, 0].sum()
    )
    return np.clip(
        np.array(
            [
                (peaks.mean() - 9.4) / 0.7,
                (peaks.std() - 1.7) / 0.4,
                (mel.max(1)[voiced].mean() - 2.52) / 0.24,
                (speed - 7.07) / 0.95,
            ],
            np.float32,
        ),
        -2.5,
        2.5,
    )


def stretch(d):
    """Phone index, centre phase, distance from phone boundaries and duration."""
    d = np.asarray(d, np.int32)
    i = np.repeat(np.arange(len(d)), d)
    right = np.cumsum(d)[i] - np.arange(len(i)) - 0.5
    span = d[i]
    left = span - right
    phase = left / span
    a = np.stack(
        (
            phase,
            1 - phase,
            np.sin(np.pi * phase),
            np.cos(np.pi * phase),
            np.exp(-left / 3),
            np.exp(-right / 3),
            np.log1p(span) - 2,
            0.1 * np.minimum(span, 24),
        ),
        1,
    )
    return i, a.astype(np.float32)


def durations(pred, hints, scale=1.0, *, text=None, phrasing=0.0):
    """Use a rounded cumulative clock to avoid systematic timing drift."""
    raw = np.clip(np.expm1(np.clip(np.asarray(pred).reshape(-1) + 2, 0, 4.2)), 0, 62)
    d = np.clip(raw * scale, np.where(hints[:, 0], 2, 0), 64)
    if phrasing:
        s = text.replace("+", "")
        if len(s) != len(d) or not 0.0 <= phrasing <= 1.0:
            raise ValueError("bad phrasing")
        # Compress only the tail. Keep the learned division of a pause between
        # its punctuation token and the following whitespace.
        for i, ch in enumerate(s):
            j = i + 1
            if ch in ".,!?:" and j < len(s):
                if s[j] == " ":
                    j += 1
                knee, slope = (11, 0.31) if ch in ",:" else (22, 0.45)
            elif ch == " " and i and s[i - 1].isalpha():
                knee, slope = 8, 0.48
            elif ch in "жшщфс":
                knee, slope = 14, 0.32
            else:
                continue
            length = d[i:j].sum()
            if length > knee:
                d[i:j] *= 1 - phrasing * (1 - slope) * (1 - knee / length)
    return np.diff(np.rint(np.cumsum(d)), prepend=0).astype(np.int64)


SPEECH = {
    "neutral": (0.0, 0.0, 0.0, 0.0),
    "joy": (0.65, 0.35, 0.25, -0.42),
    "playful": (0.84, 0.73, 0.15, -0.23),
    "curious": (0.45, 0.60, 0.10, -0.15),
    "serious": (-0.68, -0.44, 0.20, 0.24),
    "focused": (-0.28, -0.48, 0.15, -0.10),
    "calm": (-0.39, -0.45, -0.24, 0.38),
    "sad": (-0.80, -0.10, -0.65, 0.90),
    "annoyed": (0.16, 0.25, 0.85, -0.15),
    "surprised": (1.0, 0.88, 0.30, 0.0),
}


def segment(stress, limit=112):
    """Keep neighbouring sentences together, prefer whole clauses at the limit."""
    while len(stress) > limit:
        pos = max(stress.rfind(mark, limit // 3, limit) for mark in ".,!?")
        if pos < 0:
            pos = stress.rfind(" ", 1, limit)
        if pos <= 0:
            pos = limit - 1
        if stress[pos] == "+":
            pos -= 1
        piece = stress[: pos + 1].strip()
        if any(c.isalpha() for c in piece):
            yield piece
        stress = stress[pos + 1 :].lstrip()
    if any(c.isalpha() for c in stress):
        yield stress


class Synth:
    """Speech without a reference clip. The optional torch path is for development."""

    sample_rate = 24000

    def __init__(
        self,
        root,
        *,
        model=None,
        threads=2,
        accent=None,
        steps=8,
        temperature=0.84,
        rate=1.0,
        gain=1.0,
        controls=None,
        schedule=1.0,
        front=None,
    ):
        from pathlib import Path

        from shira.pronounce import Pronouncer
        from shira.vocos import Vocoder

        root = Path(root)
        self.front = front or Pronouncer(accent)
        self.settings = {
            "steps": steps,
            "temperature": temperature,
            "rate": rate,
            "gain": gain,
            "controls": controls,
            "schedule": schedule,
        }
        self.voc = Vocoder(root / "vocos.onnx", threads=threads)
        self.net = None
        if model is not None:
            import torch

            from shira.mel_model import load

            torch.set_num_threads(threads)
            self.net = load(model).requires_grad_(False)
            self.residual = self.net.config["residual"]
            self.acting = self.net.config.get("acting", False)
        else:
            from shira.ocr import session

            self.enc = session(root / "text.onnx", threads)
            self.acting = (
                self.enc.get_modelmeta().custom_metadata_map.get("controls") == "10"
            )
            self.prior = session(root / "prior.onnx", threads)
            self.flow = session(root / "flow.onnx", threads)
            self.residual = (
                self.flow.get_modelmeta().custom_metadata_map.get("residual") == "1"
            )

    def prepare(self, style="neutral"):
        list(self.stream("Так.", style, seed=33))

    def controls(self, style):
        ctrl = self.settings.get("controls")
        if ctrl is None:
            ctrl = SPEECH.get(style, SPEECH["neutral"])
        ctrl = np.asarray(ctrl, np.float32).reshape(1, 4)
        if not np.isfinite(ctrl).all():
            raise ValueError("bad speech controls")
        x = np.clip(ctrl, -2, 2)
        if getattr(self, "acting", False):
            code = self.settings.get("acting_code")
            if code is None:
                code = delivery_code(style, self.settings.get("acting_gain", 1.0))
            else:
                code = np.asarray(code, dtype="f")
                if (
                    code.shape != (6,)
                    or not np.all((code >= 0) & (code <= 3))
                    or code.sum() > 3.00001
                ):
                    raise ValueError("invalid acting control vector")
            x = np.concatenate((x, code[None]), axis=1)
        return x

    def sentence(self, s, style, rng, cancel, timing=None):
        ids, hints = letters(s)
        cfg = self.settings
        args = {"ids": ids[None], "hints": hints[None], "style": self.controls(style)}
        if self.net is not None:
            import torch

            x, d = self.net.encode(
                *(torch.from_numpy(a) for a in args.values()),
                torch.ones((1, len(ids), 1)),
            )
            d = d.numpy()
        else:
            x, d = self.enc.run(None, args)
        spans = (
            durations(d, hints, cfg["rate"], text=s, phrasing=cfg.get("phrasing", 0.0))
            if timing is None
            else timing
        )
        i, a = stretch(spans)
        n = len(i)
        if not 2 <= n <= 2048:
            raise ValueError("bad duration")
        if n % 2:
            i = np.append(i, i[-1])
            a = np.vstack([a, a[-1]])
        if cancel():
            return None
        if self.net is not None:
            mask = torch.ones(1, len(i), 1)
            cond, prior = self.net.condition(
                x, torch.from_numpy(i[None]), torch.from_numpy(a[None]), mask
            )
            prior = prior.numpy()
        else:
            cond, prior = self.prior.run(
                None, {"features": x, "indices": i[None], "phase": a[None]}
            )
        steps = cfg["steps"]
        if steps == 0:
            spec = prior
        else:
            spec = rng.standard_normal(prior.shape, dtype=np.float32) * np.float32(
                cfg["temperature"]
            )
            ts = np.linspace(0, 1, steps + 1, dtype=np.float32) ** np.float32(
                cfg["schedule"]
            )
            for t, end in itertools.pairwise(ts):
                if cancel():
                    return None
                v = np.full((1, 1, 1), t, np.float32)
                if self.net is not None:
                    vel = self.net.predict(
                        cond, torch.from_numpy(spec), torch.from_numpy(v), mask[:, ::2]
                    ).numpy()
                else:
                    vel = self.flow.run(
                        None, {"context": cond, "state": spec, "time": v}
                    )[0]
                spec += vel * (end - t)
            if self.residual:
                spec = prior + 0.5 * spec
        y = spec.reshape(-1, 100)[:n] * 2 - 2
        if not np.isfinite(y).all():
            raise ValueError("invalid mel prediction")
        return np.clip(y, -11.625, 5.375)

    def stream(self, text, style="neutral", seed=None, cancel=None):
        rng = np.random.default_rng(seed)
        stop = cancel or (lambda: False)
        for s in segment(self.front.stress(text)):
            if stop():
                return
            mel = self.sentence(s, style, rng, stop)
            if mel is None or stop():
                return
            for part in self.voc.stream(mel, stop):
                yield part * np.float32(self.settings["gain"])
