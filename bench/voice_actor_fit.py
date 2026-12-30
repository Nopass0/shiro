"""Train a clock-preserving encoder adapter on the original single-speaker takes.

Use cl15 as a frozen differentiable renderer. First teach the text features
the speaker's relative pitch intervals on a shared grapheme clock. Then
differentiate through a common noise path, four flow iterations, the reader
and Vocos. The result contains neither text nor acoustic examples.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as tf
from torch import nn

from bench.voice_actor import BOUNDS, VERSION, Actor, letter_marks
from bench.voice_adapter_fit import reader
from bench.voice_clock import ROOT, digest
from bench.voice_dialogue import args_for, render
from bench.voice_flow_probe import SEED as WAVE_SEED
from bench.voice_flow_probe import data, paired, voice
from bench.voice_links import save
from bench.voice_prosody_fit import (
    VOCOS_SHA,
    VOICE,
    C,
    autocorr,
    avg,
    box,
    flow,
    gate,
    level,
    listen,
    norm,
    robust,
    slope,
    spectral,
)
from shira.intonation import basis, hints
from shira.mel import delivery_code, letters
from shira.mel_emphasis import SOURCE
from shira.mel_model import load
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import interpretation
from shira.optim import ShiraStep
from shira.russian_flow import Voc

SEED = 816481
READER_SHA = "b9c416cbef5ecef1e0797189727f283ffc85d91d5c8ff8e32b1e589023389ee8"
READOUT_SHA = "40958c291a58fd3350094b070665f862fa9f77c8645f84ba9c316ba40eea7b9b"
PROFILE_SHA = "99ddccdc2873320a8400687f03bfaeccd8d0efe27e4f8ab5983bb366a1578ea3"


def direct_pairs(root, takes, base):
    """Round-trip through half precision, without persisting the private pairs."""
    v = voice(base)
    for j, g, s, t, ids, h, d, real, _ in data(root, takes):
        if g not in ("train", "dev"):
            continue
        c, p = paired(v, s, t, ids, h, d)
        w = render(v.synth, c, p, WAVE_SEED + j, int(d.sum()))
        yield {
            "g": g,
            "s": s,
            "t": t,
            "d": d,
            "real": real.astype("f2"),
            "c": c[0].astype("f2"),
            "p": p[0].astype("f2"),
            "q": v.dialogue.estimate(c).astype("f2"),
            "w": w.astype("f2"),
        }


class Session:
    def __init__(self):
        self.profile = VoiceProfile.load(Path("models/voice_profile.npz"), SOURCE)
        with np.load("models/voice_dialogue.npz") as f:
            self.readout = torch.tensor(f["readout"].astype("f"))
        if self.profile is None:
            raise ValueError("missing cl15 profile")
        self.cl = load(VOICE).eval().requires_grad_(False)
        self.base = basis("cpu")

    def code(self, s):
        u = self.profile.controls(s, interpretation(s, 0, None)[1])
        u[1] *= 0.78
        return np.r_[u, delivery_code(s, 0.60 if s == "playful" else 1.0)]

    def samples(self, records):
        for r in records:
            if str(r["g"]) not in ("train", "dev"):
                continue
            t = str(r["t"])
            s = str(r["s"])
            d = r["d"].astype("i")
            ids, h = letters(t)
            u = t.replace("+", "")
            a = args_for(None, d)
            st = self.code(s)
            m = np.ones((len(r["c"]), 1), "f")

            def arr(frames):
                z = frames.astype("f")
                if len(z) % 2:
                    z = np.vstack([z, z[-1]])
                return z.reshape(-1, 200)

            w = arr(r["w"])
            real = arr(r["real"])
            y = hints(
                (torch.tensor(real)[None] + 2) * 0.5,
                torch.ones(1, len(real) * 2, 1),
                self.base,
            )[0].numpy()
            features = letter_marks(u, h, st)
            # Per-letter entries and per-pair entries. Repeat an odd final phone.
            group = {
                "ids": ids[:, None],
                "h": h,
                "style": st[None],
                "valid": np.ones((len(ids), 1), "f"),
                "features": features,
            }
            extra = {
                "ix": a["indices"].reshape(-1, 2),
                "phase": a["phase"].reshape(-1, 16),
            }
            target = {
                "m": m,
                "q": r["q"].astype("f"),
                "c": r["c"].astype("f"),
                "p": r["p"].astype("f"),
                "w": w,
                "r": real,
                "y": y,
            }
            e = {
                k: torch.tensor(
                    v, dtype=torch.long if k in ("ix", "ids") else torch.float32
                )
                for k, v in dict(**group, **extra, **target).items()
            }
            yield str(r["g"]), e

    @torch.no_grad()
    def prepare(self, records):
        groups = defaultdict(list)
        basis0 = []
        for name, row in self.samples(records):
            z = {k: v[None] for k, v in row.items()}
            x = encode(self.cl, z, z["style"][:, 0])
            c, p = project(self.cl, x, z)
            row["x"] = x[0]
            row["c0"] = c[0]
            row["p0"] = p[0]
            groups[name].append(row)
            if name == "train":
                ctrl = z["style"][:, 0]
                variants = (ctrl + torch.eye(10)[:4] * 0.5).clamp(max=3.0)
                a = {k: v.expand(4, -1, -1) for k, v in z.items()}
                y = encode(self.cl, a, variants)
                basis0.append((y - x).mean(1) * 2.0)
        if len(groups["train"]) != 105 or len(groups["dev"]) != 23:
            raise ValueError("unexpected direct split")
        return groups, torch.stack(basis0).mean(0)


def encode(cl, b, code):
    x, _ = cl.encode(b["ids"][:, :, 0], b["h"], code, b["valid"])
    return x


def project(cl, x, b):
    n = len(x)
    return cl.condition(
        x,
        b["ix"].view(n, -1),
        b["phase"].view(n, -1, 8),
        b["m"].repeat_interleave(2, 1),
    )


def collate(rows, index):
    def size(k, z):
        if k in ("ids", "h", "valid", "x", "features"):
            return len(z["ids"])
        if k == "style":
            return 1
        return len(z["m"])

    block = [rows[i] for i in index]

    def one(k):
        n = max(size(k, z) for z in block)
        return torch.stack([tf.pad(z[k], (0, 0, 0, n - size(k, z))) for z in block])

    return {k: one(k) for k in block[0]}


class Brush(nn.Module):
    """Learn global controls and local displacements in encoder coordinates."""

    def __init__(self, axis):
        super().__init__()
        self.axis = axis
        self.base = nn.Parameter(torch.zeros(4))
        self.register_buffer("bounds", torch.tensor(BOUNDS))
        self.map = nn.Linear(37, 20)
        self.group = nn.Linear(60, 20)
        self.head = nn.Linear(20, 4)
        nn.init.normal_(self.head.weight, std=0.003)
        nn.init.zeros_(self.head.bias)
        self.lex = nn.Linear(256, 20, bias=False)
        self.extra = nn.Linear(20, 256)
        nn.init.normal_(self.extra.weight, std=0.002)
        nn.init.zeros_(self.extra.bias)

    def forward(self, sess, b, factor):
        offset = self.base.tanh() * self.bounds * factor
        st = b["style"][:, 0]
        ctrl = torch.cat(((st[:, :4] + offset).clamp(-2.0, 2.0), st[:, 4:]), -1)
        m = b["valid"]
        x = encode(sess.cl, b, ctrl)
        reg = offset.square().mean() * 0.022
        z = self.map(b["features"])
        z = z + 0.60 * self.lex(b["x"])
        z = z.tanh() * m
        u = (
            z
            + 0.82 * self.group(torch.cat((z, box(z, 2), box(z, 8)), dim=-1)).tanh() * m
        )
        action = self.head(u).tanh() * self.bounds * factor
        local = (0.61 * action + 0.36 * box(action, 1)) * m
        x = x + local @ self.axis
        reg = (
            reg
            + 0.031 * avg(action.square(), m)
            + 0.054 * avg(slope(action, 1).square(), m[:, 1:])
        )
        e = self.extra(u).tanh() * 0.22 * factor * m
        x = x + e
        reg = (
            reg + 2.44 * avg(e.square(), m) + 1.10 * avg(slope(e, 1).square(), m[:, 1:])
        )
        # Compare displacements with the same frozen (uncorrected) prior.
        # Preserve the public corrections already represented in b['c'] and b['p'].
        c, p = project(sess.cl, x, b)
        c = b["c"] + (c - b["c0"]) * b["m"]
        p = b["p"] + (p - b["p0"]) * b["m"]
        q = (c @ sess.readout[:-1] + sess.readout[-1]).clamp(-2.8, 2.8)
        return c, p, q, reg, offset


def stats(y, w):
    """Voiced center, spread and increments over 43, 149, 384 and 747 ms."""
    mu, s = norm(y, w)
    speed = []
    for k in (2, 7, 18, 35):
        u = w[:, k:] * w[:, :-k]
        diff = slope(y, k)
        speed.append(
            (
                (diff.square() * u).sum(1, keepdim=True)
                / u.sum(1, keepdim=True).clamp_min(0.15)
                + 0.025
            ).sqrt()
        )
    return torch.cat((mu, s, *speed), -1)


def objective(b, c, p, q, reg):
    x = b["q"]
    m = b["m"]
    y = b["y"]
    w = gate(x) * m
    u = w * gate(y)
    weight = (0.22 + 0.78 * ((x[..., 2:3] + 0.9) * 0.66).clamp(0.0, 1.0)) * m
    stats0 = stats(q[..., :1], u)
    stats1 = stats(y[..., :1], u)
    diff = stats0 - stats1
    phrase = tf.smooth_l1_loss(
        diff[..., :2], torch.zeros_like(diff[..., :2]), beta=0.25
    )
    cadence = tf.smooth_l1_loss(
        diff[..., 2:], torch.zeros_like(diff[..., 2:]), beta=0.21
    )
    pitch = robust(q[..., :1] - y[..., :1], u, 0.31)
    voice = robust(q[..., 1:] - y[..., 1:], weight, 0.28)
    delta = q[..., :1] - x[..., :1]
    jump = robust(slope(delta, 1), w[:, 1:] * w[:, :-1], 0.25)
    corr = ((p - b["p"]) * 2.0).reshape(*p.shape[:2], 2, 100)
    fake = b["w"].view_as(corr) + corr
    true = b["r"].view_as(corr)
    fakeb = spectral(fake).mean(2)
    trueb = spectral(true).mean(2)
    fe = level(fakeb)
    te = level(trueb)
    tilt = robust(box(fakeb - 0.78 * fe, 2) - box(trueb - 0.78 * te, 2), weight, 0.46)
    sh0, dev0 = norm(fakeb - 0.78 * fe, weight)
    sh1, dev1 = norm(trueb - 0.78 * te, weight)
    shade = tf.smooth_l1_loss(sh0, sh1, beta=0.15) + 0.40 * tf.smooth_l1_loss(
        dev0, dev1, beta=0.22
    )
    intensity = robust(fe - te, weight, 0.55)
    preserve = robust(c - b["c"], weight, 0.32)
    balance = robust(slope(corr.mean(2), 1), weight[:, 1:] * weight[:, :-1], 0.37)
    total = (
        1.08 * phrase
        + 0.61 * cadence
        + 0.46 * pitch
        + 0.51 * voice
        + 0.52 * jump
        + 0.50 * tilt
        + 0.93 * shade
        + 0.23 * intensity
        + 0.31 * preserve
        + 0.15 * balance
        + reg
    )
    return total, {
        "total": total,
        "phrase": phrase,
        "cadence": cadence,
        "pitch": pitch,
        "voice": voice,
        "jump": jump,
        "tilt": tilt,
        "shade": shade,
        "intensity": intensity,
        "preserve": preserve,
        "balance": balance,
        "reg": reg,
        "center": stats0[..., 0].mean() * C,
        "span": stats0[..., 1].mean() * C,
    }


def body(z):
    y = spectral(z)
    e = level(y)
    return y - 0.74 * e, e


def crop(rows, width, rng):
    offset = [int(rng.integers(max(0, len(z["m"]) - width) + 1)) for z in rows]

    def extract(x):
        return torch.stack(
            [
                tf.pad(z[i : i + width], (0, 0, 0, max(0, i + width - len(z))))
                for z, i in zip(x, offset, strict=True)
            ]
        )

    return extract


def content(ear, x, anchor, teacher, m):
    with torch.no_grad():
        c = listen(ear, anchor, m)
        t = listen(ear, teacher, m)
        soft = 0.82
        a = (c / soft).softmax(-1)
        b = (t / soft).softmax(-1)
        high = torch.minimum(a, b)
        y = a + 0.16 * high
        y = y / y.sum(-1, keepdim=True)
        # Favor high-confidence evidence in both hypotheses but avoid recruiting
        # an independent teacher transcript for disagreements.
        cert = a.amax(-1).mean(-1, keepdim=True)
        clean = (a * b).sum(-1).mean(-1, keepdim=True)
        lift = 0.56 + 0.45 * cert + 0.45 * clean
    d = listen(ear, x, m)
    kl = (y * (y.clamp_min(1e-8).log() - (d / soft).log_softmax(-1))).sum(-1)
    return avg(kl, m * lift)


def acoustic(sess, net, ear, voc, rows, rng, gen, amount=1.0, width=96):
    b = collate(rows, range(len(rows)))
    c, p, q, reg, _ = net(sess, b, amount)
    direct, obs = objective(b, c, p, q, reg)
    trim = crop(rows, width, rng)
    m = trim(b["m"])
    qx = trim(q)
    src = trim(b["q"])
    truth = trim(b["r"]).reshape(len(rows), -1, 100)
    with torch.no_grad():
        seed = gen.get_state()
        base = (
            flow(sess.cl, trim(b["c"]), trim(b["p"]), m, 4, gen).reshape_as(truth) * 2.0
            - 2.0
        )
        gen.set_state(seed)
    z = flow(sess.cl, trim(c), trim(p), m, 4, gen).reshape_as(truth) * 2.0 - 2.0
    mask = m.clone()
    mask[:, :7] = 0.0
    mask[:, -7:] = 0.0
    weight = (0.18 + 0.82 * ((src[..., 2:3] + 1.2) / 1.7).clamp(0.0, 1.0)) * mask
    cm = weight.repeat_interleave(2, 1)
    f, e = body(z)
    g, a = body(base)
    y, _ = body(truth)
    colour = robust(box(f - y, 2), cm, 0.63) + 0.25 * robust(box(f - g, 2), cm, 0.24)
    gain = robust(e - a, cm, 0.27)
    bright = robust(f[..., -5:] - g[..., -5:], cm, 0.35)
    flow_loss = content(ear, z, base, truth, mask)
    va = gate(src) * mask
    ph = robust(slope(qx[..., :1] - src[..., :1], 2), va[:, 2:] * va[:, :-2], 0.21)
    energy = robust(qx[..., 2:] - src[..., 2:], weight, 0.29)
    wave = voc.render_batch(z)
    conf, rho = autocorr(wave, qx)
    support = va[:, 1 : len(conf[0]) + 1] * rho.detach()
    harm = avg(tf.relu(0.86 - conf).square() + 0.15 * (1.0 - conf), support)
    purity = avg(conf, support)
    jump = avg((conf[:, 1:] - conf[:, :-1]).square(), support[:, 1:] * support[:, :-1])
    total = (
        0.91 * direct
        + 0.39 * colour
        + 0.24 * gain
        + 0.12 * bright
        + 0.89 * flow_loss
        + 0.15 * ph
        + 0.28 * energy
        + 0.74 * harm
        + 0.24 * jump
    )
    obs.update(
        total=total,
        direct=direct,
        colour=colour,
        gain=gain,
        bright=bright,
        ctc=flow_loss,
        ph=ph,
        energy=energy,
        harm=harm,
        purity=purity,
        fast=jump,
    )
    if not torch.isfinite(total):
        raise ValueError("nonfinite")
    return total, {k: float(v.detach()) for k, v in obs.items()}


def export(net, path):
    payload = {
        "axis": net.axis.numpy(),
        **{k: v.numpy() for k, v in net.state_dict().items()},
    }
    Actor(SOURCE, payload)
    np.savez(path, version=VERSION, source=SOURCE, **payload)
    return digest(path)


def init(seed):
    torch.manual_seed(seed)
    return Session(), np.random.default_rng(seed)


def means(rows):
    return {k: round(float(np.mean([float(r[k]) for r in rows])), 7) for k in rows[0]}


def prefit(sess, sets, axis, rng, work, limit=420):
    net = Brush(axis)
    opt = ShiraStep(net.parameters(), lr=0.01, cap=0.90, weight_decay=0.011)

    @torch.no_grad()
    def check(amount):
        metrics = []
        for i in range(0, len(sets["dev"]), 4):
            b = collate(sets["dev"], range(i, min(i + 4, len(sets["dev"]))))
            c, p, q, reg, offset = net(sess, b, amount)
            metrics.append(objective(b, c, p, q, reg)[1])
        report = means(metrics)
        return {**report, "offset": [round(float(v), 4) for v in offset]}

    history = {"base": check(0.0)}
    best = float("inf")
    selected = None
    start = perf_counter()
    for step in range(1, limit + 1):
        opt.param_groups[0]["lr"] = (
            0.0047
            * min(1.0, step / 16.0)
            * (0.22 + 0.78 * math.cos(0.5 * math.pi * step / 420) ** 2)
        )
        b = collate(sets["train"], rng.choice(len(sets["train"]), 4, replace=False))
        c, p, q, reg, _ = net(sess, b, 1.0)
        loss, _ = objective(b, c, p, q, reg)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite encoder loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.55)
        opt.step()
        if step in (1, 12, 38, 64, 100, 180, 260, 420, limit):
            metrics = check(1.0)
            history[str(step)] = metrics
            print(
                "encoder",
                step,
                metrics["total"],
                round(perf_counter() - start, 2),
                flush=True,
            )
            if metrics["total"] < best:
                selected = step
                best = metrics["total"]
                export(net, work / "initial.npz")
    return selected, history


def refine(sets, axis, work, model, vocoder, limit=240):
    sess, rng = init(SEED + 2)
    gen = torch.Generator().manual_seed(SEED + 2)
    net = Brush(axis)
    weights = Actor.load(work / "initial.npz", SOURCE)
    if weights is None or not np.array_equal(weights.weights["axis"], axis.numpy()):
        raise ValueError("unexpected control basis")
    net.load_state_dict({k: torch.tensor(weights.weights[k]) for k in net.state_dict()})
    opt = ShiraStep(net.parameters(), lr=0.00096, cap=0.70, weight_decay=0.011)
    ear = reader(model)
    voc = Voc(vocoder)

    @torch.no_grad()
    def check(amount):
        metrics = []
        ev = np.random.default_rng(SEED + 4)
        noise = torch.Generator().manual_seed(SEED + 4)
        for i in range(0, len(sets["dev"]), 3):
            group = sets["dev"][i : i + 3]
            metrics.append(acoustic(sess, net, ear, voc, group, ev, noise, amount)[1])
        offset = net.base.tanh() * net.bounds * amount
        return {**means(metrics), "offset": [round(float(v), 4) for v in offset]}

    history = {"base": check(0.0), "warm": check(1.0)}
    selected = None
    best = float("inf")
    start = perf_counter()
    for step in range(1, limit + 1):
        opt.param_groups[0]["lr"] = (
            0.00096
            * min(1.0, step / 12.0)
            * (0.22 + 0.78 * math.cos(0.5 * math.pi * step / 240) ** 2)
        )
        rows = [
            sets["train"][i] for i in rng.choice(len(sets["train"]), 3, replace=False)
        ]
        loss, _ = acoustic(sess, net, ear, voc, rows, rng, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.55)
        opt.step()
        if step in (1, 12, 36, 64, 96, 144, 200, 240, limit):
            metrics = check(1.0)
            history[str(step)] = metrics
            print(
                "wave",
                step,
                metrics["total"],
                round(perf_counter() - start, 2),
                flush=True,
            )
            if metrics["total"] < best:
                selected = step
                best = metrics["total"]
                export(net, work / "voice_actor.npz")
    return selected, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--takes", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--vocoder", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--prefit", type=int, default=420)
    p.add_argument("--refine", type=int, default=240)
    a = p.parse_args()
    if not 1 <= a.prefit <= 420 or not 1 <= a.refine <= 240:
        p.error("invalid update count")
    if (
        digest(VOICE) != SOURCE
        or digest(a.vocoder / "vocos.pt") != VOCOS_SHA
        or digest(a.reader) != READER_SHA
    ):
        raise ValueError("changed renderer or speech reader")
    for folder in (Path("models"), a.base):
        if (
            digest(folder / "voice_profile.npz") != PROFILE_SHA
            or digest(folder / "voice_dialogue.npz") != READOUT_SHA
        ):
            raise ValueError("changed timing or readout profile")
    torch.set_num_threads(1)
    a.work.mkdir(parents=True, exist_ok=True)
    sess, rng = init(SEED)
    sets, axis = sess.prepare(direct_pairs(a.source, a.takes, a.base))
    i, first = prefit(sess, sets, axis, rng, a.work, a.prefit)
    del sess
    j, second = refine(sets, axis, a.work, a.reader, a.vocoder, a.refine)
    report = {
        "version": VERSION,
        "source": SOURCE,
        "vocoder": VOCOS_SHA,
        "reader": READER_SHA,
        "seed": SEED,
        "train": len(sets["train"]),
        "dev": len(sets["dev"]),
        "prefit": first,
        "initial_step": i,
        "initial": digest(a.work / "initial.npz"),
        "refine": second,
        "final_step": j,
        "profile": digest(a.work / "voice_actor.npz"),
    }
    save(a.work / "fit.json", report)


if __name__ == "__main__":
    main()
