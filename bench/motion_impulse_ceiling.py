"""Post-hoc diagnostic only. Determine the oracle F1 attainable by deleting requests.

This program necessarily reads the answer key. Never import it for inference.
It never emits action traces or model parameters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench import motion_impulse_report as study
from bench.motion_impulse_fit import WAIT
from bench.motion_pulse_fit import sign


def optimum(enabled, exposed, matching, predicted, stable, gold, scale):
    """DP with a 9-tick separation and legal continuation of held keys.

    The state encodes cooldown 0..8 at entry and whether the prior jump
    was applied. It is never legal to request an absent jump. At a fixed
    non-vetoable request, the mechanical guard must be followed.
    """
    shape = enabled.shape
    if enabled.ndim != 2 or any(
        a.shape != shape or a.dtype != bool
        for a in (enabled, exposed, matching, predicted, stable)
    ):
        raise ValueError("Expected five equally shaped boolean arrays")
    # Use exact integer scores for 2*scale*matches - gold*predictions.
    n = len(enabled)
    best = np.zeros((n, 2, WAIT), np.int64)
    ones = np.zeros_like(best)
    hits = np.zeros_like(best)
    lag = np.maximum(0, np.arange(WAIT) - 1)
    for i in range(shape[1] - 1, -1, -1):
        # Follow a released request, including when it would have been blocked.
        base = [a[:, 0, lag] for a in (best, ones, hits)]
        # A request can only change the state when it is honored as a new
        # edge or continued from a held jump. Both options lead to held=1.
        first = stable[:, i] & enabled[:, i]
        emitted = enabled[:, i]
        reward = 2 * scale * matching[:, i].astype("i8") - gold * predicted[:, i]
        # Prefix of the arrays is the value at the following tick.
        next_best, next_ones, next_hits = [
            np.stack([a.copy(), a.copy()], axis=1) for a in base
        ]
        if emitted.any():
            for held, gate, valid, index in (
                (0, first, slice(0, 1), [WAIT - 1]),
                (1, emitted, slice(None), lag),
            ):
                press = best[:, 1, index] + reward[:, None]
                take = gate[:, None] & (
                    (press > base[0][:, valid]) | ~exposed[:, i, None]
                )
                for dest, value, spare in zip(
                    (next_best, next_ones, next_hits),
                    (
                        press,
                        ones[:, 1, index] + predicted[:, i, None],
                        hits[:, 1, index] + matching[:, i, None],
                    ),
                    base,
                    strict=True,
                ):
                    dest[:, held, valid] = np.where(take, value, spare[:, valid])
        best, ones, hits = next_best, next_ones, next_hits
    return int(hits[:, 0, WAIT - 1].sum()), int(ones[:, 0, WAIT - 1].sum())


def ceiling(enabled, exposed, matching, predicted, stable, expected):
    if (matching & ~predicted).any():
        raise ValueError("A match must be a predicted action")
    truth = int(expected.sum())
    positive, denominator = 0, 1
    for _ in range(64):
        tp, count = optimum(
            enabled, exposed, matching, predicted, stable, positive, denominator
        )
        a, b = tp * 2, max(1, count + truth)
        if a * denominator == positive * b:
            return [round(a / b, 6), tp, count, truth]
        if a * denominator < positive * b:
            raise RuntimeError("Oracle lost its own feasible path")
        positive, denominator = a, b
    raise RuntimeError("F1 did not converge")


def breakdown(z, y, support, scheduled):
    y_angle = sign(y[..., -1])
    yaw = sign(z["camera"][..., 1])
    joint = (y[..., 0] > 0) & (y[..., 4] > 0) & (y_angle != 0)
    live = (z["live"] & 8) > 0
    fresh = live & (z["age"] == 0)
    proposals = (z["pulse"] & 16) != 0
    pred = (yaw != 0) & ((z["pulse"] & 1) != 0)
    aligned = joint & (yaw == y_angle)
    count = np.cumsum(z["age"] == 0, axis=1)
    count[:, 8:] -= count[:, :-8].copy()
    rare = (np.arange(study.TICKS) >= 8) & (
        8 * count < 7 * np.minimum(np.arange(study.TICKS) + 1, 8)
    )
    active = rare & fresh & proposals
    stages = {
        "human": int(joint.sum()),
        "scheduled": int((joint & scheduled).sum()),
        "observed": int((joint & fresh).sum()),
        "signed_turn": int((aligned & fresh).sum()),
        "forward_turn": int((aligned & pred & fresh).sum()),
        "jump_requested": int((aligned & pred & proposals & fresh).sum()),
    }
    for name, stable in (("static", np.ones_like(support)), ("stable", support)):
        stages[name] = ceiling(proposals, active, aligned & pred, pred, stable, joint)
    return stages


def diagnose(work, report, out):
    result = json.loads(report.read_bytes())
    if result["lock"] != study.sha(study.LOCK) or study.protocol() != json.loads(
        study.LOCK.read_bytes()
    ):
        raise ValueError("Unrecognized frozen experiment")
    obs, labels, ground, schedules = [], [], [], []
    for reference in result["rows"]:
        file = work / (
            result["lock"][:12] + "-" + reference["episode"].replace("/", "-") + ".npz"
        )
        with np.load(file, allow_pickle=False) as a:
            z = a["trace"]
            raw = a["raw"].tobytes()
            if (
                study.source.cache.sha(raw) != reference["actions_sha256"]
                or study.source.cache.sha(z.tobytes()) != str(a["digest"])
                or json.loads(str(a["meta"]))["sha256"] != reference["sha256"]
            ):
                raise ValueError("Changed cache")
        study.jvm.verify(z)
        obs.append(z)
        y, _ = study.actions(raw)
        labels.append(y[: len(z) * study.TICKS].reshape(len(z), study.TICKS, 11))
        ground.append(study.source.support(raw, len(y)))
        schedules.append(study.jvm.pulse.schedule(len(z)))
    z = np.concatenate(obs, dtype=study.jvm.RECORD)
    g = np.concatenate(ground)
    y = np.concatenate(labels)
    keep = np.concatenate(schedules) == 0
    summary = {}
    for i, r in enumerate(study.source.cache.RATES):
        scores = breakdown(z[:, i], y, g, keep[:, i])
        for support in study.SUPPORT:
            known = result["results"][r]["methods"]
            if any(
                scores[support][0] + 1e-5 < known[k][support]["triple"][0]
                for k in ("impulse", "pulse")
            ):
                raise ValueError("Lost a feasible policy")
        summary[r] = scores
    study.dump(
        out,
        {
            "scope": "Post-hoc oracle. Outcome labels condition optimal suppression of existing Pulse jump requests only. No inference use or model selection. Earlier rejected actions, camera, other keys and all time guards remain as in replay.",
            "report": study.sha(report),
            "stages": summary,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("work", "report", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    diagnose(args.work, args.report, args.output)
