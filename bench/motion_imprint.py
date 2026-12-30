"""A causal veto of uncertain sideways motion during a forward step.

The archived v3.1 lesson and camera are unchanged. The only new information
is a fixed-size summary of an explicitly completed, earlier demonstration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench import motion_imprint_pairs as pairs

PARAMETERS = Path("reports/motion-imprint-dev.json")
NAMES = (
    "intercept",
    "side_logit",
    "plan",
    "other_side",
    "forward",
    "jump",
    "run",
    "yaw",
    "lean",
    "projected",
    "delta",
    "age",
    "gap",
    "show_both",
    "show_side",
    "show_walk",
    "show_denied",
    "show_bias",
    "show_rate",
    "show_side_rate",
    "show_correct",
    "show_start",
)
LOCAL = tuple(range(13))
SECTIONS = {
    "base": LOCAL,
    "adaptive": tuple(range(len(NAMES))),
    "brief": (0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 13, 16, 18, 19),
    "short": (0, 1, 2, 7, 8, 13, 16, 17, 18),
    "signal": (0, 1, 7, 8, 16, 17, 19),
    "style": (0, 1, 2, 5, 7, 8, 10, 11, 13, 14, 18, 19),
}
LOCKED = 115  # 1110011, every bit except left/right


def read(work, part):
    chunks = []
    ids = []
    for i, row in enumerate(pairs.known()[part]):
        z, d, q = pairs.read(work, row)
        chunks.append((z, d, q))
        ids.extend([i] * len(z))
    return (*map(np.concatenate, zip(*chunks, strict=True)), np.asarray(ids))


def demo(z, keys):
    """Summaries cover the full 8 s support and never use a query frame."""
    if z.shape != keys.shape or z.shape[1] != 160 or np.any(keys > 127):
        raise ValueError("Lesson alignment")
    walk = keys & 1 > 0
    human = keys & 12 > 0
    joint = walk & human
    prediction = z["keys"]
    proposal = (prediction & 1 > 0) & (prediction & 12 > 0)
    matched = (prediction & 12) == (keys & 12)
    # Count the first nonzero lateral sign once at each rising edge.
    press = joint & ~np.pad(joint[:, :-1], ((0, 0), (1, 0)))
    walked = walk.sum(1)
    side = human.sum(1)
    together = joint.sum(1)
    estimated = proposal.sum(1)
    denied = (proposal & ~matched).sum(1)
    p = np.sum(1 / (1 + np.exp(-z["raw"][:, :, 2:4].astype("d"))), axis=2)
    mass = (p * walk).sum(1)
    return np.stack(
        [
            np.log1p(together),
            np.log1p(side),
            np.log1p(walked),
            np.log1p(denied),
            np.clip((together - mass) / (4 + mass), -1, 2),
            together / (8 + walked),
            side / 160,
            (estimated - denied + 3) / (6 + estimated),
            np.log1p(press.sum(1)),
        ],
        axis=-1,
    )


def prior(v, zero=0):
    return np.pad(
        v[:, :-1], [(0, 0), (1, 0)] + [(0, 0)] * (v.ndim - 2), constant_values=zero
    )


def side(u):
    return np.where(u & 8 > 0, 1, np.where(u & 4 > 0, -1, 0))


def inputs(z, history):
    if z.ndim != 2 or history.shape != (len(z), 9):
        raise ValueError("History shape")
    k = z["keys"]
    selected = (k & 1 > 0) & (k & 12 > 0) & (z["age"] == 0)
    previous = prior(k)
    yaw = z["angle"][:, :, 1].astype("d")
    direction = side(k)
    left = direction < 0
    a = z["raw"].astype("d")
    logit = np.where(left, a[:, :, 2], a[:, :, 3])
    opposite = np.where(left, a[:, :, 3], a[:, :, 2])
    plan = np.where(left, a[:, :, 9], a[:, :, 10])
    delta = logit - np.where(left, prior(a[:, :, 2]), prior(a[:, :, 3]))
    local = np.stack(
        [
            np.ones_like(yaw),
            np.clip(logit, -3, 4),
            np.clip(plan, -5, 3),
            np.clip(opposite, -6, 0),
            np.clip(a[:, :, 0], -3, 5),
            k & 16 > 0,
            k & 32 > 0,
            np.minimum(np.abs(yaw), 3),
            np.clip(yaw * direction, -3, 3),
            np.clip(a[:, :, 15] * direction, -1, 1),
            np.clip(delta, -3, 3),
            (side(previous) == direction),
            np.minimum(3, prior(z["age"])),
        ],
        axis=-1,
    )
    both = np.concatenate(
        [local, np.broadcast_to(history[:, None], (*k.shape, history.shape[-1]))],
        axis=-1,
    )
    return selected, both


def eligible(keys):
    return (keys & 1 > 0) & (keys & 12 > 0)


def screen(keys, blocked, policy):
    """Only an existing lateral request can be removed.

    The instant variant re-evaluates every fresh decision. The edge
    variant takes a vote once at the start of each forward+side run. If
    forward is released, let the original lateral-only request through.
    """
    if policy == "instant":
        return np.where(eligible(keys) & blocked, keys & LOCKED, keys).astype("u1")
    if policy != "edge":
        raise ValueError("Side policy")
    before = prior(keys)
    same = (
        ((keys & 12) == (before & 12))
        & (keys & 12 > 0)
        & eligible(keys)
        & eligible(before)
    )
    index = np.arange(keys.shape[1])[None, :]
    start = np.maximum.accumulate(np.where(same, 0, index), axis=1)
    stop = np.take_along_axis(blocked, start, axis=1) & eligible(keys)
    return np.where(stop, keys & LOCKED, keys).astype("u1")


def predict(z, memory, record):
    active, x = inputs(z, memory)
    weights = np.array(record["coef"])
    if len(weights) != len(NAMES) or not np.isfinite(weights).all():
        raise ValueError("Weights")
    return np.where(active, x @ weights, np.inf)


def protected(z, blocked, policy):
    # A forward + lateral pair followed by a turn in the observation
    # cannot become a correct two-key turn by stripping a key. Require
    # at least one independent accelerator or unguarded jump on a turn.
    # Keep sneak untouched: its presence often denotes ledge navigation.
    guard = z["guard"]
    if policy in ("onset", "protected-instant", "protected-edge"):
        turn = (np.abs(z["angle"]) >= 0.75).any(-1)
        eligible = (guard & 64 == 0) & ((guard & 32 > 0) | (guard & 16 > 0) | ~turn)
        if policy == "onset":
            # Do not suppress a movement mid-stride. A veto is allowed only
            # before the first accepted request in the same left/right run,
            # after five fresh readings. No lookahead, no new lateral presses.
            recent = z["age"] == 0
            for _ in range(4):
                recent &= prior(recent)
            hold = blocked & eligible & recent & (guard & 1 > 0)
            side = guard & 12
            index = np.arange(guard.shape[1])[None, :]
            first = np.maximum.accumulate(np.where(side != prior(side), index, -1), 1)
            last = np.maximum.accumulate(np.where(~hold, index, -1), 1)
            return np.where(last < first, guard & LOCKED, guard).astype("u1")
        screened = screen(guard, blocked & eligible, policy[10:])
        return np.where(eligible, screened, guard).astype("u1")
    return screen(guard, blocked, policy)


def change(z, memory, record):
    blocked = predict(z, memory, record) < record["cut"]
    return protected(z, blocked, record["policy"])


def verify(base, filtered):
    changed = filtered ^ base
    if (
        (changed & LOCKED).any()
        or np.any((filtered & base) != filtered)
        or np.any((changed != 0) & ~eligible(base))
    ):
        raise ValueError("Only suppress an existing lateral action with W held")


def different(ids):
    indices = np.arange(len(ids))
    for i in range(1, len(ids)):
        shift = np.roll(indices, i)
        if np.all(ids != ids[shift]):
            return shift
    raise ValueError("No independent placebo")


def counts(y, k, angle):
    if y.shape != (*k.shape, 11) or angle.shape != (*k.shape, 2):
        raise ValueError("Forecast alignment")
    gold = np.sum(y[:, :, :7] * (1 << np.arange(7)), axis=2).astype("u1")
    expected = np.where(np.abs(y[:, :, -2:]) >= 0.75, np.sign(y[:, :, -2:]), 0)
    camera = np.where(np.abs(angle) >= 0.75, np.sign(angle), 0)
    lead = expected.any(2)
    turn = camera.any(2)
    right = (camera == expected).all(-1)
    active = (gold > 0) | lead
    matched = gold == k
    complete = matched & right
    useful = lead & (gold != 0)
    combo = lead & ((gold & (gold - 1)) > 0)
    jump = lead & (gold & 1 > 0) & (gold & 16 > 0)
    move = (gold & 12) > 0
    issued = (k & 12) > 0
    same = (k & 12) == (gold & 12)
    vals = {
        "ticks": np.ones_like(active),
        "keys": matched,
        "full": complete,
        "active": active,
        "active_exact": complete & active,
        "idle_command": ~active & ((k > 0) | turn),
        "joint": useful,
        "joint_exact": complete & useful,
        "compound": combo,
        "compound_exact": complete & combo,
        "jump": jump,
        "jump_exact": complete & jump,
        "side": move,
        "side_command": issued,
        "side_right": move & same,
        "motion_turn": turn & (k != 0),
        "side_fp": issued & ~same,
        "lateral_turn": (gold & 1 > 0) & lead & move,
        "lateral_turn_exact": complete & (gold & 1 > 0) & lead & move,
    }
    return {n: v.sum(1) for n, v in vals.items()}


def totals(metrics):
    z = {k: int(v.sum()) for k, v in metrics.items()}
    z["side_f1"] = round(2 * z["side_right"] / max(1, z["side_command"] + z["side"]), 6)
    z["joint_f1"] = round(
        2 * z["joint_exact"] / max(1, z["motion_turn"] + z["joint"]), 6
    )
    return z


def starts(k):
    side = k & 12
    return (side > 0) & (side != prior(side))


def compare(z, before, after, y):
    verify(before, after)
    amend = before != after
    side_true = (y[:, :, 2] > 0) & (before & 4 > 0) | (y[:, :, 3] > 0) & (
        before & 8 > 0
    )
    return {
        "removed": int(amend.sum()),
        "mistakes_removed": int((amend & ~side_true).sum()),
        "valid_removed": int((amend & side_true).sum()),
        "blocks_changed": int(amend.any(1).sum()),
        "off_mask": int((amend & (z["age"] != 0)).sum()),
        "lateral_starts": int(starts(after).sum() - starts(before).sum()),
    }


def dump(path, report):
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
