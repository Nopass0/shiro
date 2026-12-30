"""Locked Russian inputs for command routing, without making any API calls."""

import hashlib
from pathlib import Path

import numpy as np

from bench.clock_hold import PIN, holdout
from shira.goals import query_ids
from shira.plan_tokens import Goal, State

FILES = {
    "hold": ("plan_hold.tsv", PIN),
    "transfer": (
        "plan_transfer.tsv",
        "b07992ca04421a339a9ff1aa630955f623748d05fbfebe7f6e45f2b6f7a01022",
    ),
    "controls": (
        "plan_restraint.txt",
        "02d74b44ed252604c0b7c4fccb2c2f873b26b5d07a1a045f36e06d2addc7621f",
    ),
    "sound": (
        "plan_sounds.tsv",
        "6acc978ad9fb4f2774ebbba1cb37d52839b8d6290f87a5822b208b70d769b189",
    ),
}


def lines(key):
    name, expected = FILES[key]
    buf = (Path(__file__).parent / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(buf).hexdigest() != expected:
        raise ValueError(f"changed input {name}")
    return buf.decode().splitlines()


def token_key(text):
    return np.asarray(query_ids(text), dtype="<i8").tobytes()


def cases():
    original = {"hold": holdout()[0]}
    original["transfer"] = [
        (Goal[k], text)
        for line in lines("transfer")
        for k, content in [line.split("\t")]
        for text in content.split("|")
    ]
    sound = {k: v.split("|") for k, v in (line.split("\t") for line in lines("sound"))}
    sets = {"controls": [(Goal.CHAT, q) for q in lines("controls")]}
    for name, rows in original.items():
        # In the planner ABI PLAY means audio playback. Preserve the old examples
        # for reproducibility and evaluate the gaming requests separately.
        sets["games_" + name] = [(Goal.CHAT, t) for g, t in rows if g == Goal.PLAY]
        audio = iter(sound[name])
        sets[name] = [(g, next(audio) if g == Goal.PLAY else t) for g, t in rows]
        assert next(audio, None) is None
    all_keys = [token_key(q) for rows in sets.values() for _, q in rows]
    assert len(all_keys) == len(set(all_keys)) == 128 + 165 + 132 + 5 + 4
    return sets


def initial(goal):
    return State(active=True, previous=Goal.OPEN_MAIL) if goal == Goal.NEXT else State()
