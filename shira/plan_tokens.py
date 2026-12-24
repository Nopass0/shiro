"""Integer-only planning ABI. Labels are for the boundary renderer and logs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class Goal(IntEnum):
    CHAT = 0
    CLICK = 1
    DOUBLE = 2
    TYPE = 3
    SCROLL_DOWN = 4
    SCROLL_UP = 5
    KEY = 6
    OPEN_BROWSER = 7
    OPEN_MAIL = 8
    SORT_MAIL = 9
    SEARCH = 10
    WAIT = 11
    STOP = 12
    ASK = 13
    CHESS = 14
    REMEMBER = 15
    RECALL = 16
    FORGET = 17
    FIND = 18
    NEW_TAB = 19
    WRITE_NOTE = 20
    FILES = 21
    CALCULATOR = 22
    COPY_ALL = 23
    REOPEN = 24
    MAIL_QUERY = 25
    DRAFT = 26
    NEXT = 27
    BROWSE_BACK = 28
    SELECT = 29
    LEARN = 30
    PLAY = 31
    NOTEBOOK = 32


class Op(IntEnum):
    END = 0
    TALK = 1
    CLICK = 2
    DOUBLE = 3
    TYPE = 4
    SCROLL_DOWN = 5
    SCROLL_UP = 6
    KEY = 7
    BROWSER = 8
    MAIL = 9
    OBSERVE = 10
    SELECT_SORT = 11
    PAUSE = 12
    STOP = 13
    DESCRIBE = 14
    CHESS = 15
    STORE = 16
    READ = 17
    FORGET = 18
    NOTEPAD = 19
    EXPLORER = 20
    CALC = 21
    FOCUS = 22
    ASK = 23
    LOGIN = 24
    CHECK = 25
    DONE = 26
    TEACH = 27
    PLAY = 28
    HOVER = 29
    PICK = 30
    COPY = 31
    OPEN_DRAFT = 32


class Ref(IntEnum):
    NONE = 0
    TARGET = 1
    CONTENT = 2
    SHORTCUT = 3
    QUERY = 4
    DATE = 5
    SENDER = 6
    UNREAD = 7
    INBOX = 8
    SORT = 9
    SEARCH = 10
    CTRL_F = 11
    CTRL_T = 12
    CTRL_SHIFT_T = 13
    CTRL_A = 14
    CTRL_C = 15
    CTRL_L = 16
    ENTER = 17
    ALT_LEFT = 18
    EDITOR = 19
    SUBJECT = 20
    BODY = 21
    NEW_DRAFT = 22
    CONFIRM = 23
    LOGIN = 24
    CRITERION = 25
    WINDOW = 26
    STUCK = 27
    MISSING = 28
    RESULT = 29
    USER = 30
    CTRL_S = 31
    CTRL_V = 32
    CTRL_Z = 33
    CTRL_Y = 34


class Scene(IntEnum):
    NONE = 0
    DESKTOP = 1
    WINDOW = 2
    BROWSER = 3
    LOGIN = 4
    MAIL = 5
    INBOX = 6
    SORT = 7
    EDITOR = 8
    DRAFT = 9
    RESULTS = 10
    FILES = 11
    GAME = 12


class Focus(IntEnum):
    NONE = 0
    EDIT = 1
    PROTECTED = 2
    SEARCH = 3
    SUBJECT = 4


class Signal(IntEnum):
    IDLE = 0
    CHANGED = 1
    STUCK = 2
    MISSING = 3
    AMBIGUOUS = 4
    CONFIRMED = 5
    DENIED = 6


class Order(IntEnum):
    NONE = 0
    DATE = 1
    SENDER = 2
    UNREAD = 3


HORIZON = 10
HISTORY = 6
NUM_BUCKETS = 8192
QUERY_LEN = 96
SLOTS = (len(Scene), len(Focus), len(Signal), len(Order), len(Goal) + 1, 2, 2, 2)
OFFSETS = np.cumsum((0, *SLOTS[:-1])).astype(np.int64)


@dataclass(frozen=True)
class State:
    scene: Scene = Scene.NONE
    focus: Focus = Focus.NONE
    signal: Signal = Signal.IDLE
    order: Order = Order.NONE
    previous: Goal | None = None
    target: bool = False
    payload: bool = False
    active: bool = False

    def encode(self):
        return np.asarray(
            [
                self.scene,
                self.focus,
                self.signal,
                self.order,
                int(self.previous) + 1 if self.previous is not None else 0,
                int(self.target),
                int(self.payload),
                int(self.active),
            ],
            np.int64,
        )


@dataclass(frozen=True)
class Step:
    op: Op
    ref: Ref = Ref.NONE

    def pair(self):
        return int(self.op), int(self.ref)


def events(seq):
    return np.asarray(
        [0] * max(0, HISTORY - len(seq)) + [int(op) for op in seq[-HISTORY:]], np.int64
    )


def encode_steps(steps):
    a = np.zeros((HORIZON, 2), np.int64)
    if len(steps) >= HORIZON:
        raise ValueError("missing stop token")
    if steps:
        a[: len(steps)] = [s.pair() for s in steps]
    return a


def decode_steps(pairs):
    result = []
    for op, ref in pairs:
        if op == 0:
            if int(ref) != 0:
                raise ValueError("malformed stop token")
            return tuple(result)
        result.append(Step(Op(int(op)), Ref(int(ref))))
    raise ValueError("unterminated plan")
