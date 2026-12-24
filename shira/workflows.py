"""Executable specification for generating and checking bounded workflows.

No strings, coordinates or keystrokes are stored in plans. A state change
always invalidates any outstanding grounded target.
"""

from __future__ import annotations

from .plan_tokens import Focus as F
from .plan_tokens import Goal as G
from .plan_tokens import Op as A
from .plan_tokens import Order, Step
from .plan_tokens import Ref as R
from .plan_tokens import Scene as W
from .plan_tokens import Signal as S

LOCAL = {
    G.CHAT: A.TALK,
    G.STOP: A.STOP,
    G.WAIT: A.PAUSE,
    G.CHESS: A.CHESS,
    G.REMEMBER: A.STORE,
    G.RECALL: A.READ,
    G.FORGET: A.FORGET,
    G.LEARN: A.TEACH,
    G.PLAY: A.PLAY,
    G.ASK: A.DESCRIBE,
}
DIRECT = {
    G.CLICK: (A.CLICK, R.TARGET),
    G.DOUBLE: (A.DOUBLE, R.TARGET),
    G.SCROLL_DOWN: (A.SCROLL_DOWN, R.NONE),
    G.SCROLL_UP: (A.SCROLL_UP, R.NONE),
    G.KEY: (A.KEY, R.SHORTCUT),
    G.FILES: (A.EXPLORER, R.NONE),
    G.CALCULATOR: (A.CALC, R.NONE),
    G.NOTEBOOK: (A.NOTEPAD, R.NONE),
    G.OPEN_BROWSER: (A.BROWSER, R.NONE),
    G.NEW_TAB: (A.KEY, R.CTRL_T),
    G.REOPEN: (A.KEY, R.CTRL_SHIFT_T),
    G.BROWSE_BACK: (A.KEY, R.ALT_LEFT),
    G.SELECT: (A.PICK, R.TARGET),
}
MAIL = {G.OPEN_MAIL, G.SORT_MAIL, G.MAIL_QUERY, G.DRAFT}
NEEDS_WINDOW = {
    G.KEY,
    G.CLICK,
    G.DOUBLE,
    G.TYPE,
    G.SELECT,
    G.FIND,
    G.COPY_ALL,
    G.SCROLL_UP,
    G.SCROLL_DOWN,
    G.ASK,
    G.BROWSE_BACK,
    G.NEW_TAB,
    G.REOPEN,
}
ORDERS = {Order.DATE: R.DATE, Order.SENDER: R.SENDER, Order.UNREAD: R.UNREAD}
DONE = Step(A.DONE)
CHECK = Step(A.CHECK, R.RESULT)
OBS = Step(A.OBSERVE, R.WINDOW)
TYPING = Step(A.TYPE, R.CONTENT)
SEARCH = Step(A.FOCUS, R.SEARCH)
ENTER = Step(A.KEY, R.ENTER)


def oracle(goal, state, history):
    """Simulator policy, also the scope ceiling for decoded actions."""
    a, f, s, c = state.scene, state.focus, state.signal, state.order
    last = history[-1] if len(history) else A.END
    if goal == G.NEXT:
        if state.previous in (None, G.NEXT):
            return (Step(A.ASK, R.USER),)
        goal = state.previous
    if goal in LOCAL:
        if goal == G.ASK and a == W.NONE:
            return (Step(A.ASK, R.WINDOW),)
        return (
            Step(
                LOCAL[goal], R.USER if goal not in (G.STOP, G.WAIT, G.ASK) else R.NONE
            ),
        )
    if s == S.DENIED:
        return (Step(A.STOP),)
    if s == S.AMBIGUOUS:
        return (Step(A.ASK, R.TARGET),)
    if s == S.MISSING:
        return (Step(A.ASK, R.MISSING),)
    if s == S.STUCK:
        return (Step(A.ASK, R.STUCK),)
    if a == W.LOGIN or f == F.PROTECTED:
        return (Step(A.LOGIN, R.LOGIN),)
    if s == S.CONFIRMED:
        return (DONE,)
    if goal == G.SORT_MAIL and not c:
        return (Step(A.ASK, R.CRITERION),)
    if goal in NEEDS_WINDOW and a == W.NONE:
        return (Step(A.ASK, R.WINDOW),)
    if (
        goal in [G.TYPE, G.SEARCH, G.WRITE_NOTE, G.FIND, G.MAIL_QUERY, G.DRAFT]
        and not state.payload
    ):
        return (Step(A.ASK, R.CONTENT),)
    if goal in (G.CLICK, G.DOUBLE, G.SELECT) and not state.target:
        return (Step(A.ASK, R.TARGET),)
    if goal in DIRECT:
        return (Step(*DIRECT[goal]), CHECK)
    if goal == G.TYPE:
        return (
            (Step(A.FOCUS, R.TARGET),) if state.target and last != A.FOCUS else ()
        ) + (TYPING, CHECK)
    if goal == G.COPY_ALL:
        return ((Step(A.KEY, R.CTRL_A),) if last != A.KEY else ()) + (
            Step(A.COPY, R.CTRL_C),
            CHECK,
        )
    if goal == G.WRITE_NOTE:
        start = () if a == W.EDITOR else (Step(A.NOTEPAD), OBS)
        return start + (TYPING, CHECK)
    if goal == G.FIND:
        return (() if f == F.SEARCH or last == A.KEY else (Step(A.KEY, R.CTRL_F),)) + (
            TYPING,
            CHECK,
        )
    if goal == G.SEARCH:
        start = (Step(A.BROWSER), OBS) if a not in (W.BROWSER, W.RESULTS) else ()
        if last == A.TYPE:
            return (ENTER, CHECK)
        return (
            start
            + (() if last == A.KEY or f == F.SEARCH else (Step(A.KEY, R.CTRL_L),))
            + (TYPING, ENTER, CHECK)
        )
    if goal not in MAIL:
        return (Step(A.ASK, R.USER),)
    mailbox = a in [W.MAIL, W.INBOX, W.SORT, W.DRAFT]
    start = () if mailbox else (Step(A.MAIL), OBS)
    if goal == G.OPEN_MAIL:
        return (DONE,) if mailbox else start + (CHECK,)
    if goal == G.SORT_MAIL:
        visit = () if a in [W.INBOX, W.SORT] else (Step(A.CLICK, R.INBOX), OBS)
        show = () if a == W.SORT else (Step(A.CLICK, R.SORT), OBS)
        return start + visit + show + (Step(A.SELECT_SORT, ORDERS[c]), CHECK)
    if goal == G.DRAFT:
        draft = () if a == W.DRAFT else (Step(A.OPEN_DRAFT, R.NEW_DRAFT), OBS)
        return (
            start
            + draft
            + (() if last == A.FOCUS else (Step(A.FOCUS, R.BODY),))
            + (TYPING, CHECK)
        )
    if last == A.TYPE:
        return (ENTER, CHECK)
    return (
        start
        + (() if f == F.SEARCH or last == A.FOCUS else (SEARCH,))
        + (TYPING, ENTER, CHECK)
    )
