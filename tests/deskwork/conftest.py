from __future__ import annotations

import pytest

from bench.deskwork import choose
from shira.deskwork import Deskwork


@pytest.fixture
def case(tmp_path):
    return Deskwork.create(tmp_path, scenario="studio", seed=19, rows=34)


@pytest.fixture
def advance():
    def play(session, until=None):
        state = session.observe()
        for _ in range(50):
            ident = choose(state)
            if not ident or ident.split(".")[1] == until:
                return state
            state = session.step(ident, revision=state["revision"])
            assert state["ok"], (ident, state["message"])
        raise AssertionError("Did not reach the requested phase")

    return play


@pytest.fixture
def solved(case, advance):
    assert advance(case)["status"] == "done"
    return case
