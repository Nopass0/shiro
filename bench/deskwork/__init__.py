"""Decision-only teaching traces. Use Deskwork.create for actual document tests."""

from .teacher import choose

__all__ = ["choose", "trajectory"]


def trajectory(scenario=0, seed=1, rows=240, *, wording=0):
    """Yield (observation, selected ID) without allocating a workspace or scoring.

    This fast path is for training the choice of operations only. It is not a
    substitute for running the planner against files and checking its outputs.
    """
    from shira.deskwork.menu import FLOW, observe, options
    from shira.deskwork.spec import make_brief

    b = make_brief(scenario, seed, rows, wording=wording)
    labels = options(b)
    selected = {}
    facts = {}
    app = "files"
    for step in range(len(FLOW)):
        state = observe(
            b, selected, labels, revision=step, steps=step, app=app, facts=facts
        )
        ident = choose(state)
        yield state, ident
        app, stage, *arg = ident.split(".")
        selected[stage] = arg[0] if arg else ""
        if stage == "read":
            facts["letter"] = b.letter
        if stage == "doc":
            facts["document"] = b.memo
