"""Small boundary between the local worker and ARC. No stored state per task."""

from __future__ import annotations

from .arc import Solver


class ArcTask:
    """Accept exactly one unlabeled grid, plus pairs of demonstrations."""

    def __init__(self, models=None):
        self.solver = Solver(models)

    def handle(self, request, cancel=lambda: False):
        if not isinstance(request, dict):
            request = {}
        ticket = request.get("ticket")
        if type(ticket) is not int or not 0 < ticket < 1 << 64:
            ticket = 0
        examples = request.get("train")
        if (
            not ticket
            or set(request) != {"op", "ticket", "train", "input"}
            or request.get("op") != "solve"
            or not isinstance(examples, list)
            or not 1 <= len(examples) <= 20
            or not all(
                isinstance(pair, dict) and set(pair) == {"input", "output"}
                for pair in examples
            )
        ):
            return {
                "ticket": ticket,
                "ok": False,
                "status": "error",
                "message": "Нужны пары примеров и одна входная сетка без ответа.",
                "hypotheses": [],
            }
        result = self.solver.solve(examples, request["input"], cancel=cancel)
        return {"ticket": ticket, **result}
