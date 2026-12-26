"""Run a teacher or evaluate a point policy in a new isolated local browser."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from .actions import Actions, Miss, require
from .isolated import isolated, viewport
from .pilot import demonstrate
from .records import DRAFT
from .session import LAYOUTS, THEMES, Session
from .teacher import Policy, Recorder, Step
from .verify import check


def run_session(
    *,
    seed=173,
    width=1280,
    height=800,
    theme="lagoon",
    layout="left",
    policy: Policy | None = None,
    on_step: Callable[[Step], None] | None = None,
    scroll_policy=False,
    keyboard=False,
    record=None,
    root=None,
    chromium=None,
):
    """Run one headless session on a fresh loopback origin.

    policy(png_bytes, goal) returns a pair of integer pixels or None. The teacher
    still supplies the goal, typing and keys. A rejected target ends the run
    before sending a click. The optional callback on_step receives annotations
    and must be kept separate from a policy when measuring blind performance.
    """
    from playwright.sync_api import Error as BrowserError

    viewport(width, height)
    recorder = Recorder(record, on_step)
    started = perf_counter()
    result = {
        "ok": False,
        "seed": seed,
        "width": width,
        "height": height,
        "theme": theme,
        "layout": layout,
        "keyboard": keyboard,
        "policy": policy is not None,
        "scroll_policy": scroll_policy,
        "system": platform.system(),
    }
    workspace = (
        nullcontext(root)
        if root is not None
        else tempfile.TemporaryDirectory(prefix="office-web-test-")
    )
    with workspace as parent:
        session = Session(parent, seed, theme=theme, layout=layout)
        if root is not None:
            result["folder"] = str(session.files.root)
        with isolated(session, width, height, chromium) as client:
            url, page = client.url, client.page
            errors, local_requests = client.issues, client.requests
            result["chromium"] = client.version
            actions = Actions(page, url, recorder, policy, scroll_policy, errors)
            try:
                initial = page.goto(url + "/mail", wait_until="load")
                require(initial and initial.ok, "Не открылась почта.")
                actual = demonstrate(actions, keyboard)
                require(
                    actual == session.files.read("out", DRAFT),
                    "Скачанная копия черновика отличается от сохранённой.",
                )
                result["download_verified"] = True
                verdict = check(session)
                result["checks"] = verdict["checks"]
                result["ok"] = bool(verdict["ok"] and not errors)
            except Miss as exc:
                result["error"] = str(exc)
            except BrowserError as exc:
                result["error"] = "Ошибка интерфейса. " + str(exc).splitlines()[0][:220]
            if not result["ok"]:
                result["at"] = actions.current
            result.update(
                steps=recorder.count,
                bytes=recorder.size,
                actions=dict(actions.counts),
                points=actions.valid_points,
                policy_ms=actions.policy_ms,
                transitions=actions.transitions,
                views=actions.views,
                events=session.events,
                issues=errors,
                localhost_requests=len(local_requests),
            )
    result["wall_ms"] = round((perf_counter() - started) * 1000, 2)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=173)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--theme", choices=THEMES, default=THEMES[0])
    p.add_argument("--layout", choices=LAYOUTS, default=LAYOUTS[0])
    p.add_argument(
        "--record", type=Path, help="New demonstration directory (must not exist)"
    )
    p.add_argument(
        "--root", type=Path, help="Optional existing local parent for retained files"
    )
    p.add_argument("--report", type=Path, help="New JSON file")
    p.add_argument(
        "--chromium", type=Path, help="Optional path to Chromium, Edge or Chrome"
    )
    p.add_argument("--keyboard", action="store_true")
    opts = vars(p.parse_args())
    report = opts.pop("report")
    result = run_session(**opts)
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if report:
        with report.open("x", encoding="utf-8") as f:
            f.write(data)
    print(data, end="")
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
