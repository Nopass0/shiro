"""Run an unassisted screenshot policy against an isolated local exercise.

The only observations are the first task text and viewport PNGs. No controller,
selector, reference point, view name or success indicator is exposed mid-run.
"""

from __future__ import annotations

import json
import math
import operator
import platform
import queue
import tempfile
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from .isolated import isolated, viewport
from .records import DRAFT, MAX_FILE
from .session import Session
from .verify import check

Agent = Callable[[bytes, str | None], dict]
KEYS = {
    "Tab",
    "Shift+Tab",
    "Enter",
    "Space",
    "Escape",
    "/",
    "Home",
    "End",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "PageUp",
    "PageDown",
    "Backspace",
    "Delete",
    "Control+a",
    "Shift+Home",
    "Shift+End",
    "Shift+ArrowLeft",
    "Shift+ArrowRight",
}
FINISH = (
    " Сохрани черновик с коротким ответом на русском языке. "
    "Скачай «Черновик.eml», нажми «Проверить итог» и заверши смену."
)


def integer(value, lo, hi):
    if isinstance(value, bool):
        raise TypeError("Ожидается целое число.")
    x = operator.index(value)
    if not lo <= x <= hi:
        raise ValueError("Значение вне допустимого диапазона.")
    return x


def parse_action(data, width, height):
    """Validate input syntax and viewport bounds only, without seeing the page."""
    if not isinstance(data, dict):
        raise TypeError("Ожидается словарь действия.")
    kind = data.get("action")
    if kind in ("click", "mouse", "scroll"):
        x = integer(data.get("x"), 0, width - 1)
        y = integer(data.get("y"), 0, height - 1)
        if kind == "scroll":
            dy = integer(data.get("dy"), -4096, 4096)
            if dy:
                return {"action": "scroll", "x": x, "y": y, "dy": dy}
        else:
            return {"action": "click", "x": x, "y": y}
    if kind in ("key", "keys") and data.get("key") in KEYS:
        return {"action": "key", "key": data["key"]}
    if kind == "type":
        value = data.get("text")
        if (
            isinstance(value, str)
            and 1 <= len(value) <= 300
            and value.replace("\n", " ").isprintable()
        ):
            return {"action": "type", "text": value}
    if kind == "stop":
        return {"action": "stop"}
    raise ValueError("Неизвестное или некорректное действие.")


def dispatch(page, data):
    kind = data["action"]
    if kind == "click":
        page.mouse.click(data["x"], data["y"])
    elif kind == "scroll":
        page.mouse.move(data["x"], data["y"])
        page.mouse.wheel(0, data["dy"])
    elif kind == "key":
        page.keyboard.press(data["key"])
    elif kind == "type":
        page.keyboard.insert_text(data["text"])


class AgentWorker:
    """One actor thread per run. Only the foreground owns the browser."""

    def __init__(self, agent):
        self.agent = agent
        self.requests = queue.Queue()
        self.responses = queue.Queue()

    def serve(self):
        while (sample := self.requests.get()) is not None:
            try:
                reply = self.agent(*sample)
            except BaseException as err:  # noqa: BLE001 - report failure across the thread boundary
                self.responses.put((None, type(err).__name__))
            else:
                self.responses.put((reply, None))

    def __enter__(self):
        worker = threading.Thread(
            target=self.serve, daemon=True, name="office-web-policy"
        )
        worker.start()
        return self

    def __exit__(self, *_):
        self.requests.put(None)

    def get(self, img, task, deadline):
        self.requests.put((img, task))
        return self.responses.get(timeout=max(0, deadline - perf_counter()))


class Trace:
    """Optional private trace with the agent's own actions and no expert labels."""

    def __init__(self, folder):
        self.folder = Path(folder) if folder is not None else None
        if self.folder:
            self.folder.mkdir(exist_ok=False)
        self.size = 0
        self.frames = 0
        self.truncated = False

    def add(self, png, action):
        if self.folder is None or self.truncated:
            return
        name = f"{self.frames + 1:04d}.png"
        line = (
            json.dumps({"image": name, **action}, ensure_ascii=False) + "\n"
        ).encode()
        if self.size + len(png) + len(line) > 60_000_000:
            self.truncated = True
            return
        with (self.folder / name).open("xb") as f:
            f.write(png)
        with (self.folder / "actions.jsonl").open("ab") as f:
            f.write(line)
        self.frames += 1
        self.size += len(png) + len(line)


def observe(client, deadline):
    """A navigation can begin between the load event and the screen capture.

    Retry only the observation. Never send the previous action a second time.
    """
    from playwright.sync_api import Error as BrowserError

    page = client.page
    for attempt in range(3):
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        page.wait_for_timeout(min(55 + 45 * attempt, remaining * 1000))
        if client.issues or not client.local():
            return None
        try:
            timeout = max(1, min(3500, (deadline - perf_counter()) * 1000))
            page.wait_for_load_state("load", timeout=timeout)
            return page.screenshot(type="png", caret="hide", timeout=timeout)
        except BrowserError:
            if perf_counter() >= deadline:
                return None
            if attempt == 2 or page.is_closed():
                raise
    return None


def interact(client, worker, task, trace, width, height, max_steps, deadline, result):
    page = client.page
    counts = Counter()
    result["agent_ms"] = []
    result["actions"] = counts
    result["steps"] = 0
    result["frames"] = 0
    for i in range(max_steps):
        if perf_counter() >= deadline:
            return "timeout"
        # Let the browser deliver input, including wheel events, and draw it.
        # No lookup of elements, URLs of the exercise views or accepted points.
        image = observe(client, deadline)
        if image is None:
            return "timeout" if perf_counter() >= deadline else "browser_error"
        result["frames"] += 1
        if perf_counter() >= deadline:
            trace.add(image, {"action": "timeout"})
            return "timeout"
        before = perf_counter()
        try:
            data, error = worker.get(image, task if i == 0 else None, deadline)
        except queue.Empty:
            data, error = None, "timeout"
        end = perf_counter()
        result["agent_ms"].append(round((end - before) * 1000, 3))
        if end >= deadline or error == "timeout":
            trace.add(image, {"action": "timeout"})
            return "timeout"
        if error:
            client.issues.append("agent " + error)
            trace.add(image, {"action": "agent_error"})
            return "agent_error"
        try:
            command = parse_action(data, width, height)
        except (ValueError, TypeError, OverflowError):
            trace.add(image, {"action": "invalid"})
            return "invalid_action"
        trace.add(image, command)
        if command["action"] == "stop":
            return "stop"
        if client.issues or not client.local():
            return "browser_error"
        if perf_counter() >= deadline:
            return "timeout"
        dispatch(page, command)
        counts[command["action"]] += 1
        result["steps"] += 1
    return "max_steps"


def valid_downloads(downloads, session):
    """Only after interaction, compare browser downloads with persisted bytes."""
    if not downloads or not session.body:
        return False
    target = session.files.read("out", DRAFT)
    for item in downloads:
        if item.suggested_filename == DRAFT and not item.failure():
            path = item.path()
            if path and path.stat().st_size <= MAX_FILE and path.read_bytes() == target:
                return True
    return False


def run_agent(
    agent: Agent,
    *,
    seed=173,
    width=1280,
    height=800,
    theme="lagoon",
    layout="left",
    max_steps=120,
    max_seconds=180,
    record=None,
    root=None,
    chromium=None,
):
    """Run a trusted local callback in a dedicated thread, without teacher hints.

    agent(png, request) receives the request string once and None thereafter.
    Actions are {action:'click',x,y}, {action:'scroll',x,y,dy},
    {action:'key',key}, {action:'type',text} or {action:'stop'}.
    Completion requires explicit stop, a submitted review, a matching download
    and all ten checks on the final workspace. A wrong click is sent as-is.
    """
    from playwright.sync_api import Error as BrowserError

    viewport(width, height)
    integer(max_steps, 1, 500)
    if (
        not callable(agent)
        or type(max_seconds) not in (float, int)
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= 3600
    ):
        raise ValueError("Нужен агент и положительный лимит времени не более часа.")
    started = perf_counter()
    trace = Trace(record)
    result = {
        "ok": False,
        "seed": seed,
        "width": width,
        "height": height,
        "theme": theme,
        "layout": layout,
        "system": platform.system(),
        "max_steps": max_steps,
        "max_seconds": max_seconds,
        "download_verified": False,
        "actions": {},
        "agent_ms": [],
        "steps": 0,
        "frames": 0,
    }
    workspace = (
        nullcontext(root)
        if root is not None
        else tempfile.TemporaryDirectory(prefix="office-web-loop-")
    )
    with workspace as parent:
        session = Session(parent, seed, theme=theme, layout=layout, defer_review=True)
        task = session.case.brief + FINISH
        if root is not None:
            result["folder"] = str(session.files.root)
        with isolated(session, width, height, chromium) as client:
            downloads = []
            page = client.page
            page.on("download", lambda item: downloads.append(item))
            result["chromium"] = client.version
            try:
                page.goto(client.url + "/mail", wait_until="load")
                start = perf_counter()
                with AgentWorker(agent) as worker:
                    result["reason"] = interact(
                        client,
                        worker,
                        task,
                        trace,
                        width,
                        height,
                        max_steps,
                        start + max_seconds,
                        result,
                    )
                result["interaction_ms"] = round((perf_counter() - start) * 1000, 2)
                page.wait_for_timeout(80)
                # Everything below this point is withheld from the policy.
                result["download_verified"] = valid_downloads(downloads, session)
            except BrowserError as exc:
                result["reason"] = "browser_error"
                client.issues.append(str(exc).splitlines()[0][:180])
            except (OSError, ValueError):
                result["reason"] = "file_error"
                client.issues.append("file error")
            result.update(
                issues=client.issues,
                localhost_requests=len(client.requests),
                downloads=len(downloads),
            )
        verdict = check(session)
        result.update(
            checks=verdict["checks"],
            reviewed=session.events[-1:] == ["review"],
            events=session.events,
            recorded_frames=trace.frames,
            bytes=trace.size,
            trace_truncated=trace.truncated,
            agent_total_ms=round(sum(result["agent_ms"]), 3),
        )
        result["ok"] = bool(
            result["reason"] == "stop"
            and verdict["ok"]
            and result["reviewed"]
            and result["download_verified"]
            and not result["issues"]
        )
        result["actions"] = dict(result["actions"])
    result["wall_ms"] = round((perf_counter() - started) * 1000, 2)
    return result
