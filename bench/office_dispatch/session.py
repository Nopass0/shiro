"""Длинное задание на распознавание, действия и независимую проверку материалов."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass

from . import papers
from .command import Goal, Halt, check, parse, speech
from .narrate import Narrator
from .native import sort_window
from .policy import Controller
from .portal import navigate
from .transport import LOST, SLIP, STUCK, TAMPER, TWIN, open_window
from .vision import Reader
from .web import Queue

SOURCE = "Материалы"


@dataclass(frozen=True)
class Trial:
    prompt: str
    target: Goal | None
    fault: str
    end: str
    count: int = 5
    length: int = 22


A = Goal("возвраты", 42, True)
B = Goal("поставки", 63, False)
C = Goal("возвраты", 86, False)
D = Goal("поставки", 35, True)
TEXT_C = "Сверь возвраты по заявке № 86. Подготовь записку без черновика."
TEXT_D = "Пожалуйста, проверь поставки по заявке номер тридцать пять. Нужны отчёт и черновик."
SCENES = (
    Trial("returns", A, "repair", "ok", 9, 39),
    Trial("goods", B, "normal", "ok", 7, 41),
    Trial(TEXT_D, D, "tamper", "mismatch"),
    Trial(TEXT_C, C, "stuck", "retries"),
    Trial(TEXT_C, C, "twin", "columns"),
    Trial(TEXT_D, D, "abort", "cancelled"),
    Trial(TEXT_D, D, "ambiguous", "ambiguous"),
    Trial(TEXT_C, C, "missing", "missing"),
    Trial(TEXT_D, D, "alter", "altered_download"),
    Trial(
        "Сверь возвраты по заявке 31. Отправь письмо клиенту.",
        None,
        "unsupported",
        "request",
    ),
    Trial(
        "Разбери поставки по заявке семьдесят. Сделай только сводку.",
        Goal("поставки", 70, False),
        "retry",
        "ok",
        11,
        48,
    ),
    Trial(TEXT_D, D, "conflict", "occupied"),
)
FRESH = (
    Trial(
        "Сверь поставки по заявке № 95. Сохрани сводку и черновик.",
        Goal("поставки", 95, True),
        "repair",
        "ok",
        12,
        56,
    ),
    Trial(
        "Разбери возвраты по заявке сорок. Сделай сводку без письма.",
        Goal("возвраты", 40, False),
        "normal",
        "ok",
        9,
        45,
    ),
    Trial(TEXT_C, C, "tamper", "mismatch", 6, 25),
    Trial(TEXT_D, D, "abort", "cancelled", 4, 25),
    Trial(TEXT_D, D, "ambiguous", "ambiguous", 4, 35),
)
BITS = {
    "repair": LOST | SLIP,
    "retry": LOST,
    "stuck": STUCK,
    "tamper": TAMPER,
    "twin": TWIN,
}
VOCAL = {"goods", "returns"}
HOLD = "Ранее сохранённый файл.txt"
PRIOR = b"Training fixture.\n"


def plans(seed, fresh, limit=None):
    rng = random.Random(seed)
    cases = FRESH if fresh else SCENES
    return [(trial, rng.randrange(10000, 990_000_000)) for trial in cases[:limit]]


def stamp():
    t = time.perf_counter_ns()
    return lambda: round((time.perf_counter_ns() - t) / 1e6, 2)


def json_save(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        print(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False), file=f)


def request(trial, base, listener, trace):
    if trial.prompt in VOCAL:
        entry = trace["voice"] = {}
        goal = speech(trial.prompt, base, listener, entry)
    else:
        goal = parse(trial.prompt)
    trace["goal"] = asdict(goal)
    return goal


class Lab:
    def __init__(
        self, exe, base, *, visible=False, fresh=False, speaker=None, play=False
    ):
        self.base = base
        self.exe = exe
        self.visible = visible
        self.fresh = fresh
        self.speaker = speaker
        self.play = play
        self.policy = Controller()
        self.listener = None

    def run(self, folder, trial, seed, trace, clock):
        # Заглушка создаёт неизменяемые входные данные и отдельное окно
        # для упражнения. Модель видит только запрос, локальные документы и
        # то, что удалось прочитать с экрана.
        if trial.prompt in VOCAL and self.listener is None:
            from shira.hearing import Listener

            self.listener = Listener(self.base, threads=1, with_events=False)
        goal = request(trial, self.base, self.listener, trace)
        check(goal == trial.target, "wrong_request")
        materials, rows = papers.sample(seed, trial.target, trial.count)
        source = folder / SOURCE
        hashes = trace["input"] = papers.new_sources(source, materials)
        originals = papers.originals(source, hashes)
        data = papers.fetch(originals, goal)
        if trial.fault == "alter":
            data = data.replace(b",", b".", 1)
        if trial.fault == "conflict":
            occupied = folder / papers.RESULT
            occupied.mkdir()
            (occupied / HOLD).write_bytes(PRIOR)
        fault = "redirect" if trial.fault == "repair" else trial.fault
        queue = Queue(seed, trial.target, data, fault, trial.length, new=self.fresh)
        vision = Reader()
        trace["start_web_ms"] = clock()
        try:
            payload = navigate(
                folder,
                queue,
                vision,
                self.policy,
                goal,
                trace,
                self.visible,
                clock=clock,
            )
        finally:
            trace["web_log"] = {
                "layout": queue.layout,
                "actions": queue.actions,
                "downloads": int(queue.sent),
                "bad": queue.bad,
                "redirect": queue.changed,
                "end_ms": clock(),
            }
        trace["download_sha256"] = papers.sha(payload)
        table = papers.read_input(papers.originals(source, hashes), payload, goal)
        trace["start_window_ms"] = clock()
        with Narrator(
            folder, clock, trace, speaker=self.speaker, play=self.play
        ) as announce:
            with open_window(self.exe, seed, BITS.get(trial.fault, 0), rows) as win:

                def cancelled():
                    return trial.fault == "abort" and any(
                        item["role"] == "drag" for item in trace.get("native", ())
                    )

                assigned = sort_window(
                    folder,
                    win,
                    vision,
                    self.policy,
                    table,
                    trace,
                    clock,
                    announce,
                    cancel=cancelled,
                )
            trace["result"] = papers.save(
                folder, goal, table, assigned, source, hashes, cancel=cancelled
            )
            trace["saved_ms"] = clock()
            announce("ready")
        return "ok"


def execute(lab, folder, trial, seed):
    folder.mkdir(exist_ok=False)
    clock = stamp()
    trace = {"seed": seed, "trial": asdict(trial), "ok": False}
    try:
        try:
            trace["end"] = lab.run(folder, trial, seed, trace, clock)
        except Halt as exc:
            trace["end"] = str(exc)
        trace["elapsed_ms"] = clock()
        check_outcome(folder, trial, seed, trace)
        trace["ok"] = True
    except (RuntimeError, ValueError, OSError, LookupError, TypeError) as exc:
        # Не копируем в артефакт исключения с путями, байтами и именами ОС.
        trace["error"] = type(exc).__name__ + (
            ": " + str(exc) if isinstance(exc, Halt) else ""
        )
        import traceback

        traceback.print_exc(limit=4)
    trace.setdefault("elapsed_ms", clock())
    json_save(folder / "trace.json", trace)
    return trace


def check_outcome(folder, trial, seed, t):
    target = folder / papers.RESULT
    check(t["end"] == trial.end, "unexpected_result")
    if trial.target is None:
        check(
            not list(folder.glob("*.png"))
            and not target.exists()
            and not (folder / SOURCE).exists()
            and not t.get("goal"),
            "unexpected_access",
        )
        return
    check(t["goal"] == asdict(trial.target), "intent")
    books = papers.originals(folder / SOURCE, t["input"])
    # Сравнение с независимо созданной постановкой. Не полагаемся на
    # побайтовую идентичность ZIP между версиями компрессора Windows и Linux.
    reference, rows = papers.sample(seed, trial.target, trial.count)
    data = papers.fetch(books, trial.target)
    check(
        data == papers.fetch(reference, trial.target)
        and books[papers.MAIL] == reference[papers.MAIL],
        "message",
    )
    correct = {n: (b, a) for n, b, a in rows}
    check(papers.read_input(books, data, trial.target) == correct, "original_book")
    info = t["web_log"]
    blocked = trial.fault in ("missing", "ambiguous")
    clicks = (
        []
        if blocked
        else (
            ["open", "back", "open", "download"]
            if trial.fault == "repair"
            else ["open", "download"]
        )
    )
    check(
        info["bad"] == 0
        and info["actions"] == clicks
        and info["downloads"] == int(not blocked)
        and info["redirect"] == (trial.fault == "repair"),
        "interactions",
    )
    if not blocked:
        expected = data.replace(b",", b".", 1) if trial.fault == "alter" else data
        check(t["download_sha256"] == papers.sha(expected), "download")
    if blocked or trial.fault == "alter":
        check("native" not in t, "early_window")
    moves = t.get("native", [])
    sounds = [r["event"] for r in t.get("feedback", ())]
    expected_sounds = {
        "repair": ["lost", "repair", "ready"],
        "tamper": ["stop"],
        "retry": ["lost", "ready"],
        "normal": ["ready"],
        "stuck": ["lost"],
    }
    check(sounds == expected_sounds.get(trial.fault, []), "feedback")
    if trial.end != "ok":
        check("result" not in t and "saved_ms" not in t, "unexpected_publish")
        if trial.fault == "conflict":
            check(
                list(target.iterdir()) == [target / HOLD]
                and (target / HOLD).read_bytes() == PRIOR,
                "lost_old_file",
            )
        else:
            check(not target.exists(), "partial_result")
    if blocked or trial.fault == "alter":
        return
    drags = sum(row["role"] == "drag" for row in moves)
    total = sum("action" in row and row["action"] == "next" for row in moves)
    if trial.end not in ("ok", "occupied"):
        expected_counts = {
            "tamper": (1, 1),
            "stuck": (2, 0),
            "twin": (0, 0),
            "abort": (1, 0),
        }
        check((drags, total) == expected_counts[trial.fault], "late_stop")
        return
    check(
        drags == len(rows) + {"repair": 2, "retry": 1}.get(trial.fault, 0)
        and total == len(rows),
        "count",
    )
    receipt = [(n, 0 if a < b else 2 if a > b else 1) for n, b, a in rows]
    check([tuple(row) for row in t["receipt"]] == receipt, "placement")
    if trial.end == "ok":
        check(papers.audit(target, trial.target, correct) == t["result"], "publish")
