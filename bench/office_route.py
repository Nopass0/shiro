"""Локальная почта → Calc → отчёт и скачанный черновик с исправленным XLSX."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path

from bench.office_calc import imported, isolated, patch, snapshot
from bench.office_calc_eval import change, interact, ms, record
from bench.office_web.artifacts import draft, workbook
from bench.office_web.isolated import viewport
from bench.office_web.loop import FINISH, Trace, parse_action
from bench.office_web.records import BOOK, DRAFT, REPORT
from bench.office_web.session import Session
from bench.office_web.verify import check, sheet_values, truth
from integrations.office.__main__ import output_path, serving
from integrations.office.browser import window
from integrations.office.pipe import Closed
from integrations.office.pixels import PortableShift
from shira.calc_plan import COLUMNS, Agent, Planner
from shira.calc_view import NativeAgent, NativePlanner


@dataclass(frozen=True)
class Handoff:
    source: bytes
    scale: int
    mode: str = "route"
    requested: tuple[str, ...] = ("Сумма", "Объём", "Заказов")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def log(path, data):
    record(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode())


def interrupted_copy(book):
    """Подготовка рабочей копии документа текущего сеанса. Файлы извне не принимаются."""
    rows = sheet_values(book)
    group = {"Район": "zone", "Бригада": "team"}.get(rows[0][0])
    require(
        group and book == workbook(group, rows[1:-1]),
        "Полученная книга не совпадает с локальным учебным форматом.",
    )
    count = len(rows)
    return patch(
        book,
        {f"B{count}": change(rows[-1][1]), f"C{count}": None, f"D{count}": None},
    )


class LinkedSession(Session):
    """Исходный черновик остаётся для всех проверок базовой смены."""

    calc_copy = None
    linked = None

    def _draft(self, form):
        page = super()._draft(form)
        require(
            self.calc_copy and self.attachments == ("book", "summary"),
            "Для нового черновика выбери исправленную книгу и отчёт.",
        )
        self.linked = draft(
            self.package(),
            self.body,
            [(BOOK, self.calc_copy), self.read_asset("summary")],
        )
        return page

    def read_asset(self, kind):
        if kind == "draft" and self.linked is not None:
            return DRAFT, self.linked
        return super().read_asset(kind)


class Relay(PortableShift):
    """Переносит в браузер только результаты, заново прочитанные на листе."""

    waiting = False

    def collect(self, image):
        result = super().collect(image)
        if result is None:
            del self.vars["amount"], self.vars["answer"]
            self.waiting = True
        return result

    def accept_totals(self, plan):
        if not self.waiting or plan.edits or len(plan.observed) != 3:
            raise Closed("Повторная проверка итогов не завершена.")
        count, units, amount = plan.observed
        if not all(type(v) is int and 0 <= v < 100_000_000 for v in plan.observed):
            raise Closed("Не совпали типы итоговых значений.")
        self.vars["amount"] = str(amount)
        self.vars["answer"] = (
            f"Прилагаю сводку и таблицу по проекту «{self.vars['project']}». "
            f"Заказов — {count}. Объём — {units}. Общая сумма за смену — {amount} ₽."
        )
        self.waiting = False


@contextmanager
def transport(args):
    if getattr(args, "native", False):
        from bench.office_calc_msi import DIGEST
        from bench.office_calc_window import isolated as native_window

        with native_window() as app:
            yield (
                app,
                {
                    "product": "LibreOffice Calc 26.8.4 Windows x86-64",
                    "msi_sha256": DIGEST,
                },
            )
    else:
        with isolated(args.program, args.headers) as entry:
            yield entry


def calc_result(app, planner, handoff, folder, captured):
    native = isinstance(planner, NativePlanner)
    agent, commands, ticks, injected, reason, extra, elapsed, saved = interact(
        app,
        planner,
        handoff,
        folder,
        actor=NativeAgent if native else Agent,
        captured=captured,
    )
    trace = {
        "commands": commands,
        "decision_ms": ticks,
        "extra_frames": extra,
        "readback": agent.readback,
        "reason": reason,
        "injected": injected,
        "corrections": agent.corrections,
        "elapsed_ms": elapsed,
        "source_sha256": digest(handoff.source),
        "output_sha256": digest(saved),
        "scale": handoff.scale,
        "transport": "window" if native else "kit",
    }
    if native:
        trace["retry_geometry"] = "quarter"
    log(folder / "Действия.json", trace)
    require(
        agent.phase == "done" and agent.corrections == 1 and injected,
        "Calc не подтвердил ввод.",
    )
    # Заново открываем собственный результат. Скрытой проверки XML ещё нет.
    app.generated(saved, handoff.scale)
    page = app.frame()
    captured()
    snapshot(folder, "Повторное открытие.png", page)
    totals = planner.page(page, COLUMNS)
    require(not totals.edits, "После повторного открытия обнаружена ошибка.")
    return totals, saved, trace


def verify(session, downloaded, linked, observed):
    """Проверка по эталону только после выхода агента из обоих приложений."""
    original = check(session)
    _, rows = truth(session.case, session.files)
    expected = {
        f"{col}{i}": value
        for i, row in enumerate(rows, 1)
        for col, value in zip("ABCD", row, strict=True)
    }
    letter = session.case.last_approved()
    msg = BytesParser(policy=policy.default).parsebytes(downloaded)
    parts = list(msg.iter_attachments())
    body = msg.get_body(("plain",))
    checks = {
        "base": original["ok"] and session.events[-1:] == ["review"],
        "typed": tuple(rows[-1][1:]) == tuple(observed),
        "xlsx": imported(linked) == expected,
        "download": downloaded == session.linked,
        "reply": (
            msg["To"] == letter.address
            and msg["In-Reply-To"] == letter.ref
            and msg["Subject"] == "Re: " + letter.title
            and bool(body)
            and body.get_content().strip() == session.body.strip()
            and all(
                word in session.body
                for word in (
                    f"Заказов — {rows[-1][1]}.",
                    f"Объём — {rows[-1][2]}.",
                    f"Общая сумма за смену — {rows[-1][3]} ₽.",
                )
            )
        ),
        "attachments": (
            len(parts) == 2
            and {p.get_filename(): p.get_payload(decode=True) for p in parts}
            == {BOOK: linked, REPORT: session.files.read("out", REPORT)}
        ),
    }
    return original["checks"], checks


def run(args):
    viewport(args.width, args.height)
    require(
        50 <= args.delay <= 2000 and 10 <= args.scale <= 14, "Проверь параметры опыта."
    )
    if args.out.exists():
        raise FileExistsError("Выбери новую учебную папку.")
    root = output_path(args.out)
    desk = LinkedSession(root, args.seed, defer_review=True)
    native = getattr(args, "native", False)
    actor, planner = Relay(), NativePlanner() if native else Planner()
    trace = Trace(root / "Браузер")
    report = {
        "scope": "Отдельная учебная вкладка и процесс LibreOfficeKit. Выбор процесса задан сценарием. Исправление через координаты и клавиши. Реального почтового аккаунта и отправки нет.",
        "platform": platform.platform(),
        "seed": args.seed,
        "width": args.width,
        "height": args.height,
        "delay_ms": args.delay,
        "ok": False,
    }
    if native:
        report.update(
            scope="Отдельная локальная страница Edge и собственное окно LibreOffice Calc. Выбор процесса задан сценарием. Работа по снимкам окна и страницы. Щелчки и набор адресованы только этим приложениям. Реальных аккаунтов и отправки нет.",
            transport="window",
            model_sha256={
                name: digest(Path("models", name).read_bytes())
                for name in ("display.onnx", "calc_win.npz")
            },
        )
    actions = Counter()
    capture_ms = []
    browser_ms = []
    start = time.perf_counter_ns()

    def captured():
        capture_ms.append(ms(start))

    current = None
    try:
        with ExitStack() as stack:
            # Отдельный срок жизни Calc. После повторного чтения окно
            # не должно перекрывать Edge и замедлять отрисовку вкладки.
            calc = stack.enter_context(ExitStack())
            app, version = calc.enter_context(transport(args))
            url = stack.enter_context(serving(desk))
            page = stack.enter_context(
                window(url, args.width, args.height, browser=args.browser, show=native)
            )
            report.update(browser=page.version, calc=version)
            instruction = desk.case.brief + FINISH
            for i in range(100):
                if ms(start) > 240_000:
                    raise Closed("Истекло время связанного опыта.")
                # Дожидаемся ответа на действие, в том числе создания
                # книги на стороне учебного сайта, прежде чем открыть её.
                png = page.capture(args.delay / 1000)
                if actor.waiting:
                    require(
                        current is None, "Повторный переход к уже сохранённой книге."
                    )
                    with desk.lock:
                        book = desk.files.read("out", BOOK)
                    report.update(after_browser_step=i, book_sha256=digest(book))
                    handoff = Handoff(
                        interrupted_copy(book), app.zoom if native else args.scale
                    )
                    current, saved, details = calc_result(
                        app, planner, handoff, root / "Calc", captured
                    )
                    calc.close()
                    actor.accept_totals(current)
                    with desk.lock:
                        desk.calc_copy = saved
                    report.update(
                        observed=current.observed,
                        calc_steps=len(details["commands"]),
                        calc_corrections=details["corrections"],
                        calc_sha256=details["output_sha256"],
                    )
                    # После возврата требуется новый снимок вкладки.
                    png = page.capture(args.delay / 1000)
                captured()
                t = time.perf_counter_ns()
                cmd = parse_action(
                    actor(png, instruction if i == 0 else None), args.width, args.height
                )
                browser_ms.append(ms(t))
                trace.add(png, cmd)
                if cmd["action"] == "stop":
                    break
                page.dispatch(cmd)
                actions[cmd["action"]] += 1
            else:
                raise Closed("Превышен предел действий.")
            downloaded = page.downloaded()
        require(
            current is not None and downloaded, "Нужен скачанный локальный черновик."
        )
        base, checks = verify(desk, downloaded, desk.calc_copy, current.observed)
        record(root / "Проверенный ответ.eml", downloaded)
        report.update(
            base_checks=base,
            checks=checks,
            draft_sha256=digest(downloaded),
            ok=all(checks.values()) and not trace.truncated,
        )
    finally:
        report.update(
            browser_actions=dict(actions),
            browser_frames=trace.frames,
            frame_ms=capture_ms,
            browser_decision_ms=browser_ms,
            policy_stop=actor.reason,
            wall_ms=ms(start),
        )
        log(root / "Проверка.json", report)
    print(json.dumps(report, ensure_ascii=False))
    return int(not report["ok"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", type=Path)
    p.add_argument("--native", action="store_true")
    p.add_argument("--headers", type=Path)
    p.add_argument("--browser", choices=("auto", "edge", "chrome"), default="auto")
    p.add_argument("--seed", type=int, default=576983278)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=800)
    p.add_argument("--scale", type=int, default=10)
    p.add_argument("--delay", type=int, default=220)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not args.native and (not args.program or not args.headers):
        p.error("Для LibreOfficeKit требуются --program и --headers.")
    if args.native and args.browser != "edge":
        p.error("В нативном опыте нужен --browser edge.")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
