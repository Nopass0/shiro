"""Вымышленная очередь писем. Приёмник знает раскладку, зрительная модель — нет."""

from __future__ import annotations

import random
from dataclasses import dataclass

from bench.office_unseen.transport import DATA, START

from .command import DEPARTMENTS, check

STATES = ("Принято", "Отозвано", "Черновик", "Архив")
SIZES = ((1044, 701), (1168, 744), (1232, 830), (1090, 740))
FONTS = ("Arial", "Tahoma", "Segoe UI", "Verdana", "Calibri")
PALETTES = (
    ("#eff4fc", "#fdfefe", "#203956", "#41608c", "#185aa8", "#ffffff"),
    ("#121b2e", "#26344a", "#f3f5ff", "#7794b6", "#b5e3fa", "#173f58"),
    ("#f8f3e9", "#fffffc", "#3a3024", "#827453", "#704f1c", "#ffffff"),
    ("#e8f2ee", "#fcfffb", "#112a20", "#5e8076", "#187255", "#ffffff"),
)


@dataclass(frozen=True)
class Entry:
    line: int
    order: int
    kind: str
    status: str


class Queue:
    """Новая раскладка на каждом переходе. Любое чужое нажатие завершает опыт."""

    def __init__(self, seed, goal, file, fault, length=39, *, new=False):
        self.seed = seed
        self.rng = r = random.Random(seed)
        self.fault = fault
        self.data = file
        self.size = r.choice(SIZES)
        if new:
            self.size = r.choice(((1006, 703), (1312, 787), (1072, 834)))
        self.cold = new
        self.layout = []
        self.routes = {}
        self.actions = []
        self.bad = 0
        self.opened = 0
        self.changed = False
        self.sent = False
        self.active = None
        self.genuine = None
        self.kind = goal.kind
        self.order = goal.order
        other = next(k for k in DEPARTMENTS if k != goal.kind)
        pick = r.randrange(2, length - 6)
        different = [k for k in range(20, 100) if k != goal.order]
        self.rows = []
        for i in range(length):
            row = Entry(
                1001 + i, r.choice(different), r.choice(DEPARTMENTS), r.choice(STATES)
            )
            if i == pick:
                row = Entry(
                    row.line,
                    goal.order,
                    goal.kind,
                    STATES[0] if fault != "missing" else STATES[-1],
                )
                self.genuine = row
            elif i == length - 2:
                row = Entry(
                    row.line,
                    goal.order,
                    goal.kind,
                    STATES[0] if fault == "ambiguous" else STATES[1],
                )
            elif i == 0:
                row = Entry(row.line, goal.order, other, STATES[0])
            elif i == pick - 1:
                row = Entry(row.line, goal.order, goal.kind, STATES[2])
            self.rows.append(row)

    def layout_css(self):
        r = self.rng
        h = r.choice((48, 54, 58, 62))
        radius = r.choice((3, 6, 10, 16))
        fs = r.choice((18, 19, 20, 21))
        face = r.choice(FONTS)
        scheme = r.randrange(4)
        bg, paper, ink, stroke, accent, white = PALETTES[scheme]
        width = r.randint(76, 92)
        top = r.randint(24, 48)
        alt = ""
        if self.cold:
            # Независимая вёрстка второй серии. Другая типографика, интервалы,
            # выравнивание и поля, полоса навигации с заголовками.
            face = r.choice(("Trebuchet MS", "Arial", "Segoe UI", "Tahoma"))
            fs = r.choice((19, 20, 22))
            width = r.choice((79, 86, 93))
            h = r.choice((52, 56, 64))
            radius = r.choice((1, 13, 19))
            step = r.randint(8, 18)
            side = r.choice(("left", "right"))
            alt = f"""main{{margin-{side}:3%;}}
            h1{{text-align:{side};font-size:27px}}
            a,section{{gap:{step}px;margin-bottom:{step}px}}
            main > a:nth-child(odd) span{{border-width:2px}}
            p{{margin-bottom:10px;text-align:{side}}}
            aside{{margin-left:auto}}
            """
        self.layout.append([self.size, scheme, face, h, fs, width, radius])
        return f"""
*{{box-sizing:border-box}} body{{margin:0;background:{bg};color:{ink};font:{fs}px '{face}', sans-serif}}
main{{max-width:1100px;width:{width}%;margin:auto;padding:{top}px 0 30px}}
h1{{font-size:32px;margin:0 0 3px}}p{{font-size:15px;opacity:.82;margin:0 0 24px}}
a,section{{display:flex;gap:12px;margin:0 0 12px;align-items:center;text-decoration:none;color:{ink}}}
span{{display:flex;flex:1;align-items:center;justify-content:center;height:{h}px;border-radius:{radius}px;background:{paper};border:1px solid {stroke}}}
em{{font-style:normal;display:block;padding:16px 0 7px;font-size:14px}}
.b{{background:{accent};color:{white};font-weight:600}}
.n{{flex:.67;font-variant-numeric:tabular-nums}}
aside{{display:flex;gap:19px;max-width:590px;margin-top:30px}}
aside a{{flex:1}}aside span{{min-width:184px}}
{alt}
"""

    def link(self, target):
        path = f"/q{self.rng.getrandbits(49):x}"
        check(path not in self.routes, "route")
        self.routes[path] = target
        return path

    def cells(self, row, order):
        columns = (
            f'<span class="n">{row.line}</span>',
            f'<span class="n">{row.order}</span>',
            f"<span>{row.kind.capitalize()}</span>",
            f"<span>{row.status}</span>",
        )
        return "".join(columns[k] for k in order)

    def page(self):
        self.routes = {}
        css = self.layout_css()
        title = self.rng.choice(
            ("Журнал склада", "Проверка заявок", "Обмен документами", "Сверка за смену")
        )
        template = (
            '<!doctype html><html lang="ru"><meta charset="utf-8"><style>'
            + css
            + "</style><main><h1>"
            + title
            + "</h1>"
        )
        order = self.rng.sample(range(4), 4)
        if self.active is None:
            cols = ("Позиция", "Заявка", "Операция", "Статус")
            if self.cold:
                cols = (
                    "Поля в разном порядке",
                    "№ строки",
                    "№ заявки",
                    "статус и операция",
                )
            template += (
                "<p>Учебная почта &nbsp; / &nbsp; "
                + "  ·  ".join(cols[i] for i in (range(4) if self.cold else order))
                + "</p>"
            )
            for item in self.rows:
                sequence = self.rng.sample(order, 4) if self.cold else order
                template += (
                    f'<a href="{self.link(item)}">'
                    + self.cells(item, sequence)
                    + "</a>"
                )
            template += f'<section><span class="n">{1000 + len(self.rows)}</span><span>Конец</span></section>'
        else:
            template += "<p>Вложение к заявке · учебная копия</p>"
            template += "<section>" + self.cells(self.active, order) + "</section>"
            template += "<aside>"
            links = [(self.link("back"), "Назад"), (DATA, "Скачать")]
            self.rng.shuffle(links)
            for dest, label in links:
                template += f'<a href="{dest}"><span class="b">{label}</span></a>'
            template += "</aside>"
        return (template + "</main></html>").encode("utf8")

    def respond(self, path):
        if path == START:
            check(not self.actions and not self.layout, "second_start")
            return self.page()
        if path == DATA:
            self.actions.append("download")
            if (
                self.active != self.genuine
                or self.sent
                or self.fault in ("ambiguous", "missing")
            ):
                self.bad += 1
                raise ValueError("Чужая выгрузка")
            self.sent = True
            return self.data
        selected = self.routes.pop(path, None)
        if selected == "back":
            self.actions.append("back")
            if self.active is None or self.active == self.genuine:
                self.bad += 1
                raise ValueError("Неверный возврат")
            self.active = None
        elif (
            selected == self.genuine
            and self.active is None
            and self.fault not in ("ambiguous", "missing")
        ):
            self.opened += 1
            self.actions.append("open")
            self.active = selected
            if self.fault == "redirect" and self.opened == 1:
                self.active = self.rows[0]
                self.changed = True
        else:
            self.bad += 1
            raise ValueError("Неверное нажатие")
        return self.page()
