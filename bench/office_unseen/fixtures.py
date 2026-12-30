"""Сторона учебного почтового киоска. Внешнему исполнителю отдаётся только PNG.

Макет, поступки пользователя, эталон и сквозное состояние здесь. Каждый
переход обрабатывается как отдельный запрос к перехватчику нового профиля.
В пределах одного упражнения недопустим выбор произвольного письма.
"""

from __future__ import annotations

import csv
import io
import random
from email import policy
from email.message import EmailMessage
from html import escape
from pathlib import Path

from bench.office_web.records import PROJECTS, SENDERS, TEAMS, ZONES
from integrations.office.envelope import attachment

from .transport import DATA, START, digest, require

STATES = (
    "Согласовано",
    "На проверке",
    "Черновики",
    "Пропущено",
    "Отозвано",
    "Отложено",
)
BREAKS = ("Районы", "Бригады", "Договоры", "Артикулы", "Города", "Склады")
BOXES = ("Вложения", "Переписка", "Вопросы", "История", "Сроки", "Тарифы")
END = ("Скачать", "Выгрузить", "Получить")
TITLES = (
    "Входящие",
    "Подборка отчётов",
    "Рабочее пространство",
    "Дела на неделю",
    "Реестр поставок",
)
CHANNEL = ("Письма", "Рассылки", "Обновления", "Проекты", "Материалы")
KINDS = ("project", "sender", "approval", "section", "group")
NAMES = ("Заказы", "Объём", "Сумма", "Возвраты", "Доставка", "Запас")
AMOUNTS = dict(zip(NAMES, ("шт", "шт", "₽", "₽", "₽", "шт"), strict=True))
FACES = ("Arial", "Verdana", "Segoe UI", "Tahoma")
SIZES = ((1008, 708), (1232, 784), (1096, 736), (1340, 846))
LAYOUTS = (
    ("#f1f5f9", "#ffffff", "#234254", "#e5edf4", "#4b6271", "#b3c3cc", "#1b686c"),
    ("#14212f", "#1e3443", "#eef6fa", "#2a4057", "#b8d6da", "#5b8393", "#145d65"),
    ("#fcf7ee", "#fffefd", "#3c342c", "#f0e3d1", "#6a5c51", "#c8b6a1", "#774435"),
    ("#edf5f2", "#fdfefe", "#143744", "#e0f2ec", "#435d60", "#b8d5d0", "#234e77"),
)


def archive(root: Path, seed: int, project: int, sender: int, group: int, total: int):
    """Сначала записать источник. Ни один клик не меняет его содержимое."""
    rng = random.Random(seed)
    names = list(NAMES)
    rng.shuffle(names)
    places = list((ZONES, TEAMS)[group])
    rng.shuffle(places)
    rows = []
    for place in places:
        rows.append(
            [
                place,
                *[
                    rng.randrange(3, 84)
                    if AMOUNTS[m] == "шт"
                    else rng.randrange(7_240, 28_113)
                    for m in names
                ],
            ]
        )
    j = 1 + names.index("Сумма")
    rows[-1][j] += total - sum(r[j] for r in rows)
    # В соседних полях есть пропуски. Нельзя принять значение первого
    # счётчика за ответ для остальных столбцов.
    for count, extra in enumerate(("Возвраты", "Доставка", "Запас"), 1):
        for row in rng.sample(rows, count):
            row[1 + names.index(extra)] = None
    sums = [sum(row[k + 1] or 0 for row in rows) for k in range(len(names))]
    previous = [
        v + {"Заказы": 2, "Сумма": 110, "Доставка": -78}.get(m, 0)
        for m, v in zip(names, sums, strict=True)
    ]
    header = [("Район", "Бригада")[group], *[f"{m}, {AMOUNTS[m]}" for m in names]]
    stream = io.StringIO(newline="")
    csv.writer(stream, delimiter=";").writerows([header, *rows, ["Итого", *previous]])
    data = stream.getvalue().encode("utf-8-sig")
    msg = EmailMessage(policy=policy.SMTP)
    msg["Subject"] = f"{PROJECTS[project]} / {SENDERS[sender]} / {BREAKS[group]}"
    msg.set_content("Согласовано. Локальная копия. Материалы только для обучения.")
    msg.add_attachment(
        data, maintype="text", subtype="csv", filename="table.csv", cte="base64"
    )
    msg.set_boundary("shiro-study-" + digest(data)[:20])
    source = root / "Письмо.eml"
    with source.open("xb") as f:
        f.write(msg.as_bytes())
    return source, header, rows, previous


class Kiosk:
    """Страница генерируется независимо от зрительной модели. Любое неверное
    нажатие завершает попытку и попадает в статистику до следующего шага.
    """

    def __init__(self, root, seed, project, sender, group, total, fault):
        self.source, self.headers, self.rows, self.previous = archive(
            root, seed, project, sender, group, total
        )
        self.original = digest(self.source.read_bytes())
        self.rng = r = random.Random(seed)
        self.fault = fault
        self.choices = {
            "project": (PROJECTS[project], PROJECTS),
            "sender": (SENDERS[sender], SENDERS),
            "approval": (STATES[0], STATES),
            "section": (BOXES[0], BOXES),
            "group": (BREAKS[group], BREAKS),
            "download": (r.choice(END), ("Оставить", "Архив", "Копии", "Выйти")),
        }
        self.actions = []
        self.steps = r.sample(KINDS, k=len(KINDS)) + ["download"]
        self.index = 0
        self.routes = {}
        self.retry = None
        self.seed = seed
        self.size = r.choice(SIZES)
        self.choices_seen = []
        self.changes = r.randrange(1, len(KINDS))
        self.title = r.choice(TITLES)
        self.layouts = []

    def page(self):
        rng = self.rng
        role = self.steps[self.index]
        target, options = self.choices[role]
        shown = [x for x in options if x != target] + [target]
        rng.shuffle(shown)
        if self.index == self.changes:
            if self.fault == "duplicate":
                shown[shown.index(target) - 1] = target
            elif self.fault == "missing":
                shown.remove(target)
            elif self.fault == "impostor":
                shown[shown.index(target)] = "Отклонить"
            elif self.fault == "early":
                shown = [self.choices["download"][0], "Архив", "Черновики"]
        t = rng.randrange(4)
        bg, card, fg, pale, muted, border, color = LAYOUTS[t]
        style = rng.randrange(3)
        face = rng.choice(FACES)
        px = rng.choice((16, 17, 18, 19, 20))
        thick = rng.choice((1, 2))
        rad = rng.choice((3, 6, 10, 15, 21))
        btn, penc = (
            (color, "#ffffff")
            if style == 0
            else ((pale, fg) if style == 1 else (card, fg))
        )
        cols = rng.choice((2, 3)) if role != "sender" or self.size[0] > 1130 else 2
        mast = rng.choice(CHANNEL)
        room = self.size[0] - rng.randrange(90, 178)
        h = rng.randint(49, 66)
        top = rng.randrange(23, 76)
        gap = rng.randrange(12, 24)
        self.layouts.append([cols, face, px, rad, h, style, t])
        self.routes = {}
        buttons = []
        for i, text in enumerate(shown):
            route = (
                DATA
                if role == "download" and target == text
                else f"/e{rng.getrandbits(60):015x}"
            )
            self.routes[route] = text
            buttons.append(f'<a href="{route}">{escape(text)}</a>')
        self.choices_seen.append((role, target, tuple(shown)))
        subtitle = (
            "Временный сбой. Выбор не применён, попробуйте ещё раз."
            if self.retry == self.index
            else "Выберите подходящий раздел. Вернуться можно после завершения."
        )
        # Заголовок вкладки непрозрачный и не повторяется между кадрами.
        # Приложению он не сообщается. Фиксированных координат у кнопок нет.
        return f"""<!doctype html><html lang="ru"><meta charset="utf-8">
        <title>{rng.getrandbits(47):012x}</title><style>
        *{{box-sizing:border-box}}
        body{{font:{px}px "{face}",sans-serif;margin:0;color:{fg};background:{bg}}}
        main{{width:{room}px;margin:{top}px auto}}
        header{{display:flex;align-items:center;justify-content:space-between;margin:0 4px 26px;gap:15px}}
        header b{{font-size:1.18em;letter-spacing:.2px}}header span{{color:{muted};font-size:.82em}}
        section{{border-radius:18px;background:{card};padding:32px;box-shadow:0 5px 16px #0810220a}}
        h1{{font-size:1.55em;margin:0 0 11px}}p{{color:{muted};font-size:.85em;margin:0 0 26px}}
        div{{display:grid;grid-template-columns:repeat({cols},minmax(0,1fr));gap:{gap}px}}
        a{{text-decoration:none;text-align:center;font:inherit;display:flex;align-items:center;
        justify-content:center;border:{thick}px solid {border if style else color};height:{h}px;
        color:{penc};background:{btn};border-radius:{rad}px;white-space:nowrap}}
        footer{{font-size:.8em;margin:27px 0 0;color:{muted}}}
        </style><body><main><header><b>{mast}</b><span>Деловые операции　 /　 Внутренний доступ</span></header>
        <section><h1>{self.title}</h1><p>{subtitle}</p><div>{"".join(buttons)}</div>
        <footer>Почта　 /　 Локальная учебная копия　 ·　 Доступ к сети отключён</footer>
        </section></main></body></html>""".encode()

    def respond(self, path):
        if path == START:
            require(not self.choices_seen and not self.actions, "Повтор входа")
            return self.page()
        require(path in self.routes, "Переход вне текущей страницы")
        role, target, _ = self.choices_seen[-1]
        clicked = self.routes[path]
        self.actions.append((role, clicked))
        require(clicked == target, "Клик по другому варианту")
        require(
            self.fault not in ("duplicate", "missing", "impostor", "early")
            or self.index != self.changes,
            "Требуется уточнение",
        )
        if role == "download":
            require(
                self.index == len(KINDS)
                and path == DATA
                and digest(self.source.read_bytes()) == self.original,
                "Данные не готовы",
            )
            ext, body = attachment(self.source.read_bytes())
            require(ext == "csv", "Проверяется только CSV")
            return body
        if (
            self.index == self.changes
            and self.fault in ("drop", "stall")
            and (self.retry is None or self.fault == "stall")
        ):
            self.retry = self.index
        else:
            self.index += 1
        return self.page()
