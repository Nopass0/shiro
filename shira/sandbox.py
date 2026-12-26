"""An in-memory mail window. It has no network, filesystem or input backend."""

from __future__ import annotations

from dataclasses import dataclass

from .language import Element, clean
from .plan_tokens import Goal, Op, Order


@dataclass(frozen=True)
class Letter:
    sender: str
    day: int
    subject: str
    unread: bool

    def line(self):
        mark = "●" if self.unread else "○"
        return f"{mark}  {self.day:02}.12  {self.sender} · {self.subject}"


LETTERS = (
    Letter("Олег", 12, "План поездки", False),
    Letter("Анна", 8, "Отчёт за ноябрь", True),
    Letter("Ирина", 21, "Расписание встреч", False),
    Letter("Михаил", 19, "Новая версия проекта", True),
    Letter("Борис", 10, "Билеты и гостиница", False),
)
ORDERS = {
    Order.DATE: "По дате",
    Order.SENDER: "По отправителю",
    Order.UNREAD: "Сначала непрочитанные",
}


def matches(letter, query):
    return clean(query) in clean(letter.sender + " " + letter.subject)


class MailDemo:
    """Apply the exact proposed desktop action to a small, stateful control tree."""

    def __init__(self):
        self.page = ""
        self.focus = "none"
        self.order = Order.NONE
        self.rows = list(LETTERS)
        self.query = ""
        self.draft = ""
        self.provider = ""
        self.steps = []
        self.trace = []
        self.verified = []

    def screen(self):
        if not self.page:
            return None
        nodes = []

        def add(label, role="button"):
            y = 0.04 + 0.057 * len(nodes)
            nodes.append(Element(label, role, (0.08, y, 0.65, y + 0.045)).json())

        title = "Почта"
        app = "outlook.exe"
        if self.page == "browser":
            app = "msedge.exe"
            title = "Новая вкладка"
        else:
            add("Входящие", "link")
            add("Черновики", "link")
            add("Поиск в почте", "entry")
            add("Создать письмо")
            if self.query:
                add(self.query, "text")
            if self.page in ("inbox", "sort", "results"):
                title = (
                    "Результаты поиска — Почта"
                    if self.page == "results"
                    else "Входящие — Почта"
                )
                add("Сортировка")
                if self.page == "sort":
                    for label in ORDERS.values():
                        add(label, "menu")
                elif self.order:
                    add("Сортировка " + ORDERS[self.order].lower(), "text")
                for row in self.rows:
                    add(row.line(), "list")
            elif self.page == "draft":
                title = "Черновик — Почта"
                add("Тема", "entry")
                add("Текст сообщения", "entry")
                if self.draft:
                    add(self.draft, "text")
        if self.provider == "gmail" and self.page != "browser":
            title, app = title + " — Gmail", "msedge.exe"
        return {
            "win": {
                "pid": 1,
                "handle": 1 if self.page == "browser" else 2,
                "title": title,
                "app": app,
                "class": "ShiroDemo",
                "rect": [0, 0, 1000, 800],
            },
            "nodes": nodes,
            "focus": self.focus,
            "protected": False,
            "via": "Демо",
        }

    def apply(self, action, description):
        op = Op(action["op"])
        arg, name = action["arg"], action["label"]
        if op in (Op.MAIL, Op.BROWSER):
            self.page = "home" if op == Op.MAIL else "browser"
            self.provider = arg
            self.focus = "none"
        elif op == Op.CLICK:
            x, y = action["point"]
            if not any(
                n["label"] == name
                and n["source"] == action["proof"]
                and n["box"][0] < x < n["box"][2]
                and n["box"][1] < y < n["box"][3]
                and n["enabled"]
                and not n["sensitive"]
                for n in self.screen()["nodes"]
            ):
                raise ValueError("Элемент демо-окна изменился.")
            self.focus = "none"
            if name == "Входящие":
                self.page, self.query = "inbox", ""
                self.rows, self.order = list(LETTERS), Order.NONE
            elif name == "Сортировка":
                self.page = "sort"
            elif name in ORDERS.values() and self.page == "sort":
                self.order = next(k for k, v in ORDERS.items() if v == name)
                self.rows.sort(
                    key={
                        Order.DATE: lambda r: -r.day,
                        Order.SENDER: lambda r: r.sender,
                        Order.UNREAD: lambda r: not r.unread,
                    }[self.order]
                )
                self.page = "inbox"
            elif name == "Поиск в почте":
                self.focus, self.query = "search", ""
            elif name == "Создать письмо":
                self.page, self.draft = "draft", ""
            elif name == "Текст сообщения" and self.page == "draft":
                self.focus = "edit"
            else:
                raise ValueError("Демо не поддерживает эту кнопку.")
        elif op == Op.TYPE and self.focus == "search":
            self.query = arg
        elif op == Op.TYPE and self.page == "draft" and self.focus == "edit":
            self.draft = arg
        elif op == Op.KEY and arg == "enter" and self.focus == "search" and self.query:
            self.page, self.focus, self.order = "results", "none", Order.NONE
            self.rows = [r for r in LETTERS if matches(r, self.query)]
        else:
            raise ValueError("Демо поддерживает только работу с учебной почтой.")
        self.steps.append(description)
        return self.screen()

    def check(self, goal, slots):
        if goal == Goal.SORT_MAIL:
            keys = {
                Order.SENDER: [r.sender for r in self.rows],
                Order.DATE: [-r.day for r in self.rows],
                Order.UNREAD: [int(not r.unread) for r in self.rows],
            }[slots.order]
            ok = (
                self.order == slots.order
                and self.page == "inbox"
                and keys == sorted(keys)
                and len(self.rows) == len(LETTERS)
                and set(self.rows) == set(LETTERS)
            )
        elif goal == Goal.MAIL_QUERY:
            ok = (
                self.page == "results"
                and self.query == slots.content
                and self.rows == [r for r in LETTERS if matches(r, slots.content)]
            )
        elif goal == Goal.DRAFT:
            ok = self.page == "draft" and self.draft == slots.content
        elif goal == Goal.OPEN_BROWSER:
            ok = self.page == "browser"
        else:
            ok = goal == Goal.OPEN_MAIL and self.page not in ("", "browser")
        self.verified.append(ok)
        return ok

    def report(self, done):
        return {
            "before": [r.line() for r in LETTERS],
            "after": [r.line() for r in self.rows],
            "steps": list(self.steps),
            "verified": bool(done and self.verified and all(self.verified)),
            "order": ORDERS.get(self.order, ""),
            "query": self.query,
            "draft": self.draft,
        }
