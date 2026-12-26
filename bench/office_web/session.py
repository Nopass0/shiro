"""One mutable local exercise. Commands only affect its own fresh folder."""

from __future__ import annotations

import re
import threading

from .artifacts import GROUPS, aggregate, document, draft, unpack, workbook
from .records import (
    BOOK,
    DRAFT,
    MAIN,
    PATCH,
    REPORT,
    STATES,
    Files,
    Invalid,
    create_case,
    payloads,
    source,
)
from .verify import check

CHOICES = {"book": BOOK, "summary": REPORT, "input": MAIN, "patch": PATCH}
VIEWS = {"/mail", "/letter", "/files", "/table", "/report", "/draft", "/review"}
THEMES = ("lagoon", "indigo")
LAYOUTS = ("left", "right")


def short(text, limit=100):
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > limit
        or not text.isprintable()
    ):
        raise Invalid("Проверь заполнение поля и длину текста.")
    return " ".join(text.split())


def reply_body(value):
    """Keep ordinary paragraph breaks. The subject and addresses are fixed."""
    if not isinstance(value, str):
        raise Invalid("Добавь текст ответа.")
    text = value.replace("\r\n", "\n").strip()
    if not 0 < len(text) <= 300 or not text.replace("\n", " ").isprintable():
        raise Invalid("Проверь текст ответа. Ограничение — 300 символов.")
    return text


def need(test, hint):
    if not test:
        raise Invalid(hint)


class Session:
    def __init__(
        self, parent, seed, *, theme="lagoon", layout="left", defer_review=False
    ):
        need(theme in THEMES and layout in LAYOUTS, "Незнакомое оформление.")
        need(type(seed) is int and 0 <= seed <= 2**31 - 1, "Недопустимый номер смены.")
        self.theme = theme
        self.layout = layout
        self.defer_review = defer_review
        self.lock = threading.RLock()
        self.files = Files(parent)
        self.case = create_case(seed, self.files)
        self.version = 0
        self.events = []
        self.latest = ""
        self.warning = False
        self.query = ""
        self.attached = False
        self.sort = "old"
        self.selection = ("", False, "old")
        self.opened = ""
        self.packed = ""
        self.inspection = ""
        self.retry = ""
        self.restored = ""
        self.verified = False
        self.preview = None
        self.saved_settings = None
        self.fields = None
        self.attachments = ()
        self.body = ""
        self.verdict = None

    def letter(self):
        return self.case.get(self.opened)

    def package(self):
        return self.case.get(self.packed)

    def note(self, text, warning=False):
        self.latest = text
        self.warning = warning

    def reset_outputs(self):
        self.preview = None
        self.saved_settings = None
        self.fields = None
        self.body = ""
        self.attachments = ()
        self.verdict = None

    def assets(self):
        names = {}
        if self.packed:
            names.update({"input": ("work", MAIN), "patch": ("work", PATCH)})
        if self.saved_settings:
            names["book"] = ("out", BOOK)
        if self.fields:
            names["summary"] = ("out", REPORT)
        if self.body:
            names["draft"] = ("out", DRAFT)
        return names

    def read_asset(self, kind):
        if kind not in self.assets():
            raise Invalid("Сначала сохрани файл.")
        part, name = self.assets()[kind]
        return name, self.files.read(part, name)

    def intact(self):
        if not self.packed:
            return False
        pair = payloads(self.case.seed, self.packed)
        return all(
            self.files.read("work", name) == data
            for name, data in zip((MAIN, PATCH), pair, strict=True)
        )

    def apply(self, form):
        with self.lock:
            need(
                form.get("version") == str(self.version),
                "Окно устарело. Обнови страницу и повтори действие.",
            )
            action = form.get("action")
            handlers = {
                "open": self._open,
                "save": self._save,
                "inspect": self._inspect,
                "restore": self._restore,
                "retry": self._retry,
                "preview": self._preview,
                "book": self._book,
                "report": self._report,
                "draft": self._draft,
                "review": self._review,
            }
            need(action in handlers, "Действие не поддерживается.")
            destination = handlers[action](form)
            self.version += 1
            self.events.append(action)
            return destination

    def _open(self, form):
        letter = self.case.get(form.get("letter"))
        query = short(form["query"], 60) if form.get("query", "").strip() else ""
        attached = form.get("attached") == "on"
        order = form.get("order")
        need(order in {"old", "new"}, "Неизвестный порядок писем.")
        need(not attached or letter.files, "Письмо скрыто фильтром вложений.")
        need(
            query.casefold() in (letter.sender + " " + letter.title).casefold(),
            "Письмо не входит в результаты поиска.",
        )
        self.query, self.attached, self.sort = query, attached, order
        self.opened = letter.key
        self.note("Открыто письмо.")
        return "/letter"

    def _save(self, _form):
        letter = self.letter()
        _, attachments = source(self.files, letter)
        need(letter.files, "Это письмо без вложений.")
        need(
            (attachments[MAIN], attachments[PATCH])
            == payloads(self.case.seed, letter.key),
            "Источник изменился.",
        )
        # A deterministic truncated transfer. The original EML remains intact.
        self.files.write("work", MAIN, attachments[MAIN])
        patch = attachments[PATCH]
        self.files.write("work", PATCH, patch[: len(patch) // 3])
        self.packed = letter.key
        self.selection = self.query, self.attached, self.sort
        self.inspection = self.retry = self.restored = ""
        self.verified = False
        self.reset_outputs()
        self.note("Два файла в загрузках. Проверь их целостность.")
        return "/files"

    def _inspect(self, _form):
        need(self.packed, "Сначала сохрани вложения из письма.")
        self.verified = self.intact()
        self.inspection = "ready" if self.verified else "damaged"
        if self.verified:
            self.note("Оба вложения совпадают с оригиналом. Теперь их можно свести.")
        else:
            self.reset_outputs()
            self.note("Проверка не пройдена. Возьми копию того же выпуска.", True)
        return "/files"

    def _restore(self, form):
        need(self.inspection == "damaged", "Сначала проверь файлы.")
        selected = self.case.get(form.get("copy"))
        need(selected.files, "У выпуска нет копии.")
        self.retry = selected.key
        # The first attempt in this session exposes a transient write failure.
        if "restore" not in self.events:
            self.note(
                "Файл занят просмотром. Просмотр закрыт, повтори восстановление.", True
            )
        else:
            return self._retry(form)
        return "/files"

    def _retry(self, _form):
        need(
            self.retry and self.inspection == "damaged",
            "Нет прерванного восстановления.",
        )
        picked = self.case.get(self.retry)
        data = self.files.read("archive", picked.sheet)
        need(
            data == payloads(self.case.seed, picked.key)[1], "Копия в архиве изменена."
        )
        self.files.write("work", PATCH, data)
        self.restored = picked.key
        self.inspection = "copied"
        self.retry = ""
        self.verified = False
        self.reset_outputs()
        self.note("Копия восстановлена. Сравни файлы с письмом ещё раз.")
        return "/files"

    def _ready(self):
        need(self.verified and self.intact(), "Нужны два проверенных файла.")

    def raw(self):
        self._ready()
        return unpack(self.files.read("work", MAIN)) + unpack(
            self.files.read("work", PATCH)
        )

    def _preview(self, form):
        self._ready()
        args = tuple(form.get(k) for k in ("mode", "scope", "group", "order"))
        mode, scope, group, order = args
        need(
            mode in {"all", "latest", "source"}
            and scope in {"all", *STATES}
            and group in GROUPS
            and order in {"big", "small", "name"},
            "Выбери все параметры таблицы.",
        )
        selected, groups = aggregate(self.files, args)
        need(groups, "Для этих условий нет строк.")
        self.preview = (args, selected, groups)
        self.note("Сводная таблица рассчитана. Проверь порядок и итог.")
        return "/table"

    def _book(self, _form):
        self._ready()
        need(self.preview, "Сначала рассчитай сводную таблицу.")
        args, _, groups = self.preview
        data = workbook(args[2], groups)
        self.files.write("out", BOOK, data)
        self.saved_settings = args
        self.fields = None
        self.body = ""
        self.attachments = ()
        self.verdict = None
        self.note("Книга сохранена. Подготовь отчёт на её основе.")
        return "/report"

    def saved_rows(self):
        self._ready()
        need(self.saved_settings, "Сначала сохрани книгу.")
        _, groups = aggregate(self.files, self.saved_settings)
        need(
            self.files.read("out", BOOK) == workbook(self.saved_settings[2], groups),
            "Книга изменилась. Сохрани сводную заново.",
        )
        return groups

    def _report(self, form):
        groups = self.saved_rows()
        name = short(form.get("heading"))
        leader = short(form.get("leader"), 40)
        amount = short(form.get("amount"), 16).replace(" ", "")
        need(re.fullmatch(r"[0-9]{1,10}", amount), "Введи сумму целыми рублями.")
        fields = (
            name,
            leader,
            int(amount),
            form.get("style") == "title",
            form.get("emphasis") == "on",
        )
        self.files.write(
            "out", REPORT, document(self.saved_settings[2], groups, fields)
        )
        self.fields = fields
        self.body = ""
        self.attachments = ()
        self.verdict = None
        self.note("Сводка сохранена. Приложи оба результата к ответу.")
        return "/draft"

    def _draft(self, form):
        groups = self.saved_rows()
        need(self.fields, "Сначала оформи отчёт.")
        need(
            self.files.read("out", REPORT)
            == document(self.saved_settings[2], groups, self.fields),
            "Отчёт изменён. Сохрани его ещё раз.",
        )
        text = reply_body(form.get("body"))
        selected = tuple(k for k in CHOICES if form.get(k) == "on")
        attachments = [self.read_asset(k) for k in selected]
        self.files.write("out", DRAFT, draft(self.package(), text, attachments))
        self.body = text
        self.attachments = selected
        self.verdict = None
        self.note("Черновик сохранён на этом компьютере. Отправки нет.")
        return "/draft"

    def _review(self, _form):
        need(self.body, "Сначала сохрани черновик.")
        if self.defer_review:
            self.note("Результат передан на проверку.")
        else:
            self.verdict = check(self)
            self.note("Проверка завершена.", not self.verdict["ok"])
        return "/review"
