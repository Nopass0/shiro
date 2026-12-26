"""Russian server-rendered views. All controls also work by keyboard."""

from __future__ import annotations

from html import escape as e

from .artifacts import GROUPS, table
from .records import BOOK, DRAFT, HEAD, MAIN, PATCH, REPORT, payloads, source
from .session import CHOICES
from .verify import LABELS

# Small monochrome symbols constructed for the exercise.
PATHS = {
    "mail": "M3 5h18v14H3z M3 6l9 7 9-7",
    "files": "M3 6h7l2 2h9v12H3z M3 10h18",
    "table": "M3 4h18v16H3z M3 9h18 M3 14h18 M9 9v11 M15 9v11",
    "report": "M5 3h10l4 4v14H5z M14 3v5h5 M8 12h8 M8 16h6",
    "draft": "M14 5H4v15h15v-9 M9 15l1-4 9-9 3 3-9 9z M17 4l3 3",
    "review": "M4 12l5 5L20 6",
    "brief": "M9 5H5v16h14V5h-4 M9 3h6v4H9z M8 11h8 M8 15h6",
    "find": "M17 10a7 7 0 1 0-14 0 7 7 0 0 0 14 0 M15 15l6 6",
    "filter": "M4 6h16 M7 12h10 M10 18h4",
    "down": "M4 5h9 M4 10h7 M4 15h4 M17 5v14l-4-4 M17 19l4-4",
    "right": "M4 12h16 M14 6l6 6-6 6",
    "back": "M20 12H4 M10 6l-6 6 6 6",
    "save": "M12 3v12l-5-5 M12 15l5-5 M4 15v5h16v-5",
    "clip": "M10 12l6-6a2 2 0 1 1 3 3l-9 9a4 4 0 1 1-6-6l9-9 M7 14l8-8",
    "sync": "M5 7a8 8 0 0 1 14 3 M5 3v5h5 M19 17a8 8 0 0 1-14-3 M19 21v-5h-5",
    "close": "M6 6l12 12 M18 6L6 18",
    "lock": "M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3",
    "alert": "M12 4l10 16H2z M12 9v4 M12 16v.4",
    "dot": "M12 3a9 9 0 1 0 .01 0 M12 8v4l3 2",
}


def icon(name):
    return (
        f'<svg aria-hidden="true" viewBox="0 0 24 24"><path d="{PATHS[name]}"/></svg>'
    )


def checked(value):
    return " checked" if value else ""


def btn(name, ic="", style="primary", extra=""):
    return f'<button class="btn {style}" {extra}>{icon(ic) if ic else ""}{e(name)}</button>'


def anchor(path, name, ic="", style="primary"):
    return f'<a class="btn {style}" href="{path}">{icon(ic) if ic else ""}{e(name)}</a>'


def start(s, action, style=""):
    return (
        f'<form method="post" action="/apply" autocomplete="off" class="{style}">'
        f'<input type="hidden" name="version" value="{s.version}">'
        f'<input type="hidden" name="action" value="{action}">'
    )


def form_button(s, action, name, ic="", style="primary"):
    return start(s, action) + btn(name, ic, style) + "</form>"


def heading(name, sub, extra=""):
    return f'<div class="heading"><div><h1>{e(name)}</h1><p>{e(sub)}</p></div>{extra}</div>'


def flash(s):
    return f'<div role="status" class="flash {"warning" if s.warning else ""}">{icon("alert" if s.warning else "review")}{e(s.latest)}</div>'


def close(label="Закрыть"):
    return f'<button type="button" class="close" aria-label="{label}" data-close>{icon("close")}</button>'


def empty(text, path, button):
    return (
        f'<section class="card empty">{icon("brief")}<h2>{e(text)}</h2>'
        + anchor(path, button, "right")
        + "</section>"
    )


def file_link(key, label):
    return (
        f'<a href="/asset/{key}" download class="filelink">{icon("save")}{e(label)}</a>'
    )


def mail(s):
    q = e(s.query)
    case = s.case
    rows = []
    for letter in case.letters:
        mark = {"Согласовано": "green", "Отозвано": "red", "На проверке": "orange"}[
            letter.status
        ]
        initials = "".join(w[0] for w in letter.sender.split()).upper()
        icon_slot = icon("clip") if letter.files else ""
        rows.append(
            f'<button class="mailrow" name="letter" value="{letter.key}" data-index="{int(letter.when.timestamp())}" '
            f'data-has="{int(letter.files)}" data-match="{e(letter.sender + " " + letter.title)}">'
            f'<span class="from"><b class="avatar tone{len(letter.sender) % 4}">{initials}</b><span>{e(letter.sender)}</span></span>'
            f'<span class="subject">{e(letter.title)}</span><span class="label {mark}">{letter.status}</span>'
            f'<span class="clip">{icon_slot}</span><time>{letter.date}</time></button>'
        )
    parts = [
        heading("Входящие", "Почта оперативного отдела"),
        f'<div class="callout">{icon("brief")}<div><strong>Отбор писем</strong><p>Проект «<b id="project">{case.project}</b>», отправитель «<b id="sender">{case.sender}</b>». Нужен последний согласованный выпуск с вложениями.</p></div></div>',
        start(s, "open", "card listcard"),
        '<div class="toolbar">',
        f'<label class="search">{icon("find")}<input placeholder="Искать в почте" aria-label="Искать в почте" type="search" name="query" value="{q}" maxlength="60"></label>',
        f'<label class="chip">{icon("clip")}<input type="checkbox" name="attached"{checked(s.attached)}>С вложениями</label>',
        f'<button type="button" class="btn bare" id="sort">{icon("down")}<span>{"Сначала новые" if s.sort == "new" else "Сначала старые"}</span></button>',
        f'<input type="hidden" name="order" value="{s.sort}">',
        '</div><div class="mailhead"><span>Отправитель</span><span>Тема</span><span>Статус</span><span></span><span>Получено</span></div>',
        '<div class="scroll mail-list" tabindex="0" aria-label="Письма проекта">'
        + "".join(rows)
        + "</div>",
        '<div class="listfoot"><output id="hits"></output><span>Нажми / для поиска</span></div></form>',
    ]
    return "".join(parts)


def letter(s):
    if not s.opened:
        return empty("Выбери письмо", "/mail", "К входящим")
    item = s.letter()
    text, files = source(s.files, item)
    body = "<p>" + e(text).replace("\r", "").replace("\n\n", "</p><p>") + "</p>"
    links = "".join(
        f'<div class="filetile">{icon("table")}<div><strong>{name}</strong><small>CSV · {len(data):,} байт</small></div></div>'
        for name, data in files.items()
    )
    save = form_button(s, "save", "Сохранить оба файла", "save") if files else ""
    return (
        heading("Письмо", item.date, anchor("/mail", "К входящим", "back", "bare"))
        + f'<section class="card reader scroll"><div class="meta"><span>{icon("mail")}{e(item.sender)}</span><time class="stamp">{item.date}</time></div>'
        f'<h2>{e(item.title)}</h2><div class="letter">{body}</div>'
        f'<div class="attachments">{links}</div><div class="actions">{save}</div></section>'
    )


def storage(s):
    if not s.packed:
        return empty("В загрузках пока нет реестра", "/mail", "Открыть почту")
    item = s.package()
    blocks = []
    for kind, name, expected in zip(
        ("input", "patch"), (MAIN, PATCH), payloads(s.case.seed, item.key), strict=True
    ):
        actual = s.files.read("work", name)
        if s.inspection in {"ready", "damaged"}:
            mark = (
                '<span class="label green">Проверен</span>'
                if actual == expected
                else '<span class="label red">Не совпадает</span>'
            )
        else:
            mark = '<span class="label">Без проверки</span>'
        blocks.append(
            f'<div class="download">{icon("table")}<strong>{name}</strong><span>{len(actual):,} байт</span>{mark}{file_link(kind, "Скачать")}</div>'
        )
    if s.inspection == "ready":
        control = anchor("/table", "Открыть таблицы", "table")
    elif s.retry:
        control = form_button(s, "retry", "Повторить восстановление", "sync")
    elif s.inspection == "damaged":
        control = btn("Найти копию", "find", extra='type="button" data-open="copies"')
    else:
        control = form_button(
            s,
            "inspect",
            "Сверить повторно" if s.inspection == "copied" else "Проверить файлы",
            "review",
        )
    items = []
    for m in sorted(
        (x for x in s.case.letters if x.files), key=lambda x: x.when, reverse=True
    ):
        items.append(
            f'<label class="backup" data-match="{m.project}"><input type="radio" name="copy" value="{m.key}" required>'
            f"<span>{m.project}</span><span>{m.sender}</span><time>{m.date}</time></label>"
        )
    restore = (
        '<dialog id="copies">'
        + start(s, "restore", "modal")
        + f'<div class="heading"><div><h2>Хранилище копий</h2><p>{PATCH} · нужен выпуск от <b class="stamp">{item.date}</b></p></div>{close()}</div>'
        f'<label class="search">{icon("find")}<input id="archive-search" type="search" aria-label="Поиск в хранилище" placeholder="Поиск в хранилище"></label>'
        f'<div class="scroll archive-list" tabindex="0" aria-label="Копии реестров">{"".join(items)}</div>'
        f'<div class="actions">{btn("Отмена", style="bare", extra="type=button data-close")}{btn("Восстановить копию", "sync")}</div></form></dialog>'
    )
    return (
        heading(
            "Загрузки",
            "Сохрани оригиналы для сверки.",
            anchor("/letter", "Открыть письмо", "mail", "bare"),
        )
        + flash(s)
        + f'<section class="card storage"><div class="heading"><div><h2>{item.project} · сменный реестр</h2><p>{item.sender} · выпуск от <b class="stamp">{item.date}</b></p></div></div>'
        + "".join(blocks)
        + f'<div class="actions">{control}</div></section>'
        + restore
    )


def grid(headers, rows, label, cls=""):
    top = "".join(f"<th>{e(str(v))}</th>" for v in headers)
    lines = []
    for row in rows:
        cols = "".join(f"<td>{e(str(v))}</td>" for v in row)
        lines.append(f"<tr>{cols}</tr>")
    return f'<div class="scroll grid {cls}" tabindex="0" role="region" aria-label="{label}"><table><thead><tr>{top}</tr></thead><tbody>{"".join(lines)}</tbody></table></div>'


def options(caption, name, values, selected):
    tags = [
        f'<label class="choice"><input type="radio" name="{name}" value="{e(v)}"{checked(v == selected)}><span>{e(text)}</span></label>'
        for v, text in values
    ]
    return f"<fieldset><legend>{caption}</legend><div>{''.join(tags)}</div></fieldset>"


def sheets(s):
    if not s.verified:
        return empty("Нужны проверенные вложения", "/files", "Открыть загрузки")
    case = s.case
    data = s.raw()
    mode, scope, group, order = (
        s.preview[0] if s.preview else ("all", "all", "none", "name")
    )
    fields = [
        options(
            "Редакции",
            "mode",
            [("all", "Все строки"), ("latest", "Последние"), ("source", "Исходные")],
            mode,
        ),
        options(
            "Статус заказа",
            "scope",
            [("all", "Все"), ("Принято", "Принято"), ("На проверке", "На проверке")],
            scope,
        ),
        options("Группировка", "group", list(GROUPS.items()), group),
        options(
            "Порядок",
            "order",
            [("name", "По названию"), ("big", "Сумма ↓"), ("small", "Сумма ↑")],
            order,
        ),
    ]
    if case.seed // 2 % 2:
        fields[1], fields[2] = fields[2], fields[1]
    filters = (
        start(s, "preview", "card settings")
        + "".join(fields)
        + btn("Рассчитать", "table")
        + "</form>"
    )
    if s.preview:
        values = table(group, s.preview[2])
        pane = (
            f'<div class="paneheading"><h2>Сводная таблица</h2><span>{len(s.preview[1])} заказов</span></div>'
            + grid(values[0], values[1:], "Сводная таблица", "summary")
            + '<div class="actions">'
            + form_button(s, "book", "Сохранить книгу", "save")
            + "</div>"
        )
    else:
        pane = (
            f'<div class="paneheading"><h2>Объединённые данные</h2><span>{len(data)} строк</span></div>'
            + grid(HEAD, data, "Импортированные строки", "raw")
        )
    return (
        heading("Таблицы", "Две загрузки объединены по номерам заказов.")
        + f'<div class="callout">{icon("filter")}<div><strong>Условия сводки</strong><p>Последняя редакция, только принятые. Группировка — <b id="dimension">{case.dimension}</b>. Сумма по убыванию.</p></div></div>'
        + f'<div class="twocol">{filters}<section class="card data">{pane}</section></div>'
    )


def editor(s):
    if not s.saved_settings:
        return empty("Сначала собери таблицу", "/table", "Открыть таблицы")
    rows = table(s.saved_settings[2], s.saved_rows())
    name, lead, amount, styled, bold = s.fields or ("", "", "", False, False)
    settings = (
        start(s, "report", "card settings editor")
        + f'<label>Название отчёта<input name="heading" type="text" value="{e(name)}" maxlength="100" required></label>'
        + options(
            "Стиль названия",
            "style",
            [("body", "Обычный"), ("title", "Заголовок")],
            "title" if styled else "body",
        )
        + f'<label>Лидер по сумме<input name="leader" type="text" value="{e(lead)}" maxlength="40" required></label>'
        f'<label>Общая сумма в рублях<input name="amount" type="text" inputmode="numeric" value="{amount}" maxlength="16" required></label>'
        f'<label class="chip"><input type="checkbox" name="emphasis"{checked(bold)}>Жирный итог</label>'
        + btn("Сохранить отчёт", "report")
        + "</form>"
    )
    preview = (
        '<section class="card data paper"><div id="preview-title"></div>'
        '<div class="reportline"><span>Лидер по сумме — <span id="preview-lead"></span></span><span id="preview-value"></span></div>'
        + grid(rows[0], rows[1:], "Данные книги", "summary")
        + f'<div class="listfoot">{file_link("book", BOOK)}<span>Предпросмотр отчёта</span></div></section>'
    )
    return (
        heading("Отчёт", "Название оформи заголовком, итог выдели жирным.")
        + f'<div class="callout">{icon("report")}<div>Название по заданию <strong id="suggested-title">{e(s.case.heading)}</strong></div></div>'
        + f'<div class="twocol">{settings}{preview}</div>'
    )


def compose(s):
    if not s.fields:
        return empty("Оформи отчёт перед ответом", "/report", "Открыть редактор")
    item = s.package()
    pieces = list(CHOICES.items())
    if s.case.seed // 2 % 2:
        pieces = pieces[::-1]
    checklist = "".join(
        f'<label class="piece">{icon("report" if filename == REPORT else "table")}<div><strong>{filename}</strong><small>{"Итоги" if key in {"summary", "book"} else "Загрузки"}</small></div>'
        f'<input type="checkbox" name="{key}"{checked(key in s.attachments)}></label>'
        for key, filename in pieces
    )
    outputs = form_button(s, "review", "Проверить итог", "review") if s.body else ""
    saved = file_link("draft", DRAFT) if s.body else ""
    return (
        heading("Ответ на письмо", "Черновик остаётся на этом компьютере.", saved)
        + flash(s)
        + start(s, "draft", "card compose")
        + f'<div class="field"><span>Кому</span><strong>{item.sender}</strong><small>{item.address}</small></div>'
        f'<div class="field"><span>Тема</span>Re: {item.title}</div>'
        f'<label class="bodytext">Текст ответа<textarea name="body" rows="4" maxlength="300" required placeholder="Напиши короткий ответ о приложенных файлах">{e(s.body)}</textarea></label>'
        '<div class="attachrow"><button type="button" class="btn bare" data-open="pieces">'
        + icon("clip")
        + 'Выбрать файлы</button><span id="picked"></span></div>'
        '<dialog id="pieces"><div class="modal"><div class="heading"><div><h2>Вложения ответа</h2><p>Выбери готовую книгу и отчёт</p></div>'
        + close()
        + "</div>"
        + checklist
        + '<div class="actions">'
        + btn("Готово", "review", extra="type=button data-close")
        + "</div></div></dialog>"
        '<div class="actions">'
        + btn("Сохранить черновик", "save")
        + "</div></form>"
        + f'<div class="actions outside">{outputs}</div>'
    )


def review(s):
    if s.defer_review and s.events[-1:] == ["review"]:
        return (
            heading("Результат", "Проверка сохранённых файлов")
            + '<section class="card complete"><div class="seal">'
            + icon("dot")
            + "</div><h2>Результат на проверке</h2><p>Можно завершить смену.</p>"
            + "<p>Письмо не отправлено.</p></section>"
        )
    if not s.verdict:
        return empty(
            "Сохрани черновик и проверь результат", "/draft", "Вернуться к ответу"
        )
    if s.verdict["ok"]:
        items = "".join(
            file_link(k, n)
            for k, n in (("book", BOOK), ("summary", REPORT), ("draft", DRAFT))
        )
        return (
            heading("Результат", "Проверка сохранённых файлов")
            + '<section class="card complete"><div class="seal">'
            + icon("review")
            + "</div><h2>Сводка готова</h2>"
            "<p>Все суммы совпали с реестром. Книга и отчёт приложены к черновику.</p>"
            '<p>Письмо не отправлено.</p><div class="outputs">'
            + items
            + "</div></section>"
        )
    problems = "".join(
        f"<li>{e(LABELS[key])}</li>"
        for key, ok in s.verdict["checks"].items()
        if not ok
    )
    return (
        heading("Результат", "Проверка сохранённых файлов")
        + f'<section class="card reader scroll"><h2>Что нужно исправить</h2><p>Для завершения должны выполняться следующие условия.</p><ul>{problems}</ul>'
        + anchor("/draft", "Вернуться к ответу", "back")
        + "</section>"
    )


RENDER = {
    "/mail": mail,
    "/letter": letter,
    "/files": storage,
    "/table": sheets,
    "/report": editor,
    "/draft": compose,
    "/review": review,
}
NAV = {
    "mail": "Почта",
    "files": "Файлы",
    "table": "Таблицы",
    "report": "Отчёт",
    "draft": "Черновик",
}


def page(s, path, problem=None):
    key = path[1:]
    place = {"letter": "mail", "review": "draft"}.get(key, key)
    content = (
        RENDER[path](s) if not problem else empty(problem, path, "Обновить страницу")
    )
    nav = "".join(
        f'<a href="/{k}" class="nav {"active" if k == place else ""}">{icon(k)}{v}</a>'
        for k, v in NAV.items()
    )
    variant = "flip" if s.case.seed // 2 % 2 else ""
    return f'''<!doctype html>
<html lang="ru">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="/ui.css"><link rel="icon" href="data:,"><script defer src="/ui.js"></script>
<title>{NAV[place]} · Смена</title></head>
<body class="{variant} view-{place} theme-{s.theme} nav-{s.layout}">
<aside><div class="brand"><span class="symbol"><i></i><i></i><i></i></span>Смена</div>
<div class="side-label">Рабочее место</div><nav>{nav}</nav>
<div class="project"><small>Проект смены</small><strong>{s.case.project}</strong><p>{s.case.sender}</p></div>
<div class="offline">{icon("lock")}Локальный стенд</div></aside>
<main><header><div class="crumb"><span>Рабочая область</span><i>›</i><strong>{NAV[place]}</strong></div>
{btn("Поручение", "brief", "bare", 'type="button" data-open="brief"')}<div class="badge">СМ</div></header>
<div class="space">{content}</div></main>
<dialog id="brief"><section class="modal"><div class="heading"><h2>Поручение на смену</h2>{close("Свернуть поручение")}</div>
<p>{e(s.case.brief)}</p><div class="actions">{btn("К работе", "right", extra="type=button data-close")}</div></section></dialog>
</body></html>'''.encode()
