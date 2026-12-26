"""A demonstration driver. Reads visible text, not scenario objects or score data."""

from __future__ import annotations

from .actions import require


def text(page, selector):
    item = page.locator(selector)
    require(item.is_visible(), "Нет нужного текста на странице.")
    return item.inner_text().strip()


def mail(a):
    p = a.page
    a.button("Поручение", "Открой поручение на смену.")
    require("черновику" in text(p, "#brief p"), "Поручение не открылось.")
    a.button("К работе", "Закрой поручение кнопкой «К работе».")
    project = text(p, "#project")
    sender = text(p, "#sender")
    a.field("Искать в почте", project, "название проекта")
    a.click(p.locator("label.chip"), "Оставь только письма с вложениями.")
    require(p.locator("[name=attached]").is_checked(), "Фильтр вложений не включён.")
    a.button(
        "Сначала старые",
        "Измени сортировку «Сначала старые», чтобы новые письма были сверху.",
    )
    require(text(p, "#sort") == "Сначала новые", "Порядок писем не изменился.")
    row = a.locate_row(
        ".mail-list",
        ".mailrow:not([hidden])",
        lambda t: sender in t and project in t and "Согласовано" in t,
        f"Прокрути письма вниз до согласованного выпуска от «{sender}».",
    )
    date = row.locator("time").inner_text()
    a.click(row, f"Открой согласованное письмо от «{sender}» за {date}.", "/letter")
    require(
        text(p, ".stamp") == date and project in text(p, ".reader h2"),
        "Открыт другой выпуск.",
    )
    a.button("Сохранить оба файла", "Сохрани оба вложения из письма.", "/files")
    return project, date


def recover(a, project, date):
    p = a.page
    a.button(
        "Проверить файлы", "Проверь целостность двух загруженных файлов.", "/files"
    )
    require("Не совпадает" in text(p, ".storage"), "Ожидалось одно неполное вложение.")
    a.button("Найти копию", "Найди в хранилище резервную копию повреждённого файла.")
    require(
        text(p, "#copies .stamp") == date, "Хранилище открылось для другого выпуска."
    )
    a.field("Поиск в хранилище", project, "название проекта")
    row = a.locate_row(
        ".archive-list",
        ".backup:not([hidden])",
        lambda t: project in t and date in t,
        f"Прокрути копии в хранилище до выпуска от {date}.",
    )
    a.click(row, f"Выбери резервную копию «{project}» за {date}.")
    require(row.locator("input").is_checked(), "Выбрана другая копия.")
    a.button(
        "Восстановить копию", "Подтверди восстановление выбранной копии.", "/files"
    )
    require(
        "Файл занят" in text(p, ".flash"),
        "Не показана временная ошибка восстановления.",
    )
    a.button(
        "Повторить восстановление",
        "После сообщения о занятом файле повтори восстановление.",
        "/files",
    )
    require(
        "Копия восстановлена" in text(p, ".flash"), "Нет подтверждения восстановления."
    )
    a.link("Почта", "Вернись в раздел «Почта».", "/mail")
    a.link("Файлы", "Повторно открой раздел «Файлы».", "/files")
    a.button(
        "Сверить повторно", "Сверь восстановленную копию с оригиналом письма.", "/files"
    )
    require("совпадают" in text(p, ".flash"), "Загруженные файлы не совпадают.")
    a.link("Открыть таблицы", "Открой проверенные данные в таблицах.", "/table")


def tabulate(a, keyboard):
    p = a.page
    dimension = text(p, "#dimension")
    a.scroll(p.locator(".raw"), "Прокрути вниз строки исходной таблицы.")
    a.select("Последние", "Выбери последние редакции заказов.")
    if keyboard:
        a.select("Все", "Переведи фокус на статус «Все».")
        a.key("ArrowRight", "Клавишей вправо перейди к статусу «Принято».")
        require(
            p.get_by_role("radio", name="Принято", exact=True).is_checked(),
            "Фильтр статуса не выбран.",
        )
    else:
        a.select("Принято", "Оставь заказы со статусом «Принято».")
    a.select(dimension, f"Укажи группировку «{dimension}».")
    a.select("Сумма ↓", "Отсортируй сводку по сумме от большей к меньшей.")
    a.button("Рассчитать", "Рассчитай сводную таблицу.", "/table")
    region = p.locator(".summary")
    rows = region.locator("tbody tr")
    require(rows.count() > 2, "Пустая сводка.")
    lead = rows.first.locator("td").first.inner_text()
    if rows.last.evaluate(
        "el=>el.getBoundingClientRect().bottom>el.closest('.grid').getBoundingClientRect().bottom+1"
    ):
        a.scroll(region, "Прокрути сводную таблицу к итогу.")
    require(rows.last.locator("td").first.inner_text() == "Итого", "Нет строки итога.")
    amount = rows.last.locator("td").last.inner_text()
    require(amount.isnumeric(), "Итог должен быть числом.")
    a.button("Сохранить книгу", "Сохрани сводную таблицу как книгу.", "/report")
    return lead, amount


def compose(a, project, lead, amount):
    p = a.page
    title = text(p, "#suggested-title")
    a.field("Название отчёта", title, "название отчёта")
    a.select("Заголовок", "Примени к названию стиль «Заголовок».")
    a.field("Лидер по сумме", lead, "первую строку по сумме")
    a.field("Общая сумма в рублях", amount, "итоговую сумму")
    a.click(p.locator(".editor .chip"), "Выдели итог жирным шрифтом.")
    require(
        text(p, "#preview-title.title") == title
        and text(p, "#preview-lead") == lead
        and amount in text(p, "#preview-value.bold"),
        "Предпросмотр отличается от отчёта.",
    )
    a.button("Сохранить отчёт", "Сохрани отформатированный отчёт.", "/draft")
    body = f"Прилагаю сводку и таблицу по проекту «{project}». Общая сумма за смену — {amount} ₽."
    a.field("Текст ответа", body, "текст ответа")
    a.button("Выбрать файлы", "Открой выбор файлов для черновика.")
    for filename in ("Таблица.xlsx", "Сводка.html"):
        target = p.locator("label.piece").filter(has_text=filename)
        a.click(target, f"Отметь «{filename}» из папки итогов.")
        require(target.locator("input").is_checked(), "Вложение не отмечено.")
    a.button("Готово", "Заверши выбор вложений кнопкой «Готово».")
    require(
        "Сводка.html" in text(p, "#picked") and "Таблица.xlsx" in text(p, "#picked"),
        "Не хватает вложений.",
    )
    a.button("Сохранить черновик", "Сохрани черновик локально без отправки.", "/draft")
    require("Черновик сохранён" in text(p, ".flash"), "Черновик не сохранён.")
    with p.expect_download(timeout=5000) as event:
        a.click(
            p.get_by_role("link", name="Черновик.eml", exact=True),
            "Скачай сохранённый файл «Черновик.eml» для сверки.",
        )
    download = event.value
    require(
        download.suggested_filename == "Черновик.eml" and download.failure() is None,
        "Сбой скачивания черновика.",
    )
    data = download.path().read_bytes()
    a.button("Проверить итог", "Проверь итог всей смены.", "/review")
    require(text(p, ".complete h2") == "Сводка готова", "Файлы не прошли проверку.")
    return data


def demonstrate(actions, keyboard=False):
    actions.verify_page("/mail")
    project, date = mail(actions)
    recover(actions, project, date)
    leader, amount = tabulate(actions, keyboard)
    return compose(actions, project, leader, amount)
