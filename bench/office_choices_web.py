"""Перенос чтения подписей на независимую форму локального Chromium.

Вся разметка нужна только проверяющему. Во время решения модель
видит один PNG и фразу. Указатель действует внутри нового контекста.
"""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path
from time import perf_counter

from bench.office_web.isolated import BROWSER_ARGS, executable

PROFILES = (
    ("Arial", 16, 1, False),
    ("DejaVu Sans", 19, 1.25, True),
    ("Liberation Serif", 20, 1.5, False),
    ("Open Sans", 15, 1.25, False),
    ("Noto Sans", 18, 1, True),
    ("Liberation Sans", 14, 1.75, False),
)
ORDERS = (
    (
        ("Заказов", "Сумма", "Объём", "Номер", "Возвраты"),
        "Сверь заказы и сумму, но пропусти объём",
        ("Заказов", "Сумма"),
    ),
    (
        ("Выручка", "Стоимость", "Закупки", "Доход", "Код"),
        "Возьми выручку и закупки, не включай код",
        ("Выручка", "Закупки"),
    ),
    (
        ("Тираж", "Артикул", "Упаковка", "Масса", "Платёж"),
        "Мне нужны тираж и масса, кроме платежа",
        ("Тираж", "Масса"),
    ),
    (
        ("Объём", "Расходы", "Ящики", "Скидка", "Доходы"),
        "Отметь ящики, доходы и объём без скидки",
        ("Ящики", "Доходы", "Объём"),
    ),
    (
        ("Номер", "Сумма", "Сборы", "Сумка", "Аванс"),
        "Только сумму, а не сумку",
        ("Сумма",),
    ),
    (
        ("Доход", "Расход", "Переход", "Проход", "Артикул"),
        "Проверь доход, не трогай расход",
        ("Доход",),
    ),
    (
        ("Оплата", "Время", "Задаток", "Страховка", "Выручка"),
        "Сложи страховые взносы за июнь",
        (),
    ),
    (("Сумма", "Сумма", "Номер", "Взнос", "Выплаты"), "Сверь сумму", ()),
    (
        ("Доход", "Затраты", "Итого", "Комиссия", "Выплаты"),
        "Без комиссии посчитай затраты и выплаты",
        ("Затраты", "Выплаты"),
    ),
    (
        ("Площадь", "Длина", "Ширина", "Сумма", "Скорость"),
        "Ширину не бери, выбери длину и площадь",
        ("Длина", "Площадь"),
    ),
    (("Сумма", "Код", "Ставка", "Выручка", "Заказов"), "Отметь выручку и скидку", ()),
    (
        ("Сбор", "Сбыт", "Вес", "Маржа", "Расходы"),
        "Исключи расходы, выбери вес и маржу",
        ("Вес", "Маржа"),
    ),
)


# Отдельный перенос после настройки чтения на ORDERS. Все подписи новые.
TRANSFER = (
    ("Noto Sans", 17, 1.1, True),
    ("DejaVu Serif", 19, 1.25, False),
    ("Liberation Mono", 17, 1.3, False),
    ("DejaVu Sans", 14, 1.5, True),
    ("Open Sans", 20, 1.65, False),
    ("Liberation Sans", 16, 2, True),
)
HOLDOUT = (
    (
        ("Бюджет", "Касса", "Аренда", "Ремонт", "Связь"),
        "Пожалуйста, сверь аренду и ремонт, связь не трогай",
        ("Аренда", "Ремонт"),
    ),
    (
        ("Чеки", "Продажи", "Пошлина", "Налоги", "Потери"),
        "Чеки не считай, мне нужны только продажи и налоги",
        ("Продажи", "Налоги"),
    ),
    (
        ("Накладная", "Партия", "Отгрузка", "Поставка", "Разгрузка"),
        "Сначала исключи поставку, потом отметь партию",
        ("Партия",),
    ),
    (
        ("Балл", "Уроки", "Тест", "Вопросы", "Ответы"),
        "Нужны балл, вопросы, ответы без теста",
        ("Балл", "Вопросы", "Ответы"),
    ),
    (
        ("Фаза 1", "Фаза 2", "Фаза 3", "Замер", "Оценка"),
        "Отметь фазу 3, а не фазу 2",
        ("Фаза 3",),
    ),
    (
        ("Минуты", "Сессии", "Показы", "Открытия", "Поиск"),
        "Проверь только минуты и показы. Сессии пропусти",
        ("Минуты", "Показы"),
    ),
    (
        ("Цех", "Склад", "Гараж", "Пункт", "Офис"),
        "Выбери склад и гараж, но не офис",
        ("Склад", "Гараж"),
    ),
    (
        ("Баланс", "Акт", "Долг", "Фонд", "Премия"),
        "Без долга, пожалуйста, пересчитай премию",
        ("Премия",),
    ),
    (
        ("Экспорт", "Импорт", "Брак", "Товар", "Запуск"),
        "Пометь импорт, экспорт и брак",
        ("Импорт", "Экспорт", "Брак"),
    ),
    (
        ("Перевозка", "Пакеты", "Остатки", "Сдача", "Погрузка"),
        "Нужны погрузка и сдача. Перевозку пропусти",
        ("Погрузка", "Сдача"),
    ),
    (
        ("Осадки", "Ветер", "Снег", "Град", "Туман"),
        "Исключи осадки, выбери град и туман",
        ("Град", "Туман"),
    ),
    (
        ("Вызов", "Вывод", "Ввоз", "Вывоз", "Вход"),
        "Мне нужен вывоз, не вывод",
        ("Вывоз",),
    ),
    (("Вечер", "День", "Утро", "Ночь", "Вечер"), "Проверь вечер", ()),
    (
        ("Смена", "Этап", "Период", "Давление", "Пауза"),
        "Сверь смену и скорость ветра",
        (),
    ),
    (("Январь", "Февраль", "Март", "Апрель", "Май"), "Возьми март или апрель", ()),
    (("Восток", "Юг", "Север", "Запад", "Центр"), "Не бери восток и центр", ()),
)


def content(labels, profile, rng):
    face, sz, _, dark = profile
    bg, fg, box, muted = (
        ("#141c30", "#e2e8f0", "#21334e", "#9dbde3")
        if dark
        else ("#f2f4f9", "#1d324c", "#ffffff", "#395977")
    )
    width = rng.randrange(350, 487)
    margin = rng.randrange(70, 290)
    gap = rng.randrange(7, 14)
    height = rng.randrange(34, 50)
    rows = "".join(
        f'<label><input type="checkbox" value="{i}"><span>{html.escape(value)}</span><small>{rng.randrange(12, 9000)} шт.</small></label>'
        for i, value in enumerate(labels)
    )
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
    <style>
    *{{box-sizing:border-box}}
    body{{color:{fg};background:{bg};font:{sz}px "{face}",sans-serif;margin:{rng.randrange(27, 86)}px {margin}px}}
    main{{background:{box};padding:22px;width:{width}px;border-radius:12px}}
    header{{font-weight:bold;font-size:1.35em;margin-bottom:7px}}
    p{{font-size:0.86em;color:{muted}}}
    label{{display:flex;align-items:center;gap:{gap}px;height:{height}px;cursor:pointer}}
    label+label{{border-top:1px solid {bg}}}
    input{{margin:0;width:{sz}px;height:{sz}px;accent-color:#8053b5;color-scheme:{"dark" if dark else "light"}}}
    small{{margin-left:auto;color:{muted}}}
    footer{{font-size:.78em;color:{muted};margin-top:14px}}
    </style></head><body><main>
    <header>Состав отчёта</header><p>Выбор показателей для выгрузки</p>
    {rows}
    <footer>Проверка без подключения к сети</footer></main></body></html>"""


def run(folder, seed, profiles=PROFILES, orders=ORDERS, model=None):
    from playwright.sync_api import sync_playwright

    folder.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    results = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(
            headless=True, executable_path=executable(), args=BROWSER_ARGS
        )
        try:
            for i, p in enumerate(profiles):
                ctx = b.new_context(
                    viewport={"width": 940, "height": 660},
                    device_scale_factor=p[2],
                    offline=True,
                    service_workers="block",
                    accept_downloads=False,
                )
                ctx.route("**/*", lambda route: route.abort())
                try:
                    page = ctx.new_page()
                    for j, (names, command, wanted) in enumerate(orders):
                        labels = list(names)
                        rng.shuffle(labels)
                        page.set_content(content(labels, p, rng))
                        png = page.screenshot(type="png")
                        key = f"{i:02d}-{j:02d}"
                        (folder / f"{key}.png").write_bytes(png)
                        data = {
                            "key": key,
                            "profile": p,
                            "command": command,
                            "labels": labels,
                            "wanted": list(wanted),
                        }
                        if model is not None:
                            started = perf_counter()
                            reply = model(png, command)
                            elapsed = round(1000 * (perf_counter() - started), 3)
                            actions = reply.get("hits", [])
                            for hit in actions:
                                page.mouse.click(hit["x"] / p[2], hit["y"] / p[2])
                            # Контрольный канал читает только фактический результат действий.
                            checked = page.locator("input:checked").evaluate_all(
                                "nodes=>nodes.map(n=>Number(n.value))"
                            )
                            actual = [labels[k] for k in checked]
                            ok = len(actions) == len(wanted) and sorted(
                                actual
                            ) == sorted(wanted)
                            data.update(reply=reply, ms=elapsed, actual=actual, ok=ok)
                            if actions:
                                (folder / f"{key}-after.png").write_bytes(
                                    page.screenshot(type="png")
                                )
                        results.append(data)
                finally:
                    ctx.close()
            summary = {"seed": seed, "engine": b.version, "results": results}
        finally:
            b.close()
    (folder / "checks.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--samples", action="store_true")
    p.add_argument("--held-out", action="store_true")
    args = p.parse_args()
    if args.samples:
        run(args.out, args.seed, profiles=PROFILES[:2], orders=ORDERS[:3])
        return
    from integrations.office.choices import Choice

    profiles, orders = (TRANSFER, HOLDOUT) if args.held_out else (PROFILES, ORDERS)
    out = run(args.out, args.seed, profiles, orders, model=Choice())
    print(sum(r["ok"] for r in out["results"]), len(out["results"]))


if __name__ == "__main__":
    main()
