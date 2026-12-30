"""Учебные выгрузки для самостоятельной проверки клиента без доступа к почте."""

import argparse
import base64
import hashlib
import json
import subprocess
from email import policy
from email.message import EmailMessage
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from bench.office_match_verify import CASES, FIRST, SECOND, inputs
from bench.office_pair_verify import PROFILES, SOURCE, check, files
from bench.office_transfer_verify import INPUTS
from integrations.office import reconcile, totals
from integrations.office.envelope import attachment, picture
from shira.deskwork.office import read_book, workbook

PAIR = {
    "reordered": "01 Подбор полей",
    "ambiguous": "02 Два одинаковых столбца",
    "balanced": "03 Равные итоги",
    "duplicates": "04 Дубли и пропуски",
    "clean": "05 Обратный порядок",
    "choices": "06 На втором листе",
    "blocked": "07 Разные валюты",
}
LEDGER = "08 Запомнить выбор"
INBOX = "09 Проверить вложение"
PAYMENT = "10 Сверить счёт в письме"
PNG_SHA = "7ec4648be66b33bde033df153877341ffbd2492b044ad56a538e2ea8db048356"
GRID = (
    "Группа;Доход ₽;Расход ₽;Возврат ₽\r\n"
    "Центр;700,50;-222;1000\r\nЮг;50;50;-100\r\nИтого;750,00;-172;901\r\n"
).encode("utf-8-sig")
EXAMPLE = {
    "А": "Филиал;Заказов;Объём;Сумма, ₽\nТверь;2;5;21\nВладимир;3;9;100\nИтого;5;14;121\n",
    "Б": "Филиал;Объём;Сумма, ₽;Заказов\nЗлатоуст;6;42;14\nКурск;8;30;6\nТверь;12;53;11\nИтого;26;125;31\n",
    "В": "Филиал;Объём;Сумма, ₽;Заказов\nИваново;6;45;12\nОрёл;18;30;8\nИтого;29;75;20\n",
}

HELP = """Ши́ро   /   Проверка на учебных копиях

1. Распакуй архив в обычную локальную папку, куда можно писать.
2. В полной сборке Shiro для Windows открой Shiro.exe → Задачи.
3. Начни с папки 01. Остальные задания можно проверять в любом порядке.

Все сведения вымышлены. В архиве только исходные документы и эта инструкция.
Для заданий 01–10 не нужны почтовый аккаунт, интернет или Excel.
Перетаскивай файлы из Проводника прямо в окно Ши́ро.
Чтобы остановить работу, нажми F9. Уже сохранённые файлы останутся на месте.

Две выгрузки   /   папки 01–07

Для каждого задания нажми «Сравнить два файла». Первым выбери CSV, вторым XLSX.
Если для CSV нужен разделитель, укажи точку с запятой. После выбора полей нажми
«Сравнить строки». Разница считается как вторая величина минус первая.
«Сохранить сопоставление» создаёт книгу в новой папке «Сверка Shiro» рядом с CSV.

01   Попроси Ши́ро выбрать поля
Нажми «Подобрать по данным». В первом файле ключ «Пломба», показатель «Приход».
Во втором — «Пакет» и «По факту». Здесь всё измерено в штуках. Подтверди, что
единицы и масштаб одинаковы. При сравнении ожидается одно расхождение.
У Ф-0005 вместо 19 стоит 1. Итоги равны 175 и 157. Разница равна −18.
После сохранения книги можно нажать «Подготовить письмо» и увидеть сводку.
В черновике нет получателя, индивидуальных сумм и исходных строк.

02   Проверь отказ от неоднозначного выбора
Снова нажми «Подобрать по данным». Теперь в обоих файлах есть столбец «Отметка»
с теми же значениями. Ши́ро должна попросить выбрать поля вручную.
Для ручного повтора укажи те же четыре поля, что в первом задании.

03   Найди две ошибки, которые скрывают друг друга
Столбцы слева — «Номер» и «Оплата, ₽». Справа — «Код операции» и «Сумма, руб.».
В обоих файлах по 2 225,00 ₽, но у ОП-003 разница −75 ₽, а у ОП-004 +75 ₽.

04   Проверь дубли и пропуски
Выбери те же поля. Из 11 строк двух исходных файлов получится 9 записей.
Одно совпадение, 8 замечаний. У ОП-004 нельзя угадать, какие строки образуют пару.
Второй итог неизвестен, потому что у ОП-002 нет значения.

05   Убедись, что перестановка строк допустима
Выбери те же поля, что в папке 03. Четыре записи совпадут.
Книгу можно сохранить. Письмо о расхождениях не требуется.

06   Смени лист
В книге выбери лист «Выдачи». Слева нужны «Номер» и «Количество».
Справа — «Код операции» и «Количество, шт.». Подтверди одинаковые единицы.
Код 00094 сохранит нули в начале. Найдётся разница в три штуки, 40 и 37.

07   Проверь защиту от разных валют
В первой таблице рубли, во второй — доллары. Ключи те же, что в задании 03.
Выбери суммы с разными валютами. Сравнение должно быть недоступно.

Обучение на одной правке   /   папка 08

Здесь нужен режим «Сверить таблицу». Вся работа остаётся на этом компьютере.
Открой «Реестр А.csv». Введи «Сверь заказы, объём и сумму».
При пустых флажках нажми «Выбрать по окну». Ши́ро должна отметить три столбца.
Сними отметку «Объём». Нажми «Обучить на правке».
Отметь «Предложить эту правку в следующей таблице».
Открой в этой же панели «Реестр Б.csv» в течение десяти минут.
Введи тот же запрос и снова нажми «Выбрать по окну». Столбцы переставлены.
Ши́ро предложит исключить объём. Подтверди через «Применить правку».
В сводке должны остаться 31 заказ и 125 ₽.
Для отрицательной проверки повтори обучение на А и вместо Б открой В.
У объёма сумма по строкам 24, в исходном итоге 29. Пропускать расхождение нельзя.
Ожидаются все три отметки. Перенос одноразовый. F9 удаляет правку из памяти.

Вложение без почтового аккаунта   /   папка 09

Перетащи «Проверка объёма.eml» в «Задачи». Почтовую программу открывать не нужно.
В письме одна таблица. Вручную отметь три показателя и «В письмо только расхождения».
После «Сохранить новый XLSX» нажми «Подготовить письмо». Для объёма разница −5.
В сводку письма должен попасть только этот столбец.
«Сохранить черновик EML» записывает копию на диск. Письмо никому не отправляется.

Проверка суммы на картинке   /   папка 10

Перетащи всю папку 10 в «Задачи». Выбери «Восток.eml».
Отметь только «Доход ₽» и «В письмо только расхождения». Запиши новый XLSX.
В исходной таблице указано 750,00. По двум строкам должно получиться 750,50.
Нажми «Сверить PNG из письма», затем «Прочитать PNG из письма».
В строке «Итого» 750,51 до скидки. Ши́ро должна показать разницу в одну копейку.
Исправь подпись на «К оплате» и повтори чтение. Теперь сумма и валюта совпадают.
Вернись к книге. В сводке письма проверь разницу 0,50 с исходной таблицей.
Черновик должен содержать только лист сверки без картинки и без получателей.

Самостоятельное прохождение учебной смены

Открой «Задачи» → «Смена в браузере» → «Посмотреть задание».
Для этой отдельной проверки нужен установленный Edge или Chrome.
Укажи номер 576983278. Включи проверку опечатки и флажок
«Разрешить Ши́ро самостоятельно сохранить учебные результаты».
Выбери показатели, реши, нужна ли сводка и черновик, затем нажми «Запустить в Edge».
В отдельном окне будет вымышленная почта. Логин и пароль не требуются.
Если нужно остановиться, нажми F9. При сворачивании клиента задание прервётся.
"""


def draft():
    message = EmailMessage(policy=policy.SMTP)
    message["X-Unsent"] = "1"
    message["Subject"] = "Учебная сверка объёма"
    message.set_content(
        "Пример ведомости с ошибкой в строке итогов. Получатели не указаны."
    )
    message.add_attachment(
        EXAMPLE["В"].encode(), maintype="text", subtype="csv", filename="Реестр В.csv"
    )
    message.set_boundary("training-shiro-check-09")
    raw = message.as_bytes()
    check(attachment(raw) == ("csv", EXAMPLE["В"].encode()), "Вложение не прочитано")
    return raw


def invoice():
    png = Path(__file__).with_name("fixtures").joinpath("office", "statement.png")
    check(not png.is_symlink() and png.stat().st_size < 50_000, "Счёт повреждён")
    data = png.read_bytes()
    check(hashlib.sha256(data).hexdigest() == PNG_SHA, "Счёт изменён")
    message = EmailMessage(policy=policy.SMTP)
    message["X-Unsent"] = "1"
    message["Subject"] = "Учебный счёт со скидкой"
    message.set_content("К оплате после скидки. Получатели не указаны.")
    message.add_attachment(
        GRID, maintype="text", subtype="csv", filename="Выгрузка.csv"
    )
    message.add_attachment(data, maintype="image", subtype="png", filename="Счёт.png")
    message.set_boundary("training-shiro-check-10")
    raw = message.as_bytes()
    check(
        attachment(raw, pictures=[]) == ("csv", GRID) and picture(raw) == data,
        "Неверный счёт",
    )
    return raw


def materials():
    output = {"00 Начни здесь.txt": HELP.replace("\n", "\r\n").encode("utf-8-sig")}
    for kind, folder in PAIR.items():
        csv, pages = (inputs if kind in CASES else files)(kind)
        titles = (FIRST, SECOND) if kind in CASES else SOURCE
        output[f"{folder}/{titles[0]}"] = csv
        output[f"{folder}/{titles[1]}"] = workbook(pages)
    for letter, data in EXAMPLE.items():
        check(
            hashlib.sha256(data.encode()).hexdigest() == INPUTS[letter],
            "Пример изменился",
        )
        output[f"{LEDGER}/Реестр {letter}.csv"] = data.encode()
    output[f"{INBOX}/Проверка объёма.eml"] = draft()
    output[f"{PAYMENT}/Восток.eml"] = invoice()
    return output


def item(raw, kind, **kwargs):
    return {
        "encoding": "auto",
        "separator": "auto",
        "sheet": 0,
        "kind": kind,
        "data": base64.b64encode(raw).decode(),
        **kwargs,
    }


def tasks(entries):
    for kind in CASES:
        folder = PAIR[kind]
        pair = [
            item(entries[f"{folder}/{title}"], ext)
            for title, ext in [(FIRST, "csv"), (SECOND, "xlsx")]
        ]
        yield (
            "reconcile",
            kind,
            {"files": pair, "mapping": "suggest", "confirm_unit": False},
        )
        if kind == "reordered":
            yield (
                "reconcile",
                "accepted",
                {"files": pair, "mapping": [[1, 2], [1, 0]], "confirm_unit": True},
            )
    for kind in PROFILES:
        folder = PAIR[kind]
        left = item(entries[f"{folder}/{SOURCE[0]}"], "csv", separator=";")
        right = item(
            entries[f"{folder}/{SOURCE[1]}"], "xlsx", sheet=int(kind == "choices")
        )
        yield (
            "reconcile",
            kind,
            {
                "files": [left, right],
                "mapping": [[0, 1], [2, 0]],
                "confirm_unit": kind == "choices",
            },
        )
    for letter in EXAMPLE:
        yield (
            "totals",
            letter,
            item(
                entries[f"{LEDGER}/Реестр {letter}.csv"],
                "csv",
                selected=[1, 2, 3],
                audit=True,
            ),
        )
    yield (
        "totals",
        "mail",
        item(
            entries[f"{INBOX}/Проверка объёма.eml"],
            "eml",
            selected=[1, 2, 3],
            audit=True,
            differences=True,
        ),
    )

    yield (
        "totals",
        "payment",
        item(
            entries[f"{PAYMENT}/Восток.eml"],
            "eml",
            selected=[1],
            audit=True,
            differences=True,
        ),
    )


def verify(kind, answer):
    if kind in ("blocked", "ambiguous"):
        word = "Единицы" if kind == "blocked" else "однозначно"
        check(not answer["ok"] and word in answer["error"], "Не подтверждён отказ")
    elif kind == "reordered":
        check(
            answer["ok"] and answer["suggestion"] == [[1, 2], [1, 0]],
            "Неверный выбор полей",
        )
    elif kind == "payment":
        check(
            answer["ok"]
            and answer["png_attachment"]
            and answer["audit_columns"] == [1]
            and answer["columns"][0]["total"] == "750,50"
            and answer["columns"][0]["delta"] == "0,50"
            and answer["columns"][0]["amount_unit"] == "₽",
            "Счёт не совпадает с книгой",
        )
    elif kind in EXAMPLE or kind == "mail":
        expected = {
            "А": [5, 14, 121],
            "Б": [26, 125, 31],
            "В": [24, 75, 20],
            "mail": [24, 75, 20],
        }[kind]
        check(
            answer["ok"]
            and [v["total"] for v in answer["columns"]]
            == [f"{v},00" for v in expected],
            "Не сходится итог",
        )
        if kind == "mail":
            sheet = read_book(base64.b64decode(answer["audit"]))["Сверка"]
            check(
                len(sheet) == 2
                and sheet[1][0] == "Объём"
                and answer["audit_columns"] == [1]
                and answer["columns"][0]["delta"] == "−5,00",
                "Неверные расхождения",
            )
    else:
        check(answer["ok"], "Сверка не завершилась")
        result = answer["comparison"]
        expected = {
            "accepted": (10, 1, -1800),
            "balanced": (4, 2, 0),
            "clean": (4, 0, 0),
            "duplicates": (9, 8, None),
            "choices": (4, 1, -300),
        }
        check(
            (sum(result["counts"]), result["review"], result["totals"][2])
            == expected[kind],
            "Не совпали результаты " + kind,
        )


def command(folder, exe, wine, module, line):
    args = [
        str(exe),
        "-I",
        "-B",
        "-S",
        "-X",
        "utf8",
        "-m",
        "integrations.office." + module,
    ]
    if wine:
        args.insert(0, "wine")
    return json.loads(
        subprocess.run(
            args,
            input=line + b"\n",
            capture_output=True,
            check=True,
            timeout=45,
            cwd=folder,
        ).stdout
    )


def check_all(entries, root=None, wine=False):
    count = 0
    for module, kind, payload in tasks(entries):
        line = json.dumps(payload).encode("utf8")
        actual = (reconcile if module == "reconcile" else totals).process(line)
        verify(kind, actual)
        if root:
            value = command(root, root / "runtime/python.exe", wine, module, line)
            verify(kind, value)
            check(value == actual, "Разные ответы среды Windows и Linux")
        count += 1
    return count


def build(path, root=None, wine=False):
    entries = materials()
    n = check_all(entries, root, wine)
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        for name, data in entries.items():
            z.writestr(name, data)
    with ZipFile(path) as z:
        check(
            z.testzip() is None and entries == {k: z.read(k) for k in z.namelist()},
            "Повреждён архив",
        )
    return n


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--wine", action="store_true")
    args = cli.parse_args()
    print(build(args.output, args.root.resolve() if args.root else None, args.wine))
