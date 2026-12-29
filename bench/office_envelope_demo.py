"""Собрать из проверенной записи Windows ролик и файлы учебной сверки."""

import argparse
import json
import subprocess
from email import policy
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_verify import verify
from bench.office_mail_demo import AMBER, HEIGHT, LILAC, MINT, MUTE, WHITE, WIDTH, put
from bench.office_portable_movie import frames
from bench.office_scope_demo import lines, mark

FPS = 12
CLIENT = (
    (
        "edge",
        65,
        397,
        "Из Edge в окно Ши́ро",
        "Скачанный EML совпал с проверенной копией. Дальше тест управляет кнопками клиента.",
        39,
    ),
    (
        "loaded",
        181,
        488,
        "Из письма извлечена таблица",
        "Шесть строк из файла XLSX. Адреса и текст письма в новый черновик не переносятся.",
        27,
    ),
    (
        "prompt",
        181,
        488,
        "Какие столбцы нужны?",
        "В поле задано поручение «Сверь заказы и сумму без объёма». Ши́ро получит снимок панели.",
        28,
    ),
    (
        "scan",
        181,
        488,
        "Первое чтение по пикселям",
        "Проверка подписей и флажков в собственном окне Win32. Координаты строк тест не передаёт.",
        20,
    ),
    (
        "scan",
        181,
        488,
        "Повторная проверка окна",
        "Ещё один снимок перед выбором. Если строки сменятся, отметки не появятся.",
        19,
    ),
    (
        "selected",
        181,
        518,
        "Два столбца из трёх",
        "Ши́ро отметила заказы и сумму. Объём 1 546 остался за пределами сверки. Отметки поставил сам клиент.",
        46,
    ),
    (
        "saved",
        187,
        354,
        "Новая книга сохранена",
        "Два листа в локальной книге. Данные и результат сверки можно посмотреть отдельно.",
        29,
    ),
    (
        "draft",
        263,
        624,
        "В черновике только нужные итоги",
        "Получатель пуст. В приложенной книге «Сверка.xlsx» один лист и два показателя, без исходных строк.",
        49,
    ),
    (
        "finished",
        213,
        293,
        "Оба результата проверены",
        "Повторное чтение файлов и сверка с исходной ведомостью подтвердили результат. Отправки нет.",
        24,
    ),
)
GUIDED = (
    (
        "scan",
        114,
        501,
        "После загрузки Ши́ро открыла таблицу",
        "Разрешение дано перед запуском Edge. Хеш письма проверен. Сводка совпала с таблицей. Дальше клиент читает флажки по снимку.",
        31,
    ),
    (
        "scan",
        114,
        501,
        "Видимое окно проверено дважды",
        "При изменении области выбора между кадрами клиент останавливает проверку.",
        22,
    ),
    (
        "initial",
        114,
        537,
        "Заказы, объём и сумма отмечены",
        "Распознаватель выбрал три показателя. В письме есть ещё отчёт. Проверим его отдельно.",
        36,
    ),
    (
        "document",
        167,
        705,
        "Сводка из второго вложения",
        "Лидирует «Вектор». Все строки и сумма совпали с таблицей. Ши́ро показывает содержимое проверенного отчёта без выполнения HTML.",
        53,
    ),
    (
        "before",
        114,
        537,
        "Уточнение от пользователя",
        "Тестовый сценарий имитирует правку пользователя. В расчёте останутся заказы и сумма.",
        33,
    ),
    (
        "corrected",
        114,
        568,
        "Ручная правка ещё не обучает модель",
        "Объём снят вручную. Нажатие «Обучить на правке» разрешает учесть этот пример в текущей таблице.",
        41,
    ),
    (
        "learned",
        114,
        568,
        "Правка учтена в памяти",
        "Три примера. Обновлены 256 весов. При закрытии таблицы они удалятся. Проверим подсказку после сброса.",
        44,
    ),
    (
        "cleared",
        114,
        545,
        "Все отметки сняты",
        "Сохранение недоступно. В поле остался прежний запрос, включая объём.",
        30,
    ),
    (
        "scan",
        114,
        536,
        "Повторное распознавание с нуля",
        "Ши́ро читает новый снимок. Модель правки получит только проверенные подписи и единицы.",
        25,
    ),
    (
        "scan",
        114,
        536,
        "Ши́ро ещё раз сверяет видимые строки",
        "Для подсказки требуется совпадение файла, листа, текста запроса и набора показателей.",
        23,
    ),
    (
        "suggested",
        114,
        642,
        "Подсказка есть. Отметки пока прежние",
        "Ши́ро предложила убрать объём. На экране по-прежнему три отметки. Кнопка сохранения ждёт решения.",
        55,
    ),
    (
        "selected",
        114,
        570,
        "Правка применена после подтверждения",
        "Теперь два показателя. Удалим модель из памяти и проверим, что отметки сохранятся.",
        36,
    ),
    (
        "forgotten",
        114,
        711,
        "Правка забыта, выбор остался",
        "Учебная модель удалена. Остаются два флажка. Подтверждение записи даёт тестовый сценарий.",
        32,
    ),
    *CLIENT[-3:],
)
PHASE = (
    (2, "Разобрать поручение в учебной почте"),
    (9, "Найти согласованный выпуск среди похожих"),
    (12, "Забрать два файла и проверить каждый"),
    (21, "Восстановить повреждённый файл"),
    (28, "Отобрать принятые заказы и сверить итог"),
    (34, "Составить отчёт по найденным заказам"),
    (38, "Заметить и исправить ошибку в сумме"),
    (46, "Собрать локальный черновик с двумя файлами"),
    (49, "Скачать письмо и проверить содержимое"),
)
ACTION = {
    "click": "Щелчок",
    "type": "Ввод текста",
    "scroll": "Прокрутка",
    "key": "Ctrl+A",
    "stop": "Задача выполнена",
}
STILLS = {
    9: "search",
    19: "retry",
    28: "table",
    36: "correction",
    38: "corrected",
    49: "download",
}


def seconds(value):
    return f"{value / 1000:.3f} с".replace(".", ",")


def sidebar(d, step, ms, action, note, extra, color):
    put(d, (1135, 221), step, 23, MUTE)
    put(d, (1135, 274), seconds(ms), 44, MINT, True)
    d.line((1135, 365, 1553, 365), fill="#334664", width=2)
    put(d, (1135, 399), action, 26, color, True)
    if lines(d, 1135, 465, note, 420, 25) > 699:
        raise ValueError(note)
    if lines(d, 1135, 704, extra, 420, 21, MUTE) > 830:
        raise ValueError(extra)


def web(folder, ticket):
    end = ticket["elapsed_ms"]
    for i, (_, path, row, _, caption, hold) in enumerate(frames(folder), 1):
        kind = row["action"]
        title = next(title for last, title in PHASE if i <= last)
        canvas, d = panel(
            "EDGE   /   УЧЕБНЫЕ ДАННЫЕ",
            title,
            "Монтаж по снимкам. Время от старта до запроса действия. Оранжевое кольцо показывает точку щелчка или прокрутки.",
        )
        with Image.open(path) as src:
            position = stamp(canvas, src.convert("RGB"), (40, 182, 1098, 822))
        done = kind == "stop"
        sidebar(
            d,
            "Проверка" if done else f"Действие {i} из 48",
            end if done else ticket["steps_ms"][i - 1],
            ACTION[kind],
            caption,
            "Решения Ши́ро по снимкам страницы. Без чтения DOM и входа в аккаунт.",
            AMBER,
        )
        point = position(row["x"], row["y"]) if kind in ("click", "scroll") else None
        yield canvas, point, max(hold, 26 if i in STILLS else 6), STILLS.get(i)


def client(folder, route):
    ticket = route["events"][0]["detail"]
    start = ticket["elapsed_ms"] + ticket["handoff_ms"]
    guided = route["events"][1]["kind"] == "guided"
    sequence = GUIDED if guided else CLIENT
    panels = iter(sequence)
    seen = 0
    for i, event in enumerate(route["events"]):
        if event["kind"] != "frame":
            continue
        seen += 1
        stage, top, end, title, caption, hold = next(panels)
        detail = event["detail"]
        if stage != detail["stage"]:
            raise ValueError("Незнакомая последовательность кадров")
        canvas, d = panel(
            "КЛИЕНТ SHIRO   /   WIN32",
            title,
            "Фрагмент настоящего окна. Пути файлов скрыты обрезкой. Время от запуска Edge. Длительность показа увеличена для чтения.",
        )
        with Image.open(folder / detail["file"]) as src:
            left, right = (190, 940) if stage == "document" else (216, 1100)
            view = src.convert("RGB").crop((left, top, right, end))
            position = stamp(canvas, view, (40, 182, 1098, 822))
        follow = route["events"][i + 1]
        point = None
        if follow["kind"] == "driver":
            action = follow["detail"]
            if top <= action["y"] < end:
                point = position(action["x"] - left, action["y"] - top)
            label = (
                "Ввод поручения" if stage == "loaded" else "«" + action["label"] + "»"
            )
            extra = "Следующий шаг тестового сценария — " + label + "."
        else:
            extra = (
                "Тест не задаёт, какие строки отмечать."
                if detail["capture"]
                else "Входное письмо осталось без изменений."
            )
        sidebar(
            d,
            f"Кадр клиента {seen} из {len(sequence)}",
            start + event["ms"],
            "Чтение окна" if detail["capture"] else "Ши́ро для Windows",
            caption,
            extra,
            LILAC,
        )
        yield (
            canvas,
            point,
            hold,
            stage
            if stage
            in {
                "edge",
                "selected",
                "draft",
                "initial",
                "document",
                "learned",
                "suggested",
                "forgotten",
            }
            else None,
        )


def summary(data):
    guided = data["client"].get("guided")
    elapsed = seconds(data["client"]["elapsed_ms"])
    canvas, d = panel(
        "ПРОВЕРКА ФАЙЛОВ   /   ЛИНИЯ",
        "Сверка завершена за " + seconds(data["elapsed_ms"]),
        "Время одного учебного сеанса с паузами и записью кадров. Windows Server 2025, Edge 159. Реальной отправки писем нет.",
    )
    rows = (
        (
            "01",
            "Edge",
            "35 щелчков, 7 вводов, 5 прокруток, Ctrl+A",
            seconds(data["browser"]["elapsed_ms"]),
        ),
        (
            "02",
            "Файлы",
            "Проверка и передача копии письма",
            seconds(data["browser"]["handoff_ms"]),
        ),
        (
            "03",
            "Ши́ро",
            "Сводка, правка, обучение, книга и черновик"
            if guided
            else "Два чтения окна, книга и черновик",
            elapsed,
        ),
    )
    for i, (n, name, note, time) in enumerate(rows):
        y = 213 + i * 107
        put(d, (46, y), n, 23, MUTE, True)
        put(d, (130, y), name, 30, LILAC, True)
        put(d, (375, y), note, 29, WHITE)
        put(d, (1330, y), time, 30, MINT, True)
        d.line((40, y + 66, 1560, y + 66), fill="#334664", width=2)
    put(d, (46, 581), "58 заказов   ·   707 876 ₽", 49, MINT, True)
    put(
        d,
        (46, 692),
        "Проверены исходная таблица, новая книга и письмо с итогами.",
        29,
        WHITE,
    )
    put(
        d,
        (46, 752),
        "Тест показал правку и подтвердил её. Ши́ро заново распознала выбор и предложила уточнение."
        if guided
        else "В Edge решения принимала Ши́ро. В клиенте тест задал запрос и подтвердил сохранение.",
        25,
        MUTE,
    )
    return canvas, None, 58, "summary"


def checked(folder):
    data = verify(folder)
    # Сценарий и подписи относятся только к проверенным записям Windows.
    if data != json.loads(
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath(
            "reports",
            "office-guided-windows.json"
            if data["client"].get("guided")
            else "office-envelope-windows.json",
        )
        .read_bytes()
    ):
        raise ValueError("Ожидается исходная проверенная запись Windows")
    return data


def pages(folder, data):
    route = json.loads((folder / "route.json").read_bytes())
    yield from web(folder, route["events"][0]["detail"])
    yield from client(folder, route)
    yield summary(data)


def package(folder, prefix, data):
    summary = BytesParser(policy=policy.default).parsebytes(
        (folder / "Новый черновик.eml").read_bytes()
    )
    (attachment,) = summary.iter_attachments()
    files = {
        "Прочти меня.txt": (
            "Учебный пример «Линия». Все записи вымышлены.\r\n"
            "В исходной таблице шесть бригад. В отдельной книге сверки есть данные и итоги.\r\n"
            "В новом черновике нет получателей. Приложена только краткая сверка заказов и суммы.\r\n"
            "Файл Сверка.xlsx извлечён из этого письма, чтобы его можно было проверить отдельно.\r\n"
            "Ни одно письмо не отправлено. Входное письмо и адреса в комплект не входят.\r\n"
        ).encode("utf-8-sig"),
        "Исходная учебная таблица.xlsx": (folder / "Таблица.xlsx").read_bytes(),
        "Результат сверки.xlsx": (folder / "Новая книга.xlsx").read_bytes(),
        "Новый черновик.eml": (folder / "Новый черновик.eml").read_bytes(),
        "Сверка.xlsx": attachment.get_payload(decode=True),
        "Проверка.json": (
            json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        ).encode(),
    }
    archive = prefix.with_suffix(".zip")
    with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
        for name, value in files.items():
            z.writestr(name, value)
    with ZipFile(archive) as z:
        if z.testzip() or {k: z.read(k) for k in z.namelist()} != files:
            raise ValueError("Не удалось проверить файлы в архиве")


def save(folder, prefix):
    data = checked(folder)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(prefix.with_suffix(".mp4")),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for frame, point, hold, key in pages(folder, data):
                if key:
                    saved = mark(frame, point, 23) if point else frame
                    with prefix.with_name(prefix.name + "-" + key + ".png").open(
                        "xb"
                    ) as f:
                        saved.save(f, format="PNG")
                raw = frame.tobytes()
                for i in range(hold):
                    left = hold - i
                    image = (
                        mark(frame, point, 30 - 3 * left).tobytes()
                        if point and left <= 6
                        else raw
                    )
                    proc.stdin.write(image)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Ошибка кодирования видео")
    package(folder, prefix, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("prefix", type=Path)
    args = cli.parse_args()
    save(args.folder, args.prefix)
