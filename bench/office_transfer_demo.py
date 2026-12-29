"""Показать перенос правки и отказ на другой ведомости по журналу Win32."""

import argparse
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

from bench.office_counts_demo import panel, stamp
from bench.office_envelope_demo import seconds
from bench.office_mail_demo import AMBER, LILAC, MINT, MUTE, put
from bench.office_scope_demo import mark
from bench.office_timed_demo import side
from bench.office_transfer_verify import INPUTS, verify

FPS = 15
STRIP = "Замедленный монтаж кадров Win32   ·   Тест вводит запросы, исправляет выбор и даёт согласие   ·   Ши́ро распознаёт поля и учится"
# Индекс события в подтверждённом журнале и видимая полоса экрана.
SHOTS = (
    (
        5,
        228,
        523,
        "Ведомость А",
        "Три показателя",
        "Тест просит Ши́ро найти заказы, объём и сумму. Видны сами поля и сверка с итоговой строкой.",
    ),
    (
        9,
        251,
        515,
        "Правка выбора",
        "Исключить объём",
        "Ши́ро правильно отметила все три поля. Тест снимает одну отметку, как если бы цель изменилась.",
    ),
    (
        11,
        216,
        531,
        "Один пример",
        "Запомнить правку",
        "Нужны два столбца. Для обучения требуется отдельное согласие.",
    ),
    (
        13,
        217,
        574,
        "Разрешение на перенос",
        "Только для следующей таблицы",
        "После согласия Ши́ро предложит тот же выбор для другой ведомости с такими же заголовками.",
    ),
    (
        19,
        223,
        532,
        "Ведомость Б",
        "Порядок изменился",
        "Теперь объём идёт первым, заказы последними. Нужна новая проверка по снимку.",
    ),
    (
        22,
        230,
        517,
        "Повторное чтение",
        "Другая просьба",
        "Вместо «сверь» в запросе теперь «проверь». Изменились числовые итоги и число строк.",
    ),
    (
        26,
        241,
        606,
        "Предложение Ши́ро",
        "Убрать «Объём»",
        "В выборе пока все три поля. Видны новая сумма и количество заказов. Без отдельного нажатия подсказка не применяется.",
    ),
    (
        28,
        215,
        510,
        "После подтверждения",
        "Два поля из трёх",
        "Отметка снята у первого поля. На исходной форме объём был вторым.",
    ),
    (
        32,
        258,
        694,
        "Проверка черновика",
        "31 заказ и 125 ₽",
        "Во вложении только сверка выбранных полей. Адресата нет. Тест сохраняет файл без отправки.",
    ),
    (
        48,
        220,
        579,
        "Повторное обучение на А",
        "Новый пример",
        "Первый перенос израсходован. Для проверки отказа тест снова снимает отметку и разрешает перенос.",
    ),
    (
        55,
        233,
        501,
        "Ведомость В",
        "Ошибка в объёме",
        "В итоговой строке 29. В двух строках данных 6 и 18. Сумма равна 24.",
    ),
    (
        59,
        226,
        526,
        "Ши́ро отменила перенос",
        "Расхождение -5",
        "Ши́ро оставила спорное поле отмеченным. Для этой ведомости нет новой книги или письма.",
    ),
)
KEYS = {13: "permission", 26: "proposal", 28: "accepted", 32: "draft", 59: "refusal"}


def shots(folder):
    data = json.loads((folder / "route.json").read_bytes())["events"]
    for at, (i, top, bottom, caption, action, note) in enumerate(SHOTS, 1):
        ev, following = data[i], data[i + 1]
        canvas, d = panel("ПЕРЕНОС ПРАВКИ", caption, STRIP)
        with Image.open(folder / ev["detail"]["file"]) as src:
            cut = src.crop((215, top, 1102, bottom)).convert("RGB")
        # В черновике скрыть путь к папке временного тестового пользователя.
        if i == 32:
            ImageDraw.Draw(cut).rectangle(
                (0, 622 - top, cut.width, 650 - top), fill="#192136"
            )
        local = stamp(canvas, cut, (36, 199, 1114, 793))
        point = None
        if following["kind"] == "driver" and i != 28:
            click = following["detail"]
            if not (215 <= click["x"] < 1102 and top <= click["y"] < bottom):
                raise ValueError("Щелчок вне вырезки")
            point = local(click["x"] - 215, click["y"] - top)
        put(d, (1135, 193), seconds(ev["ms"]), 35, MINT, True)
        color = AMBER if i >= 55 else LILAC
        side(d, f"Снимок   {at}   из   {len(SHOTS)}", action, note, color)
        put(d, (40, 792), "Время на снимке отсчитано от начала проверки.", 20, MUTE)
        put(d, (1135, 792), "Кольцо — щелчок теста", 20, AMBER)
        yield i, canvas, point


def package(folder, prefix, report):
    with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as arc:
        arc.writestr(
            "О примере.txt",
            "Учебные данные Ши́ро. Имена и значения вымышлены.\n"
            "В папке «Вход» лежат три разные таблицы. Правку из А применили в Б.\n"
            "Для В правка отменена из-за расхождения −5, нового файла нет.\n"
            "В папке «Итоги» две книги и один черновик без адресата.\n"
            "SHA-256 входных и выходных файлов указаны в проверке.\n",
        )
        for key in INPUTS:
            f = folder / f"Реестр {key}.csv"
            arc.write(f, "Вход/" + f.name)
        for f in sorted((folder / "Сверка Shiro").iterdir()):
            arc.write(f, "Итоги/" + f.name)
        arc.writestr("Проверка.json", json.dumps(report, ensure_ascii=False, indent=2))


def export(folder, prefix):
    report = verify(folder)
    if report != json.loads((folder / "verified.json").read_bytes()) or not report[
        "record"
    ]["transport"].startswith("Win32"):
        raise ValueError("Нужна исходная запись Win32 и результат CI")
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
        "1600x900",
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
        for index, canvas, point in shots(folder):
            n = 68 if index in KEYS else 51
            marked = mark(canvas, point, 23) if point else canvas
            if index in KEYS:
                with prefix.with_name(prefix.name + "-" + KEYS[index] + ".png").open(
                    "xb"
                ) as out:
                    marked.save(out, "PNG")
            for frame in range(n):
                proc.stdin.write((marked if frame > n // 2 else canvas).tobytes())
        proc.stdin.close()
        if proc.wait(timeout=40):
            raise ValueError("Не удалось сохранить запись")
    package(folder, prefix, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("prefix", type=Path)
    args = p.parse_args()
    export(args.folder, args.prefix)
