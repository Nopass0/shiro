"""Монтаж трёх проверенных потоков cl15 и фактических кадров одного прогона."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .office_columns import SPEC
from .office_outbox_movie import (
    BASE,
    FPS,
    FULL,
    LILAC,
    LOW,
    MINT,
    PALE,
    PANEL,
    SAND,
    SOFT,
    TOP,
    H,
    Playback,
    W,
    commentary,
    font,
    line_block,
    pair,
    place,
    read,
    require,
    save_video,
    wav,
    write,
)
from .office_request_movie import RATE

LINES = (
    ("calm", "Начнём с трёх запросов по одной таблице."),
    ("focused", "Теперь сверяю прокат и печать бирок."),
    ("calm", "Все шесть чисел совпали. Отчёт можно приложить к письму."),
    ("neutral", "Добавляю две сводки. Строки филиалов остаются в папке."),
    ("focused", "За прокат вышло меньше. За печать немного больше."),
    ("neutral", "А теперь я верну папку и снова открою черновик."),
    ("neutral", "Здесь есть ошибка. Разница всего в одну копейку."),
)


def narrative(folder, base):
    commentary(
        folder,
        base,
        408762,
        lines=LINES,
        retakes={0: 113491, 1: 113492, 5: 113489, 6: 113494},
    )


# Кадры исходного окна. Для каждого блока задаётся масштаб вырезки.
HEADERS = (205, 155, 883, 523)
SAVE = (204, 250, 884, 715)
STEPS = [
    [(0, 0, FULL), (0.15, 2, TOP), (0.4, 4, TOP), (0.66, 6, TOP)],
    [],
    [],
    [],
    [
        (0, 22, HEADERS),
        (0.1, 23, HEADERS),
        (0.21, 24, SAVE),
        (0.52, 26, SAVE),
        (0.66, 28, SAVE),
        (0.81, 30, SAVE),
    ],
    [
        (0, 33, TOP),
        (0.17, 35, TOP),
        (0.38, 37, FULL),
        (0.59, 39, FULL),
        (0.72, 42, TOP),
        (0.83, -1, None),
    ],
    [(0, 45, TOP), (0.15, 47, FULL), (0.42, 49, LOW), (0.74, 51, TOP)],
    [],
    [
        (0, 53, TOP),
        (0.13, 55, TOP),
        (0.26, 57, TOP),
        (0.39, 59, TOP),
        (0.52, 61, TOP),
        (0.61, 62, FULL),
        (0.69, 64, TOP),
    ],
    [(0, 66, TOP)],
]


def seconds(ms):
    return f"{ms / 1000:.2f} с".replace(".", ",")


class Columns(Playback):
    clicks, browser = 24, 42
    frames, pair_index = 37, 7
    lines = LINES
    narration = (0, None, None, None, 1, 2, 3, 4, 5, 6)

    def prepare(self, results, times):
        pass

    def documents(self, view):
        pair(view, self.external, self.totals)

    def __init__(self, folder, external):
        results = json.loads(read(folder / "verified.json"))
        require(
            results["direct"] == "columns"
            and results["transport"].startswith("Win32")
            and results["browser"][1]["version"].startswith("Edg"),
            "Нужны исходные кадры Windows с проверкой в Edge",
        )
        self.seed, self.rows = results["seed"], results["files"]["rows"]
        self.transport = results["transport"]
        self.totals = results["files"]["totals"]
        h = [e["ms"] for e in json.loads(read(folder / "route.json"))["events"]]
        self.delays = (results["ms"], h[39] - h[38], h[42] - h[41])
        self.cues = list(STEPS)
        self.audio = {}
        self.durations = [5.0, 0.0, 0.0, 0.0, 6.3, 7.4, 5.4, 5.65, 7.65, 5.25]
        self.scenes = [
            (
                "Два листа",
                "Пользователь перетащил в Ши́ро внешнюю книгу. На обоих листах те же заголовки. Выбран лист «Расходы».",
                f"Строк данных · {self.rows}",
                "Выбор листа и подтверждения воспроизводит тест. Жёлтый круг показывает щелчок.",
            ),
            (
                "Нет «Доставки»",
                "Вторая часть запроса не подходит к этой книге. Ши́ро просит повторить названия. Все флажки пусты.",
            ),
            (
                "Два наибольших",
                "Величину можно задать голосом. Здесь пользователь очищает фразу. Условие отбора не переносится в новый запрос.",
            ),
            (
                "Новые названия",
                "Оба заголовка есть в книге. Сначала нужно проверить текст. Для снимка окна требуется отдельное нажатие.",
            ),
            (
                "Два флажка",
                "Ши́ро нашла «Печать бирок» и «Прокат». Самая большая сумма у «Фрахта». Этот столбец остался без отметки.",
                f"Выбор за {seconds(h[24] - h[21])}",
                "Два кадра для проверки отметок. После выбора тест включает, отключает и снова включает отдельную папку.",
            ),
            (
                "Проверка в Edge",
                "Ши́ро создала книгу и отчёт Word. На локальной странице она прочитала цифры по изображению и сверила их с расчётом.",
                "6 из 6 совпали",
                f"Открытие и чтение цифр заняли {seconds(self.delays[1])}. Контрольный показ страницы занял ещё {seconds(self.delays[2])}.",
            ),
            (
                "Письмо без адреса",
                "Включаем вложение Word. В письмо попадают две сводки. Рабочая таблица с полными строками хранится отдельно.",
                f"Запись за {h[51] - h[50]} мс",
                "Файл EML остался на диске. Ши́ро сверяет оба вложения после сохранения.",
            ),
            (),
            (
                "Возврат папки",
                "После переноса и восстановления файлы совпали с оригиналами. Закрываем задачу и заново открываем только EML.",
                f"Сверка за {h[64] - h[63]} мс",
                "Суммы и разницы в обоих вложениях совпали. Личность отправителя по ним установить нельзя.",
            ),
            (
                "Одна копейка",
                "Для проверки подмены изменили только отчёт Word. Сводка Excel осталась прежней. Ши́ро остановила проверку.",
                "Отправки не было",
                f"Весь опыт занял {seconds(results['ms'])}. Черновик и исходная книга сохранились без изменений.",
            ),
        ]
        for i, ((index, _, _, _, _, name), arm) in enumerate(
            zip(SPEC, (9, 13, 19), strict=True), 1
        ):
            packet = json.loads(read(folder / (name + ".json")))
            t0 = packet["stream_start_ms"] - h[arm]
            require(0 <= t0 < 10000, "Нет привязки звука к кадру")
            onset = 850
            final = onset + h[arm + 1] - h[arm]
            duration = final + (2610 if i != 2 else 3230)
            self.durations[i] = duration / 1000
            self.cues[i] = [
                (0, arm - 2, HEADERS),
                (onset / duration, arm, HEADERS),
                (final / duration, arm + 1, HEADERS),
            ]
            if i == 2:
                self.cues[i].append(((duration - 650) / duration, 16, HEADERS))
            t = onset + t0
            last = t + packet["last_heard_ms"]
            require(last <= final, "Слишком раннее действие")
            src = folder / f"spoken-{index}.wav"
            with wave.open(str(src), "rb") as voice:
                data = np.frombuffer(
                    voice.readframes(voice.getnframes()), "<i2"
                ).astype(np.float32)
            self.audio[i] = results["speech"][name], t + 256, last, final, data
        self.prepare(results, h)
        super().__init__(folder, external)
        self.sizes = [round(s * FPS) for s in self.durations]
        require(
            all(self.events[pos]["detail"]["stage"] == "armed" for pos in (9, 13, 19)),
            "Порядок сцен",
        )
        require(
            self.checked["frames"] == self.frames and self.checked["ocr"] == 2,
            "Другая траектория",
        )
        for i in self.audio:
            status = self.audio[i][0]
            require(
                status["source"].lower().replace(",", "").rstrip(".") == status["text"],
                "Есть оговорки в расшифровке",
            )

    def sound(self, path, target):
        from scipy.signal import resample_poly

        # Синтез комментария не перекрывает ни одной входной команды.
        scenes = [(i,) for i in self.narration]
        wav(path, target, self.lines, scenes, self.sizes)
        with wave.open(str(target), "rb") as src:
            track = np.frombuffer(src.readframes(src.getnframes()), "<i2").astype(
                np.float32
            )
        for i, (_, onset, _, _, raw) in self.audio.items():
            data = resample_poly(raw, 3, 2)
            start = sum(self.sizes[:i]) * RATE // FPS + round(onset * RATE / 1000)
            end = start + len(data)
            require(
                end <= sum(self.sizes[: i + 1]) * RATE // FPS
                and not track[start:end].any(),
                "Пересечение реплик",
            )
            track[start:end] = data * 27000 / max(np.abs(data).max(), 1.0)
        with wave.open(str(target), "wb") as dst:
            dst.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            dst.writeframes(track.round().astype("<i2").tobytes())

    def spoken(self, d, i, frac):
        record, onset, last, final, data = self.audio[i]
        now = frac * self.sizes[i] * 1000 / FPS
        title, note = self.scenes[i]
        accent = SAND if i == 1 else MINT
        if now < onset:
            status = "Ожидание фразы"
        elif now < onset + len(data) / 16:
            status = "Ши́ро слушает"
        elif now < last:
            status = "Распознавание"
        elif now < final:
            status = "Ответ готов"
        else:
            status = title
        write(d, 38, 130, status, 33, accent, True, 508)
        line_block(d, 39, 212, "«" + record["source"].rstrip(".") + "»", 490, 28, PALE)
        ms = 1000 * len(data) / 16000
        progress = max(0, min(1, (now - onset) / ms))
        wave_bins = np.max(
            np.abs(np.reshape(data[: len(data) // 96 * 96], (96, -1))), axis=1
        )
        for p, height in enumerate(wave_bins):
            x = 42 + p * 4.6
            length = max(2, 35 * height / wave_bins.max())
            d.line(
                (x, 376 - length, x, 376 + length),
                fill=accent if p < progress * 96 else "#44586c",
                width=3,
            )
        if now >= last:
            write(d, 40, 455, "Распознано дословно", 23, MINT)
            write(d, 40, 500, f"Ответ через {record['after_pcm_ms']} мс", 24, PALE)
            write(d, 40, 540, "после конца звука", 21, SOFT, False)
        else:
            write(d, 40, 476, "Входной звук · cl15", 25, LILAC)
        if now >= final:
            y = line_block(d, 40, 606, note, 496, 21, SOFT)
            require(y < 799, "Подпись слишком длинная")

    def render(self, i, frac):
        view = Image.new("RGB", (W, H), BASE)
        d = ImageDraw.Draw(view)
        ms = None
        if i == self.pair_index:
            self.documents(view)
        else:
            if i in self.audio:
                self.spoken(d, i, frac)
            else:
                title, body, number, foot = self.scenes[i]
                write(d, 40, 133, title, 35, PALE, True, 502)
                require(
                    line_block(d, 40, 215, body, 491, 25, PALE) < 492,
                    "Слишком длинное описание",
                )
                write(
                    d,
                    40,
                    506,
                    number,
                    30,
                    SAND if i == len(self.scenes) - 1 else MINT,
                    True,
                    503,
                )
                require(
                    line_block(d, 40, 570, foot, 492, 22, SOFT) < 801,
                    "Слишком длинная подпись",
                )
            cues = self.cues[i]
            j = max(p for p, z in enumerate(cues) if z[0] <= frac)
            start, at, crop = cues[j]
            end = cues[j + 1][0] if j + 1 < len(cues) else 1.0
            d.rounded_rectangle((520, 97, 1564, 783), 24, fill=PANEL)
            if at == -1:
                ms = self.events[self.browser]["ms"]
                place(
                    view,
                    self.folder / "browser.png",
                    (27, 35, 998, 510),
                    533,
                    103,
                    1018,
                    675,
                )
            else:
                event = self.events[at]
                ms = event["ms"]
                point = place(
                    view,
                    self.folder / event["detail"]["file"],
                    crop,
                    533,
                    109,
                    1018,
                    660,
                )
                if at in self.marks:
                    m = self.marks[at]
                    x, y = point(m["x"], m["y"])
                    require(520 <= x <= 1565 and 98 <= y <= 783, "Щелчок вне кадра")
                    pct = (frac - start) / (end - start)
                    if pct >= 0.57:
                        r = round(13 + 26 * (pct - 0.57))
                        d.ellipse((x - r, y - r, x + r, y + r), outline=SAND, width=4)
                        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=SAND)
        write(d, 38, 31, "SHIRO   /   СВЕРКА", 24, MINT)
        write(d, 376, 32, "Учебная запись   ·   Windows Server 2025", 22, PALE, False)
        d.text(
            (1557, 32),
            f"Кадр на {seconds(ms)}" if ms is not None else "Проверка файлов",
            font=font(23),
            fill=LILAC,
            anchor="rt",
        )
        d.line((40, 813, 1550, 813), fill="#344760", width=4)
        d.line(
            (40, 813, 40 + 1510 * (i + frac) / len(self.scenes), 813),
            fill=MINT,
            width=4,
        )
        note = (
            "Звучит тестовая команда cl15. Скорость входной речи и время ожидания ответа сохранены."
            if i in self.audio
            else "Кадры с паузами для чтения. Комментарий добавлен после прогона голосом cl15."
        )
        write(d, 40, 846, note, 21, SOFT, False, 1430)
        d.text(
            (1557, 846),
            f"{i + 1:02d}    /    {len(self.scenes):02d}",
            font=font(20),
            fill=PALE,
            anchor="rt",
        )
        return view


def main():
    from .office_outbox_movie import archive

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--external", type=Path, required=True)
    cli.add_argument("--voice", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--base", type=Path)
    args = cli.parse_args()
    play = Columns(args.folder, args.external)
    if args.base:
        narrative(args.voice, args.base)
    dest = args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    # До запуска кодировщика проверяем все кадры со щелчками.
    for scene, cues in enumerate(play.cues):
        for j, (start, at, _) in enumerate(cues):
            end = cues[j + 1][0] if j + 1 < len(cues) else 1.0
            play.render(scene, start + 0.8 * (end - start))
    for i, label, frac in [
        (1, "missing", 0.91),
        (2, "change", 0.86),
        (3, "heard", 0.91),
        (4, "selected", 0.465),
        (5, "edge", 0.93),
        (6, "attachments", 0.66),
        (7, "documents", 0.65),
        (9, "refused", 0.82),
    ]:
        picture = play.render(i, frac)
        with dest.with_name(f"{dest.name}-{label}.png").open("xb") as out:
            picture.save(out, "PNG")
    archive(play, args.voice, dest)
    save_video(
        play,
        args.voice,
        dest,
        audio=play.sound,
        sizes=play.sizes,
        render=Columns.render,
    )


if __name__ == "__main__":
    main()
