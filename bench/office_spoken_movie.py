"""Воспроизвести реальный учебный путь от PCM до файлов в изолированном окне."""

import argparse
import hashlib
import json
import wave
from functools import partial
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_request_movie import (
    ACTIONS,
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    RATE,
    VIOLET,
    WHITE,
    H,
    W,
    font,
    place,
    save_video,
    sec,
    wav,
    write,
)
from bench.office_request_stream import source
from bench.office_request_verify import episode
from bench.office_request_voice import commentary

LINES = (
    ("neutral", "План готов. Можно начинать?"),
    ("focused", "Нашла письмо. Проверю отправителя."),
    ("neutral", "Нужна другая копия. Проверю дату."),
    ("neutral", "Вот сводка по районам. Посмотрим на сумму."),
    ("focused", "Минуточку. Сумма не совпала. Исправляю."),
    ("calm", "Скачала письмо и открыла вложение."),
    ("neutral", "Для сверки оставлю только сумму."),
    ("focused", "До порога немного не хватило. Сохранила книгу и записку."),
)
# Время первой сцены определяется фактическим временем появления плана.
MINIMUM = (0, 4.3, 4.7, 5.2, 5.7, 5.2, 4.8, 5.7, 6.7)
TITLES = (
    "Приём команды",
    "План из шести пунктов",
    "Почта",
    "Загрузки и исправления",
    "Таблица и сводка",
    "Проверка суммы",
    "Письмо с вложением",
    "Отметки по снимку",
    "Готовые документы",
)


def command():
    ref = source(0)
    packet = (Path("bench/fixtures/office") / ref["wav"]).read_bytes()
    if hashlib.sha256(packet).hexdigest() != ref["sha256"]:
        raise ValueError("Другая фраза")
    return np.frombuffer(packet[44:], "<i2")


class Route:
    def __init__(self, path):
        self.path = path
        self.report = episode(path, True)
        if (
            self.report != json.loads((path / "verified.json").read_bytes())
            or self.report["mode"] != "stream"
        ):
            raise ValueError("Нужен проверенный прогон с аудиоблоками")
        self.audio = self.report["audio"]
        self.events = json.loads((path / "route.json").read_bytes())["events"]
        self.sound = json.loads((path / "voice.json").read_bytes())["events"]
        self.human = self.events[3]["detail"]
        self.web = self.events[4]["detail"]
        self.desktop = [e for e in self.events if e["kind"] == "adapter"]
        self.rows = [
            json.loads(s)
            for s in (path / "Кадры/actions.jsonl")
            .read_text(encoding="utf8")
            .splitlines()
        ]
        self.steps = self.web["steps_ms"] + [self.web["elapsed_ms"]]
        if len(self.rows) != len(self.steps) or [
            e["detail"]["action"] for e in self.desktop
        ] != [3, 4, 6, 0]:
            raise ValueError("Неполная последовательность")
        self.hit = next(
            i for i, r in enumerate(self.rows) if r.get("key") == "Control+a"
        )
        self.copy = (
            next(
                i for i, r in enumerate(self.rows) if r.get("text") == "Ирис" and i > 6
            )
            - 2
        )
        self.table = (
            next(
                i
                for i, r in enumerate(self.rows)
                if str(r.get("text", "")).startswith("Сводка по проекту")
            )
            - 8
        )
        self.browser = (
            "Edge" if self.report["edge"]["system"] == "Windows" else "Chromium"
        )
        self.system = "Windows Server 2025" if self.browser == "Edge" else "Linux"
        self.offset = self.audio["stream_start_ms"]
        self.total = self.audio["stream_to_finish_ms"]
        self.sizes = [round(q * FPS) for q in MINIMUM]
        self.sizes[0] = max(
            round(8.7 * FPS), int((self.audio["plan_ms"] + 390) * FPS / 1000)
        )
        self.ranges = {
            2: (0, self.copy),
            3: (self.copy, self.table),
            4: (self.table, self.hit),
            6: (self.hit + 2, len(self.steps)),
        }
        data = command()
        self.bars = np.array(
            [np.max(np.abs(v.astype(np.int32))) for v in np.array_split(data, 163)]
        )
        self.bars = (
            (76 * (self.bars / max(self.bars)) ** 0.56).round().clip(3).astype(int)
        )

    def draw_label(self, draw, i, ms):
        write(draw, 39, 37, "SHIRO    /    УЧЕБНАЯ ПОЧТА", 23, GREEN)
        write(draw, 487, 32, TITLES[i], 35)
        write(draw, 1188, 41, self.system + "   /   " + self.browser, 22, GREY)
        draw.line((40, 98, 1560, 98), fill=LINE, width=2)
        draw.line((40, 817, 1560, 817), fill=LINE, width=2)
        write(draw, 38, 842, sec(ms) + "     /     " + sec(self.total), 21, VIOLET)
        write(
            draw,
            435,
            842,
            "Звук в исходном темпе     •     Синтетическая фраза cl15     •     Без микрофона"
            if i == 0
            else "Монтаж по кадрам и журналу    •    Слева исходное время    •    Комментарий добавлен после теста",
            20,
            GREY,
            False,
        )

    def listener(self, canvas, pct):
        d = ImageDraw.Draw(canvas)
        ms = min(int(self.sizes[0] * pct * 1000 / FPS), self.audio["plan_ms"])
        self.draw_label(d, 0, ms)
        write(d, 62, 159, "Входящий звук", 33)
        write(d, 1145, 166, "16 кГц    /    32 мс на блок", 24, GREY)
        n = self.audio["pcm_duration_ms"]
        current = max(0, min(1, (ms - 256) / n))
        for j, h in enumerate(self.bars):
            x = 67 + j * 9
            ink = GREEN if j <= current * len(self.bars) else LINE
            d.rounded_rectangle((x, 318 - int(h), x + 5, 318 + int(h)), 3, fill=ink)
        d.rounded_rectangle((44, 448, 1555, 790), 22, fill="#161f30")
        final = []
        partials = {}
        changed = 0
        for item in self.sound:
            if item["ms"] > ms:
                break
            tag = item["event"]
            if tag == "heard":
                final.append(item["text"])
                partials.pop(item["id"], None)
            if tag == "partial":
                partials[item["id"]] = item["text"]
                changed += 1
        hyp = " ".join(final + list(partials.values())).strip()
        complete = ms >= self.audio["last_heard_ms"]
        title = "Расшифровка готова" if complete else "T-One  /  Промежуточный текст"
        write(d, 77, 490, title, 28, GREEN if complete else VIOLET)
        write(d, 1190, 496, "Обновлений    " + str(changed), 24, GREY)
        pieces = [""]
        for word in hyp.split():
            longer = (pieces[-1] + " " + word).strip()
            if d.textlength(longer, font=font(39, False)) > 1400:
                pieces.append(word)
            else:
                pieces[-1] = longer
        if len(pieces) > 3:
            raise ValueError("Длинная строка")
        if not hyp:
            pieces = ["Жду первые слова…"]
        for j, line in enumerate(pieces):
            write(d, 75, 565 + 58 * j, line, 39, WHITE if hyp else GREY, False)
        now = (
            "План готов"
            if ms >= self.audio["plan_ms"]
            else ("Составляю план" if complete else "Действия пока запрещены")
        )
        write(d, 77, 735, now, 24, GREY)

    def side(self, canvas, i, ms, title, lines, last, ink=GREEN):
        d = ImageDraw.Draw(canvas)
        self.draw_label(d, i, ms)
        write(d, 40, 154, f"ЭТАП    {i}   /   {len(TITLES) - 1}", 20, ink)
        write(d, 38, 209, title, 32, WHITE, True, 452)
        for j, s in enumerate(lines):
            write(d, 39, 300 + j * 42, s, 25, WHITE, False, 452)
        d.rounded_rectangle((40, 617, 437, 760), 18, fill="#151e2f")
        write(d, 63, 643, last[0], 30, ink, True, 420)
        write(d, 64, 705, last[1], 22, GREY, False, 425)

    def browser_frame(self, canvas, i, pct):
        start, end = self.ranges[i]
        j = min(end - 1, start + int(pct * (end - start)))
        move = self.rows[j]
        act = move["action"]
        what = {
            "click": "Щелчок мышью",
            "type": "Ввод текста",
            "scroll": "Прокрутка",
            "key": "Клавиши",
            "stop": "Проверка",
        }[act]
        when = (
            self.events[4]["ms"] - self.offset - self.web["elapsed_ms"] + self.steps[j]
        )
        items = {
            2: (
                "Найти «Ирис»",
                ("Ши́ро фильтрует письма", "по проекту и проверяет", "имя отправителя."),
            ),
            3: (
                "Восстановить CSV",
                (
                    "Одна копия не прошла",
                    "проверку. Ши́ро ищет",
                    "файл того же выпуска.",
                ),
            ),
            4: (
                "По районам",
                (
                    "Шесть районов.",
                    "Ши́ро объединяет CSV,",
                    "считает итог и заполняет",
                    "учебную форму.",
                ),
            ),
            6: (
                "Загрузить EML",
                (
                    "Письмо на странице",
                    "создаётся для проверки.",
                    "Это образец. Его никто",
                    "не отправляет.",
                ),
            ),
        }
        title, lines = items[i]
        self.side(
            canvas,
            i,
            when,
            title,
            lines,
            (
                what,
                f"Действие {min(j + 1, len(self.steps) - 1)} из {len(self.steps) - 1}",
            ),
        )
        point = (move["x"], move["y"]) if "x" in move else None
        place(
            canvas,
            475,
            124,
            self.path / "Кадры" / move["image"],
            (0, 0, 1280, 800),
            point,
            GREEN,
            (1070, 673),
        )

    def draw(self, i, pct):
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        if i == 0:
            self.listener(canvas, pct)
        elif i == 1:
            a = self.audio
            self.side(
                canvas,
                i,
                self.events[2]["ms"] - self.offset,
                "План ждёт ответа",
                (
                    "От конца звука до плана",
                    f"прошло {a['after_pcm_ms']} мс.",
                    "Тест нажимает кнопку",
                    "подтверждения один раз.",
                    "Потом только наблюдает.",
                ),
                (f"{a['after_last_heard_ms']} мс", "после расшифровки"),
                PEACH,
            )
            point = (self.human["x"], self.human["y"]) if pct > 0.69 else None
            place(
                canvas,
                466,
                115,
                self.path / "02-plan.png",
                (199, 10, 1117, 539),
                point,
                PEACH,
                area=(1090, 688),
            )
        elif i in self.ranges:
            self.browser_frame(canvas, i, pct)
        elif i == 5:
            k = self.hit + int(pct >= 0.3) + int(pct >= 0.62)
            ms = (
                self.events[4]["ms"]
                - self.offset
                - self.web["elapsed_ms"]
                + self.steps[k]
            )
            self.side(
                canvas,
                i,
                ms,
                "Лишний рубль",
                (
                    "Стенд добавил рубль.",
                    "Ши́ро заметила ошибку",
                    "и заново ввела сумму.",
                ),
                (
                    "Ctrl + A" if k == self.hit else "695 785 ₽",
                    "Выделить всю сумму" if k == self.hit else "Повторный ввод",
                ),
                PEACH,
            )
            for j, tag in enumerate(("С ошибкой", "После исправления")):
                write(d, 489, 155 + j * 327, tag, 27, PEACH if j == 0 else GREEN)
                if j == 0 or pct >= 0.62:
                    idx = self.hit + j * 2
                    place(
                        canvas,
                        484,
                        206 + j * 327,
                        self.path / "Кадры" / self.rows[idx]["image"],
                        (232, 477, 534, 576),
                        area=(702, 225),
                    )
                    write(d, 1230, 287 + j * 327, ("695 786", "695 785")[j], 48, WHITE)
        elif i == 7:
            idx = min(2, int(pct * 3))
            ev = self.desktop[idx]
            rec = ev["detail"]
            self.side(
                canvas,
                i,
                ev["ms"] - self.offset,
                "Только сумма",
                (
                    "Сняты отметки заказов",
                    "и объёма. Точки выбраны",
                    "по изображению клиента.",
                ),
                (f"Шаг {idx + 1} из 3", ACTIONS[rec["action"]]),
            )
            place(
                canvas,
                472,
                120,
                self.path / f"input-{idx + 1:02}.png",
                (0, 0, 1120, 685),
                rec["point"],
                GREEN,
                (1076, 680),
            )
        else:
            self.side(
                canvas,
                i,
                self.total,
                "Ниже порога",
                (
                    "695 785 < 700 000 ₽.",
                    "Условие не выполнено.",
                    "Дополнительное письмо",
                    "не создаётся.",
                ),
                ("XLSX и DOCX", "Содержимое проверено"),
            )
            place(
                canvas,
                468,
                143,
                self.path / self.events[-2]["detail"]["file"],
                (206, 67, 1116, 339),
                area=(1090, 400),
            )
            write(
                d,
                488,
                578,
                f"{len(self.steps) - 1} действий в браузере    /    3 в клиенте",
                29,
                GREEN,
            )
            write(
                d, 489, 651, "Проверены сумма, группировка и записка.", 28, WHITE, False
            )
            write(
                d,
                489,
                714,
                "Все данные вымышлены. Внешних отправок нет.",
                24,
                GREY,
                False,
            )
        d.rectangle(
            (
                0,
                H - 8,
                int(W * (sum(self.sizes[:i]) + pct * self.sizes[i]) / sum(self.sizes)),
                H,
            ),
            fill=GREEN,
        )
        return canvas


def audio(folder, dest, *, route):
    from scipy.signal import resample_poly

    scenes = [(None,)] + [(i,) for i in range(len(LINES))]
    wav(folder, dest, lines=LINES, scenes=scenes, sizes=route.sizes)
    with wave.open(str(dest), "rb") as sound:
        track = np.frombuffer(sound.readframes(sound.getnframes()), "<i2").copy()
    # Подать исходную запись один раз с фактическими 256 мс стартовой тишины.
    recorded = command()
    converted = (
        resample_poly(recorded.astype(np.float32), 3, 2)
        .round()
        .clip(-32768, 32767)
        .astype("<i2")
    )
    pre = RATE * 256 // 1000
    if pre + len(converted) > route.sizes[0] * RATE // FPS:
        raise ValueError("Сигнал длиннее первой сцены")
    track[pre : pre + len(converted)] = converted
    with wave.open(str(dest), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(track.tobytes())


def export(route, name):
    with ZipFile(name.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "Прочти.txt",
            (
                "Голосовой тест Широ. Материалы созданы для закрытого стенда.\r\n"
                "Звук — синтетическое задание, переданное без микрофона в штатный аудиопроцесс.\r\n"
                "После подтверждения в интерфейсе Широ выполнила упражнение сама.\r\n"
                "Входная таблица загружена из учебного письма. Сумма меньше заданного порога,\r\n"
                "поэтому после сверки созданы книга и записка без нового черновика.\r\n"
                "Файлы открываются локально. Ни одного сообщения не было отправлено.\r\n"
            ).encode("utf-8-sig"),
        )
        z.write("bench/fixtures/office/task-01.wav", "Задание.wav")
        for f in (
            "02-plan.png",
            "voice.json",
            "verified.json",
            route.events[-2]["detail"]["file"],
        ):
            z.write(route.path / f, "Ход работы/" + f)
        z.write(route.path / "Таблица.xlsx", "Исходное вложение.xlsx")
        for f in ("Новая книга.xlsx", "Сводка по сверке.docx"):
            z.write(route.path / "result" / f, "Результат/" + f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voice", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--preview", action="store_true")
    opt = parser.parse_args()
    route = Route(opt.folder)
    if opt.preview:
        story = Image.new("RGB", (3 * 475, 3 * 267))
        for i, n in enumerate(route.sizes):
            ticks = range(*route.ranges[i]) if i in route.ranges else range(4)
            for k in range(len(ticks)):
                route.draw(i, (k + 0.66) / len(ticks))
            frame = route.draw(i, 0.84).resize((475, 267))
            story.paste(frame, (i % 3 * 475, i // 3 * 267))
        story.save(opt.output.with_suffix(".png"))
        return
    if not opt.voice:
        parser.error("Для экспорта нужна локальная озвучка")
    if not opt.voice.exists():
        if not opt.base:
            parser.error("Укажи путь к протестированным графам cl15")
        commentary(opt.voice, opt.base, 1861, LINES)
    manifest = json.loads((opt.voice / "manifest.json").read_bytes())
    if (
        manifest["model"]
        != "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
    ):
        raise ValueError("Нужен голос cl15")
    for i, p, stem in (
        (1, 0.79, "plan"),
        (5, 0.80, "correction"),
        (7, 0.27, "selection"),
        (8, 0.95, "result"),
    ):
        route.draw(i, p).save(
            opt.output.with_name(opt.output.name + "-" + stem + ".png")
        )
    save_video(
        route,
        opt.voice,
        opt.output,
        audio=partial(audio, route=route),
        sizes=route.sizes,
        render=Route.draw,
    )
    export(route, opt.output)


if __name__ == "__main__":
    main()
