"""Повтор по кадрам Win32 и тактам входного и выходного PCM. Только тест с отказом."""

from __future__ import annotations

import argparse
import io
import json
import wave
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import resample_poly

from bench.office_clarify_movie import line_block
from bench.office_request_movie import (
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
    save_video,
    sec,
    write,
)

from . import feedback, grid_prompt
from .grid_client import BOOK, GROUP, LEAF, RESULT, bundle, require

HOLD = {
    "suggested": 2050,
    "repeated": 1400,
    "difference": 1800,
    "unrelated": 1800,
    "blocked": 1850,
    "income": 960,
    "matched": 2800,
}
CASES = {
    "start": (
        "Выгрузка из Edge",
        "Учебная страница отдала CSV. Ши́ро получает локальную копию. Приложение работает в окне 892 × 832.",
    ),
    "request": (
        "Выбор в таблице",
        "Тест задаёт запрос. Ши́ро ищет нужный столбец на снимке окна. Любая запись требует подтверждения.",
    ),
    "selected": (
        "Новая книга",
        "Тест подтверждает запись. Ши́ро создаёт XLSX в отдельной папке и проверяет итоги. Исходник остаётся на месте.",
    ),
    "choice": (
        "Проверка по снимку",
        "В книге выбран доход. Для сверки нужна подпись столбца и номер строки. Подготовлен синтетический запрос cl15.",
    ),
    "armed": (
        "Диктовка",
        "Входной звук идёт блоками по 32 мс через распознаватель T-One. В записи говорится «заявка».",
    ),
    "suggested": (
        "«звявка» или «заявка»?",
        "Ши́ро предлагает исправить одно слово. Тест отклоняет предложение. Поля ещё не изменены.",
    ),
    "cancelled": (
        "Отмена принята",
        "Номера в форме нет. Тест заново включает диктовку.",
    ),
    "second": (
        "Тот же звук ещё раз",
        "В распознаватель поступают те же байты. Повтор нужен, чтобы продолжить проверку после отказа.",
    ),
    "repeated": (
        "«Заявка» без ошибки",
        "Во второй раз слово распознано верно. Тест подтверждает заполнение номера и заголовка.",
    ),
    "lookup": (
        "Заявка 003170",
        "Ведущие нули сохранены. На снимке Ши́ро будет искать долг. В книге по-прежнему выбран доход.",
    ),
    "difference": (
        "Лишняя копейка",
        "В книге 750,50 ₽. На снимке на копейку больше. Заголовок тоже расходится. Подготовка письма заблокирована.",
    ),
    "unrelated": (
        "Суммы теперь равны",
        "По 750,50 ₽ в двух соседних ячейках. Ши́ро читает долг. В книге доход, поэтому сверка не пройдена.",
    ),
    "blocked": (
        "Черновик заблокирован",
        "Тест пробует подготовить письмо. Ши́ро сохраняет запрет до повторной сверки нужного столбца.",
    ),
    "again": (
        "Смена столбца",
        "Тест вручную меняет «Долг» на «Доход» и передаёт тот же снимок ещё раз.",
    ),
    "matched": (
        "Найдена нужная ячейка",
        "Ши́ро перешла к сумме правее. Теперь совпадают номер, столбец, валюта и число. Письмо не создавалось.",
    ),
}


@lru_cache(4)
def frame(path):
    with Image.open(path) as raw:
        return raw.convert("RGB")


def text(path):
    return json.loads(bundle.read(path))


class Recording:
    def __init__(self, root, browser, seed):
        self.root = root
        self.browser = browser
        check = grid_prompt.verify(root, seed, browser=browser)
        self.check = check
        require(
            check == text(root / "verified.json")
            and check["transport"].startswith("Win32")
            and [x["corrected"] for x in check["replays"]] == [True, False],
            "Нужен проверенный опыт Win32 с отказом и повтором",
        )
        self.route = text(root / "route.json")["events"]
        self.stills, self.clicks, self.commands, self.holds = [], [], [], []
        self.cues = []
        source = np.frombuffer(bundle.read(root / grid_prompt.WAV)[44:], "<i2")
        sound = (
            np.rint(resample_poly(source.astype(np.float32), 3, 2))
            .clip(-32768, 32767)
            .astype("<i2")
        )
        for i, name in enumerate(("declined", "accepted")):
            meta = text(root / (name + ".json"))
            t = (
                meta["stream_start_ms"]
                + meta["block_size"] * meta["prefix_blocks"] / 16
            )
            self.cues.append(
                (t, sound, "Запрос " + str(i + 1) + "   ·   тестовый синтез cl15")
            )
            self.commands.append(meta)
        case, turn = "start", 0
        for item in self.route:
            t, d = item["ms"], item["detail"]
            if item["kind"] == "driver":
                self.clicks.append((t, d))
            elif item["kind"] == "frame":
                stage = d["stage"]
                if stage == "armed":
                    turn += 1
                if stage in CASES:
                    case = "second" if turn == 2 and stage == "armed" else stage
                self.stills.append((t, case, root / d["file"]))
                if stage in HOLD:
                    end = next(
                        (
                            x["ms"]
                            for x in self.route
                            if x["ms"] > t and x["kind"] in ("driver", "provide")
                        ),
                        check["ms"] + 20,
                    )
                    end = max(
                        end - 1,
                        *(
                            z["detail"]["start_ms"]
                            + z["detail"]["callback_ms"]
                            + z["detail"]["rendered"] / 24
                            + 1
                            for z in self.route
                            if z["kind"] == "spoken" and z["detail"]["stage"] == stage
                        ),
                        0,
                    )
                    self.holds.append((end, HOLD[stage], stage))
            elif item["kind"] == "spoken":
                part = np.frombuffer(
                    bundle.read(root / "voice" / (d["stage"] + ".pcm")), "<i2"
                )
                self.cues.append(
                    (d["start_ms"] + d["callback_ms"], part, "Ши́ро   ·   " + d["text"])
                )
        self.cues.sort(key=lambda x: x[0])
        for t, samples, _ in self.cues:
            require(
                not any(t <= p < t + len(samples) / 24 for p, _, _ in self.holds),
                "Монтажная пауза обрезала звук",
            )
        require(len(self.holds) == len(HOLD), "Не все остановки")
        self.length = round(
            (self.holds[-1][0] + sum(d for _, d, _ in self.holds)) * FPS / 1000
        )

    def to_show(self, ms):
        return ms + sum(d for p, d, _ in self.holds if p < ms)

    def to_clock(self, at):
        for p, d, _ in self.holds:
            if at <= p:
                break
            if at < p + d:
                return p, True
            at -= d
        return at, False

    def soundtrack(self, dest):
        track = np.zeros(self.length * RATE // FPS, "<i2")
        stop = 0
        for t, part, _ in self.cues:
            start = round(self.to_show(t) * RATE / 1000)
            require(
                start >= stop and start + len(part) <= len(track), "Наложение реплик"
            )
            stop = start + len(part)
            track[start:stop] = part
        feedback.pack(track, dest)

    def table(self, canvas, draw, case):
        source = "changed.png" if case == "difference" else "matched.png"
        index = 0 if case == "difference" else 2 if case == "matched" else 1
        x, y = 963, 360
        crop = (44, 107, 798, 359)
        factor = 579 / (crop[2] - crop[0])
        sample = frame(self.root / source).crop(crop)
        small = sample.resize(
            (579, round(sample.height * factor)), Image.Resampling.LANCZOS
        )
        canvas.paste(small, (x, y))
        a, b, c, d = self.check["positions"][index]
        left = round(x + (a - crop[0]) * factor) - 7
        right = round(x + (c - crop[0]) * factor) + 6
        top = round(y + (b - crop[1]) * factor) - 6
        bottom = round(y + (d - crop[1]) * factor) + 5
        tint = "#087354" if index == 2 else "#c55416"
        draw.rounded_rectangle(
            (left, top, right, bottom), radius=5, outline=tint, width=3
        )
        draw.line((x + 25, bottom, x + 95, bottom), fill=tint, width=3)
        draw.line((left, y + 39, right, y + 39), fill=tint, width=3)
        write(
            draw,
            x,
            581,
            "Снимок   ·   " + ("Доход" if index == 2 else "Долг"),
            23,
            GREEN if index == 2 else PEACH,
        )
        write(draw, x + 442, 581, "750,51 ₽" if index == 0 else "750,50 ₽", 24, WHITE)
        write(draw, x, 625, "Книга       ·   Доход", 23, VIOLET)
        write(draw, x + 442, 625, "750,50 ₽", 24, WHITE)

    def highlight(self, canvas, draw, case, still, ms):
        x = 963
        if case in ("difference", "unrelated", "blocked", "again", "matched"):
            self.table(canvas, draw, case)
            return
        if case in ("suggested", "repeated", "lookup", "cancelled"):
            snippet = frame(still).crop((216, 257, 868, 426))
            canvas.paste(
                snippet.resize((590, 153), Image.Resampling.LANCZOS), (956, 367)
            )
            draw.rounded_rectangle(
                (955, 365, 1547, 521), radius=6, outline=LINE, width=2
            )
        if case in ("suggested", "repeated"):
            take = int(case == "repeated")
            replay = self.check["replays"][take]
            phrase = "заявка" if take else "звявка"
            write(
                draw,
                x,
                558,
                f"В расшифровке   «{phrase}»",
                26,
                GREEN if take else PEACH,
            )
            write(draw, x, 615, "От конца записи до плана", 21, GREY, False)
            write(draw, x + 435, 615, str(replay["after_pcm_ms"]) + " мс", 21)
        elif case in ("armed", "second"):
            take = int(case == "second")
            start = self.commands[take]["stream_start_ms"] + 256
            if ms > start:
                draw.rounded_rectangle((953, 368, 1545, 541), radius=22, fill="#1e2944")
                write(draw, x + 16, 394, "Входной запрос", 19, VIOLET)
                write(draw, x + 16, 441, "«Заявка 003170,", 28)
                write(draw, x + 16, 488, "столбец Долг»", 28)
                write(draw, x, 588, "Один и тот же WAV  ·  16 кГц", 22, GREY)
                write(draw, x, 630, "1 канал  ·  3,627 с  ·  без микрофона", 22, GREY)
        elif case in ("start", "request", "selected", "choice"):
            for i, (name, desc) in enumerate(
                (
                    ("01", "CSV из локального Edge"),
                    ("02", "Контрольная книга XLSX"),
                    ("03", "Диктовка номера и поля"),
                    ("04", "Сверка с изображением"),
                )
            ):
                tone = (
                    GREEN if i <= int(case != "start") + int(case == "choice") else GREY
                )
                top = 363 + 75 * i
                draw.rounded_rectangle(
                    (958, top, 1015, top + 51), radius=15, fill="#1b2a40"
                )
                write(draw, 972, top + 17, name, 19, tone)
                write(draw, 1042, top + 12, desc, 23, WHITE if tone == GREEN else GREY)
        else:
            write(draw, x, 578, "В книгу ничего не внесено", 22, PEACH)
            write(draw, x, 625, "Изображение не сохраняется", 22, GREY)

    def draw(self, at):
        ms, paused = self.to_clock(at)
        ms = min(ms, self.check["ms"])
        current = [x for x in self.stills if x[0] <= ms]
        _, case, still = current[-1] if current else self.stills[0]
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        if current:
            canvas.paste(frame(still), (18, 34))
            d.rounded_rectangle((16, 32, 911, 867), radius=7, outline=LINE, width=2)
        else:
            write(d, 145, 372, "Две суммы по 750,50 ₽", 48, WHITE)
            write(d, 150, 464, "Как выбрать правильный столбец?", 31, GREEN)
        clicks = [(t, z) for t, z in self.clicks if t <= ms]
        if current and clicks:
            t, z = clicks[-1]
            if t >= current[-1][0] and t <= ms < t + 230 and not paused:
                x = 18 + round(z["x"])
                y = 34 + round(z["y"])
                d.ellipse((x - 20, y - 20, x + 20, y + 20), outline=PEACH, width=4)
                d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=PEACH)
        color = (
            PEACH
            if case in ("suggested", "difference", "unrelated", "blocked")
            else GREEN
        )
        d.rounded_rectangle(
            (933, 32, 1579, 868), radius=21, fill="#141f32", outline=LINE, width=2
        )
        write(d, 963, 65, "ШИ́РО    /    СВЕРКА", 19, color)
        write(d, 1350, 65, "Windows Server 2025", 18, GREY)
        headline, desc = CASES[case]
        write(d, 961, 125, headline, 35, WHITE)
        h = line_block(d, 963, 193, desc, 1549, size=23, color="#d6e0f4")
        require(h < 365, "Длинная подпись")
        self.highlight(canvas, d, case, still, ms)
        d.line((962, 682, 1546, 682), fill=LINE, width=2)
        playing = next(
            (
                caption
                for t, sound, caption in self.cues
                if self.to_show(t) <= at < self.to_show(t) + len(sound) / 24
            ),
            None,
        )
        caption = playing or (
            "Пауза на кадре" if paused else "Кадры и время исходного прогона"
        )
        write(d, 963, 711, caption, 21, VIOLET if playing else GREY)
        write(d, 963, 760, sec(ms) + "   /   " + sec(self.check["ms"]), 22, WHITE)
        write(d, 1282, 760, f"Нажатия теста   {len(clicks)} / 14", 20, GREY)
        d.rounded_rectangle((963, 800, 1546, 807), radius=3, fill=LINE)
        d.rounded_rectangle(
            (963, 800, 964 + 582 * ms / self.check["ms"], 807), radius=3, fill=color
        )
        write(
            d,
            963,
            827,
            "Учебные данные    ·    Покадровый повтор с паузами",
            18,
            GREY,
            False,
        )
        return canvas

    def render(self, prefix, dry=False):
        for t, _, _ in self.stills:
            self.draw(self.to_show(t))
        for p, d, key in self.holds:
            still = self.draw(self.to_show(p) + d // 2)
            with prefix.with_name(prefix.name + "-" + key + ".png").open("xb") as f:
                still.save(f, format="PNG")
        if dry:
            return
        save_video(
            self,
            None,
            prefix,
            sizes=[self.length],
            audio=lambda _, dest: self.soundtrack(dest),
            render=lambda _, i, x: self.draw(x * self.length * 1000 / FPS),
        )
        with ZipFile(prefix.with_suffix(".zip"), "x", ZIP_DEFLATED) as z:
            z.writestr(
                "Описание.txt",
                "Учебная сверка Ши́ро в Windows. Программа создала книгу из вымышленного CSV. Исправление распознанного слова предложено и отклонено. Повтор синтетического запроса подтверждён кнопкой. После двух остановок сценарий меняет столбец и повторяет сверку. Письмо не создавалось. Звук запроса синтезирован на Windows, вывод записан из проигрывателя приложения. Подтверждения и ручные исправления вводит тестовый сценарий. В видео добавлены паузы для чтения.\n",
            )
            for name in [
                GROUP + "/" + LEAF,
                GROUP + "/" + RESULT + "/" + BOOK,
                "verified.json",
                "route.json",
                "declined.json",
                "accepted.json",
                "prompt.json",
                grid_prompt.WAV,
                "matched.png",
                "changed.png",
            ]:
                z.writestr(name, bundle.read(self.root / name))
            for _, _, path in self.stills:
                z.writestr("Кадры/" + path.name, bundle.read(path, 2 << 20))
            for key in grid_prompt.PHRASES:
                wav = np.frombuffer(
                    bundle.read(self.root / "voice" / (key + ".pcm")), "<i2"
                )
                data = io.BytesIO()
                with wave.open(data, "wb") as file:
                    file.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    file.writeframes(wav.tobytes())
                z.writestr("Реплики/" + key + ".wav", data.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("browser", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    Recording(args.root, args.browser, args.seed).render(args.prefix, args.dry)
