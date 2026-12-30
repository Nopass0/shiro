"""Повтор закрытого сценария по проверенным пикселям, кликам и потоку PCM из Windows."""

from __future__ import annotations

import argparse
import io
import json
import math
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

from . import feedback, invoice_client
from .invoice_client import (
    BOOK,
    DRAFT,
    GROUP,
    INBOX,
    RESULT,
    bill,
    digest,
    read,
    require,
)

STAGES = {
    "start": (
        "Файлы остаются локально",
        "Тест собрал одно письмо из скачанного CSV и учебной картинки со скидкой. В папке есть два похожих имени.",
    ),
    "listing": (
        "Что в папке",
        "Запускается распознавание речи. Ни микрофон, ни почтовая программа для теста не открывались.",
    ),
    "armed": (
        "Письмо «Восток»",
        "Вход — подготовленная реплика cl15. Клиент получает звук порциями и строит предложение, не читая таблицу до нажатия.",
    ),
    "voice": (
        "План нужно подтвердить",
        "Ши́ро предлагает файл и поле «Доход». Команда из текста внутри письма не исполняется.",
    ),
    "scan": (
        "Выбор по изображению",
        "В кадре есть несколько денежных полей. Клик по нужной строке проверяется повторным чтением флажка.",
    ),
    "decision": (
        "Только доход",
        "В CSV указан итог 750,00 ₽. По строкам получается 750,50 ₽. Клиент предлагает исправить копию.",
    ),
    "book": (
        "Новая книга",
        "В XLSX сохранены данные и лист сверки. PNG есть в исходном письме. Для чтения нужно отдельное разрешение.",
    ),
    "choice": (
        "Чтение вложения",
        "Сеть видит изображение и подпись «Итого». Контрольное число из книги ей не передаётся.",
    ),
    "difference": (
        "Разница в копейку",
        "Итог на изображении выше на одну копейку. До ручного выбора или подтверждения письмо заблокировано.",
    ),
    "withheld": (
        "Проверка не завершена",
        "Книга уже записана. В целевой папке один файл, черновика пока нет.",
    ),
    "blocked": (
        "Кнопка не сработала",
        "Тест нажал «Подготовить письмо» после расхождения. Черновик не открылся.",
    ),
    "again": (
        "Где сумма к оплате",
        "Можно ввести подпись или выбрать фрагмент. Тест открывает список строк.",
    ),
    "rows": (
        "Выбор строки",
        "Распознанные подписи рядом с исходными пикселями. Тест выбирает «К оплате». Число в запрос не подставляется.",
    ),
    "edited": (
        "Нужно перечитать",
        "После щелчка изменилась только подпись. Ши́ро снова проверяет оригинал и фрагмент суммы.",
    ),
    "matched": (
        "Сумма совпала",
        "750,51 ₽ минус скидка 0,01 ₽. В строке «К оплате» и в новой книге ровно 750,50 ₽.",
    ),
    "back": (
        "Сверка пройдена",
        "Сводку можно посмотреть до записи. Ни имя исходника, ни PNG не добавляются в черновик.",
    ),
    "letter": (
        "Только расхождения",
        "В черновике разница с исходной таблицей, 0,50 ₽. Получателей нет. В приложенной книге один лист.",
    ),
    "saved": (
        "Черновик на диске",
        "Черновик EML сохранён рядом с XLSX. Адресаты отсутствуют. Отправки нет.",
    ),
    "archived": (
        "Отмена с сохранением",
        "Тест подтвердил перенос результата в соседнюю папку. Исходное письмо осталось на месте.",
    ),
    "restored": (
        "Восстановление",
        "Два файла вернулись. Их контрольные суммы совпали с исходом перед отменой. Начальное письмо не изменилось.",
    ),
}
EDGE = [
    (
        "Выгрузка из Edge",
        "Собственный учебный сайт. Ши́ро видит кадр и ищет колонку «Итого» для заявки 003291.",
    ),
    (
        "Ошибка в карточке",
        "Вместо 750,50 ₽ в карточке 750,51 ₽. Ши́ро возвращается в таблицу без выгрузки.",
    ),
    (
        "Столбцы переместились",
        "После возврата поле уже в другом месте. Новое чтение заменяет запомненную точку.",
    ),
    (
        "Проверка перед CSV",
        "В карточке 750,50 ₽. Ши́ро нажимает на выгрузку. Полученный CSV проверяется побайтово.",
    ),
]
HOLD = {
    "decision": 1000,
    "difference": 1500,
    "blocked": 1200,
    "rows": 2100,
    "edited": 580,
    "matched": 1300,
    "letter": 1400,
    "archived": 750,
    "restored": 1600,
}
CALL = "review-04.wav"


@lru_cache(maxsize=4)
def pic(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def data(path):
    return json.loads(read(path))


def draw_click(d, x, y, ink):
    d.ellipse((x - 19, y - 19, x + 19, y + 19), outline="#121c2c", width=7)
    d.ellipse((x - 18, y - 18, x + 18, y + 18), outline=ink, width=4)
    d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=ink)


class Replay:
    def __init__(self, folder, seed, *, draft=False):
        self.root = folder
        self.edge = folder.parent / "office-grid" / "browser" / "00"
        self.route = data(folder / "route.json")["events"]
        self.check = invoice_client.verify(folder, seed)
        require(
            self.check == data(folder / "verified.json"),
            "Результаты отличаются от Windows",
        )
        from .invoice_pixels import audit

        self.pixels = audit(folder, self.route)
        self.stats = self.check["session"]
        self.native = self.stats["transport"].startswith("Win32")
        require(self.native or draft, "Нужны результаты Windows")
        self.info = data(self.edge / "browser.json")
        steps = self.info["steps"]
        require(
            self.info["clicked"] == ["open", "back", "open", "export"]
            and self.info["visible"]
            and self.info["browser"].startswith("Edg/")
            and len(steps) == 4
            and [s["proposal"]["cents"] for s in steps] == [75050, 75051, 75050, 75050],
            "Другой сеанс Edge",
        )
        for i, step in enumerate(steps):
            require(
                step["frame"] == f"edge-{i:02}.png"
                and digest(read(self.edge / step["frame"])) == step["sha256"]
                and step["click_ms"] is not None,
                "Нет подтверждённого кадра",
            )
        self.screens = []
        self.taps = []
        self.audio = []
        self.stops = []
        self.incoming = Path("bench/fixtures/office") / CALL
        incoming = read(self.incoming)
        meta = data(folder / "heard.json")
        require(
            digest(incoming) == meta["sha256"] and meta["no_device"], "Другая запись"
        )
        wave_in = np.frombuffer(incoming[44:], "<i2")
        self.start = meta["stream_start_ms"]
        self.audio.append(
            (
                self.start + meta["block_size"] * meta["prefix_blocks"] / 16,
                np.clip(
                    np.rint(resample_poly(wave_in.astype(np.float32), 3, 2)),
                    -32768,
                    32767,
                ).astype("<i2"),
                "Запрос   ·   учебный синтез cl15",
            )
        )
        self.partial = [
            (self.start + e["ms"], e["text"]) for e in meta["events"] if e["text"]
        ]
        key = "start"
        for event in self.route:
            t = event["ms"]
            entry = event["detail"]
            if event["kind"] == "frame":
                if entry["stage"] in STAGES:
                    key = entry["stage"]
                self.screens.append((t, key, self.root / entry["file"]))
            elif event["kind"] == "driver":
                self.taps.append((t, entry))
            elif event["kind"] == "spoken":
                block = read(folder / "voice" / (entry["stage"] + ".pcm"), 768000)
                self.audio.append(
                    (
                        entry["start_ms"] + entry["callback_ms"],
                        np.frombuffer(block, "<i2"),
                        "Ши́ро   ·   " + entry["text"],
                    )
                )
        self.audio.sort(key=lambda e: e[0])
        for i, (t, key, path) in enumerate(self.screens):
            if key not in HOLD or any(a == key for _, _, a in self.stops):
                continue
            end = (
                self.screens[i + 1][0] - 1
                if i + 1 < len(self.screens)
                else self.stats["ms"]
            )
            at = min(end, t + 230)
            for first, clip, _ in self.audio:
                last = first + len(clip) / 24
                if first <= at < last:
                    at = first - 1 if t < first else last + 1
            require(t <= at <= end, "Недостаточно кадров до или после реплики")
            self.stops.append((at, HOLD[key], key))
        require(len(self.stops) == len(HOLD), "Пропущены события")
        self.intro = len(EDGE) * 2250
        self.length = math.ceil(
            (self.intro + self.stats["ms"] + sum(v for _, v, _ in self.stops))
            * FPS
            / 1000
        )
        self.bill = Image.open(io.BytesIO(bill())).convert("RGB")

    def show_time(self, t):
        return self.intro + t + sum(v for k, v, _ in self.stops if k < t)

    def real_time(self, t):
        t -= self.intro
        for k, v, _ in self.stops:
            if t <= k:
                break
            if t < k + v:
                return k, True
            t -= v
        return min(t, self.stats["ms"]), False

    def sound(self, _, out):
        track = np.zeros(self.length * RATE // FPS, "<i2")
        stop = 0
        for at, x, _ in self.audio:
            i = round(self.show_time(at) * 24)
            require(i >= stop and i + len(x) <= len(track), "Перекрытие дорожек")
            track[i : i + len(x)] = x
            stop = i + len(x)
        feedback.pack(track, out)

    def browser(self, dest, d, t):
        i = int(t // 2250)
        step = self.info["steps"][i]
        canvas = pic(self.edge / step["frame"])
        require(list(canvas.size) == self.info["size"], "Размер окна Edge")
        ratio = min(935 / canvas.width, 787 / canvas.height)
        w, h = round(canvas.width * ratio), round(canvas.height * ratio)
        y = (H - h) // 2
        dest.paste(canvas.resize((w, h), Image.Resampling.LANCZOS), (28, y))
        ink = PEACH if i == 1 else GREEN
        write(d, 28, 42, "УЧЕБНЫЙ САЙТ    /    EDGE", 20, GREY)
        write(d, 738, 42, "Кадр " + str(i + 1) + "   /   4", 20, VIOLET)
        write(
            d,
            28,
            820,
            "Ши́ро управляет мышью   ·   увеличенное время показа кадров",
            22,
            WHITE,
        )
        left, top, right, bottom = step["proposal"]["bounds"]
        d.rounded_rectangle(
            (
                23 + left * ratio,
                y + top * ratio - 4,
                33 + right * ratio,
                y + bottom * ratio + 4,
            ),
            outline="#108470" if i != 1 else "#df6b25",
            width=3,
            radius=5,
        )
        if t % 2250 > 600:
            px, py = step["proposal"]["point"]
            draw_click(d, 28 + px * ratio, y + py * ratio, ink)
        x = 1021
        d.rounded_rectangle(
            (994, 32, 1576, 865), radius=18, fill="#141f32", outline=LINE, width=1
        )
        write(d, x, 70, "ШИ́РО    /    СЧЁТ И ПИСЬМО", 20, ink)
        title, desc = EDGE[i]
        line_block(d, x, 134, title, 1554, 32, WHITE, True)
        end = line_block(d, x, 250, desc, 1554, 23, "#dee7f8")
        require(end < 435, "Заголовок Edge")
        detail = canvas.crop(
            (round(left) - 9, round(top) - 9, round(right) + 9, round(bottom) + 9)
        )
        ratio = min(455 / detail.width, 133 / detail.height)
        large = detail.resize(
            (round(detail.width * ratio), round(detail.height * ratio)),
            Image.Resampling.LANCZOS,
        )
        write(d, x, 473, "Фрагмент исходного кадра", 20, GREY)
        dest.paste(large, (x, 519))
        write(d, x, 715, f"Обработка   {step['vision_ms']:.0f} мс", 25, ink)
        write(d, x, 773, "Щелчок в Edge    + " + sec(step["click_ms"]), 21, WHITE)
        write(d, x, 820, "Вымышленный реестр   ·   локально", 18, GREY)

    def details(self, canvas, d, stage, ms):
        x = 961
        if stage in (
            "difference",
            "withheld",
            "blocked",
            "again",
            "rows",
            "edited",
            "matched",
            "choice",
            "back",
        ):
            raw = self.bill.crop((94, 335, 949, 570))
            ratio = 574 / raw.width
            overlay = raw.resize(
                (574, round(raw.height * ratio)), Image.Resampling.LANCZOS
            )
            canvas.paste(overlay, (x, 420))
            write(d, x, 370, "Фрагмент вложения из того же письма", 20, GREY)
            selected = stage in ("edited", "matched", "back")
            top = 420 + round((500 if selected else 351) * ratio - 335 * ratio)
            d.rounded_rectangle(
                (x + 6, top - 3, x + 566, top + 27),
                radius=6,
                width=3,
                outline="#15755a" if selected else "#cc552a",
            )
            write(d, x, 616, "Скидка   0,01 ₽", 24, GREEN if selected else PEACH)
        elif stage in ("start", "listing", "armed", "voice"):
            if ms < self.start:
                for i, label in enumerate(
                    (
                        "Клиент открывает учебную папку",
                        "Запускается T-One",
                        "Ожидается голосовая команда",
                    )
                ):
                    y = 398 + i * 76
                    d.rounded_rectangle((x, y, 1015, y + 50), radius=12, fill=LINE)
                    write(d, x + 12, y + 15, f"{i + 1:02d}", 18, VIOLET)
                    write(d, x + 69, y + 12, label, 22, WHITE)
            else:
                current = [s for t, s in self.partial if t <= ms]
                if current:
                    phrase = current[-1]
                    write(d, x, 385, "Распознано к этому моменту", 20, GREY)
                    end = line_block(d, x, 445, "«" + phrase + "»", 1546, 27, VIOLET)
                    require(end < 600, "Длинная частичная фраза")
                if self.start + self.check["input"]["plan_ms"] <= ms:
                    write(
                        d,
                        x,
                        631,
                        "План после звука   "
                        + str(self.check["input"]["after_pcm_ms"])
                        + " мс",
                        21,
                        GREEN,
                    )
        elif stage in ("scan", "decision", "book"):
            for i, (title, value) in enumerate(
                (
                    ("В таблице", "750,00 ₽"),
                    ("Сумма строк", "750,50 ₽"),
                    ("Разница", "0,50 ₽"),
                )
            ):
                y = 390 + 83 * i
                write(d, x, y, title, 24, GREY)
                write(d, 1322, y, value, 26, GREEN if i else WHITE)
                d.line((x, y + 53, 1541, y + 53), fill=LINE, width=1)
        else:
            for i, (title, value) in enumerate(
                (
                    ("Сводка", "1 столбец"),
                    ("Снимок в письме", "нет"),
                    ("Получатели", "0"),
                )
            ):
                y = 385 + 80 * i
                write(d, x, y, title, 23, GREY)
                write(d, 1320, y, value, 24, GREEN)
            if stage == "restored":
                write(d, x, 628, "Контроль файлов пройден", 23, GREEN)

    def draw(self, at):
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        if at < self.intro:
            self.browser(canvas, d, at)
            return canvas
        ms, paused = self.real_time(at)
        current = [s for s in self.screens if s[0] <= ms]
        t, stage, path = current[-1] if current else self.screens[0]
        img = pic(path)
        require(img.size == (892, 832), "Изменён размер интерфейса")
        canvas.paste(img, (18, 34))
        d.rounded_rectangle((16, 32, 912, 868), radius=8, outline=LINE, width=2)
        for k, point in self.taps:
            if t <= k <= ms < k + 250:
                draw_click(d, 18 + point["x"], 34 + point["y"], PEACH)
        d.rounded_rectangle(
            (935, 32, 1578, 868), radius=18, fill="#141f32", outline=LINE, width=1
        )
        color = PEACH if stage in ("blocked", "difference", "withheld") else GREEN
        write(d, 961, 68, "ШИ́РО    /    СЧЁТ И ПИСЬМО", 19, color)
        write(
            d,
            1342,
            68,
            "Windows Server 2025" if self.native else "Черновик Linux",
            18,
            GREY,
        )
        title, desc = STAGES[stage]
        write(d, 961, 126, title, 34, WHITE)
        end = line_block(d, 961, 194, desc, 1548, size=23, color="#d6e0f4")
        require(end < 360, "Слишком длинное описание")
        self.details(canvas, d, stage, ms)
        playing = next(
            (
                caption
                for t, clip, caption in self.audio
                if self.show_time(t) <= at < self.show_time(t) + len(clip) / 24
            ),
            None,
        )
        d.line((961, 681, 1546, 681), fill=LINE, width=2)
        write(
            d,
            961,
            708,
            playing or ("Пауза на кадре" if paused else "Повтор по кадрам приложения"),
            20,
            VIOLET if playing else GREY,
        )
        write(d, 961, 759, sec(ms) + "   /   " + sec(self.stats["ms"]), 21, WHITE)
        write(
            d,
            1277,
            759,
            f"Нажатия теста   {sum(k <= ms for k, _ in self.taps)} / {len(self.taps)}",
            20,
            GREY,
        )
        d.rounded_rectangle((961, 800, 1541, 808), radius=4, fill=LINE)
        d.rounded_rectangle(
            (961, 800, 963 + 578 * ms / self.stats["ms"], 808), radius=4, fill=color
        )
        write(d, 961, 828, "Учебный сеанс   ·   подтверждения даёт тест", 19, GREY)
        return canvas

    def render(self, prefix, draft):
        for s, _, _ in self.screens:
            self.draw(self.show_time(s) + 1)
        for t, _ in self.partial:
            self.draw(self.show_time(t) + 10)
        for t, _, _ in self.audio:
            self.draw(self.show_time(t) + 70)
        for i in range(4):
            self.draw(2250 * i + 1500)
        for k, v, name in [*self.stops, (3400 - self.intro, 0, "edge")]:
            if name in ("edited", "archived"):
                continue
            image = self.draw(self.show_time(k) + v // 2)
            with prefix.with_name(prefix.name + "-" + name + ".png").open("xb") as f:
                image.save(f, format="PNG")
        if draft:
            return
        save_video(
            self,
            None,
            prefix,
            sizes=[self.length],
            audio=self.sound,
            render=lambda _, i, p: self.draw(self.length * 1000 * p / FPS),
        )
        with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
            z.writestr(
                "Прочти меня.txt",
                "Учебное письмо, книга, неподписанный черновик и запись закрытого сеанса Ши́ро в Windows. "
                "Все суммы вымышлены. Ни внешней отправки, ни подключения к аккаунту не было. "
                "Стенд составил письмо из выгрузки Edge и заранее нарисованного счёта. "
                "Речь запроса синтезирована заранее с cl15. Звук ответов взят из клиентского проигрывателя. "
                "В браузере выбор делала Ши́ро. Подтверждения и исправление подписи в приложении вводил тест. "
                "Кадры Edge показаны медленнее исходных интервалов. В клиенте есть паузы для чтения. "
                "Файлы EML можно открыть в Ши́ро, отправлять их не требуется.\n",
            )
            for name in (
                "verified.json",
                "route.json",
                "heard.json",
                GROUP + "/" + INBOX,
                GROUP + "/" + RESULT + "/" + BOOK,
                GROUP + "/" + RESULT + "/" + DRAFT,
            ):
                z.writestr(name, read(self.root / name))
            z.writestr("Счёт.png", bill())
            z.writestr("Вырезки.json", json.dumps(self.pixels, indent=2))
            z.writestr("Реплики/Запрос.wav", read(self.incoming))
            for _, _, path in self.screens:
                z.writestr("Кадры/" + path.name, read(path))
            for name in (
                "browser.json",
                "table.csv",
                *[s["frame"] for s in self.info["steps"]],
            ):
                z.writestr("Edge/" + name, read(self.edge / name))
            for label in invoice_client.PHRASES:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as f:
                    f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    f.writeframes(read(self.root / "voice" / (label + ".pcm")))
                z.writestr("Реплики/" + label + ".wav", buf.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    Replay(args.folder, args.seed, draft=args.draft).render(args.prefix, args.draft)
