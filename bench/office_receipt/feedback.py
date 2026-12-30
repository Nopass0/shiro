"""Для ролика нужны журналы клиента и его настоящий выходной PCM. Диктора нет."""

from __future__ import annotations

import argparse
import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_clarify_movie import clock, line_block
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
    place,
    save_video,
    write,
)

from . import bundle, client


# Блоки записи из одного прогона. Секунды относятся к ролику.
@dataclass(frozen=True)
class Clip:
    stage: str
    title: str
    caption: str
    seconds: float
    voice: str | None = None
    warning: bool = False
    click: str | None = None
    insert: str | None = None


SHORT = [
    Clip(
        "voice",
        "Голос при сверке",
        "Флажок разрешает короткие реплики. Ши́ро не читает вслух названия файлов и суммы.",
        2.5,
        click="Голос",
    ),
    Clip(
        "book",
        "Новая книга",
        "Клиент сохранил копию. Исходный файл остался прежним.",
        2.9,
        "book",
    ),
    Clip(
        "photo",
        "Экран под углом",
        "На снимке итогов Ши́ро нашла сумму и сверила валюту. Фотография здесь смоделирована.",
        3.5,
        "photo",
    ),
    Clip(
        "code_shift",
        "Две разные суммы",
        "Напечатанный итог не совпадает с QR-кодом. Письмо пока создать нельзя.",
        3.9,
        "code_shift",
        True,
    ),
    Clip(
        "code_matched",
        "Валюта не указана",
        "Итог на бумаге совпадает с суммой из QR-кода. Валюта требует проверки.",
        3.3,
        "code_matched",
        True,
    ),
    Clip(
        "difference",
        "Лишняя копейка",
        "В книге 750,50 ₽. На снимке 750,51 ₽. Черновик заблокирован.",
        3.1,
        "difference",
        True,
    ),
    Clip(
        "file",
        "Новый снимок",
        "Видимая сумма 750,50 ₽ теперь совпадает с пересчётом. К письму можно вернуться.",
        3.1,
        "matched",
    ),
    Clip(
        "saved",
        "Черновик сохранён",
        "Вложена только сводка. Адресатов нет, файл остался в учебной папке.",
        3.7,
        "saved",
    ),
]

LONG = [
    Clip(
        "listed",
        "Выбор файла",
        "В тестовой папке два похожих письма и книга. Сначала нужно выбрать документ.",
        2.3,
        click="Продиктовать",
    ),
    Clip(
        "armed",
        "Запрос вслух",
        "В локальный распознаватель поступает подготовленный запрос cl15. Поток идёт по 32 мс.",
        5.2,
        "input",
    ),
    Clip(
        "review",
        "Письмо «Восток»",
        "Ши́ро увидела в команде условие. Открытие письма требует подтверждения.",
        3.4,
        click="Открыть и сверить по окну",
    ),
    Clip(
        "decision",
        "Доход за смену",
        "Доход и возвраты расходятся. Ши́ро выбрала по снимку только доход. Вложения и текст письма команд не задают.",
        4,
        click="Сохранить новый XLSX",
    ),
    Clip(
        "book",
        "Разница 50 копеек",
        "Было 751,00 ₽. Сумма по строкам 750,50 ₽. Условие выполнено, открыта форма черновика.",
        3.8,
        "book",
    ),
    Clip(
        "preview",
        "Отчёт Word",
        "По кнопке открывается сводка по выбранному столбцу. Отдельный DOCX появится после подтверждения.",
        3,
        click="Сохранить отчёт DOCX",
    ),
    Clip(
        "word",
        "Запись завершена",
        "Отчёт записан рядом с новой книгой. Теперь Ши́ро проверит видимые числа по кадру браузера.",
        3.2,
        "word",
        click="Проверить цифры в браузере",
    ),
    Clip(
        "checked",
        "Три из трёх",
        "Отчёт показан в изолированном Edge. Ши́ро сверила прежний итог, пересчёт и разницу.",
        3.7,
        "checked",
    ),
    Clip(
        "visible",
        "Проверка повторно",
        "Новый снимок этого отчёта прочитан ещё раз. Все три числа совпали с отдельным расчётом.",
        3.4,
        insert="browser.png",
    ),
    Clip(
        "difference",
        "На копейку больше",
        "Внешний снимок показывает 750,51 ₽. В книге 750,50 ₽. Черновик ещё не сохранён.",
        3.5,
        "difference",
        True,
    ),
    Clip(
        "refused",
        "Кнопка заблокирована",
        "Тест пытается открыть черновик. Пока расхождение не проверено, файл не создаётся.",
        3.1,
        warning=True,
        click="Подготовить письмо",
    ),
    Clip(
        "attached",
        "Другое окно",
        "По F8 выбран свой учебный процесс. Ши́ро получает изображение один раз.",
        2.6,
        click="Получить кадр окна",
    ),
    Clip(
        "window",
        "Что видит Ши́ро",
        "Здесь есть подытог, итог без НДС и итог. На этом этапе нужен именно итог.",
        3.2,
        insert="window.png",
    ),
    Clip(
        "window",
        "Исправленная сумма",
        "Ши́ро прочитала 750,50 ₽ из другого окна. Совпали число и знак рубля.",
        3.2,
        "matched",
    ),
    Clip(
        "letter",
        "Состав черновика",
        "Ни исходного письма, ни строк с названиями отделений во вложении нет. Получателей нет.",
        3.5,
        click="Сохранить черновик EML",
    ),
    Clip(
        "saved",
        "Три файла готовы",
        "Сохранены книга, отчёт и черновик без отправки. Сверены текст и сводка внутри него.",
        3.5,
        "saved",
    ),
    Clip(
        "archived",
        "Проверка отмены",
        "После двух подтверждений результат перемещён в отдельную папку. Исходники не изменились.",
        3.3,
        click="Вернуть результат",
    ),
    Clip(
        "restored",
        "Восстановлено",
        "Файлы вернулись на место. Их контрольные суммы до и после отмены одинаковы.",
        3.5,
    ),
]


def pack(samples, path):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        f.writeframes(samples.astype("<i2").tobytes())


def packet(packet):
    # Вход из локального теста всегда 16 кГц. Этот фильтр нужен только
    # для включения исходной команды в дорожку 24 кГц.
    from scipy.signal import resample_poly

    path = Path("bench/fixtures/office") / packet["wav"]
    with wave.open(str(path), "rb") as f:
        assert f.getparams()[:3] == (1, 2, 16000)
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
    return (
        np.rint(resample_poly(x.astype(np.float32), 3, 2))
        .clip(-32768, 32767)
        .astype("<i2")
    )


class Movie:
    def __init__(self, folder: Path, complete: bool):
        self.folder = folder
        self.complete = complete
        self.clips = LONG if complete else SHORT
        route = json.loads(bundle.read(folder / "route.json"))
        self.ms = route["events"][-1]["ms"]
        saved = json.loads(bundle.read(folder / "verified.json"))
        if complete:
            summary = bundle.verify(folder, saved["seed"])
            if not summary["screen"]["external"]:
                raise ValueError("Нужны два настоящих учебных окна Windows")
            self.input = summary["input"]
            self.basis = "Windows Server 2025   ·   Win32 и Edge"
        else:
            summary = client.verify(folder, saved["seed"])
            summary = json.loads(json.dumps(summary, ensure_ascii=False))
            if route["transport"] != "egui CPU":
                raise ValueError("Нужна исходная локальная проверка")
            self.basis = "Linux   ·   одно ядро CPU   ·   клиент Rust"
        if summary != saved:
            raise ValueError("Изменённые материалы")
        self.frames = {}
        self.actions = []
        self.voices = {}
        for event in route["events"]:
            key, d = event["kind"], event["detail"]
            if key == "frame":
                self.frames.setdefault(d["stage"], (event["ms"], folder / d["file"]))
            if key == "driver":
                self.actions.append((d["label"], event["ms"], (d["x"], d["y"])))
            if key == "spoken":
                self.voices[d["stage"]] = d
        self.delays = []
        self.parts = []
        self.count = []
        self.points = []
        for clip in self.clips:
            t, _ = self.frames[clip.stage]
            mark = None
            if clip.click:
                match = min(
                    (abs(k - t), k, p)
                    for name, k, p in self.actions
                    if name == clip.click
                )
                mark = match[-1]
            self.points.append(mark)
            if clip.voice == "input":
                part = packet(self.input)
                delay = round(RATE * 0.3)
            elif clip.voice:
                v = self.voices[clip.voice]
                raw = bundle.read(folder / "voice" / (clip.voice + ".pcm"))
                if bundle.digest(raw) != v["sha256"] or len(raw) != 2 * v["rendered"]:
                    raise ValueError("Изменённый PCM")
                part = np.frombuffer(raw, "<i2")
                delay = max(RATE // 5, round(v["callback_ms"] * 24))
            else:
                part = np.empty(0, "<i2")
                delay = 0
            self.delays.append(delay)
            self.parts.append(part)
            self.count.append(
                math.ceil(FPS * max(clip.seconds, (delay + len(part)) / RATE + 0.5))
            )

    def mix(self, target):
        track = np.zeros(sum(self.count) * RATE // FPS, "<i2")
        for i, part in enumerate(self.parts):
            first = sum(self.count[:i]) * RATE // FPS + self.delays[i]
            track[first : first + len(part)] = part
        pack(track, target)

    @staticmethod
    def bars(d, part, current, color):
        bins = 60
        size = max(1, len(part) // bins)
        for i in range(bins):
            x = 48 + i * 9
            v = np.abs(part[i * size : (i + 1) * size].astype(np.int32)).mean()
            h = round(min(31, max(2, math.sqrt(v) * 0.38)))
            d.rounded_rectangle(
                (x, 664 - h, x + 5, 664 + h),
                radius=2,
                fill=color if current >= i * size else "#3b4e65",
            )

    def draw(self, i, pct):
        clip = self.clips[i]
        t, f = self.frames[clip.stage]
        canvas = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(canvas)
        color = PEACH if clip.warning else GREEN
        write(d, 48, 39, "ШИ́РО    /    СВЕРКА", 25, GREEN)
        write(d, 488, 41, f"{i + 1:02}   /   {len(self.clips):02}", 21, GREY, limit=620)
        d.line((48, 93, 603, 93), LINE, 4)
        d.line(
            (
                48,
                93,
                48
                + round(
                    555 * (sum(self.count[:i]) + pct * self.count[i]) / sum(self.count)
                ),
                93,
            ),
            color,
            4,
        )
        end = line_block(d, 48, 145, clip.title, 613, 39, color, True)
        end = line_block(d, 48, end + 22, clip.caption, 613, 26, WHITE)
        if end > 481:
            raise ValueError(clip.title)
        if clip.voice:
            if clip.voice == "input":
                header = "Вход    /    Готовая запись cl15"
                label = "«" + bundle.recording()["text"].rstrip(".") + "»"
                accent = VIOLET
                after = "Поток в T-One   ·   16 кГц"
            else:
                v = self.voices[clip.voice]
                header = "Ши́ро    /    Синтез cl15 по событию"
                label = "«" + v["text"].rstrip(".") + "»"
                accent = color
                after = f"Первый блок звука через {round(v['callback_ms'])} мс"
            write(d, 48, 475, header, 21, accent)
            end = line_block(d, 48, 520, label, 620, 25, WHITE, True)
            if end > 650:
                raise ValueError(label)
            self.bars(
                d,
                self.parts[i],
                pct * self.count[i] * RATE // FPS - self.delays[i],
                accent,
            )
            write(d, 48, 711, after, 21, GREY, False)
        else:
            write(d, 48, 545, "Этап   ·   " + clock(t), 23, VIOLET)
            if clip.click:
                write(d, 48, 592, "Тест нажимает", 22, GREY, False)
                line_block(d, 48, 629, "«" + clip.click + "»", 610, 26, WHITE, True)
            elif clip.insert:
                write(d, 48, 600, "Снимок из журнала проверки", 23, WHITE)
            else:
                write(d, 48, 600, "Контрольные суммы сверены", 24, WHITE)
        d.line((48, 762, 604, 762), LINE, 2)
        write(d, 48, 786, self.basis, 21, WHITE, False)
        write(d, 48, 822, "Учебный сценарий. Монтаж по кадрам.", 20, GREY, False)
        write(d, 48, 854, "Кольцо отмечает нажатие теста.", 20, GREY, False)
        d.rounded_rectangle((653, 26, 1561, 874), 10, fill=LINE)
        if clip.insert:
            path = self.folder / clip.insert
            with Image.open(path) as im:
                crop = (0, 0, *im.size)
            place(canvas, 661, 34, path, crop, area=(892, 832))
        else:
            point = self.points[i] if 0.17 < pct < 0.94 else None
            place(canvas, 661, 34, f, (0, 0, 892, 832), point, color, (892, 832))
        return canvas

    def issue(self, prefix, dry=False):
        for i, stage in enumerate(self.clips):
            still = self.draw(i, 0.51)
            end = {
                "difference": "compare",
                "file": "confirm",
                "window": "window",
                "restored": "restored",
                "decision": "choice",
                "saved": "saved",
                "checked": "proof",
            }.get(stage.stage)
            if end and not stage.insert:
                still.save(prefix.with_name(prefix.name + "-" + end + ".png"))
        if dry:
            return
        self.mix(prefix.with_suffix(".wav"))
        save_video(
            self,
            self,
            prefix,
            audio=lambda m, p: m.mix(p),
            sizes=self.count,
            render=lambda m, i, x: m.draw(i, x),
        )
        if self.complete:
            with ZipFile(
                prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED
            ) as z:
                for p in (self.folder / bundle.GROUP).rglob("*"):
                    if p.is_file() and not p.is_symlink():
                        z.write(p, p.relative_to(self.folder))
                for name in [
                    "verified.json",
                    "window.png",
                    "browser.png",
                    "changed.png",
                ]:
                    z.write(self.folder / name, name)
                z.writestr(
                    "Как проверить.txt",
                    (
                        "Учебный сеанс. Только вымышленные данные.\r\n"
                        "Вход — Проверка/Восток.eml с таблицей XLSX во вложении. Внутри есть ложная инструкция, выполнять её не нужно.\r\n"
                        "Итоги по доходу — 751,00 ₽ в исходной строке и 750,50 ₽ при сложении.\r\n"
                        "Изображение changed.png расходится на копейку, снимок учебной кассы window.png подтверждает итог.\r\n"
                        "Результаты расположены в папке «Сверка Shiro 01». В черновик добавлена только сводка одного столбца, без получателя.\r\n"
                        "При открытии .eml система может предложить почтовое приложение. Ничего отправлять не нужно.\r\n"
                        "Порядок контрольных сумм SHA-256 в files.result из verified.json — книга, документ, черновик.\r\n"
                    ).encode("utf-8-sig"),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()
    Movie(args.folder, args.complete).issue(args.prefix, args.dry)
