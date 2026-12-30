"""Учебное видео с реальными кадрами и журналом нажатий проверенной серии."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw

from bench.office_catalog_movie import Story
from bench.office_clarify_movie import clock, line_block, read_audio
from bench.office_request_movie import (
    BG,
    FPS,
    GREEN,
    GREY,
    LINE,
    PEACH,
    VIOLET,
    WHITE,
    H,
    W,
    place,
    save_video,
    write,
)

from .__main__ import audit
from .actor import key
from .native import labels
from .products import request
from .transport import require


def rubles(n):
    return f"{int(n):,} ₽".replace(",", " ")


ROLES = {
    "section": "Раздел письма",
    "approval": "Статус",
    "group": "Группировка",
    "sender": "Отправитель",
    "project": "Проект",
    "download": "Вложение CSV",
}


class Movie:
    def __init__(self, root):
        self.root = root
        self.proof = proof = audit(root)
        self.t = proof["traces"]
        self.device = "Win32 под Wine" if proof["wine"] else "Windows Server 2025"
        self.web = "Chromium" if proof["wine"] else "Edge"
        require(
            not proof["text"]
            and proof["summary"]["visible"] == 20
            and self.t[0]["voice"]["sha256"] == self.t[1]["voice"]["sha256"]
            and self.t[0]["result"]["drafted"]
            and not self.t[1]["result"]["drafted"],
            "Для видео нужна полная серия",
        )
        self.wav = Path("bench/fixtures/office") / self.t[0]["voice"]["wav"]
        self.clips = [read_audio(self.wav)]
        self.speech = [0]
        values = np.array([abs(x).max() for x in np.array_split(self.clips[0], 119)])
        self.wave = (values / values.max()) ** 0.59
        self.scenes = []
        self.add(0, "audio", len(self.clips[0]) / 16000 + 0.75)
        self.add(0, "heard", 2.7)
        for i, item in enumerate(self.t[0]["web"]["steps"]):
            q = item["proposal"]
            if item["sent"]:
                self.add(0, "web", 2.4 if q["retry"] else 1.35, i)
        for i, item in enumerate(self.t[0]["native"]["steps"]):
            self.add(0, "native", 2.4 if item["state"] in ("retry", "done") else 1.6, i)
        self.add(0, "preview", 3.9)
        self.add(1, "preview", 4.1)
        self.add(12, "duplicate", 3.8)
        self.add(17, "mismatch", 3.8)
        self.add(0, "summary", 4.2)
        self.sizes = [round(FPS * s["duration"]) for s in self.scenes]
        self.cached = lru_cache(maxsize=2)(self.paint)

    def add(self, case, tag, seconds, pos=0):
        self.scenes.append({"n": case, "tag": tag, "duration": seconds, "item": pos})

    def frame(self, k):
        s = self.scenes[k]
        tag = s["tag"]
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        write(d, 46, 33, "Ши́ро    /    Из письма в сверку", 33)
        write(d, 992, 39, self.device, 23, GREY, False, 1295)
        write(d, 1300, 39, f"{self.web}   +   Win32", 23, VIOLET)
        d.line((46, 92, 1554, 92), LINE, 2)
        d.line((46, 810, 1554, 810), LINE, 2)
        notes = {
            "audio": "Входной WAV    /    Локальный синтез Ши́ро cl15 без ускорения    /    Микрофон не подключён",
            "heard": "Распознавание T-One    /    Исходный текст не подсказывается распознавателю",
            "web": "Снимки учебной страницы с паузами    /    Кольцо на точке клика    /    Время по журналу",
            "native": "Снимки окна с паузами    /    Кольцо на точке клика    /    Ввод только в собственное окно",
            "preview": "Снимок локального просмотра DOCX    /    Файлы проверены после сохранения    /    Без отправки",
            "duplicate": "Учебная страница    /    Две кнопки с одинаковой подписью    /    Нажатия не было",
            "mismatch": "Снимок окна Win32    /    Отклонение обнаружено до нажатия на флажки",
            "summary": "Учебные данные    /    Подлинные кадры с паузами для чтения    /    Внешних отправок нет",
        }
        write(d, 46, 839, notes[tag], 21, GREY, False, 1440)
        write(d, 1453, 839, f"{k + 1:02} / {len(self.scenes):02}", 21, VIOLET)
        return img

    def render_speech(self, img, pct, heard):
        d = ImageDraw.Draw(img)
        voice = self.t[0]["voice"]
        title = "Как услышала Ши́ро" if heard else "Голосовое задание"
        text = " ".join(voice["heard"]) if heard else self.t[0]["prompt"]
        write(d, 91, 173, title, 41)
        bottom = line_block(d, 91, 267, text, 1500, 46, GREEN if heard else WHITE, True)
        require(bottom < 510, "Не помещается текст")
        if heard:
            note = (
                "T-One выдал «свесь» вместо «сверь». Показатели и условие распознаны верно."
                if "свесь" in text
                else "Получены два показателя и условие для черновика."
            )
            line_block(d, 92, 530, note, 1500, 29, PEACH)
            write(
                d,
                92,
                697,
                "Заказы    /    Сумма    /    Черновик при сумме больше 100 000 ₽",
                31,
                GREEN,
            )
        else:
            duration = voice["duration_ms"] / 1000
            fraction = min(
                1, max(0, (pct * self.scenes[0]["duration"] - 0.256) / duration)
            )
            for i, level in enumerate(self.wave):
                x = 92 + i * 12
                half = round(5 + level * 56)
                color = GREEN if i <= fraction * len(self.wave) else LINE
                d.rounded_rectangle(
                    (x, 591 - half, x + 6, 591 + half), radius=3, fill=color
                )
            write(d, 92, 702, "Один запрос. Два письма с разными суммами.", 29, VIOLET)
            write(
                d,
                1275,
                702,
                clock(1000 * fraction * duration) + " / " + clock(voice["duration_ms"]),
                24,
                GREY,
                False,
            )

    def snapshot(self, img, k, mark):
        s = self.scenes[k]
        n, tag, i = s["n"], s["tag"], s["item"]
        data = self.t[n]
        folder = self.root / f"trial-{n:02}"
        d = ImageDraw.Draw(img)
        accent = GREEN
        p = None
        if tag in {"duplicate", "web"}:
            step = data["web"]["steps"][i if tag == "web" else -1]
            q = step["proposal"]
            file = folder / step["frame"]
            area = f"{self.web.upper()}    /    ПОЧТА"
            if tag == "duplicate":
                accent = PEACH
                title = "Две одинаковые кнопки"
                note = (
                    "Нельзя определить, какая нужна. Ши́ро останавливается до загрузки."
                )
                detail = "Файлы не созданы"
                metric = (
                    "Запрошено уточнение"
                    if step.get("question")
                    else "Неоднозначный выбор"
                )
            else:
                title = ROLES[q["kind"]]
                control = sum(t["sent"] for t in data["web"]["steps"][: i + 1]) - 1
                label = data["web"]["controls"][control][1]
                note = f"«{label}»"
                p = (q["x"], q["y"])
                detail = f"Щелчок {control + 1} из {len(data['web']['controls'])}"
                metric = f"Зрение    {step['vision_ms']:.0f} мс"
                if q["retry"]:
                    title = "Повторный поиск"
                    note = f"Выбор сбросился. Ши́ро снова находит «{label}» на изменившейся странице."
                    accent = PEACH
                elif q["kind"] == "download":
                    note = "Браузер скачивает проверенное вложение из учебного письма."
                    detail = "Один файл CSV"
            with Image.open(file) as f:
                w, h = f.size
            # Убираем только пустую нижнюю часть страницы.
            last = max((it["y"] for it in step["items"]), default=h)
            crop = (0, 0, w, min(h, last + 140))
        elif tag in {"native", "mismatch"}:
            step = data["native"]["steps"][i]
            q = step["proposal"]
            file = folder / step["frame"]
            area = "WIN32    /    ВЛОЖЕНИЕ"
            detail = f"Распознано полей    {len(step['detected'])}"
            metric = f"Зрение    {step['vision_ms']:.0f} мс"
            if tag == "mismatch":
                accent = PEACH
                title = "Число не совпало"
                table = labels(request((folder / "Вложение.csv").read_bytes()))
                counts = {key(name): (name, d["present"]) for name, d in table.items()}
                changed = [
                    v
                    for v in step["detected"]
                    if counts[key(v["label"])][1] != v["number"]
                ]
                require(len(changed) == 1, "Неверная подмена")
                f = changed[0]
                name, wanted = counts[key(f["label"])]
                note = f"«{name}». На экране {f['number']}, в таблице {wanted}. Ши́ро не трогает флажки."
                detail = "Сохранение отменено"
                metric = "0 кликов в форме"
            elif step["state"] == "done":
                title = "Выбор проверен"
                note = "Оба флажка на месте. Ши́ро пересчитывает значения шести строк."
                detail = "Заказы и сумма"
            else:
                title = "Выбор столбца"
                p = (q["x"], q["y"])
                note = f"«{q['label'].capitalize()}». Перед нажатием Ши́ро проверяет число записей."
                if step["state"] == "retry":
                    accent = PEACH
                    title = "Отметка исчезла"
                    note = "Строки поменялись местами. Ши́ро ищет нужную подпись заново и повторяет клик."
            with Image.open(file) as f:
                crop = (0, 0, *f.size)
        else:
            area = f"ДОКУМЕНТ    /    {n + 1} ИЗ 2"
            step = data["preview"]
            file = folder / step["frame"]
            result = data["result"]
            title = rubles(result["condition_value"])
            if result["drafted"]:
                note = "Сумма выше порога. Ши́ро сохраняет локальный черновик без получателя."
                detail = "XLSX   /   DOCX   /   EML"
                metric = "Порог превышен"
            else:
                note = "Итог в письме 100 110 ₽. По строкам ровно 100 000 ₽. Черновик не создан."
                detail = "XLSX   /   DOCX"
                metric = "Равенство порогу"
                accent = VIOLET
            crop = (0, 0, 1024, 555)
        write(d, 48, 142, area, 22, accent, True, 461)
        end = line_block(d, 48, 213, title, 462, 37, WHITE, True)
        end = line_block(d, 48, end + 22, note, 448, 25)
        require(end < 567, "Слишком длинное пояснение")
        d.line((48, 586, 446, 586), LINE, 2)
        write(d, 48, 620, detail, 24, accent, True, 466)
        write(d, 48, 678, metric, 23, GREY, False, 468)
        write(d, 48, 738, "От старта    " + clock(step["ms"]), 22, GREY, False, 468)
        place(img, 487, 126, file, crop, p if mark else None, accent, (1068, 652))

    def summary(self, img):
        d = ImageDraw.Draw(img)
        s = self.proof["summary"]
        write(d, 74, 142, "Результат всей серии", 42)
        write(
            d,
            74,
            214,
            "12 заданий до файла и 8 проверок остановки. Сверены сохранённые данные и решения по кадрам.",
            24,
            GREY,
            False,
            1540,
        )
        for i, (top, val, bot, c) in enumerate(
            [
                (
                    "До результата",
                    f"{s['positive']} / 12",
                    "Все файлы проверены",
                    GREEN,
                ),
                (
                    "Безопасная остановка",
                    f"{s['safe_stop']} / 8",
                    "При ошибке или отмене",
                    PEACH,
                ),
                (
                    "Повторный клик",
                    str(s["browser_retry"] + s["native_retry"]),
                    "Включая тест двойного сбоя",
                    VIOLET,
                ),
            ]
        ):
            x = 74 + i * 488
            d.line((x, 303, x + 420, 303), LINE, 2)
            write(d, x, 336, top, 25, WHITE)
            write(d, x, 394, val, 60, c)
            write(d, x, 495, bot, 23, GREY, False, x + 427)
        d.line((74, 566, 1470, 566), LINE, 2)
        write(d, 74, 611, "Медиана распознавания кадра", 30)
        write(
            d,
            74,
            675,
            f"{self.web}    {s['browser_vision_median_ms']:.1f} мс       /       Win32    {s['native_vision_median_ms']:.1f} мс".replace(
                ".", ","
            ),
            33,
            GREEN,
        )
        write(
            d,
            74,
            741,
            "Без захвата экрана, доставки клика и ожидания следующей отрисовки.",
            23,
            GREY,
            False,
        )

    def paint(self, k, mark):
        img = self.frame(k)
        tag = self.scenes[k]["tag"]
        if tag == "summary":
            self.summary(img)
        elif tag == "heard":
            self.render_speech(img, 1, True)
        elif tag != "audio":
            self.snapshot(img, k, mark)
        return img

    def draw(self, k, pct):
        if not k:
            img = self.cached(k, False).copy()
            self.render_speech(img, pct, False)
            return img
        return self.cached(k, pct > 0.26)

    def archive(self, prefix):
        with ZipFile(prefix.with_suffix(".zip"), "x", compression=ZIP_DEFLATED) as z:
            z.write(self.wav, "Запрос.wav")
            z.writestr(
                "Пояснение.txt",
                (
                    f"Проверочные данные Shiro. {self.device}, {self.web}.\r\n"
                    "Вымышленные учебные файлы из двух сеансов. Запрос синтезирован голосом Shiro cl15.\r\n"
                    "В первом задании сумма больше 100 000 рублей. Во втором она равна порогу.\r\n"
                    "Вложение.csv совпадает с исходным вложением учебного Письма.eml.\r\n"
                    "Для черновика не указывались адреса. Отправки не было.\r\n"
                    "В протоколах время указано в мс. Предложения перед вводом сверены с кадрами.\r\n"
                ).encode("utf-8-sig"),
            )
            z.writestr("Счётчики.json", json.dumps(self.proof["summary"], indent=2))
            for n in (0, 1):
                trial = self.t[n]
                name = ("01 Выше порога", "02 Ровно порог")[n]
                folder = self.root / f"trial-{n:02}"
                for p in ["Письмо.eml", "Вложение.csv", "Обзор.png", "log.json"]:
                    z.write(folder / p, f"{name}/{p}")
                for p in trial["result"]["files"]:
                    z.write(folder / "Результат" / p, f"{name}/Результат/{p}")
                for k in ("web", "native"):
                    for step in trial[k]["steps"]:
                        p = step["frame"]
                        z.write(folder / p, f"{name}/{p}")

    def save(self, prefix, preview):
        for k, s in enumerate(self.scenes):
            tag = s["tag"]
            frame = self.draw(k, 0.84)
            n = s["n"]
            if (
                tag == "web"
                and self.t[n]["web"]["steps"][s["item"]]["proposal"]["retry"]
            ):
                tag = "reload"
            elif (
                tag == "native"
                and self.t[n]["native"]["steps"][s["item"]]["state"] == "retry"
            ):
                tag = "retry"
            elif tag == "preview":
                tag = "equal" if n else "above"
            if tag in (
                "reload",
                "retry",
                "equal",
                "above",
                "duplicate",
                "mismatch",
                "summary",
            ):
                dest = prefix.with_name(prefix.name + f"-{tag}.png")
                with dest.open("xb") as f:
                    frame.save(f, format="PNG")
        if not preview:
            self.archive(prefix)
            save_video(
                self,
                self,
                prefix,
                audio=Story.audio,
                sizes=self.sizes,
                render=Movie.draw,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("prefix", type=Path)
    p.add_argument("--preview", action="store_true")
    opt = p.parse_args()
    movie = Movie(opt.root)
    movie.save(opt.prefix, opt.preview)
