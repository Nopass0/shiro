"""Compare strong-joy register before and after the voice contour guard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from bench.voice_articulation import synthesize
from bench.voice_challenge import Judge, paired, score, summarize, verified_count
from bench.voice_clock import BASE, ROOT
from bench.voice_emphasis import active
from shira import mel_emphasis

CASES = [
    ("green", "Зелёный квадрат всё время был под ладонью!"),
    ("blue", "Как красиво блестит синяя краска на стенах!"),
    ("rise", "Смотри, на самой верхушке горит маленький огонёк!"),
    ("order", "Список сам выстроился в правильном порядке."),
    ("maze", "Мы выбрались из лабиринта с первой попытки!"),
    ("coffee", "А ты помнишь то уютное кафе у реки?"),
    ("chess", "Один смелый ход, и белые уже впереди."),
    ("star", "Да там же целое созвездие!"),
    ("frog", "Гляди, какая забавная лягушка!"),
    ("celebrate", "Ты всё решил! И даже не заглянул в ответ."),
    ("gold", "Хочешь узнать, что в золотом сундучке?"),
    ("window", "Нашла нужное окно! Здесь даже сохранились все пометки."),
    ("mail", "Какое длинное письмо! Почти целая книга!"),
    ("need", "А у меня как раз есть нужная деталь."),
    ("last", "Смотри, последняя строчка наконец появилась!"),
    ("bravo", "Вот это отличный результат! Давай ещё разок!"),
    ("boo", "Ой, кто это так громко топает по крыше?"),
    ("timer", "У нас осталось ещё десять секунд!"),
    ("speed", "Мы чуть не пропустили поворот налево!"),
    ("ship", "После долгой зимы корабль вернулся домой."),
    ("cable", "А вторая половинка ведь прямо перед нами!"),
    ("idea", "Есть идея! Что если поменять их местами?"),
    ("light", "Ты видел? Весь город вдруг засветился!"),
    ("finish", "Наш финиш уже за тем мостом!"),
]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--report", type=Path, default=Path("reports/voice-register.json"))
    p.add_argument("--listen", type=Path)
    a = p.parse_args()
    checked = verified_count(CASES, a.source, a.source / "cl15/report.json")
    v = active(a.base, a.models)
    judge = Judge()
    modes = {"current": [], "bound": []}
    if a.listen:
        a.listen.mkdir(parents=True, exist_ok=True)

    def unbounded(_q, target, _gate):
        return target

    for j, (label, t) in enumerate(CASES):
        for mode in ("bound", "current") if j % 2 else ("current", "bound"):
            fn = mel_emphasis.soften_register if mode == "bound" else unbounded
            with patch.object(mel_emphasis, "soften_register", fn):
                x, timing = synthesize(v, t, "elated")
            if a.listen:
                sf.write(a.listen / f"{label}-{mode}.wav", np.pad(x, (0, 6240)), 24000)
            r = score(judge, t, x)
            modes[mode].append({"case": label, "phrase": t, **r, **timing})
            print(mode, label, r["f0_hz"], r["errors"], r["errors_220"], flush=True)
    output = {
        "modes": {k: summarize(r) for k, r in modes.items()},
        "changes": paired(modes["current"], modes["bound"]),
        "verified": checked,
        "results": modes,
    }
    a.report.parent.mkdir(exist_ok=True, parents=True)
    a.report.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    run()
