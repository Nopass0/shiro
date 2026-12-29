"""Extra held-out voice systems used only after calibration. No Shiro samples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from bench.race_speech import ASK, NEAR, ORDERS, OTHER
from shira.pronounce import Pronouncer
from shira.train_voice import base

NOVEL = (
    "Цвет пока не меняй.",
    "Прошу, не трогай бирюзовые.",
    "Теперь закат.",
    "Поменяй мне билет на завтра.",
    "Смени свет в комнате.",
    "Меняй порядок.",
    "Сними свет.",
    "Оставь свет.",
    "Подвинь цветок.",
    "Мне нужен другой цвет для фона.",
    "Пусть ворота остаются.",
    "Ворота большие.",
    "А если это другой цвет?",
    "Дальше прямо.",
    "Который час, Широ?",
    "Дальше тёмные.",
    "А сколько у тебя очков?",
    "Перестань.",
    "Я слышу лай.",
    "Уверен, ты справишься.",
    "Мы договорились?",
    "По очерку.",
    "Сколько таких цветов?",
    "Какой сегодня день?",
    "Хорошего дня!",
    "Смени ответ.",
    "Поменяй счёт.",
    "Составь ответ.",
    "Выбери янтарь.",
    "Другой свет.",
    "Куда ты собираешься?",
    "Широ, отмени.",
    "Широ, стой.",
    "Чередуя цвета.",
    "Говори дальше.",
    "Кнопка справа внизу.",
    "Листай.",
    "Мы говорили про это?",
    "Мне нравится.",
    "Пока!",
)


@torch.inference_mode()
def run(root, speakers, rates, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    voice = base()
    p = Pronouncer(Path(".local/models/accent.bin"))
    assert voice.config.sampling_rate == 16000
    for sid in speakers:
        folder = root / f"vits{sid}"
        folder.mkdir(exist_ok=True, parents=True)
        items = []
        for rep, tempo in enumerate(rates):
            voice.speaking_rate = tempo
            for kind, lines in [
                ("ask", ASK),
                ("order", ORDERS),
                ("near", NEAR),
                ("other", OTHER),
                ("novel", NOVEL),
            ]:
                for i, text in enumerate(lines):
                    ids = torch.as_tensor(p.encode(text))[None, :]
                    y = voice(input_ids=ids, speaker_id=sid).waveform[0].numpy()
                    assert y.ndim == 1 and len(y) >= 2000 and np.isfinite(y).all()
                    x = np.rint(y * (20500 / max(np.abs(y).max(), 0.016))).astype("<i2")
                    dest = folder / f"{rep}-{kind}-{i}.pcm"
                    x.tofile(dest)
                    items.append(
                        {
                            "file": dest.name,
                            "group": kind,
                            "text": text,
                            "speaker": folder.name,
                            "rate": tempo,
                            "ms": len(x) / 16,
                            "hash": hashlib.sha256(x.tobytes()).hexdigest(),
                        }
                    )
                    if len(items) % 20 == 0:
                        print(sid, rep, len(items), text, len(x) / 16, flush=True)
        (folder / "manifest.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--speakers", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--rates", nargs="+", type=float, default=[1.0, 1.12, 0.90])
    ap.add_argument("--seed", type=int, default=31882)
    run(**vars(ap.parse_args()))
