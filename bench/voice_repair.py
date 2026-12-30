"""Audit a bounded first-consonant repair on previously unused prompts.

Each profile gets the same original text, accents, seed, flow and Vocos.
The control bypasses this one intervention. All other profiles stay on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io.wavfile import write

from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT
from bench.voice_flow_probe import voice
from bench.voice_links import save
from bench.voice_noise import Judge
from bench.voice_prosody_eval import deltas, means
from bench.voice_turn_live import render
from shira import mel_contact as mc
from shira.mel_emphasis import SOURCE

ROWS = [
    ("stove", "annoyed", "Я так и знала, что ты оставил плиту включённой!"),
    ("cat", "joy", "Я так соскучилась по нашему рыжему коту!"),
    ("wind", "neutral", "Я так понимаю, ветер к вечеру утихнет?"),
    ("train", "playful", "Я так ждала этой поездки! Уже собрал рюкзак?"),
    ("hour", "focused", "Я так и запишу в план на пятницу."),
    ("box", "neutral", "Я там оставила коробку с красками."),
    ("lamp", "playful", "Я там видела лампу в виде облака."),
    ("note", "calm", "Я так долго пыталась вспомнить эту мелодию."),
    ("class", "neutral", "Я так и передала, что занятие переносится."),
    ("paint", "joy", "Я так мечтала рисовать с тобой на улице!"),
    ("north", "serious", "Я так больше не смогу. Нужна хотя бы минута тишины."),
    ("glasses", "neutral", "Я там ничего не трогала, только положила очки."),
    ("books", "joy", "Ура! Нам достался целый ящик книг!"),
    ("chess", "playful", "Ура! Я забрала твоего ферзя!"),
    ("parcel", "neutral", "Ура! Почтальон принёс посылку."),
    ("chair", "joy", "Ура! У меня получилось собрать этот стул!"),
    ("rain", "calm", "Ура! Дождь наконец закончился."),
    ("bread", "playful", "Ура! Успели к завтраку!"),
    ("ride", "joy", "Ура! Мы проехали мимо всех флажков!"),
    ("friends", "joy", "Ура! Завтра мы увидимся с друзьями!"),
    ("lights", "playful", "Ура! Ёлка засияла всеми цветами!"),
    ("secret", "playful", "Ура! Ты нашёл секретный проход!"),
    ("table", "neutral", "Ура! Все числа в таблице сошлись."),
    ("paint2", "curious", "Ура! Это твой первый рисунок за весь год?"),
    ("comma", "joy", "Ура, мы выиграли турнир!"),
    ("quiet", "calm", "Я тихо посижу рядом, пока ты читаешь."),
    ("book", "focused", "Я тогда открою последнюю главу."),
    ("grade", "curious", "Я тебе уже показывала этот фокус?"),
    ("lesson", "neutral", "Урок игры на скрипке начнётся через час."),
    ("work", "focused", "Я только проверю, что письмо сохранилось."),
    ("together", "playful", "Я тоже хочу поиграть!"),
    ("lamp2", "joy", "А я так люблю маленькие фонарики!"),
]


def skip(text, spans, x, c, p, *args):
    return spans, c, p


def audit(base, source, folder, keep):
    if len({key for key, _, _ in ROWS}) != len(ROWS):
        raise ValueError("duplicate key")
    n = verified_count(
        [(s, t) for _, s, t in ROWS], source, source / "cl15/report.json"
    )
    v = voice(base)
    judge = Judge(base)
    folder.mkdir(parents=True, exist_ok=True)
    records = {"A": [], "B": []}
    changed = []
    halo = []
    retained = 0
    for k, s, t in ROWS:
        entry = (k, s, t, 1.0, {})
        with patch.object(mc, "opening", skip):
            y, a = render(v, entry)
        out, b = render(v, entry)
        if len(y) != len(out):
            raise ValueError("speech clock changed")
        hit = not np.array_equal(y, out)
        if hit:
            changed.append(k)
            if not t.startswith(("Я так ", "Я там ")):
                raise ValueError("unrelated phrase changed")
            with patch.object(mc, "_MARGIN", 1024):
                full, _ = render(v, entry)
            residue = out.astype("f8") - full
            halo.append(float(np.sqrt(np.mean(residue**2))))
            if halo[-1] > 1.0:
                raise ValueError("cropped prior mismatch")
            if retained < keep:
                write(folder / f"{k}-A.wav", 24000, y)
                write(folder / f"{k}-B.wav", 24000, out)
                retained += 1
        first = score(judge, t, y.astype("f") / 32768.0)
        last = score(judge, t, out.astype("f") / 32768.0) if hit else first
        for tag, stats, values in [("A", a, first), ("B", b, last)]:
            records[tag].append(dict(key=k, s=s, tag=tag, hit=hit, **stats, **values))
        print(k, int(hit), len(changed), flush=True)
        save(folder / "detail.json", records)
    if not changed:
        raise ValueError("no tested changes")
    a, b = records.values()
    stats = {}
    for tag, admit in (("all", lambda r: True), ("affected", lambda r: r["hit"])):
        left, right = ([r for r in items if admit(r)] for items in (a, b))
        stats[tag] = {
            "base": means(left),
            "candidate": means(right),
            "delta": deltas(left, right),
        }
    return {
        "source": SOURCE,
        "rows_sha256": hashlib.sha256(
            json.dumps(ROWS, ensure_ascii=False).encode()
        ).hexdigest(),
        "training_rows_checked": n,
        "affected": changed,
        "matched_durations": len(a),
        "largest_prefix_rms_in_pcm16_units": round(max(halo), 4),
        "scores": stats,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_repair.json")
    )
    parser.add_argument("--keep", type=int, default=0)
    args = parser.parse_args()
    result = audit(args.base, args.source, args.work, args.keep)
    save(args.report, result)
    print(json.dumps(result["scores"]["affected"]["delta"], indent=2))


if __name__ == "__main__":
    main()
