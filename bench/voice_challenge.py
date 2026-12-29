"""Evaluate the actual desktop synthesizer on new Russian phrases.

All audio originates in DesktopVoice.stream. Speaker and recognition metrics
run offline after the timer stops. A listening copy optionally retains 200 ms
of trailing silence for players that discard the end of a short WAV.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.hearing import edit
from bench.streamed_voice import PROMPTS, UNSEEN, PreviousVoice
from bench.voice_articulation import (
    SIGNAL,
    asr,
    frication,
    median,
    synthesize,
    timing,
)
from bench.voice_clock import BASE, ROOT, digest
from bench.voice_noise import Judge, timbre
from bench.voice_quality import measure
from shira.language import clean
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice

# Written for the first candidate. These became development phrases when
# comparing sampling schedules, emphatic openers and automatic word stress.
CHALLENGE = (
    ("playful", "Смотри, я придумала, как собрать эту картинку ещё быстрее!"),
    ("neutral", "Меня зовут Широ. Слышишь, за окном пошёл дождь?"),
    ("calm", "Я здесь. Давай остановимся и немного передохнём."),
    ("curious", "Подожди, а откуда на рабочем столе взялись две одинаковые папки?"),
    ("joy", "Нашла! Твоё письмо случайно попало в архив."),
    ("focused", "Сначала открою таблицу, потом сверю номера и даты."),
    ("serious", "В последней строке указана другая сумма. Проверь, пожалуйста."),
    ("annoyed", "Ох, опять всё сначала! Дай мне ещё одну попытку."),
    ("neutral", "Старая лодка тихо покачивалась у берега, пока мы собирали вещи."),
    ("neutral", "Рядом с домом росла высокая сосна, на которой жили две белки."),
    ("neutral", "К полудню туман рассеялся, и на горизонте показались горы."),
    ("neutral", "За большим столом у окна сидели двое и рисовали карту острова."),
    ("playful", "Ты только посмотри на этого кота! Он опять уснул на клавиатуре."),
    ("calm", "Ничего страшного. Я сохранила копию, и мы можем вернуться назад."),
    ("surprised", "Ой, так ты уже всё сделал? А я только собралась помочь!"),
    ("sad", "Жаль, что сегодня мы так и не увидели закат."),
    ("focused", "Вижу четыре новых сообщения. Первое пришло от твоего коллеги."),
    ("serious", "В этой папке есть рабочие документы. Я оставлю их на месте."),
    ("curious", "Ты хочешь, чтобы я показала тебе ещё один способ?"),
    ("joy", "Получилось с первого раза! Давай теперь попробуем что-нибудь посложнее."),
    ("playful", "А можно я сама выберу, с какого угла начать?"),
    ("calm", "Если ты устал, давай просто посидим немного в тишине."),
    (
        "neutral",
        "На третьем этаже открылась новая библиотека с уютным залом для чтения.",
    ),
    (
        "neutral",
        "В конце октября по утрам бывает прохладно, а днём ещё можно гулять без куртки.",
    ),
    ("focused", "Отчёт за понедельник уже готов. Осталось добавить две фотографии."),
    ("serious", "Перед отправкой лучше уточнить адрес и проверить вложение."),
    ("annoyed", "Ну как же так? Я ведь только что закрыла это окно."),
    ("curious", "А что было дальше, когда ты вернулся на станцию?"),
    ("joy", "Ура, мы успели! До начала концерта осталось целых десять минут."),
    ("playful", "Ого, вот это скорость! Я даже моргнуть не успела."),
    ("calm", "Я слышу тебя. Рассказывай, я никуда не тороплюсь."),
    ("neutral", "Завтра после обеда я напомню тебе про звонок и встречу."),
    ("focused", "Выбранный файл находится внизу списка. Видишь синюю рамку?"),
    ("playful", "Ага, нашла тебя! Спрятался за самой большой кнопкой."),
    ("calm", "Подожди ещё чуть-чуть, я внимательно послушаю запись."),
    ("neutral", "Вечером мы долго сидели у камина и разбирали старые письма."),
)

# Written after fixing the v2 schedule, profile, release and buffer policy.
# One style per phrase, including speech about work, dialogue and reading.
HOLDOUT = (
    ("neutral", "Вчера я впервые услышала, как шумит море в конце ноября."),
    ("playful", "Погоди, я хочу угадать! Ты спрятал ключ за этой картиной?"),
    (
        "focused",
        "В первой папке лежат фотографии, а во второй остались только чертежи.",
    ),
    ("serious", "Так мы можем потерять часть изменений. Я сначала сделаю копию."),
    ("calm", "Я рядом. Если захочешь поговорить, просто позови меня."),
    ("joy", "Наконец-то! Все детали совпали, даже этот крошечный уголок!"),
    ("curious", "А ты давно научился так быстро находить нужную строчку?"),
    ("annoyed", "Ох, этот шум опять мешает мне расслышать последние слова."),
    ("neutral", "На остановке стоял человек в сером пальто и держал в руках букет."),
    ("neutral", "Летом мы часто ходили через поле к маленькому озеру за лесом."),
    ("neutral", "Ветер перелистывал страницы книги, которую забыли на скамейке."),
    ("neutral", "Утром весь город проснулся от громкого раската весеннего грома."),
    ("playful", "Только честно, ты ведь тоже заметил эту синюю точку?"),
    ("surprised", "Ничего себе! Да тут целая коллекция старых фотографий!"),
    ("sad", "Я немного расстроилась. Столько времени ушло на эту работу."),
    ("calm", "Давай я прочитаю тебе пару страниц, а ты пока закрой глаза."),
    ("focused", "Сейчас на экране два окна. Выбираю то, которое слева."),
    ("joy", "Получилось! Теперь можно посмотреть, как играет наша команда."),
    ("serious", "Я вижу, что изменились реквизиты. Перед оплатой лучше их уточнить."),
    ("curious", "Как думаешь, почему на этой странице пропали подписи под рисунками?"),
    ("playful", "Ага, вот в чём секрет! Сначала надо повернуть красный квадрат."),
    ("annoyed", "Да сколько же здесь одинаковых названий! Сейчас разберусь."),
    ("focused", "Открою календарь и сравню свободное время на ближайшие три дня."),
    ("neutral", "В общем списке пять человек, но за столом сидят только четверо."),
    ("calm", "Да, Широ на связи. Я хорошо тебя слышу, можешь продолжать."),
    ("neutral", "Старинные часы у входа в музей показывали ровно половину пятого."),
    ("playful", "А можно ещё один вопрос? Почему именно зелёный?"),
    ("joy", "Отличная новость! Нам привезли посылку на два дня раньше."),
    ("curious", "Ты просил напомнить про встречу во вторник или в среду?"),
    ("serious", "В приложении остался несохранённый текст. Подожди секунду."),
    ("neutral", "Прежде чем идти дальше, ребята решили проверить карту и компас."),
    ("calm", "Я тут. У нас ещё есть несколько минут, давай без спешки."),
)


def canonical(text):
    return "".join(c for c in text.casefold().replace("ё", "е") if c.isalpha())


def verified_count(prompts, source, reference):
    pending = {canonical(s) for _, s in prompts}
    if len(pending) != len(prompts):
        raise ValueError("duplicate challenge text")
    hashes = json.loads(reference.read_text())["shards"]
    count = 0
    for name, expected in hashes.items():
        path = source / name
        if digest(path) != expected:
            raise ValueError("changed training manifest")
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["manifest"].tobytes())
        for item in meta["examples"]:
            if canonical(item["stress"]) in pending:
                raise ValueError("challenge text found in corpus")
            count += 1
    return count


def score(judge, prompt, x):
    ref = clean(prompt).split()
    hyp = asr(judge.listener, x)
    padded = asr(judge.listener, np.pad(x, (5280, 0)))
    reference, within = timbre(resample_poly(x, 2, 3), judge.camp, judge.centroid)
    q = measure(x)
    return {
        "words": len(ref),
        "errors": edit(ref, hyp.split()),
        "errors_220": edit(ref, padded.split()),
        "last_word_error_220": int(ref[-1:] != padded.split()[-1:]),
        "hyp": hyp,
        "hyp_220": padded,
        "timbre": reference,
        "within": within,
        **{
            key: q[key]
            for key in SIGNAL
            + (
                "peak_dbfs",
                "p90_dbfs",
                "trailing_ms",
                "clicks",
                "break_count",
                "longest_pause_ms",
            )
        },
        **frication(x),
    }


def summarize(rows):
    fields = SIGNAL + (
        "timbre",
        "within",
        "trailing_ms",
        "length_ms",
        "leading_ms",
        "frication_ms",
        "frication_max_ms",
        "frication_change_db",
        "p90_dbfs",
        "longest_pause_ms",
    )
    return {
        "cases": len(rows),
        "exact": sum(r["errors"] == 0 for r in rows),
        "exact_220": sum(r["errors_220"] == 0 for r in rows),
        "with_clips": sum(r["clipped_pct"] > 0 for r in rows),
        "max_peak_dbfs": max(r["peak_dbfs"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "words",
                "errors",
                "errors_220",
                "last_word_error_220",
                "clicks",
                "frication_gaps",
                "break_count",
            )
        },
        "medians": {k: median(r[k] for r in rows) for k in fields},
        "speed": timing(rows),
    }


def paired(left, right):
    """Whole-utterance resampling, so samples inside a clip stay together."""
    if len(left) != len(right) or not left:
        raise ValueError("paired utterances required")
    out = {}
    random = np.random.default_rng(263)
    for k in (
        "errors",
        "errors_220",
        "hnr_db",
        "f0_hz",
        "span_st",
        "weak_core_pct",
        "sibilant_hf_p90_db",
        "timbre",
        "within",
        "length_ms",
        "first_ms",
    ):
        diff = np.asarray(
            [
                b[k] - a[k]
                for a, b in zip(left, right, strict=True)
                if a[k] is not None and b[k] is not None
            ]
        )
        if not len(diff):
            continue
        resampled = random.choice(diff, size=(5000, len(diff)), replace=True)
        agg = np.mean if k.startswith("errors") else np.median
        values = agg(resampled, axis=1)
        out[k] = {
            "n": len(diff),
            "positive": int((diff > 0).sum()),
            "negative": int((diff < 0).sum()),
            "delta": round(float(agg(diff)), 5),
            "interval": np.percentile(values, (2.5, 97.5)).round(5).tolist(),
        }
    return out


def run(args):
    cases = HOLDOUT if args.suite == "holdout" else CHALLENGE
    if args.suite == "office":
        cases = PROMPTS + [
            (kind, text) for kind in ("playful", "neutral") for text in UNSEEN
        ]
    count = (
        verified_count(cases, args.source, args.reference)
        if args.suite in ("challenge", "holdout")
        else None
    )
    setup = time.perf_counter()
    voices = {
        "adv1": PreviousVoice(args.legacy, threads=1),
        "cl15": DesktopVoice(
            args.base, threads=1, calibrated=False, articulation=False
        ),
        "articulated": DesktopVoice(args.base, threads=1, calibrated=False),
        "candidate": DesktopVoice(args.base, threads=1, calibrated=False),
    }
    candidate = voices["candidate"]
    candidate.profile = VoiceProfile.load(args.profile, candidate.identity)
    if candidate.profile is None:
        raise ValueError("incompatible candidate")
    warm = time.perf_counter() - setup
    if args.listen:
        args.listen.mkdir(parents=True, exist_ok=True)
    methods = list(voices)
    for voice in voices.values():
        synthesize(voice, "Так.")
    judge = Judge()
    rows = {key: [] for key in methods}
    report = {
        "scope": "Measured streaming int16 PCM, 24kHz, Linux CPU, one thread per graph, rotated order. No playback driver. Optional WAV copies add 200ms trailing silence after measurement.",
        "method": "adv1 uses old 3-step speech. Other variants use the same 4-step cl15. T-One at onset and with an extra 220ms of silence at recognizer input only. CAM++ cosines vs the existing local reference and between halves. Speed arrays are p50 and p95. Positive paired differences increase a metric. Error deltas are means per utterance, other deltas medians. Bootstrap 95% intervals, 5000 resamples by utterance, repeated office texts are dependent.",
        "suite": args.suite,
        "sampling": {"steps": 4, "temperature": 0.58, "time_exponent": 0.82},
        "reference_sha256": digest(args.reference) if count else None,
        "excluded_manifest_rows": count,
        "voices": {k: v.identity for k, v in voices.items()},
        "calibration_sha256": digest(args.profile),
        "total_load_ms": round(warm * 1000, 1),
        "cases": cases,
        "rows": rows,
    }
    for i, (style, text) in enumerate(cases):
        j = i % len(voices)
        for name in methods[j:] + methods[:j]:
            x, t = synthesize(voices[name], text, style)
            if args.listen:
                import soundfile as sf

                sf.write(
                    args.listen / f"{i + 1:02d}-{style}-{name}.wav",
                    np.pad(x, (0, 4800)),
                    24000,
                    subtype="PCM_16",
                )
            rows[name].append({**t, **score(judge, text, x)})
        print(
            i + 1,
            {
                k: (sum(r["errors"] for r in v), sum(r["errors_220"] for r in v))
                for k, v in rows.items()
            },
            flush=True,
        )
    report["summary"] = {k: summarize(v) for k, v in rows.items()}
    report["paired"] = {k: paired(rows[k], rows["candidate"]) for k in methods[:-1]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15" / "report.json")
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--legacy", type=Path, default=Path(".local/models"))
    p.add_argument(
        "--suite", choices=("challenge", "office", "holdout"), default="holdout"
    )
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--listen", type=Path)
    run(p.parse_args())


if __name__ == "__main__":
    main()
