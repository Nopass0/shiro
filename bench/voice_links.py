"""Evaluate pause and contour control on long Russian turns outside the training set.

WAVs contain the direct unpadded 24 kHz stream. The two recognition offsets
are averaged for each turn before bootstrap sampling. The same 64-frame
first block isolates synthesis changes from CPU-dependent block selection.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.voice_boundaries import RATE, cuts, gather
from bench.voice_challenge import score, verified_count
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track, runs
from bench.voice_noise import Judge
from shira.mel_sampler import DesktopVoice

TAGS = ("separate", "linked")

# These texts are outside the training set. Probes may inform follow-up work.
CHALLENGE = {
    "route": (
        "focused",
        "Я нарисую стрелку от входа в пещеру к ближайшему мосту и покажу тебе, где лучше всего спуститься к воде, чтобы не потерять половину здоровья.",
    ),
    "tower": (
        "curious",
        "Почему мы всякий раз возвращаемся к той же башне, хотя на карте между рекой и деревней отмечена совсем короткая тропинка?",
    ),
    "wait": (
        "calm",
        "Можно ещё минутку подождать, пока программа сохраняет результат. Я скажу тебе, когда появится новая строка в нижней части экрана.",
    ),
    "late": (
        "annoyed",
        "Мы ведь договорились о встрече ещё неделю назад, а приглашение почему-то до сих пор лежит в черновиках на другом компьютере.",
    ),
    "chess": (
        "serious",
        "Если сейчас разменять обе ладьи, чёрный король останется у самого края доски без защиты, но за пешкой всё равно придётся возвращаться.",
    ),
    "side": (
        "playful",
        "Может, поменяемся местами? Теперь ты будешь искать на фотографии чашку с трещиной, а я попробую подсказать, в какую сторону тебе смотреть.",
    ),
    "wave": (
        "surprised",
        "Ого, ты уже нашёл все детали с кусочками синего неба! Пока я разбирала зелёные веточки, у тебя получилась почти вся верхняя половина.",
    ),
    "guest": (
        "neutral",
        "За дверью как будто кто-то разговаривает. Я убавлю громкость музыки и на секунду замолчу, чтобы ты мог услышать, о чём там говорят.",
    ),
    "read": (
        "focused",
        "Справа от имени отправителя я вижу серый значок в форме скрепки. Показать тебе список вложений или открыть письмо в отдельном окне?",
    ),
    "angle": (
        "calm",
        "Поверни камеру немного влево и чуть ближе к экрану, иначе я не смогу уверенно прочитать самые мелкие слова над кнопкой подтверждения.",
    ),
    "task": (
        "neutral",
        "Я ошиблась в первом подсчёте, потому что дважды учла расходы за октябрь. Сейчас верну исходную формулу и проверю соседние ячейки.",
    ),
    "export": (
        "serious",
        "Сначала проверь, в какую папку программа собирается записать готовое видео, и только потом нажимай большую зелёную кнопку внизу.",
    ),
    "word": (
        "curious",
        "А помнишь, мы вчера спорили о произношении одного забавного слова? Мне кажется, я нашла подходящий пример в старом словаре твоей бабушки.",
    ),
    "snow": (
        "joy",
        "Посмотри, у нас за окном наконец-то пошёл настоящий снег! На крыше соседнего дома уже белеет тонкая полоска вдоль самого края.",
    ),
    "wind": (
        "sad",
        "Очень жаль, что запись оборвалась прямо на середине разговора. В конце остался только шум ветра и чей-то тихий голос на заднем плане.",
    ),
    "lost": (
        "focused",
        "В описании задачи нет ни слова о том, какой элемент считать первым. Давай сравним несколько примеров и проверим оба возможных варианта.",
    ),
    "camera": (
        "neutral",
        "Я вижу на экране небольшой прямоугольник с бледной надписью и двумя похожими кнопками под ней но нижний край пока закрыт твоей рукой",
    ),
    "mail": (
        "focused",
        "По твоей просьбе я отложу все письма с билетами на поезд в отдельную папку а в основном списке оставлю только сообщения от коллег за этот месяц",
    ),
    "desk": (
        "calm",
        "Как только ты закончишь работу над второй главой я могу открыть начало текста и прочитать его вслух чтобы ты услышал неудачные повторы",
    ),
    "keys": (
        "serious",
        "При каждом повороте направо я всё ещё слышу два коротких щелчка хотя ты нажимаешь клавишу один раз и сразу отпускаешь её",
    ),
    "missed": (
        "neutral",
        "Несколько минут назад ты говорил о встрече с друзьями возле старой станции но я не расслышала в какой день вы собираетесь туда поехать",
    ),
    "count": (
        "curious",
        "Как ты думаешь сколько времени нам понадобится чтобы без единой подсказки собрать из этих кусочков весь рисунок и найти на нём маленького котёнка",
    ),
    "note": (
        "focused",
        "Вместо длинного списка исправлений я подчеркну карандашом только те слова в которых есть ошибки и оставлю короткое пояснение на полях",
    ),
    "story": (
        "playful",
        "Я только хотела спросить как тебе удалось так быстро добраться до вершины а ты уже успел построить там маленький дом и посадить перед ним яблоню",
    ),
}


TRANSFER = {
    "panorama": (
        "focused",
        "Мне понадобится фотография верхней части монитора, иначе я не увижу, какую из двух похожих вкладок ты выбрал в самом начале.",
    ),
    "train": (
        "joy",
        "Нам достались два места у окна в самом начале вагона, и мы сможем смотреть, как солнце медленно поднимается над заснеженными крышами!",
    ),
    "coding": (
        "neutral",
        "Пока загружается программа, я расскажу о вчерашнем обновлении и покажу, как теперь выбрать другой язык для всплывающих подсказок.",
    ),
    "study": (
        "calm",
        "Не переживай, что у тебя не получилось прочитать всё с первого раза. Этот отрывок я тоже перечитала несколько раз, пока не поняла смысл.",
    ),
    "service": (
        "serious",
        "После сохранения отчёта сделай копию исходных данных на другом диске, чтобы можно было вернуться к ним в случае ошибки.",
    ),
    "accident": (
        "sad",
        "Мне очень жаль, что прощальная фотография получилась размытой, хотя на маленьком экране фотоаппарата казалось, что всё в порядке.",
    ),
    "hint": (
        "curious",
        "Может быть, попробуем начать с углов и оставить все кусочки одного цвета напоследок? Ты ведь не хочешь, чтобы я сразу подсказала ответ?",
    ),
    "travel": (
        "playful",
        "А знаешь, почему наш маленький кораблик упорно идёт ко дну, даже когда ты обращаешься с ним так осторожно и ласково?",
    ),
    "party": (
        "surprised",
        "Ого, ты успел украсить весь зал и даже придумал маленькие подарки гостям, пока я выбирала подходящую открытку для нашего именинника!",
    ),
    "storm": (
        "neutral",
        "В комнате зашумел дождь и мне показалось что ты сказал о перемене погоды но потом я различила только глухие удары по стеклу",
    ),
    "back": (
        "annoyed",
        "Мы уже третий раз открываем одну и ту же папку хотя ты только что сказал что нужную картинку сохранил на рабочем столе",
    ),
    "pencils": (
        "calm",
        "Я обведу зелёным карандашом строку с правильным ответом а остальные варианты пока оставлю на экране чтобы мы могли проверить их вместе",
    ),
    "station": (
        "focused",
        "От ближайшей станции подземной железной дороги надо идти вдоль площади в сторону реки и у светофора свернуть к старой пекарне",
    ),
    "chess": (
        "serious",
        "Я не стала бы забирать эту пешку потому что после размена у соперника остаётся возможность дать шах незащищённому королю",
    ),
    "shout": (
        "surprised",
        "Ты правда слышал крик во дворе, когда мы обсуждали новую игру, или это был какой-то странный звук из соседней комнаты?",
    ),
    "muted": (
        "focused",
        "Могу убрать подсказки на время записи, чтобы никто в комнате не отвлекался на посторонние звуки. На твоём экране всё видно?",
    ),
    "list": (
        "curious",
        "Скажи, ты хочешь, чтобы я ещё раз медленно прочитала весь список, или тебе достаточно услышать только фамилии тех, кто пришёл недавно?",
    ),
    "square": (
        "playful",
        "Пригляделась к последней картинке и наконец заметила смешного медвежонка, который выглядывает из окна маленького домика в самом центре!",
    ),
    "bus": (
        "neutral",
        "Время отправления нашего автобуса поменяли ещё в начале недели, но в сообщении от организатора остались прежние дата и время.",
    ),
    "fruit": (
        "calm",
        "На фотографии я вижу синюю чашку с белыми цветами и две тарелки. В левой лежат зелёные груши, а в правой осталось только одно яблоко.",
    ),
    "missing": (
        "sad",
        "В прошлой записи вы вместе смеялись над этой историей, а теперь мне удалось разобрать лишь несколько тихих слов в самом начале.",
    ),
    "mail": (
        "focused",
        "Сначала соберу все письма от участников встречи в новую папку, а затем проверю, какие из вложений тебе уже удалось сохранить на диске.",
    ),
    "mirror": (
        "curious",
        "Мы можем пока оставить изображение в этом положении, чтобы ты успел спокойно рассмотреть каждую деталь. Тебе хорошо видно?",
    ),
    "quick": (
        "joy",
        "Ты справился с последним заданием гораздо быстрее меня, хотя я с самого начала знала, где именно спрятана недостающая часть картинки!",
    ),
    "quiet": (
        "serious",
        "Я могу на время убрать звук в приложении и показать ход проверки только на экране. Ты сможешь следить за сообщениями, если будет тихо?",
    ),
    "cost": (
        "neutral",
        "Проверила каждую строку, кроме последней, и нашла две одинаковые записи о покупке билетов на утренний сеанс в субботу.",
    ),
    "mark": (
        "focused",
        "Все важные места я отметила тонкой линией и увеличила фрагмент со схемой маршрута, чтобы ты мог рассмотреть мелкие надписи. Так понятно?",
    ),
    "books": (
        "playful",
        "Ого, да у тебя на книжной полке целая библиотека, и чуть ли не на каждой обложке я вижу портрет одного и того же забавного лиса!",
    ),
    "same": (
        "calm",
        "Хорошо, я останусь рядом и буду молчать, пока ты дочитаешь последнюю страницу. Просто позови меня, когда понадобится помощь.",
    ),
    "action": (
        "neutral",
        "На общем экране открылся новый документ с предложением проверить адрес и дату встречи, а рядом с ним появилась кнопка для ответа.",
    ),
}


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=float)
        + "\n",
        encoding="utf-8",
    )


def render(base, work, source, prompts):
    checked = verified_count(prompts.values(), source, source / "cl15/report.json")
    voice = DesktopVoice(base, threads=1, numbers=False)
    if not (voice.clusters and voice.boundaries):
        raise ValueError("install matching cl15 and all voice profiles")
    voice.fast_cpu = False
    list(voice.stream("Можно начинать."))
    results = {tag: {} for tag in TAGS}
    for tag in TAGS:
        (work / tag).mkdir(parents=True, exist_ok=True)
    for i, (key, (style, text)) in enumerate(prompts.items()):
        for tag in TAGS[:: (-1 if i % 2 else 1)]:
            voice.links = tag == "linked"
            y, info = gather(voice, style, text)
            cuts(y, info["parts"])
            path = work / tag / f"{key}.wav"
            sf.write(path, y, RATE, subtype="PCM_16")
            results[tag][key] = {"hash": digest(path), **info}
        print(key, flush=True)
    meta = {
        "source": voice.identity,
        "train_checked": checked,
        "boundary_hash": digest(base / "voice_boundaries.npz"),
    }
    save(work / "raw.json", {"meta": meta, "results": results})


def boundary_stats(x, parts):
    """Both sides use up to 16 voiced bins within 650 ms of the cut."""
    signal = mono(x, RATE)
    level, threshold = levels(signal)
    f = pitch_track(signal, threshold)
    voiced = np.flatnonzero((f >= 120) & (f < 450))
    for boundary in parts[:-1]:
        center = round(boundary["at"] / 240) - 2
        left = voiced[(center - 65 <= voiced) & (voiced < center)][-16:]
        right = voiced[(center <= voiced) & (voiced < center + 65)][:16]
        if min(len(left), len(right)) < 5:
            continue
        pitch = 12 * np.log2(np.median(f[right]) / np.median(f[left]))
        db = np.median(level[right + 2]) - np.median(level[left + 2])
        boundary.update(pitch_st=round(float(pitch), 4), level_db=round(float(db), 4))
    # Deep, short internal dips can be articulation as well as breaks.
    dips = 0
    limit = np.percentile(level, 90) - 15
    for a, b in runs(level <= threshold):
        if (
            a >= 4
            and b + 5 <= len(level)
            and 4 <= b - a < 16
            and min(max(level[a - 4 : a]), max(level[b : b + 5])) >= limit
        ):
            dips += 10 * (b - a)
    # 80 ms / 80 ms / 80 ms over voiced windows. A straight rise
    # or fall cancels. Skip windows that cross a substantial pause.
    width = 8
    if len(voiced) < 3 * width:
        return {"dips_ms": dips}
    mid = np.lib.stride_tricks.sliding_window_view(12 * np.log2(f[voiced] / 245), width)
    notes = np.median(mid, axis=-1)
    residual = notes[width:-width] - 0.5 * (notes[: -2 * width] + notes[2 * width :])
    nearby = (voiced[3 * width - 1 :] - voiced[: 1 - 3 * width]) < 3 * width + 18
    if not nearby.any():
        return {"dips_ms": dips}
    return {
        "dips_ms": dips,
        "local_st_p95": round(float(np.percentile(np.abs(residual[nearby]), 95)), 5),
    }


def assess(work, prompts):
    raw = json.loads((work / "raw.json").read_text(encoding="utf-8"))
    judge = Judge()
    for key, (style, text) in prompts.items():
        for tag in TAGS:
            record = raw["results"][tag][key]
            path = work / tag / f"{key}.wav"
            if digest(path) != record["hash"] or (record["style"], record["text"]) != (
                style,
                text,
            ):
                raise ValueError("mismatched held-out prompt or PCM")
            x, sr = sf.read(path, dtype="float32")
            if sr != RATE or x.ndim != 1:
                raise ValueError("mono 24 kHz expected")
            record.update(score(judge, text, x))
            record.update(boundary_stats(x, record["parts"]))
        print(
            key,
            [
                (rows[key]["errors"], rows[key]["errors_220"])
                for rows in raw["results"].values()
            ],
            flush=True,
        )
        save(work / "scored.json", raw)
    return raw


def percentiles(items):
    items = list(items)
    if not items:
        return None
    p = np.percentile(items, [50, 90, 95]).round(4)
    return dict(zip(("median", "p90", "p95"), p.tolist(), strict=True))


def summary(group):
    records = list(group.values())
    joins = [p for row in records for p in row["parts"][:-1]]

    def by_kind(edges):
        scored = [p for p in edges if "pitch_st" in p]
        return {
            "count": len(edges),
            "measured": len(scored),
            "pitch_st": percentiles(abs(p["pitch_st"]) for p in scored),
            "level_db": percentiles(abs(p["level_db"]) for p in scored),
            "gap_ms": percentiles(p["gap"] for p in edges),
            "loud_edges": sum(p["last_rms_db"] > -23 for p in edges),
        }

    fields = (
        "timbre",
        "within",
        "f0_hz",
        "span_st",
        "hnr_db",
        "cpu_first",
        "cpu_required",
        "cpu_rtf",
        "duration",
        "local_st_p95",
        "dips_ms",
    )
    totals = (
        "words",
        "errors",
        "errors_220",
        "last_word_error_220",
        "clicks",
        "break_count",
    )
    return {
        "turns": len(records),
        **{k: int(sum(r[k] for r in records)) for k in totals},
        "clipped": sum(r["clipped_pct"] > 0 for r in records),
        "all_joins": by_kind(joins),
        "commas": by_kind([p for p in joins if p["text"].endswith(",")]),
        "metrics": {
            k: percentiles(r[k] for r in records if r.get(k) is not None)
            for k in fields
        },
    }


def paired(left, right):
    """Resample whole turn pairs, preserving both ASR offsets and all cuts."""
    if set(left) != set(right) or not left:
        raise ValueError("need matched utterances")
    rng = np.random.default_rng(3107)
    pairs = list(zip(left.values(), (right[key] for key in left), strict=True))
    n = len(pairs)
    sample = rng.integers(0, n, size=(10000, n))
    delta = {}

    def describe(observed, bootstrap):
        return {
            "value": round(float(observed), 5),
            "interval_95": np.percentile(bootstrap, (2.5, 97.5)).round(5).tolist(),
        }

    words = np.array([a["words"] for a, _ in pairs])
    if any(a["words"] != b["words"] for a, b in pairs):
        raise ValueError("word counts disagree")
    err = np.array(
        [
            0.5 * (b["errors"] - a["errors"] + b["errors_220"] - a["errors_220"])
            for a, b in pairs
        ]
    )
    delta["wer_points"] = describe(
        100 * err.sum() / words.sum(), 100 * err[sample].sum(1) / words[sample].sum(1)
    )
    for k in (
        "timbre",
        "within",
        "hnr_db",
        "span_st",
        "local_st_p95",
        "cpu_first",
        "cpu_rtf",
        "dips_ms",
    ):
        if all(a.get(k) is not None and b.get(k) is not None for a, b in pairs):
            diff = np.array([b[k] - a[k] for a, b in pairs])
            delta[k] = describe(np.median(diff), np.median(diff[sample], axis=1))
    return delta


def matching(left, right):
    """Match an actual comma seam by letter offset, independent of accents."""

    def identify(rows):
        out = {}
        for key, row in rows.items():
            count = 0
            for part in row["parts"][:-1]:
                count += len(re.sub("[^а-яё]+", "", part["text"]))
                if "pitch_st" in part and part["text"].endswith(","):
                    out[(key, count)] = part
        return out

    a, b = identify(left), identify(right)
    keys = sorted(a.keys() & b.keys())
    result = {
        "pairs": len(keys),
        "only_separate": len(a) - len(keys),
        "only_linked": len(b) - len(keys),
    }
    if not keys:
        return result
    for name in ("pitch_st", "level_db", "gap"):
        x, y = [np.array([abs(group[k][name]) for k in keys]) for group in (a, b)]
        result[name] = {
            "separate": percentiles(x),
            "linked": percentiles(y),
            "lower": int(np.sum(y < x)),
            "higher": int(np.sum(y > x)),
            "median_difference": round(float(np.median(y - x)), 4),
        }
    return result


def report(raw, path, prompts):
    results = raw["results"]
    output = {
        **raw["meta"],
        "block": 64,
        "threads": 1,
        "prompt_keys": list(prompts),
        **{k: summary(group) for k, group in results.items()},
        "paired": paired(*(results[tag] for tag in TAGS)),
        "same_comma": matching(*(results[tag] for tag in TAGS)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, output)
    for tag in TAGS:
        g = output[tag]
        print(tag, g["errors"], g["errors_220"], g["commas"])
    print(output["paired"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--transfer", action="store_true", help="reserved long-turn set"
    )
    args = parser.parse_args()
    prompts = TRANSFER if args.transfer else CHALLENGE
    render(args.base, args.work, args.source, prompts)
    output = args.out or Path("reports") / (
        "voice_links_transfer.json" if args.transfer else "voice_links.json"
    )
    report(assess(args.work, prompts), output, prompts)


if __name__ == "__main__":
    main()
