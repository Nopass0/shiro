"""Compare readings of HH:MM on identical utterances with local synthesis and local ASR."""

from pathlib import Path
import argparse, json
from time import perf_counter
import numpy as np
from scipy.signal import resample_poly
from shira.hearing import Listener
from shira.mel_sampler import DesktopVoice
from shira.ru_front import _CLOCK, _clock, _cardinal, _form, _UNITS
from bench.phrase_listen import save
from bench.phrase_lead import words, lev

FRAMES = (
    "Встреча завтра в {}.",
    "Я перезвоню в {}.",
    "Предлагаю созвониться в среду в {}.",
    "Напоминаю, что занятие в понедельник в {}.",
    "Встречу перенесли на четверг в {}.",
    "Здравствуйте! Подтверждаю консультацию сегодня в {}.",
)
NEXT = (
    "Собеседование пройдёт в пятницу в {}.",
    "Я буду на связи завтра в {}.",
    "Давай встретимся в {}.",
    "Извините, я не смогу прийти в {}.",
    "Можно перенести звонок на вторник в {}?",
    "Договорились. Жду вас в {}.",
)


def full(m):
    h, k = map(int, m.groups())
    if h == 1:
        base = "час"
    else:
        base = _cardinal(h) + " " + _UNITS["ч"][1 + _form(h)]
    if k:
        base += (
            " "
            + _cardinal(k, "f")
            + " "
            + ("минуту" if _form(k) == 0 else _UNITS["мин"][1 + _form(k)])
        )
    return base.replace("одна минуту", "одну минуту")


def render(text, m):
    if m == "short":
        return text
    if m == "full":
        return _CLOCK.sub(full, text)
    raise ValueError


def items(held):
    if held:
        for k in range(60):
            h = (k * 7 + 19) % 24
            yield NEXT[(k // 10 + 3 * k) % 6], h, k
    else:
        for r in range(8):
            for j, k in enumerate((45, 25, 55, 35, 45, 40, 15, 20, 5)):
                yield FRAMES[(r + j) % 6], 6 + (r * 5 + 3 * j) % 17, k


NUMS = set(("ноль час одну две " + " ".join(_cardinal(i) for i in range(60))).split())


def numbers(text):
    return [x for x in words(text) if x in NUMS]


def evaluate(a):
    a.cache.mkdir(exist_ok=True, parents=True)
    from bench.phrase_assets import verify

    manifest = verify(a.base, a.cache, create=True)
    engine = DesktopVoice(a.base, threads=1, turn_pauses=True)
    listener = Listener(a.base, threads=1, with_events=False)
    list(engine.stream("Начнём с самого важного."))
    result = []
    for i, (frame, h, k) in enumerate(items(a.held)):
        text = frame.format(f"{h:02}:{k:02}")
        for mode in a.modes:
            name = f"{i:03}-{mode}"
            sent = render(text, mode)
            s = perf_counter()
            packet = []
            for pcm in engine.stream(
                sent, style="neutral", rate=1.0, expression={}, seed=None
            ):
                if not packet:
                    first = 1000 * (perf_counter() - s)
                packet.append(pcm)
            x = np.concatenate(packet)
            speed = 1000 * (perf_counter() - s)
            if a.keep or i < 15:
                save(a.cache / (name + ".wav"), x)
            truth = _CLOCK.sub(_clock, sent)
            audio = (
                np.rint(resample_poly(x.astype("f"), 2, 3))
                .clip(-32768, 32767)
                .astype("<i2")
            )
            trans = []
            for ms in a.pad:
                heard = listener.transcribe(np.pad(audio, (ms * 16, 0)))
                trans.append(
                    dict(
                        ms=ms,
                        heard=heard,
                        exact=numbers(heard) == numbers(truth),
                        edits=lev(words(heard), words(truth)),
                    )
                )
            result.append(
                dict(
                    i=i,
                    mode=mode,
                    text=sent,
                    gold=truth,
                    k=k,
                    h=h,
                    first_ms=round(first, 2),
                    synth_ms=round(speed, 2),
                    seconds=round(len(x) / 24000, 4),
                    transcripts=trans,
                )
            )
        if i % 6 == 5:
            print(i, score(result), flush=True)
            (a.cache / "cache.json").write_text(
                json.dumps(result, ensure_ascii=False), encoding="utf8"
            )
    final = dict(assets=manifest, held=a.held, summary=score(result), records=result)
    a.out.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def score(result):
    out = {}
    for m in sorted({r["mode"] for r in result}):
        s = [r for r in result if r["mode"] == m]
        p = np.array([[x["exact"] for x in r["transcripts"]] for r in s])
        out[m] = dict(
            n=len(s),
            exact=p.sum(0).tolist(),
            correct_all=int(p.all(1).sum()),
            average_duration=round(float(np.mean([r["seconds"] for r in s])), 3),
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--modes", nargs="+", default=["short", "full"])
    p.add_argument("--held", action="store_true")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--pad", nargs="+", type=int, default=[192, 320])
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
