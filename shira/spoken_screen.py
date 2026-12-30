"""Read-only voice to caption alignment, scoped to one foreground frame."""

from __future__ import annotations

from .point_speech import MAX_WORDS, PointSpeech, decode, label
from .watch import captions, check, distinct, private, verdict

TARGET = "Подсказка голосом"


def result(message, *, item=None, protected=False):
    return dict(
        verdict(message, target=TARGET, item=item, protected=protected),
        source="spoken-label",
        hint=True,
    )


VISUAL = str.maketrans("abekmhopctyx", "авекмнорстух")


def glyphs(s):
    # Restoring lookalikes in mixed-script OCR helps Russian words like
    # "k реестру". All-Latin acronyms may mean something quite different.
    s = s.lower()
    if any("а" <= c <= "я" or c == "ё" for c in s):
        return s.translate(VISUAL)
    return s


def candidates(parts):
    """Keep the same label at different locations. It makes a cue ambiguous."""
    return [
        (*item[:4], name, item[5])
        for item in distinct(captions(parts))
        if (name := label(glyphs(item[4])))
    ]


def rank(net, raw, scores, items):
    if not 1 <= len(items) <= MAX_WORDS:
        return result(
            "На экране много текста. Можно сузить окно."
            if items
            else "Не удалось прочитать подписи."
        )
    answer = net.pick(raw, scores, [item[4] for item in items])
    if answer is not None:
        index, prob = answer
        x, y, r, b, _, confidence = items[index]
        if confidence >= 0.72:
            return result(
                "Похоже, здесь. Проверь подсказку.",
                item=(x, y, r, b, TARGET, min(confidence, prob)),
            )
    return result("Не уверена. Скажи «покажи» и точную надпись.")


def search(watch, frame, packet, cancel=lambda: False):
    stream = packet.get("stream")
    utterance = packet.get("spoken")
    if (
        packet.get("target") != TARGET
        or packet.get("hint") is not True
        or "choose_row" in packet
        or type(stream) is not int
        or not 0 < stream < 2**64
        or not isinstance(utterance, dict)
        or set(utterance) != {"raw", "data"}
    ):
        watch.reset()
        raise ValueError("spoken frame")
    raw = utterance["raw"]
    scores = decode(raw, utterance["data"])
    if scores is None:
        watch.reset()
        raise ValueError("spoken evidence")
    # Only the OCR cache may cross turns on the same stream. Never reuse a
    # verdict, words or per-frame probabilities, even for identical pixels.
    state = (stream, frame.shape, TARGET, "spoken")
    if state != watch.stream:
        watch.reset()
        watch.stream = state
    check(cancel)
    parts = watch.index(frame, cancel)
    check(cancel)
    if not watch.index.complete:
        watch.reset()
        return result("На экране много текста. Можно сузить окно.")
    if private(parts) or private([(*p[:4], glyphs(p[4]), p[5]) for p in parts]):
        watch.reset()
        return result("В окне могут быть личные данные.", protected=True)
    if watch.spoken is None:
        watch.spoken = PointSpeech(watch.models / "point_speech.npz")
    answer = rank(watch.spoken, raw, scores, candidates(parts))
    check(cancel)
    return answer
