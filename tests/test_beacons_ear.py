"""Scope of the moving-beacons grammar plus portable runtime discovery."""

from types import SimpleNamespace

import numpy as np
import pytest

from shira.beacons_ear import MODE, vote
from shira.duplex import Decoder
from shira.race_ear import ALPHABET


def tape(text):
    x = np.full(((len(text) * 2 + 17) // 10 * 10, 35), -25.0, dtype=np.float32)
    x[:, -1] = 0
    for i, c in enumerate(text):
        x[3 + i * 2, -1] = -24.0
        x[3 + i * 2, ALPHABET.index(c)] = 0.0
    return list(x.reshape((-1, 10, 35)))


def test_commands_and_questions_are_disjoint():
    objects = (
        "бирюзовое кольцо",
        "бирюзовый плюс",
        "желтое кольцо",
        "желтый плюс",
        "алое кольцо",
        "алый плюс",
        "красное кольцо",
        "красный плюс",
    )
    for verb in ("теперь", "выбери", "дальше"):
        for i, name in enumerate(objects):
            q = f"{verb} {name}"
            assert vote(q, tape(q)) == (100, 101, 102, 103, 104, 105, 104, 105)[i]
    for slot, q in [
        (108, "что ты ищешь"),
        (109, "сколько осталось"),
        (110, "сколько прыжков"),
    ]:
        assert vote(q, tape(q)) == slot


def test_negative_and_noncommands_cannot_select():
    q = "теперь красный плюс"
    for alt in (
        "не " + q,
        "не" + q,
        "без " + q,
        "теперь не красный плюс",
        "нет красный плюс",
        "теперь красный груз",
        "выберем красный плюс",
        "теперь красный",
        "стоп",
        "мне нравится красный плюс",
        "красный плюс",
        "теперь красный минус",
        "выбери синий плюс",
        "теперь алый плед",
    ):
        assert vote(alt, tape(alt)) is None
        assert vote(q, tape(alt)) is None
    assert vote("выбери малый плюс", tape("выбери алый плюс")) is None
    assert vote("выперекрасное котцо", tape("выбери красное кольцо")) is None
    assert vote("не " + q, tape(q)) is None
    assert vote("теперь криптовалюта", tape(q)) is None


def test_brake_is_local_and_short_competing_nouns_are_not_brakes():
    for word, expected in (("пауза", "паза"), ("стой", "стойв"), ("стоп", "стопы")):
        assert vote(expected, tape(word)) == 111
    for other in ("стойка", "поза", "пазл", "позже", "стою"):
        assert vote(other, tape(other)) is None


def test_missing_uncertain_or_invalid_audio_evidence():
    raw = "выбери алое кольцо"
    for bad in (
        None,
        [],
        [np.zeros((10, 34))],
        [np.zeros((10, 35))],
        tape(raw) * 4,
        [np.full((10, 35), np.nan)],
    ):
        assert vote(raw, bad) is None
    a, b = tape("теперь красный плюс"), tape("теперь красный груз")
    assert (
        vote(
            "теперь красный плюс", [np.maximum(x, y) for x, y in zip(a, b, strict=True)]
        )
        is None
    )


def test_decision_belongs_to_the_active_turn_only():
    q = "дальше желтый плюс"
    heard = []
    net = SimpleNamespace(
        reset=lambda: None, buffer=q, quiet=64, frames=6, recognize=lambda x: q
    )
    dec = Decoder(net, heard.append)
    for i, (scope, trigger, blocks) in enumerate(
        (
            (MODE + 4, 0, tape(q)),
            (MODE + 4, 3, tape(q)),
            (MODE + 4, 0, None),
            (None, 0, tape(q)),
            (47, 0, tape(q)),
        )
    ):
        dec.consume(("start", i, scope))
        net.turn_scores = blocks
        dec.consume(("finish", i + 1, (0, False)))
        dec.consume(("finish", i, (trigger, False)))
    assert len(heard) == 5
    assert all(e["text"] == q for e in heard)
    assert [e.get("race_vote") for e in heard] == [103, None, None, None, None]
    assert [e.get("race") for e in heard] == [MODE + 4, MODE + 4, MODE + 4, None, 47]


@pytest.mark.parametrize("nano", [True, False])
def test_runtime_imports_beacon_decisions_without_training(nano):
    from scripts.package_windows import modules

    writes = {}
    dest = SimpleNamespace(source=lambda path: None, write=writes.__setitem__)
    modules(dest, nano)
    for name in ("beacons_ear", "duplex", "race_prefix", "race_gate", "race_ear"):
        assert "shira/" + name + ".py" in writes
    assert all(not path.startswith("bench/") for path in writes)
