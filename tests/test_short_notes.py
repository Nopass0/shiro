import random

from bench.short_notes import HOUSE, SCENES, SLOTS, generate, slots
from bench.span_data import digest


def test_questions_and_surface_forms_do_not_overlap():
    for topic in SCENES + [HOUSE]:
        assert len({f.kind for f in topic}) == len(topic)
        for f in topic:
            assert len(f.forms) >= 2 and len(f.questions) >= 2
            assert f.questions[-1] not in f.questions[:-1]
            assert f.forms[-1] not in f.forms[:-1]
            for form in f.forms:
                assert form.count("[]") == 1 and form.count("~") <= 1
            assert f.kind in SLOTS or f.kind == "money"
    assert HOUSE not in SCENES
    for kind in SLOTS:
        values = SLOTS[kind].split("|")
        assert len(set(values)) == len(values)
        n = max(2, len(values) // 5)
        for dev, allowed in [(True, values[-n:]), (False, values[:-n])]:
            for i in range(8):
                x, y = slots(random.Random(i), kind, dev)
                assert x != y and x in allowed and y in allowed


def test_short_notes_roundtrip():
    sets = [generate(1300, dev) for dev in (False, True)]
    assert len({e.context for ds in sets for e in ds}) == 2600
    assert generate(80) == sets[0][:80]
    for ds in sets:
        assert 300 < sum(not e.answers for e in ds) < 500
        for item in ds:
            assert item.document == digest(item.context)
            assert item.question.endswith("?")
            assert not any(x in item.context for x in ("[]", "~"))
            assert len(item.answers) <= 1
            for a, b in item.answers:
                assert 0 <= a < b <= len(item.context)
                quote = item.context[a:b]
                assert quote == quote.strip() and item.context.count(quote) == 1
