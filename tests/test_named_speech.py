import functools
import operator
from types import SimpleNamespace

import numpy as np
import pytest

from bench.names_data import PAIR, plan
from shira import excerpt
from shira.doc_reader import Finding
from shira.duplex import Decoder
from shira.named_speech import (
    ALPHABET,
    BLANK,
    FILE,
    choice,
    encode,
    revise,
    scores,
    suffix,
    sum_paths,
    transcript,
)
from shira.race_ear import ctc

DOCUMENT = "Проект «Озеро». Бюджет 100 рублей. Проект «Озеро 2». Бюджет 250 рублей."
Q = "какой бюджет проекта озеро"


def near(text):
    d = np.full((len(text) * 2 + 1, 35), -15.0, np.float32)
    d[0::2, BLANK] = 0.0
    for n, c in enumerate(text):
        d[n * 2 + 1, ALPHABET.index(c)] = 0.0
    return d


def wire(q):
    return encode(q, [near(q)])


def test_nonpersistent_ctc_and_noise():
    q = Q + " два"
    scores0 = near(q)
    names = (q, Q, Q + "а")
    assert transcript(scores0) == q
    assert np.allclose(ctc(scores0, names), sum_paths(scores0, names))
    assert np.array_equal(scores(wire(q)), scores0)
    assert scores("oops" * 1000) is None
    assert encode(q, [np.ones((181, 35))]) is None
    assert encode(q, [np.full((40, 35), np.nan)]) is None
    assert scores("") is None


@pytest.mark.parametrize(
    "q",
    [
        "открой проект озеро",
        "назови бюджет не проекта озеро",
        "сколько у проекта озеро или гора",
        "какой бюджет проекта озеро 2",
        "какой бюджет проекта озеро а не море",
        "сколько потратили",
        "сколько потратили на проект abc",
        "какой бюджет проекта озеро\n",
    ],
)
def test_never_rewrite_general_queries(q):
    assert not suffix(q) and encode(q, [near(Q)]) is None


def test_numbers_and_duplicates(tmp_path):
    assert revise(Q, DOCUMENT, wire(Q), tmp_path) == (
        "какой бюджет проекта «Озеро»",
        "Озеро",
        False,
    )
    q = Q + " два"
    assert revise(q, DOCUMENT, wire(q), tmp_path) == (
        "какой бюджет проекта «Озеро 2»",
        "Озеро 2",
        False,
    )
    assert revise(q, DOCUMENT, wire(Q), tmp_path) is None
    assert revise(q, DOCUMENT.replace("Озеро 2", "Озеро 1"), wire(q), tmp_path) is None
    assert revise(Q, DOCUMENT.replace("Озеро 2", "Озеро"), wire(Q), tmp_path) is None
    assert (
        revise(Q, DOCUMENT.replace("Озеро».", "Озеро 1»."), wire(Q), tmp_path) is None
    )
    assert revise(Q, DOCUMENT, wire(Q + " два"), tmp_path) is None
    # Do not insert or lose a number even when the main name is very close.
    assert choice(Q, ["Озера 2"], near(Q)) is None
    assert choice(q, ["Озеро"], near(q)) is None


def test_recovery_requires_model_and_bound_to_visible_file(tmp_path):
    q = Q[:-1] + "а"
    assert revise(q, DOCUMENT, wire(q), tmp_path) is None
    weights = tmp_path / FILE
    np.savez_compressed(weights, beta=np.zeros(20), cut=-1.0)
    assert revise(q, DOCUMENT, wire(q), tmp_path) == (
        "какой бюджет проекта «Озеро»",
        "Озеро",
        True,
    )
    np.savez_compressed(weights, beta=np.zeros(20), cut=1.0)
    assert revise(q, DOCUMENT, wire(q), tmp_path) is None
    np.savez_compressed(weights, beta=np.full(20, np.nan), cut=1.0)
    assert revise(q, DOCUMENT, wire(q), tmp_path) is None


def test_do_not_reuse_utterance_on_another_file_or_keep_acoustic_values(tmp_path):
    seen = []
    calls = []

    def pick(q, context, cancel):
        calls.append(q)
        a = context.index("250 рублей")
        return Finding(a, a + len("250 рублей"), "record")

    app = SimpleNamespace(
        models=tmp_path,
        doc_reader=SimpleNamespace(predict=pick),
        send=lambda e, **v: seen.append(v),
    )
    for q, hint, want in [
        (Q + " два", wire(Q + " два"), "Озеро 2"),
        (Q, wire(Q + " два"), None),
        (Q, None, None),
    ]:
        msg = {
            "id": 5,
            "excerpt": DOCUMENT,
            "extract": True,
            "query": q,
            "from_mic": True,
            "file_scores": hint,
        }
        excerpt.explain(app, msg, lambda: False)
        assert seen[-1].get("selected") == want
        assert seen[-1]["error"] == bool(not want)
        assert msg == {"id": 5}
    assert calls == ["какой бюджет проекта «Озеро 2»"]
    assert seen[0]["text"] == "250 рублей"


def test_trace_taken_only_in_file_mode():
    class Net:
        def reset(self):
            self.turn_scores = None
            self.quiet = 24
            self.frames = 7
            self.buffer = Q

        def recognize(self, x):
            if self.turn_scores is not None and not self.turn_scores:
                self.turn_scores.append(near(Q))
            return Q

    hits = []
    d = Decoder(Net(), hits.append)
    for mode in ["document", None, "chat", None]:
        d.consume(("start", 51, mode))
        d.consume(("finish", 51, (0, False)))
        assert hits[-1]["event"] == "heard"
        assert ("file_scores" in hits[-1]) == (mode == "document")
        assert d.net.turn_scores is None


def test_names_splits_disjoint_and_seeded():
    names = [s.replace("|", " ").split() for s in PAIR.values()]
    assert sum(map(len, names)) == len(set(functools.reduce(operator.iadd, names, [])))
    assert len(list(plan("train", "denis"))) == 360
    assert len(list(plan("held", "dmitri"))) == 256


def test_clarification_is_a_local_choice_and_never_carries_over(tmp_path):
    from shira.named_speech import confirm, options

    old = Q[:-1] + "а"
    assert options(old, DOCUMENT, wire(old)) == ["Озеро", "Озеро 2"]
    assert options(old, DOCUMENT, wire(Q)) == []
    assert options(old, DOCUMENT.replace("Озеро 2", "Озеро"), wire(old)) == []
    assert options(old, DOCUMENT.replace("Проект", "Папка"), wire(old)) == []
    assert options(old, DOCUMENT.replace("Озеро 2", "Счёт 584250990"), wire(old)) == []
    for idx in (None, False, True, 1.0, "0", -1, 2, 7):
        assert confirm(old, DOCUMENT, idx) is None
    assert confirm(old, DOCUMENT, 1) == (
        "какой бюджет проекта «Озеро 2»",
        "Озеро 2",
        False,
    )
    replies = []
    seen = []

    def predict(query, context, cancel):
        seen.append(query)
        i = context.index("250 рублей")
        return Finding(i, i + 10, "record")

    app = SimpleNamespace(
        models=tmp_path,
        doc_reader=SimpleNamespace(predict=predict),
        send=lambda e, **v: replies.append(v),
    )
    obj = {
        "id": 6,
        "excerpt": DOCUMENT,
        "extract": True,
        "query": old,
        "from_mic": True,
        "file_scores": wire(old),
    }
    excerpt.explain(app, obj, lambda: False)
    assert (
        not seen and obj == {"id": 6} and replies[0]["choices"] == ["Озеро", "Озеро 2"]
    )
    obj = {
        "id": 7,
        "excerpt": DOCUMENT,
        "query": old,
        "extract": True,
        "from_mic": True,
        "selection": 1,
    }
    excerpt.explain(app, obj, lambda: False)
    assert seen == ["какой бюджет проекта «Озеро 2»"]
    assert replies[-1]["selected"] == "Озеро 2" and "choices" not in replies[-1]
    assert replies[-1]["text"] == "250 рублей" and obj == {"id": 7}
