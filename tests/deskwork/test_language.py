"""The free-form training vocabulary stays separate from the public challenge."""

import re

from bench.deskwork import trajectory
from bench.deskwork.language import PHRASES


def grams(text, n=4):
    words = re.findall(r"[а-яa-z]+", text.casefold().replace("ё", "е"))
    return {tuple(words[i : i + n]) for i in range(len(words) + 1 - n)}


def test_dictionary_options_and_development_separation():
    examples = []
    labels = set()
    assert len(PHRASES) == 11
    for stage, options in PHRASES.items():
        for choice, lines in options.items():
            assert 12 <= len(lines) <= 20
            assert all(s.strip() == s and re.search("[а-я]", s) for s in lines)
            labels.add(f"sheet.{stage}.{choice}")
            examples.extend(lines)
    assert len(labels) == 34
    assert len({s.casefold() for s in examples}) == len(examples)
    words = set().union(*(grams(s) for s in examples))
    witnessed = set()
    for i in range(120):
        trace = list(trajectory(i % 24, 670000 + i, wording=3))
        state = trace[-1][0]
        for text in [
            state["task"],
            state["facts"]["letter"],
            state["facts"]["document"],
        ]:
            assert not (grams(text) & words)
        witnessed.update(gold for _, gold in trace)
    assert labels <= witnessed
