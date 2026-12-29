"""Restrict acoustic repairs to one active slalom turn."""

import numpy as np

from .race_ear import ALPHABET, ctc, evidence, intent, trim_outer_spaces
from .race_prefix import marginal

# An imperative can differ from an observation by one final consonant.
# Use the same suffix for the matched target and its non-imperative forms.
INFLECTIONS = {
    "смени": ("сменив", "сменил", "сменила", "сменю", "сменить", "сменит"),
    "поменяй": ("поменяю", "поменял", "поменяла", "поменяет", "поменять"),
    "чередуй": ("чередую", "чередует", "чередуют", "чередуем", "чередуя"),
    "меняй": ("меняю", "меняет", "меняют", "меняем", "меняя", "менял"),
    "выбери": ("выберем", "выберу", "выберет", "выбираю"),
    "оставь": ("оставив", "оставил", "оставила", "оставлю", "оставит"),
}


def uncertain_prefix(raw, target, logp):
    """Compare the whole command with the same words after a weak negation.

    Time reversal commutes with CTC collapse, including repeated letters.
    Starting at the last frame shares the long identical suffix in the trie.
    """
    first = raw.split()[0]
    if len(first) == 1 or first in {
        "ни",
        "не",
        "нет",
        "неа",
        "без",
        "нельзя",
        "неее",
        "никогда",
        "ненадо",
        "стоп",
        "хватит",
        "отмена",
    }:
        return True
    verb, _, tail = target.partition(" ")
    varied = INFLECTIONS.get(verb, ())
    if first in varied:
        return True
    candidates = tuple((pre + target)[::-1] for pre in ("", "не ", "не", "н ", "нет "))
    candidates += tuple((word + " " + tail)[::-1] for word in varied if tail)
    x = trim_outer_spaces(logp)
    if x is None:
        return True
    y = x[::-1]
    scores = marginal(y, candidates, ALPHABET)
    if scores is None:
        scores = ctc(y, candidates)
    return not np.isfinite(scores[0]) or scores[0] < 3.0 + np.logaddexp.reduce(
        scores[1:]
    )


def verify(model, text, logp):
    label = intent(text)
    if logp is None:
        # Includes front-end key conflicts and a discarded/overlong tape.
        return 9 if label >= 4 else None
    if label < 0:
        proposal = model.suggest(text, logp)
        if proposal is None:
            return None
        if proposal["class"] >= 4 and uncertain_prefix(text, proposal["text"], logp):
            return 9
        return proposal["class"]
    if label >= 4:
        # Even verbatim output is unsafe when 'свет' or 'чередой' competes.
        e = evidence(text, logp)
        if e is None or e[0] != label or e[2][14] < 3.0 or e[2][1] < 2.2:
            return 9
        if uncertain_prefix(text, text, logp):
            return 9
    return None
