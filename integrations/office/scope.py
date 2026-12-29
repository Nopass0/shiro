"""Обобщение связей между глаголами и цепочками заголовков.

Слова имён остаются только в модели сопоставления. Для ролей видны
служебные значения, длины цепочек и расстояние до ближайшего глагола.
"""

import numpy as np


def role_code(word, code):
    if word in ("нужны", "требуются"):
        return 10
    if word in ("нужен", "нужна", "нужно", "требуется"):
        return 11
    if word in ("без", "кроме"):
        return 12
    if word in ("только", "затем", "далее", "потом"):
        return 13
    return code


def side(seq):
    """Смотреть от заголовка наружу. Учитывать только соседнюю фразу."""
    kept = []
    for code in seq:
        if code == 5:
            continue
        if code == 7:
            break
        if code == 0 and kept:
            if kept[-1] == 0:
                continue
            if kept[-2:] == [0, 6] or kept[-4:] == [0, 8, 0, 8]:
                # Однородный перечень с «и» схлопываем до одной позиции.
                # Две группы с запятой сохраняем, так как после запятой
                # может появиться противоположная по смыслу часть.
                kept.pop()
                continue
        kept.append(code)
    j = next((i for i, c in enumerate(kept) if c not in (0, 6, 8)), len(kept))
    local = kept[: j + 3]
    return (local + [9] * 8)[:8] + (local[j:] + [9] * 3)[:3]


def scope(codes, indices):
    left = side(codes[: indices[0]][::-1])
    right = side(codes[indices[-1] + 1 :])
    return np.eye(14, dtype=np.float32)[left + right].reshape(-1)


def syntax_groups(seq, codes, groups):
    """Собрать названия однородного перечня перед подачей в сеть.

    При перестановке однородных членов тип связи с глаголом остаётся прежним.
    Одна роль присваивается всем членам каждого такого ряда. Слов заголовков,
    знакомых примеров, позиций и частот в этих признаках нет.
    """
    raw = [role_code(s, c) for s, c in zip(seq, codes, strict=True)]
    names = {g[0]: i for i, g in enumerate(groups)}
    phrases = [[]]
    for i, code in enumerate(raw):
        if code == 7:
            phrases.append([])
        elif code == 0:
            if i in names:
                phrases[-1].append((0, [names[i]]))
        elif code != 5 and seq[i] not in {"затем", "далее", "потом"}:
            phrases[-1].append((code, []))

    def phrases_of(words):
        words = list(words)
        while words and words[-1][0] == 8:
            words.pop()
        while words and words[0][0] == 8:
            words.pop(0)
        tokens = [t for t, _ in words]
        cuts = []
        for i, t in enumerate(tokens):
            if t not in (6, 8):
                continue
            a, b = tokens[:i], tokens[i + 1 :]
            if 0 not in a or 0 not in b:
                continue
            pred_l = any(w not in (0, 6, 8) for w in a)
            pred_r = any(w not in (0, 6, 8) for w in b)
            # В двух частях есть свои глаголы, один из них у самого разделителя.
            if pred_l and pred_r and (a[-1] or b[0]):
                cuts.append((3, i))
            # Союз перед последним элементом слева завершает перечисление.
            elif t == 8 and a[-3:] == [0, 6, 0] and pred_l and pred_r and b[-1]:
                cuts.append((2, i))
            elif t == 8 and pred_l and pred_r and a.count(0) == b.count(0) == 1:
                cuts.append((1, i))
        if cuts:
            _, cut = max(cuts)
            yield from phrases_of(words[:cut])
            yield from phrases_of(words[cut + 1 :])
            return
        # У ряда без начального глагола запятая перед единственным
        # исключением может менять смысл. Не объединяем такие случаи,
        # решения по каждому названию остаются за сетью.
        if tokens and tokens[0] == 0 and 8 in tokens and tokens[-1] not in (0, 10):
            last = len(tokens) - 1 - tokens[::-1].index(8)
            if 6 not in tokens[last:]:
                yield words
                return
        compact = []
        for t, refs in words:
            if (
                t == 0
                and len(compact) > 1
                and compact[-2][0] == 0
                and compact[-1][0] in (6, 8)
            ):
                compact.pop()
                compact[-1][1].extend(refs)
            else:
                compact.append((t, refs))
        if compact:
            yield compact

    features = [None] * len(groups)
    for raw_phrase in phrases:
        for clause in phrases_of(raw_phrase):
            types = [t for t, _ in clause]
            for i, (_, members) in enumerate(clause):
                if members:
                    x = scope(types, [i])
                    for j in members:
                        features[j] = x
    return features
