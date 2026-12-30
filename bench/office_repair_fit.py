"""Поправка к одному слову. Голосовой запрос не исполняется.

Сравниваем строгую грамматику, две простые отсечки расстояния и один
обученный логит. Кандидаты извлекаются тем же Rust-кодом, что в клиенте.
Для обучения и контроля порога пригодны только две заранее объявленные
серии. Другие дикторы доступны отдельной команде проверки после заморозки.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from bench.office_repair_data import ROLES, cases

WIDTH = 24
FIELDS = 5 + WIDTH
L2 = 0.18
# Не одобряем произвольный вариант при почти равных логитах.
GAP = 0.75


class Row(NamedTuple):
    key: int
    voice: str
    kind: str
    source: str
    target: tuple | None
    parsed: tuple | None
    extra: list


def observations(folder, role):
    for speaker in ROLES[role]:
        path = folder / f"{role}-{speaker}-v1.jsonl"
        records = path.read_text("utf8").splitlines()
        for spec, line in zip(cases(role), records, strict=True):
            q = json.loads(line)
            if (
                q["voice"] != speaker
                or any(q[k] != v for k, v in spec.items())
                or q["accepted"]
                and len(q["heard"]) != 1
                or len(q["sha256"]) != 64
            ):
                raise ValueError("Условия распознавания изменились")
            yield q


def query(data, probe, features=True):
    blob = []
    jobs = []
    for r in data:
        for source, body in (
            ("typed", r["control"]),
            ("asr", r["heard"][0] if r["accepted"] else ""),
        ):
            fields = [body, *r["names"]]
            if any(set(w) & set("\n\r\0\t/\\") for w in fields):
                raise ValueError("Неверный текст")
            jobs.append((r, source))
            blob.append("\t".join(fields))
    answer = subprocess.run(
        [str(probe.resolve(strict=True))],
        input=("\n".join(blob) + "\n").encode("utf8"),
        capture_output=True,
        timeout=25,
        check=True,
    )
    lines = answer.stdout.decode("utf8").splitlines()
    if not features:
        return lines
    rows = []
    for (r, source), line in zip(jobs, lines, strict=True):
        fields = line.split("\t")
        role = fields.pop(0)
        parsed = tuple(fields) if role == "ok" else None
        target = tuple(r["expected"]) if r["expected"] else None
        if source == "typed" and parsed != target:
            raise ValueError("На исходной фразе не совпадает строгая грамматика")
        extra = []
        if role == "ask":
            if len(fields) % FIELDS:
                raise ValueError("Повреждены признаки")
            for k in range(0, len(fields), FIELDS):
                name, command, raw, repaired, distance, *features_ = fields[
                    k : k + FIELDS
                ]
                inputs = np.array(features_, dtype=np.float32)
                if (
                    not np.isfinite(inputs).all()
                    or inputs.shape != (WIDTH,)
                    or int(distance) not in (1, 2, 3)
                ):
                    raise ValueError("Повреждён набор признаков")
                extra.append(((name, command), raw, repaired, int(distance), inputs))
        rows.append(
            Row(r["index"], r["voice"], r["case"], source, target, parsed, extra)
        )
    return rows


def train(fit):
    points = [(e[-1], int(e[0] == r.target)) for r in fit for e in r.extra]
    x = np.stack([v for v, _ in points]).astype(np.float64)
    target = np.array([y for _, y in points], dtype=np.float64)
    w = np.zeros(WIDTH)
    n = len(x)

    def objective(beta):
        logits = x @ beta
        return float(
            (np.logaddexp(0, logits) - target * logits).sum() + 0.5 * L2 * (beta @ beta)
        )

    trace = [objective(w)]
    for _ in range(40):
        p = 1 / (1 + np.exp(-(x @ w)))
        grad = x.T @ (p - target) + L2 * w
        hessian = (x.T * (p * (1 - p))) @ x + L2 * np.eye(WIDTH)
        if np.linalg.norm(grad) < 1e-8:
            break
        step = np.linalg.solve(hessian, grad)
        while objective(w - step) > trace[-1]:
            step *= 0.5
        w -= step
        trace.append(objective(w))
    return w.astype(np.float32), {
        "points": n,
        "positive": int(target.sum()),
        "negative": n - int(target.sum()),
        "steps": len(trace) - 1,
        "regularized_loss_per_candidate": [round(v / n, 7) for v in trace],
        "gradient_norm": round(float(np.linalg.norm(grad)), 9),
    }


def logit(x, w):
    # Поэлементная сумма именно в порядке операции Rust.
    return float(np.cumsum(x * w, dtype=np.float32)[-1])


def top(row, method, w):
    if not row.extra or method == "strict":
        return None

    def score(e):
        if method == "edit":
            return -e[3]
        if method == "ratio":
            return -e[3] / len(e[2])
        return logit(e[-1], w)

    ranked = sorted(((score(e), e[0], e[1], e[2]) for e in row.extra), reverse=True)
    best = ranked[0]
    gap = GAP if method == "fit" else 1e-7
    if any(z[1] != best[1] and best[0] - z[0] < gap for z in ranked[1:]):
        return None
    return best


def tune(rows, method, w):
    proposals = [(r, q) for r in rows if (q := top(r, method, w))]
    # Повышаем порог до ближайшего значения, строго превосходящего
    # все ошибочные расширения на обучающей и проверочной выборках.
    keys = [q[0] for r, q in proposals if q[1] != r.target]
    ceiling = max(keys, default=-math.inf)
    options = {
        "edit": [-1, -2, -3],
        "ratio": [-0.01 * k for k in range(1, 61)],
        "fit": [k * 0.125 for k in range(128)],
    }[method]
    possible = [v for v in options if v > ceiling + 1e-5]
    if not possible:
        return 99.0
    return min(possible)


def accepted(r, method, w, cut, seen=None):
    if r.parsed:
        return r.parsed
    if method == "seen":
        q = top(r, "fit", w)
        if not q or q[2:] not in seen:
            return None
    else:
        q = top(r, method, w)
    return q[1] if q and q[0] >= cut else None


def evaluate(rows, w, limits, seen=None):
    out = {}
    for method, cut in limits.items():
        tally = Counter()
        for row in rows:
            answer = accepted(row, method, w, cut, seen)
            if row.target is None:
                tally["extra_on_reject" if answer else "rejected"] += 1
            elif answer is None:
                tally["miss"] += 1
            elif answer == row.target:
                tally["direct" if row.parsed else "repair"] += 1
            else:
                tally["strict_wrong" if row.parsed else "repair_wrong"] += 1
        out[method] = {
            k: tally[k]
            for k in (
                "direct",
                "repair",
                "strict_wrong",
                "repair_wrong",
                "miss",
                "rejected",
                "extra_on_reject",
            )
        }
    return out


def by_group(rows, w, limits, seen=None):
    return {
        voice: evaluate(
            [r for r in rows if r.voice == voice and r.source == "asr"], w, limits, seen
        )
        for voice in sorted({r.voice for r in rows})
    } | {
        "typed": evaluate(
            [r for r in rows if r.voice == rows[0].voice and r.source == "typed"],
            w,
            limits,
            seen,
        )
    }


def summary(data):
    return {
        "voice_and_commands_sha256": hashlib.sha256(
            json.dumps(
                [
                    [
                        r["voice"],
                        r["role"],
                        r["index"],
                        r["sha256"],
                        r["control"],
                        r["heard"],
                        r["accepted"],
                    ]
                    for r in data
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest(),
        "rows": len(data),
        "valid": sum(r["expected"] is not None for r in data),
        "unclear_or_multiple_vad": sum(not r["accepted"] for r in data),
        "pcm_seconds": round(sum(r["ms"] for r in data) * 0.001, 3),
        "asr_cpu_seconds": round(sum(r["asr_cpu_ms"] for r in data) * 0.001, 3),
        "verbatim": sum(r["heard"] == [r["control"]] for r in data),
    }


def fit(folder, probe):
    docs = {k: list(observations(folder, k)) for k in ("fit", "dev")}
    rows = {k: query(v, probe) for k, v in docs.items()}
    w, meta = train(rows["fit"])
    limits = {"strict": 0.0}
    for method in ("edit", "ratio", "fit"):
        limits[method] = tune(rows["fit"] + rows["dev"], method, w)
    return {
        "method": "Логистическая регрессия с L2. Порог выбран без ошибочных новых подсказок на fit + dev.",
        "frozen_cases": "a9087eb",
        "asr": "T-One q7 (b7e843dee0e656374e778171f9eaf0fbf2cc40c3226da45b903f81d5f17d4c59)",
        "coefficients": w.tolist(),
        "limits": limits,
        "gap": GAP,
        "l2": L2,
        "training": meta,
        "samples": {k: summary(v) for k, v in docs.items()},
        "results": {k: by_group(rs, w, limits) for k, rs in rows.items()},
    }


def vocab(rows, w, cut):
    # Допустимы лишь фактически зарегистрированные подмены одного слова.
    # Личные имена и строки каталога никогда не входят в массив.
    seen = set()
    rejected = set()
    for row in rows:
        candidate = top(row, "fit", w)
        if (
            candidate
            and candidate[0] >= cut
            and candidate[1] == row.target
            and row.source == "asr"
        ):
            seen.add(candidate[2:])
        for result, heard, fixed, *_ in row.extra:
            if result != row.target:
                rejected.add((heard, fixed))
    return seen - rejected


def freeze_vocab(folder, probe, path, out):
    v = json.loads(path.read_bytes())
    w = np.array(v["coefficients"], np.float32)
    data = list(observations(folder, "fit"))
    if (
        summary(data)["voice_and_commands_sha256"]
        != v["samples"]["fit"]["voice_and_commands_sha256"]
    ):
        raise ValueError("Другие тексты или распознавание исходных примеров")
    seen = vocab(query(data, probe), w, v["limits"]["fit"])
    with out.open("x", encoding="utf8") as f:
        print(
            "// Пары из обучающей выборки a9087eb после порога и проверки отказов.",
            file=f,
        )
        print("pub(super) const ALLOWED: &[(&str,&str)] = &[", file=f)
        for first, last in sorted(seen):
            if not (
                first.isalpha()
                and last.isalpha()
                and len(first) <= 15
                and len(last) <= 15
            ):
                raise ValueError("Ожидалось одно слово")
            print(f'    ("{first}", "{last}"),', file=f)
        print("];", file=f)


def training_digest(data: bytes) -> str:
    """Считаем хеш JSON в представлении git, до замены LF на CRLF при checkout."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def hold(folder, probe, path, parity=None):
    v = json.loads(path.read_bytes())
    w = np.array(v["coefficients"], np.float32)
    data = list(observations(folder, "test"))
    rows = query(data, probe)
    seen = vocab(query(list(observations(folder, "fit")), probe), w, v["limits"]["fit"])
    limits = v["limits"] | {"seen": v["limits"]["fit"]}
    proof = {
        "training_sha256": training_digest(path.read_bytes()),
        "samples": summary(data),
        "results": by_group(rows, w, limits, seen),
        "seen_count": len(seen),
    }
    if parity:
        check = query(data, parity, features=False)
        for row, line in zip(rows, check, strict=True):
            proposed = accepted(row, "seen", w, limits["seen"], seen)
            if line != ("\t".join(proposed) if proposed else "-"):
                raise ValueError("Клиент выдал другую рекомендацию")
        proof["rust_parity"] = len(rows)
    return proof


def export(result, path):
    weights = result["coefficients"]
    if len(weights) != WIDTH or not np.isfinite(weights).all():
        raise ValueError("Некорректные веса")
    with path.open("x", encoding="utf8") as f:
        print(
            "// Создано командой python -m bench.office_repair_fit --export.\n"
            "// Источники и проверка находятся в reports/office-repair-fit.json.",
            file=f,
        )
        print(f"pub(super) const LIMIT: f32 = {result['limits']['fit']!r};", file=f)
        print(f"pub(super) const GAP: f32 = {result['gap']!r};", file=f)
        print(f"pub(super) const WEIGHTS: [f32; {WIDTH}] = [", file=f)
        for w in weights:
            print(f"    {np.float32(w)!s},", file=f)
        print("];", file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--hold", type=Path)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--vocab", type=Path)
    a = parser.parse_args()
    if a.vocab:
        freeze_vocab(a.root, a.probe, a.report, a.vocab)
        raise SystemExit()
    result = (
        fit(a.root, a.probe) if not a.hold else hold(a.root, a.probe, a.hold, a.client)
    )
    with a.report.open("x", encoding="utf8") as f:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=f)
    if a.export and not a.hold:
        export(result, a.export)
    print(result["samples"])
    print(result["results"])
