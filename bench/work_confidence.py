"""Measure selective risk for one known operation in a synthetic paragraph.

Only public training utilities are used. The private text holdout and the
deployed model remain unchanged. No file operations are chosen or executed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.deskwork import trajectory
from bench.deskwork.transfer import FRAMES, TERMS, examples
from bench.work_meaning import BASE, MODEL, WEIGHTS, cases, checksum
from bench.work_transfer import READER
from shira.work_meaning import ROLE, _find
from shira.work_policy import WorkPolicy
from shira.work_transfer import CUES, LABELS, TOPICS, WorkTransfer, numbers, passages

GATES = (0.5, 0.65, 0.8, 0.9, 0.95, 0.99, 0.999)
FILTERS = {
    "deployed": "Regular suggestion with minimum confidence.",
    "one_topic": "Also exactly one sentence with matching predicted role.",
    "consistent": "Require all sentences with matching predicted role to independently support the selected value, at least one.",
    "one_with_lexical_support": "One sentence matches the role. Require the set with lexical markers to be the same singleton.",
    "one_either": "Exactly one sentence matches by topic prediction or lexical markers.",
    "no_disagreement": "Among sentences relevant by topic or markers, reject two distinct strong choices in separate sentences.",
    "topic_conflict": "Reject a pair of matching role predictions with distinct highest-scoring value choices.",
    "independent_conflict": "Reject a pair of matching role predictions with distinct, independently strong choices after arithmetic and lexical checks.",
    "scoped_conflict": "Apply no_disagreement, excluding solitary monetary tolerances from comparison of the two sides of a dispute.",
}


def menus():
    """Constrain the test to the model's role, without solving the workflow."""
    result = {}
    for obs, target in trajectory(0, 204, rows=80, wording=1):
        stage = target.split(".")[1]
        if stage in ROLE:
            result[stage] = [
                c for c in obs["candidates"] if c["id"].startswith(f"sheet.{stage}.")
            ]
    return result


def probes(seed=96073):
    """Natural training excludes these contrasting and arithmetic templates."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    rows = list(examples(seed=seed))
    for label, text, family in rows:
        if family == "contrast":
            pool[label.split(".")[0]].append(text)
    by_role = menus()

    def make(stage, lines, distractors=None):
        source = ROLE[stage]
        if distractors is None:
            distractors = [
                rng.choice(pool[s]) for s in ROLE if s != stage and ROLE[s] == source
            ]
        body = list(distractors) + lines
        rng.shuffle(body)
        obs = {
            "ok": True,
            "task": "",
            "facts": {"letter": "", "document": ""},
            "status": "active",
            "candidates": rng.sample(by_role[stage], len(by_role[stage])),
        }
        text = "\n".join(body)
        if source == "task":
            obs["task"] = text
        else:
            obs["facts"][source] = text
        return obs

    for label, text, family in rows:
        if family in ("contrast", "numbers"):
            stage = label.split(".")[0]
            yield family, stage, make(stage, [text]), "sheet." + label
    for stage in ROLE:
        others = [
            rng.sample(pool[s], 30)
            for s in ROLE
            if s != stage and ROLE[s] == ROLE[stage]
        ]
        for distractors in zip(*others, strict=True):
            yield "missing", stage, make(stage, [], distractors), None
        opts = [label for label in TERMS if label.startswith(stage + ".")]
        for label in opts:
            others = [key for key in opts if key != label]
            for pattern in FRAMES:
                if "{y}" in pattern:
                    continue
                for _ in range(2):
                    pair = [
                        pattern.format(x=rng.choice(TERMS[key]))
                        for key in (label, rng.choice(others))
                    ]
                    yield "incompatible", stage, make(stage, pair), None
    for label, text, family in rows:
        if family == "numbers" and label.startswith("trigger."):
            # Every numerical pair has a difference of at least 6. The added
            # tolerance is smaller and cannot change the example's direction.
            amount = f"{rng.randrange(1, 6)},{rng.randrange(100):02d}"
            limit = rng.choice(
                [
                    f"Модуль расхождения должен быть выше {amount} ₽.",
                    f"Допуск на разницу в суммах равен {amount} рубля.",
                    f"Отклонения в пределах {amount} ₽ не отражайте.",
                    f"Пусть абсолютная величина разницы составит более {amount} рубля.",
                ]
            )
            yield (
                "with_limit",
                "trigger",
                make("trigger", [text, limit]),
                "sheet." + label,
            )


def monetary_limit(stage, line):
    """A threshold in rubles can coexist with a separate directional condition."""
    return bool(
        stage == "trigger"
        and len(numbers(line)) == 1
        and ("₽" in line or _find(line, "рубл|руб"))
        and _find(line, "допуск|порог|отклон|разниц|расхожд|предел")
        and not _find(
            line,
            "счет|претенз|расчет|переплат|недоплат|запрос|заяв|завыш|заниж|выстав|направлен|знак|обе стор|в обе",
        )
    )


def decides(policy, stage, line):
    """An independent per-sentence preference, if it reaches the same gate."""
    result = policy._score(stage, line)
    if result is None:
        return None
    if result[0] == "familiar":
        return "sheet." + policy.labels[result[1]]
    values = result[1]
    key = max(values, key=values.get)
    best = values[key]
    den = float(np.exp(np.asarray(list(values.values())) - best).sum())
    if best >= 1.0 and 1 / den >= 0.65:
        return f"sheet.{stage}.{key}"
    return None


def support(policy, stage, obs, chosen):
    """Check explicit predicted topic support from each individual sentence.

    These diagnostic filters neither update nor replace the deployed policy.
    """
    source = ROLE[stage]
    body = obs["task"] if source == "task" else obs["facts"][source]
    units = [unit for unit in passages(body) if not unit[1]]
    active = {"deployed"}
    if not units or chosen is None:
        return active
    logits = policy._reader_output(units)
    topics = logits[:, len(LABELS) + 1 :].argmax(axis=1)
    matching = np.flatnonzero(topics == TOPICS.index(stage))
    ix = [i for i, key in enumerate(LABELS) if key.startswith(stage + ".")]
    predicted = logits[np.ix_(matching, ix)].argmax(axis=1)
    choices = {"sheet." + LABELS[ix[j]] for j in predicted}
    markers = {j for j, (text, _) in enumerate(units) if _find(text, CUES[stage])}
    if len(matching) == 1:
        active.add("one_topic")
        if markers == set(matching):
            active.add("one_with_lexical_support")
    if choices == {chosen}:
        active.add("consistent")
    if len(choices) <= 1:
        active.add("topic_conflict")
    evidence = set(matching) | markers
    if len(evidence) == 1:
        active.add("one_either")
    selected = {i: decides(policy, stage, units[i][0]) for i in sorted(evidence)}
    if len(set(selected.values()) - {None}) <= 1:
        active.add("no_disagreement")
    if len({selected[i] for i in matching} - {None}) <= 1:
        active.add("independent_conflict")
    scoped = {selected[i] for i in selected if not monetary_limit(stage, units[i][0])}
    if len(scoped - {None}) <= 1:
        active.add("scoped_conflict")
    return active


def summarize(rows):
    result = {"examples": len(rows), "thresholds": {}}
    for gate in GATES:
        selected = [correct for correct, prob in rows if prob >= gate]
        wrong = len(selected) - sum(selected)
        result["thresholds"][str(gate)] = {
            "accepted": len(selected),
            "wrong": wrong,
            "risk_given_acceptance": round(wrong / len(selected), 5)
            if selected
            else None,
        }
    return result


def measure(policy):
    table = defaultdict(lambda: defaultdict(list))
    for family, stage, obs, target in probes():
        policy.reset()
        suggestion = policy.suggest(obs)
        chosen = suggestion and suggestion["candidate"]
        prob = suggestion["confidence"] if suggestion else 0.0
        active = support(policy, stage, obs, chosen)
        for mode in FILTERS:
            table[mode][family].append(
                (target == chosen, prob if mode in active else 0.0)
            )
    policy.reset()
    return {
        mode: {family: summarize(rows) for family, rows in families.items()}
        for mode, families in table.items()
    }


def workflow(policy, count=36):
    """Measure how often the extra checks would interrupt ordinary practice."""
    out = {}
    for wording in range(4):
        completed = {mode: 0 for mode in FILTERS}
        hits = {mode: 0 for mode in FILTERS}
        for path in cases(wording, count, "dev"):
            policy.reset()
            passed = set(FILTERS)
            for obs, gold in path:
                result = policy.suggest(obs)
                if (
                    result is None
                    or result["candidate"] != gold
                    or result["confidence"] < 0.65
                ):
                    passed.clear()
                    continue
                stage = gold.split(".")[1]
                if stage in ROLE:
                    active = support(policy, stage, obs, result["candidate"])
                    passed.intersection_update(active)
                    for mode in active:
                        hits[mode] += 1
            for mode in passed:
                completed[mode] += 1
        out[str(wording)] = {
            "traces": count,
            "accepted_correct_traces": completed,
            "semantic_decisions": count * len(ROLE),
            "accepted_correct_decisions": hits,
        }
    policy.reset()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    if args.report.exists() or args.report.is_symlink():
        p.error("choose a fresh report destination")
    from bench.deskwork import transfer
    from shira import work_meaning, work_policy, work_transfer

    files = [Path(__file__), BASE, WEIGHTS, READER]
    files.extend(
        Path(mod.__file__)
        for mod in (transfer, work_transfer, work_meaning, work_policy)
    )
    files.extend(MODEL / f for f in ("ru_scale.npy", "ru_table.npy", "ru_tokens.json"))
    policy = WorkTransfer(WorkPolicy(BASE), READER, MODEL)
    out = {
        "method": "Known role and visible options only. Same-source distractors concern different roles. Seed 96073. Arithmetic and contrast templates are public diagnostics, not unseen families. With_limit repeats 84 numerical cases with an additional tolerance. Workflow uses 36 gold histories per public dev format with a gate of 0.65. Diagnostic filters were explored on these controls.",
        "negative_controls": "Any selection in missing or incompatible counts as wrong. Incompatible means no unique target, with two directions and no tie breaker.",
        "filters": FILTERS,
        "sha256": {f.name: checksum(f) for f in files},
        "results": measure(policy),
        "workflow": workflow(policy),
    }
    with args.report.open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
