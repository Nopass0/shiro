"""Guards and regression cases for the local, optional office value ranker."""

from pathlib import Path

import numpy as np
import pytest

from bench.deskwork import trajectory
from bench.work_meaning import BASE, MODEL, WEIGHTS, cases, evaluate
from shira.work_meaning import (
    ROLE,
    WorkMeaning,
    _symbolic,
    clauses,
    encode,
    normalized,
)
from shira.work_policy import BIND, WorkPolicy


@pytest.mark.parametrize(
    ("stage", "text", "choice"),
    [
        ("trigger", "Если заявили 170, насчитали 100, отметь такую разницу.", "excess"),
        ("trigger", "Если насчитали 180, а заявили 90, отметьте спор.", "short"),
        ("trigger", "Важна сумма в заявке ниже вычисленной.", "short"),
        ("trigger", "Важна сумма по расчёту ниже заявленной.", "excess"),
        ("trigger", "Нужны ошибки обоих знаков.", "any"),
        ("basis", "Дата выезда не оплачивается.", "night"),
        ("basis", "День выезда тоже оплачивается.", "day"),
        ("basis", "Нужна нехватка в упаковках по восемь.", "pack"),
        ("returns", "Если продали 80 и вернулось 10, покажи 70.", "net"),
        ("returns", "Если продали 80 и вернулось 10, покажи 80.", "sales"),
        ("returns", "Если продали 80 и вернулось 10, покажи 10.", "refunds"),
        ("revision", "У документа версии 7 и 12, используйте 7.", "first"),
        ("revision", "Версии 4 и 7, в отчёт 7.", "last"),
        ("group", "Итог не по клиенту, а по филиалу.", "branch"),
        ("order", "Сортировка по дате начала, при равенстве по номеру.", "date"),
        ("fx", "Не по дате договора, а по дате счёта берём курс.", "billing"),
        ("fx", "Бери курс договора вместо курса счёта.", "contract"),
        ("status", "Считай лишь ожидающие проверки позиции.", "pending"),
        ("offer", "Выбери не по цене, а по скорости.", "fast"),
        ("fee", "Поставщик отправляет без доплаты за доставку.", "none"),
        ("correction", "Принимай оба уровня подтверждения.", "approved"),
    ],
)
def test_relation_orientation(stage, text, choice):
    assert set(_symbolic(stage, text.casefold().replace("ё", "е"))) == {choice}


@pytest.mark.parametrize(
    ("stage", "text"),
    [
        ("status", "аренда на проведение мастер-классов"),
        ("trigger", "запиши сумму возврата с минусом"),
        ("order", "равные значения сортируй по номеру"),
        ("basis", "найди самый выгодный курс валют"),
    ],
)
def test_no_spurious_match(stage, text):
    assert not _symbolic(stage, text)


def test_sentences_do_not_break_prices_dates_or_invent_operations():
    lines = clauses(
        "Цена 320.15 руб. Дата 21.09.2026. Затем 100,15 за набор!\nАО «Файл.xlsx»"
    )
    assert lines[:3] == ["цена 320.15 руб", "дата 21.09.2026", "затем 100,15 за набор"]
    assert "xlsx" not in " ".join(lines)
    assert clauses(" ") == []
    assert len(clauses("Нужны цены." * 500)) <= 48
    assert normalized("курс   111") == normalized("курс   222")


class ClippingModel:
    def tokenize(self, lines):
        out = np.zeros((len(lines), 96), dtype=np.int64)
        for row, s in zip(out, lines, strict=True):
            row[: min(len(s.split()) * 6, 96)] = 1
            if "хвост" in s.split()[:16]:
                row[0] = 2
        return out

    def embed(self, tokens):
        out = np.zeros((len(tokens), 312), np.float32)
        out[:, 0] = 1
        out[:, 1] = tokens[:, 0] - 1
        return out


def test_encoder_combines_fragments_including_tail():
    vectors = encode(ClippingModel(), ["пример", ("данные " * 31) + "хвост"])
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0], atol=1e-6)
    assert vectors[0, 1] == 0 and vectors[1, 1] > 0


def fixture(stage, wording=0):
    return next(
        (o, gold)
        for o, gold in trajectory(2, 1123, wording=wording)
        if gold.split(".")[1] == stage
    )


@pytest.fixture
def policy():
    return WorkMeaning(WorkPolicy(BASE), WEIGHTS, ClippingModel())


def test_inactive_and_unavailable_follow_base_policy(policy):
    state, _ = fixture("status")
    assert policy.suggest({**state, "ok": False}) is None
    assert policy.suggest({**state, "status": "paused"}) is None
    assert policy.scores({**state, "candidates": []}) is None
    fake = {"id": "sheet.unknown.foo", "title": "новый шаг", "kind": "select"}
    assert policy.suggest({**state, "candidates": [fake]}) is None


def test_missing_source_and_conflicting_known_clauses_abstain(policy):
    state, _ = fixture("revision")
    assert policy.suggest({**state, "facts": {}}) is None
    assert policy.suggest({**state, "facts": {"letter": "x " * 4000}}) is None
    letters = {}
    for i in range(50):
        obs, gold = next(
            (a, b)
            for a, b in trajectory(i % 24, i + 25)
            if b.startswith("sheet.revision.")
        )
        letters[gold] = obs["facts"]["letter"]
        if len(letters) == 2:
            break
    assert len(letters) == 2
    changed = {
        **state,
        "facts": {**state["facts"], "letter": "\n".join(letters.values())},
    }
    assert policy.suggest(changed) is None
    candidates, logits, _ = policy.scores(changed)
    assert sum(logits == logits.max()) >= 2
    assert len(candidates) == len(logits)


def test_bound_names_never_bypass_reference_checks(policy):
    for state, action in trajectory(2, 393, wording=3):
        if action.split(".")[1] not in BIND:
            continue
        assert policy.suggest(state) == policy.policy.suggest(state)
        # Other active stages may still be legitimate choices. Isolate the
        # name-bound candidates before removing all references to their titles.
        candidates = [
            {**c, "title": "Несуществующее имя"}
            for c in state["candidates"]
            if c["id"].split(".")[1] == action.split(".")[1]
        ]
        assert candidates
        assert policy.suggest({**state, "candidates": candidates}) is None


def test_stage_ranking_and_source_provenance(policy, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    opts = [
        {"id": "sheet.revision.first"},
        {"id": "sheet.revision.last"},
        {"id": "sheet.group.client"},
    ]
    scores = np.array([4.0, 2.0, -1.0], np.float32)
    obs = {
        "task": "Бери первую редакцию.",
        "facts": {"letter": "Для этой версии важен максимальный номер."},
    }
    ranked = policy.rerank(obs, opts, scores)
    assert ranked.argmax() == 1
    assert ranked[1] == scores.max()
    assert ranked[2] == scores[2]
    assert scores.tolist() == [4.0, 2.0, -1.0]
    obs["facts"]["letter"] = "Для этой версии важен минимальный номер."
    assert policy.rerank(obs, opts, scores).argmax() == 0
    assert policy._cache and all(type(k) is int for k in policy._cache)
    policy.reset()
    assert not policy._last and not policy._cache and policy.policy.last is None
    assert not list(Path.cwd().iterdir())


def test_bad_head_disallowed(tmp_path):
    with np.load(WEIGHTS, allow_pickle=False) as f:
        w = dict(f)
    for i, (k, v) in enumerate(
        [
            ("meaning", np.zeros((312, 1))),
            ("scale", np.array([1.0, np.nan])),
            ("labels", np.array(["sheet.extra"])),
            ("columns", w["columns"] + 110),
        ]
    ):
        path = tmp_path / f"invalid{i}.npz"
        np.savez_compressed(path, **{**w, k: v})
        with pytest.raises(ValueError):
            WorkMeaning(WorkPolicy(BASE), path, ClippingModel())


def test_original_prompts_and_labels(policy):
    assert set(policy.groups) == set(ROLE)
    for w in range(3):
        result = evaluate(policy, cases(w, 6, "dev"))
        assert result["accepted_traces"] == 6 and result["correct"] == 6 * 29


@pytest.mark.skipif(
    not (MODEL / "semantic.onnx").exists(), reason="optional local Russian encoder"
)
def test_current_semantic_encoder_on_development_phrasings():
    policy = WorkMeaning(WorkPolicy(BASE), WEIGHTS, MODEL)
    baseline = evaluate(policy.policy, cases(3, 6, "dev"))
    new = evaluate(policy, cases(3, 6, "dev"))
    assert new["accepted_traces"] == new["traces"]
    assert new["correct"] > baseline["correct"] and new["accepted_wrong"] == 0
