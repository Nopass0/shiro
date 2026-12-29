"""Point features, episode boundaries and replay formats on synthetic data."""

import json
import struct
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np
import pytest

from bench.learn_sequence import induce
from bench.office_agent import REGRESSION, Scene, fresh, parser, series
from bench.sight_movie import events
from shira.sight import (
    DAYS,
    Sight,
    features,
    goal_key,
    logits,
    marks,
    text_key,
    time_score,
)


def png(image):
    ok, content = cv2.imencode(".png", image)
    assert ok
    return content.tobytes()


@pytest.fixture(scope="module")
def sight():
    return Sight()


def test_sight_scans_only_bounded_real_png(sight):
    image = np.full((160, 320, 3), 248, np.uint8)
    data = png(image)
    assert np.array_equal(sight.scan(data), image)
    assert sight.choose("Где почта?") is None
    for bad in (
        None,
        b"",
        b"PNG",
        image,
        data[:24],
        data[:16] + struct.pack(">II", 4097, 160) + data[24:],
    ):
        with pytest.raises(ValueError, match="viewport"):
            sight.scan(bad)


def test_empty_field_below_its_label_is_also_a_candidate(sight):
    sample = np.full((200, 400, 3), 250, np.uint8)
    cv2.rectangle(sample, (24, 48), (326, 92), (40, 40, 40), 1)
    nodes = marks(
        sample,
        [
            (0.07, 0.12, 0.30, 0.20, "название отчета", 0.96),
            (0.36, 0.12, 0.70, 0.20, "метка", 0.91),
        ],
    )
    fields = [n for n in nodes if n.below]
    assert len(fields) == 1 and fields[0].inside((24, 48, 302, 44))
    label = next(n for n in nodes if n.text == "название отчета" and not n.below)
    assert "метка" in label.neighbours
    assert not label.inside((24, 48, 302, 44))
    shifted = [
        replace(
            n,
            x=n.x + 10,
            r=n.r + 10,
            y=n.y + 27,
            b=n.b + 27,
            point=(n.point[0] + 10, n.point[1] + 27),
        )
        for n in nodes
    ]
    goal = "Выбери поле «Название отчёта»."
    before, after = [features(goal, items, sight.bank) for items in (nodes, shifted)]
    assert before.shape == (len(nodes), 53)
    assert np.array_equal(before, after)
    scores = logits(before, sight.weights)
    assert np.isfinite(scores).all()
    chosen = nodes[scores.argmax()]
    assert chosen == fields[0]


def test_goal_abstraction_does_not_store_dates_or_numbers(sight):
    a, b = "12 марта 10:45", "15 июля 07:40"
    assert DAYS.fullmatch(a) and DAYS.fullmatch(b)
    assert time_score(a, "12 марта 1045") == 1.0
    assert time_score(a, "12 марта 10045") >= 0.96
    assert time_score(a, "12 марта 10:46") < 0.96
    assert time_score(a, "13 марта 10:45") < 0.96
    assert goal_key(f"Письмо «Луг» за {a}") == goal_key(f"Письмо «Ель» за {b}")
    assert text_key(a) == text_key("18 марта 20:17")
    assert sight.bank
    for entry in sight.bank.values():
        assert set(entry) == {"row", "terms", "below"}
        words = [name for name, _ in entry["terms"]] + entry["row"]
        assert not any(c.isdigit() for word in words for c in word)


def test_episode_split_is_disjoint_balanced_and_repeatable():
    trials = fresh()
    assert trials == fresh()
    assert len(trials) == len({t.seed for t in trials}) == 16
    assert {t.seed for t in trials}.isdisjoint(
        {173, 991, *range(3700, 3706), *(t.seed for t in REGRESSION)}
    )
    cells = Counter((t.theme, t.layout) for t in trials)
    assert len(cells) == 4 and set(cells.values()) == {4}
    assert series(parser().parse_args(["--suite", "fresh"])) == trials
    reserve = series(parser().parse_args(["--suite", "transfer"]))
    assert reserve == fresh(2718281) and len(reserve) == 16
    assert len({t.seed for t in (*trials, *reserve)}) == 32
    with pytest.raises(ValueError):
        Scene(True)
    with pytest.raises(ValueError):
        Scene(0, width=924)


def test_case_list_has_no_room_for_controls_or_answers(tmp_path):
    path = tmp_path / "set.json"
    args = parser().parse_args(["--cases", str(path)])
    path.write_text('[{"seed":24,"layout":"right"}]', encoding="utf8")
    assert series(args) == (Scene(24, layout="right"),)
    path.write_text('[{"seed":24,"answer":"secret"}]', encoding="utf8")
    with pytest.raises(TypeError):
        series(args)
    path.write_text("[]", encoding="utf8")
    with pytest.raises(ValueError):
        series(args)


def test_empty_or_duplicate_demonstrations_cannot_induce_a_route(tmp_path):
    with pytest.raises(ValueError):
        induce([])
    with pytest.raises(ValueError, match="duplicate"):
        induce([tmp_path, tmp_path / "."])


def test_replay_reads_actual_actions_even_when_there_are_policy_notes(tmp_path):
    folder = tmp_path / "shots"
    folder.mkdir()
    (tmp_path / "choices.json").write_text('[[3,4,"click",8]]', encoding="utf8")
    rows = [
        {"image": "0001.png", "action": "click", "x": 112, "y": 92},
        {"image": "0002.png", "action": "type", "text": "Сводка"},
        {"image": "0003.png", "action": "stop"},
    ]
    log = folder / "actions.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    result = list(events(tmp_path))
    assert result == list(events(folder))
    assert result[0][3] == (112, 92)
    assert result[1][1:] == ("Сводка", "type", None)
    assert result[-1][2:] == ("stop", None)
    log.write_text('{"image":"../bad.png","action":"stop"}', encoding="utf8")
    with pytest.raises(ValueError):
        list(events(tmp_path))


def test_empty_training_frame_counts_as_a_miss_instead_of_disappearing():
    torch = pytest.importorskip("torch")
    from bench.train_sight import evaluate, tensors

    sample = np.full((100, 240, 3), 252, np.uint8)
    nodes = marks(sample, [(0.12, 0.12, 0.33, 0.29, "пример", 0.97)])
    rows = [
        ("Нажми кнопку", [], np.zeros(0, bool), "blank"),
        ("Нажми кнопку", nodes, np.ones(1, bool), "seen"),
    ]
    data = tensors(rows, {})
    assert data[0].shape == (2, 1, 53)
    hits, stats = evaluate(torch.nn.Linear(53, 1), data, rows, debug=True)
    assert hits == 1 and stats["possible"] == 1 and stats["click"] == [1, 2]
    with pytest.raises(ValueError):
        tensors(rows[:1], {})


def test_route_parameterizes_visible_text_and_collapses_conditional_scroll():
    from types import SimpleNamespace

    from bench.learn_sequence import extract

    def step(action, goal, value=None):
        return SimpleNamespace(action=action, goal=goal, value=value)

    row = [
        step("scroll", "Прокрути письма от «Редакция»."),
        step("scroll", "Прокрути письма от «Редакция»."),
        step("click", "Открой согласованное письмо от «Редакция» за 8 апреля, 18:10."),
        step("click", "Выбери «Барс» за 8 апреля, 18:10."),
        step("click", "Укажи группировку «Отдел»."),
        step("scroll", "Прокрути сводную таблицу к итогу."),
        *(
            step("type", "Введи строку.", v)
            for v in ["Барс", "Барс", "Отчёт", "Сосны", "7341", "Пример ответа"]
        ),
    ]
    route = extract(row)
    assert [s for k, s in route if k == "type"] == [
        "project",
        "project",
        "heading",
        "leader",
        "amount",
        "answer",
    ]
    assert [s for k, s in route if k == "scroll"] == ["Прокрути письма от «{sender}»."]
    assert route[2] == ("click", "Выбери «{project}» за {stamp}.")
    assert route[3] == ("click", "Укажи группировку «{group}».")
    assert extract([*row, step("key", "Дальше", "Enter")]) is None
    with pytest.raises(ValueError, match="ambiguous"):
        extract([*row, step("click", "Укажи группировку «Комната».")])


def test_copy_of_a_log_is_not_an_independent_demonstration(tmp_path):
    locations = [tmp_path / "a", tmp_path / "b"]
    for folder in locations:
        folder.mkdir()
        (folder / "steps.jsonl").write_text("[]", encoding="utf8")
    with pytest.raises(ValueError, match="duplicate demonstration log"):
        induce(locations)
