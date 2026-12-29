"""Повторить решения по сохранённым кадрам, проверить условие и локальные файлы."""

import argparse
import hashlib
import json
from pathlib import Path

from bench.office_decide_verify import local_requests
from bench.office_envelope_verify import browser, frame, original
from bench.office_goals_verify import products, valid_path
from bench.office_mail_verify import check, sha
from integrations.office.decide import Controller
from shira.deskwork.office import read_document
from shira.office_request import DIGEST, PROJECTS, load, plan

CONFIRM = "Выполнить в учебной папке"


def note(folder, rows, project, fields):
    blob = (folder / "Сводка по сверке.docx").read_bytes()
    check(len(blob) < 65536, "Размер записки")
    paragraphs, tables = read_document(blob)
    cols = [j for j in (1, 2, 3) if fields & (1 << (j - 1))]
    wanted = [[rows[0][0], *(rows[0][j] for j in cols)]]
    for k, row in enumerate(rows[1:], 1):
        values = [f"{row[j]:,}".replace(",", " ") for j in cols]
        wanted.append(["Всего" if k == len(rows) - 1 else row[0], *values])
    check(tables == [wanted], "Утеряна строка или столбец в записке")
    check(
        len(paragraphs) == 4
        and paragraphs[0] == f"Сверка по проекту «{PROJECTS[project]}»",
        "Заголовок записки",
    )
    check(
        paragraphs[1] == "Учебные данные. Итоги пересчитаны по строкам вложения.",
        "Назначение документа",
    )
    check(
        paragraphs[3] == ("По бригадам" if rows[0][0] == "Бригада" else "По районам"),
        "Группировка документа",
    )
    parts = []
    for i, col in enumerate(cols, 1):
        label = ("Число заказов", "Общий объём", "Общая сумма")[col - 1]
        parts.append(f"{label} — {wanted[-1][i]}" + (" ₽." if col == 3 else "."))
    check(paragraphs[2] == " ".join(parts), "Итоги в тексте записки")
    return sha(blob)


def episode(folder, transcript):
    full = json.loads((folder / "route.json").read_bytes())
    events = full["events"]
    kinds = [event["kind"] for event in events]
    check(
        kinds[:5] == ["request", "proposal", "frame", "driver", "edge"],
        "Нарушен порядок выдачи задания",
    )
    request, proposal, _, grant, ticket = [event["detail"] for event in events[:5]]
    check(
        request["mode"]
        in ({"transcript", "replay", "stream"} if transcript else {"typed"}),
        "Способ ввода",
    )
    voice = None
    if request["mode"] == "stream":
        from bench.office_request_stream import audit

        packet = json.loads((folder / "voice.json").read_bytes())
        voice = audit(packet, 0)
        voice["stream_start_ms"] = packet["stream_start_ms"]
        check(voice["text"] == request["text"], "План составлен по другой расшифровке")
    check(
        grant["label"] == CONFIRM and 0 < grant["x"] < 1120 and 0 < grant["y"] < 870,
        "Не подтверждено разрешение",
    )
    seed = 419956091 if transcript else 576983278
    check(request["seed"] == seed, "Начальные условия")
    replay = plan(request["text"], seed, load("models"))
    check(
        abs(replay.pop("score") - proposal["score"]) < 0.00002,
        "Несовпадение уверенности",
    )
    target = {
        "seed": seed,
        "project": 3 if transcript else 7,
        "sender": 2,
        "group": 0 if transcript else 1,
        "fields": 4 if transcript else 5,
        "inspect": not transcript,
        "mail": True,
        "document": True,
        "condition": {"field": 4, "relation": "gt", "value": 700000},
    }
    check(
        replay == target == {k: v for k, v in proposal.items() if k != "score"},
        "Ошибка понимания задания",
    )
    proof = json.loads((folder / "Проверка.json").read_bytes())
    check(
        proof["seed"] == seed and proof["rapid"],
        "Другой набор писем или темп исполнения",
    )
    local_requests(proof)
    edge = browser(folder, proof, ticket)
    rows, source = original(folder, proof, ticket)
    total = sum(row[3] for row in rows[1:-1])
    check(
        total == rows[-1][3] and total == (695785 if transcript else 707876),
        "Пересчёт суммы",
    )
    mail = total > 700000
    goal = proposal["fields"], proposal["inspect"], mail
    count = (7 ^ goal[0]).bit_count() + 2 * (goal[1] + goal[2]) + 2
    check(
        kinds[5:] == ["adapter", "frame"] * count + ["frame", "checked"],
        "Ввод после разрешения либо пропуск решения",
    )
    check(
        events[-1]["detail"]
        == {
            "source_unchanged": True,
            "draft": mail,
            "user_inputs_after_confirmation": 0,
        },
        "Итоговые файлы",
    )
    check(full["captures"] == 0, "Запрос кадра другой панели")
    if full["transport"].startswith("Win32"):
        check(
            full["print_window"] + full["wm_printclient"] == count + 2,
            "Не все кадры сняты с Win32",
        )
    elapsed = [e["ms"] for e in events]
    check(elapsed == sorted(elapsed) and elapsed[0] >= 0, "Метки времени событий")
    if voice is not None:
        begin = voice["stream_start_ms"]
        check(
            begin >= voice["startup_ms"]
            and begin + max(voice["plan_ms"], voice["sent_ms"]) <= elapsed[0] + 1,
            "План не мог появиться до приёма аудио",
        )
        voice["stream_to_finish_ms"] = elapsed[-1] - begin
    route = []
    rendered = hashlib.sha256()
    obs = hashlib.sha256()
    policy = Controller()
    for i, event in enumerate(events):
        rec = event["detail"]
        if event["kind"] == "frame":
            stage = (
                "plan" if i == 2 else "finished" if i == len(events) - 2 else "shown"
            )
            file = f"{i:02}-{stage}.png"
            check(
                rec == {"file": file, "stage": stage, "capture": False},
                "Снимок интерфейса",
            )
            frame(folder / file, (1120, 870), rendered)
        if event["kind"] == "adapter":
            path = folder / f"input-{len(route) + 1:02}.png"
            frame(path, (1120, 870), obs)
            decision = policy.decision(path.read_bytes(), goal)
            check(
                all(
                    rec[k] == decision[k]
                    for k in ("frame", "action", "page", "read", "selected")
                )
                and rec["point"]
                == (list(decision["point"]) if decision["point"] else None)
                and abs(rec["score"] - decision["score"]) < 1e-5,
                "Действие не повторяется на приложенном кадре",
            )
            route.append(rec["action"])
    valid_path(route, goal)
    result = folder / "result"
    docs = products(result, rows, goal)
    docs["docx_sha256"] = note(result, rows, proposal["project"], proposal["fields"])
    check(len(list(result.iterdir())) == 2 + mail, "Дополнительные выходные файлы")
    return {
        "mode": request["mode"],
        "project": PROJECTS[proposal["project"]],
        "model_sha256": DIGEST,
        "elapsed_ms": elapsed[-1] - elapsed[0],
        "parse_ui_ms": elapsed[1] - elapsed[0]
        if voice is None
        else voice["after_last_heard_ms"],
        **({"audio": voice} if voice is not None else {}),
        "after_click_ms": elapsed[-1] - elapsed[3],
        "transport": full["transport"],
        "edge": edge,
        "source": source,
        "amount": total,
        "threshold": 700000,
        "draft": mail,
        "actions": route,
        "products": docs,
        "observed_sha256": obs.hexdigest(),
        "rendered_sha256": rendered.hexdigest(),
        "external_recipients": 0,
    }


def verify(path):
    results = [
        episode(path / branch, branch == "transcript")
        for branch in ("typed", "transcript")
    ]
    check(
        [r["draft"] for r in results] == [True, False], "Не покрыты обе ветви сравнения"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = verify(args.folder)
    with (args.folder / "verified.json").open("x", encoding="utf8") as f:
        print(json.dumps(report, indent=2, ensure_ascii=False), file=f)
    for row in report:
        print(
            row["mode"],
            row["project"],
            row["amount"],
            "draft",
            row["draft"],
            "ms",
            row["elapsed_ms"],
        )


if __name__ == "__main__":
    main()
