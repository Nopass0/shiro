"""Проверить все 28 маршрутов от флажков цели до итоговых файлов."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path
from statistics import median

from bench.office_envelope_verify import Files, frame
from bench.office_mail_verify import audit_bytes, check, ru, sha
from bench.office_web.records import BOOK, REPORT, create_case
from bench.office_web.verify import ReadReport, sheet_values, truth
from integrations.office.decide import MODEL, Controller, parse_goal
from shira.deskwork.office import read_book

ALLOW = "Разрешить Ши́ро самостоятельно сохранить учебные результаты"
SHOW = "Показать сводку из письма"
DRAFT = "Подготовить черновик"
FIELDS = ("Заказы", "Объём", "Сумма, ₽")
OUTPUT = "Новая книга.xlsx"
LETTER = "Новый черновик.eml"


def source(folder, record):
    original = (folder / "Вход.eml").read_bytes()
    check(sha(original) == record["sha256"], "Изменены байты учебного письма")
    data = Files()
    case = create_case(record["seed"], data)
    _, rows = truth(case, data)
    mail = BytesParser(policy=policy.default).parsebytes(original)
    parts = list(mail.iter_attachments())
    check(
        not mail.defects
        and len(parts) == 2
        and mail["In-Reply-To"] == case.last_approved().ref,
        "Не совпадает входное письмо",
    )
    docs = {part.get_filename(): part.get_payload(decode=True) for part in parts}
    check(
        set(docs) == {BOOK, REPORT}
        and sheet_values(docs[BOOK]) == rows
        and ReadReport(docs[REPORT]).matches(case, rows),
        "Исходная книга или документ отличается от реестра",
    )
    return rows


def products(folder, rows, tokens):
    mask, _, draft = tokens
    columns = [i for i in (1, 2, 3) if mask & (1 << (i - 1))]
    body = []
    data = (folder / OUTPUT).read_bytes()
    sheets = read_book(data)
    check(
        list(sheets) == ["Данные", "Сверка"]
        and [tuple(row) for row in sheets["Данные"]] == rows,
        "Изменены строки в обработанной копии",
    )
    audit = sheets["Сверка"]
    check(len(audit) == len(columns) + 1, "Лишние или потерянные итоги")
    for pos, i in enumerate(columns, 1):
        subtotal = sum(Decimal(r[i]) for r in rows[1:-1])
        label = rows[0][i]
        check(
            rows[-1][i] == subtotal
            and audit[pos]
            == [label, "Совпало", subtotal, subtotal, 0, len(rows) - 2, 0, None],
            "Итог или состав выбранных полей",
        )
        body.append(f"{label} — {ru(subtotal)} (итог совпадает).")
    result = {"selected": [rows[0][i] for i in columns], "book_sha256": sha(data)}
    letters = {f.name for f in folder.glob("*.eml")} - {"Вход.eml"}
    check(letters == ({LETTER} if draft else set()), "Несогласованный черновик")
    if not draft:
        return result
    data = (folder / LETTER).read_bytes()
    msg = BytesParser(policy=policy.default).parsebytes(data)
    parts = list(msg.iter_parts())
    check(
        not msg.defects
        and sorted(msg.keys())
        == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and msg["X-Unsent"] == "1"
        and msg["Subject"] == "Сверка итогов таблицы"
        and len(parts) == 2
        and parts[0].get_content_type() == "text/plain"
        and not any(p.defects for p in parts),
        "Черновик содержит адресата или лишние части",
    )
    expected = (
        "Здравствуйте!\n\n"
        f"Во вложении сводка по таблице. Строк данных — {len(rows) - 2}. Проверено столбцов — {len(columns)}.\n\n"
        + "\n".join(body)
        + "\n\nПожалуйста, проверьте результаты перед использованием."
    )
    check(
        parts[0].get_content().replace("\r\n", "\n") == expected,
        "Лишние строки или неверные числа в ответе",
    )
    item = parts[1]
    attachment = item.get_payload(decode=True)
    check(
        item.get_filename() == "Сверка.xlsx"
        and item.is_attachment()
        and audit_bytes(attachment) == {"Сверка": [r[:6] for r in audit]},
        "Во вложении должны быть только выбранные итоги",
    )
    return {
        **result,
        "eml_sha256": sha(data),
        "attachment_sha256": sha(attachment),
        "recipients": 0,
    }


def switches(events):
    names = [e["detail"]["label"] for e in events if e["kind"] == "driver"]
    check(
        names and names[0] == ALLOW and len(names) == len(set(names)),
        "Некорректное подтверждение",
    )
    fields, inspect, draft = 5, True, True
    for name in names[1:]:
        if name == SHOW:
            inspect = False
        elif name == DRAFT:
            draft = False
        elif name in FIELDS:
            fields ^= 1 << FIELDS.index(name)
            check(fields != 0, "Нельзя убрать последний показатель")
        else:
            raise ValueError("Стенд нажал на другую кнопку")
    return fields, inspect, draft


def valid_path(actions, tokens):
    """Независимый автомат с любым допустимым порядком снятия отметок."""
    fields, inspect, draft = tokens
    chosen = 7
    page = "table"
    seen = False
    for move in actions:
        if page == "table" and move == 1 and inspect and not seen:
            page = "report"
            seen = True
        elif page == "report" and move == 2:
            page = "table"
        elif (
            page == "table"
            and move in (3, 4, 5)
            and ((chosen ^ fields) & (1 << (move - 3)))
        ):
            chosen ^= 1 << (move - 3)
        elif page == "table" and move == 6 and seen == inspect and chosen == fields:
            page = "book"
        elif page == "book" and move == 7 and draft:
            page = "letter"
        elif page == "letter" and move == 8:
            page = "saved"
        elif page == ("saved" if draft else "book") and move == 0:
            page = "done"
        else:
            raise ValueError("Недопустимое нажатие, пропуск или повтор")
    check(page == "done", "Незавершённое действие")


def episode(folder, seed):
    full = json.loads((folder / "route.json").read_bytes())
    events = full["events"]
    kinds = [e["kind"] for e in events]
    tokens = switches(events)
    meta = events[0]["detail"]
    check(meta["seed"] == seed and kinds.count("goal") == 1, "Подмена задания")
    goal_idx = kinds.index("goal")
    check(parse_goal(events[goal_idx]["detail"]) == tokens, "Изменилась цель")
    check(
        kinds[:goal_idx] == ["sample"] + ["driver"] * (goal_idx - 2) + ["frame"],
        "Подмена флажков",
    )
    count = (7 ^ tokens[0]).bit_count() + 2 * (tokens[1] + tokens[2]) + 2
    check(
        kinds[goal_idx:]
        == ["goal"] + ["adapter", "frame"] * count + ["frame", "checked"]
        and events[-1]["detail"]
        == {"source_unchanged": True, "embedded": tokens[2], "user_inputs": 0},
        "Лишние действия после подтверждения",
    )
    elapsed = [e["ms"] for e in events]
    check(elapsed == sorted(elapsed) and elapsed[0] >= 0, "Порядок событий")
    check(full["captures"] == 0, "Запрошен захват другого окна")
    if full["transport"].startswith("Win32"):
        check(
            full["print_window"] + full["wm_printclient"] == count + 2,
            "Нужны кадры окна Win32",
        )
    rows = source(folder, meta)
    result = products(folder, rows, tokens)
    visible = hashlib.sha256()
    images = hashlib.sha256()
    route = []
    spent = []
    policy = Controller()
    for i, e in enumerate(events):
        rec = e["detail"]
        if e["kind"] == "frame":
            role = (
                "choice"
                if i < goal_idx
                else "finished"
                if i == len(events) - 2
                else "shown"
            )
            name = f"{i:02}-{role}.png"
            check(
                rec == {"file": name, "stage": role, "capture": False}, "Запись кадра"
            )
            frame(folder / name, (1120, 870), visible)
        if e["kind"] == "adapter":
            src = folder / f"input-{len(route) + 1:02}.png"
            frame(src, (1120, 870), images)
            replay = policy.decision(src.read_bytes(), tokens)
            check(
                all(
                    rec[k] == replay[k]
                    for k in ("frame", "action", "page", "read", "selected")
                )
                and (list(replay["point"]) if replay["point"] else None) == rec["point"]
                and abs(rec["score"] - replay["score"]) < 0.00001,
                "Решение не подтверждается снимком",
            )
            route.append(rec["action"])
            spent.append((rec["vision_ms"], rec["predict_us"]))
    valid_path(route, tokens)
    return {
        "seed": seed,
        "source": meta["sha256"],
        "transport": full["transport"],
        "goal": list(tokens),
        "fields_out_of_training": tokens[0] == 5,
        "actions": route,
        "elapsed_ms": elapsed[-1] - elapsed[goal_idx],
        "choice_to_file_ms": elapsed[-1],
        "observations_sha256": images.hexdigest(),
        "visible_frames_sha256": visible.hexdigest(),
        "result": result,
    }, spent


def verify(folder, base):
    weights = json.loads(Path("reports/office-decide-train.json").read_bytes())
    check(
        weights["sha256"] == sha(MODEL.read_bytes()) and weights["held_goal_mask"] == 5,
        "Модель изменилась",
    )
    items = []
    latency = []
    for i in range(28):
        record, times = episode(folder / f"{i:02}", base + 38_003 * i)
        expected = ((i * 3 + 4) % 7 + 1, not bool(i & 1), not bool(i & 2))
        check(tuple(record["goal"]) == expected, "Комбинация отличается от плана")
        items.append(record)
        latency.extend(times)
    combinations = Counter(tuple(item["goal"]) for item in items)
    check(
        combinations
        == Counter(itertools.product(range(1, 8), [False, True], [False, True])),
        "Не все варианты проверены",
    )
    check(len({item["source"] for item in items}) == 28, "Повтор письма")
    return {
        "base_seed": base,
        "weights_sha256": weights["sha256"],
        "totals": {
            "distinct_receipts": len(items),
            "distinct_goals": len(combinations),
            "goals_with_held_fields": sum(
                item["fields_out_of_training"] for item in items
            ),
            "books": len(items),
            "drafts": sum("eml_sha256" in item["result"] for item in items),
            "decisions": len(latency),
            "presses": len(latency) - len(items),
            "documents_opened": sum(1 in item["actions"] for item in items),
            "median_vision_ms": round(median(t for t, _ in latency), 3),
            "median_adapter_us": round(median(t for _, t in latency), 3),
            "median_panel_ms": median(item["elapsed_ms"] for item in items),
            "median_choice_to_file_ms": median(
                item["choice_to_file_ms"] for item in items
            ),
        },
        "cases": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    data = verify(options.folder, options.seed)
    with (options.out or options.folder / "verified.json").open(
        "x", encoding="utf8"
    ) as stream:
        print(json.dumps(data, ensure_ascii=False, indent=2), file=stream)
    print(data["totals"])
