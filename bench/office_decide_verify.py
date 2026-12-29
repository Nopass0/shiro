"""Пересчитать результат каждой ветви и воспроизвести выбор по PNG."""

import argparse
import hashlib
import json
from decimal import Decimal
from email import policy
from email.parser import BytesParser
from pathlib import Path
from statistics import median

from integrations.office.decide import MODEL, Controller
from bench.office_envelope_verify import browser, frame, original, products
from bench.office_mail_verify import audit_bytes, check, ru, sha
from shira.deskwork.office import read_book

CASES = {"main": (5, True, True), "book": (3, False, False), "amount": (4, True, True)}
INPUT = "Загруженный черновик.eml"
BOOK = "Новая книга.xlsx"
MAIL = "Новый черновик.eml"


def copied(folder, name, required):
    return (folder / "Сверка Shiro" / name).read_bytes() == (
        folder / required
    ).read_bytes()


def outputs(folder, rows, name, goal):
    if name == "main":
        return products(folder, rows)
    book = (folder / BOOK).read_bytes()
    check(copied(folder, "Вложение — сверка 01.xlsx", BOOK), "Копия книги отличается")
    sheets = read_book(book)
    check(
        list(sheets) == ["Данные", "Сверка"]
        and [tuple(r) for r in sheets["Данные"]] == rows,
        "Строки или состав книги",
    )
    indices = [i + 1 for i in range(3) if goal[0] & (1 << i)]
    cells = sheets["Сверка"]
    check(len(cells) == len(indices) + 1, "Число выбранных полей")
    for n, i in enumerate(indices, 1):
        total = sum(Decimal(r[i]) for r in rows[1:-1])
        check(
            total == rows[-1][i]
            and cells[n]
            == [rows[0][i], "Совпало", total, total, 0, len(rows) - 2, 0, None],
            "Ошибка сверки",
        )
    result = {"selected": [rows[0][i] for i in indices], "book_sha256": sha(book)}
    written = {f.name for f in (folder / "Сверка Shiro").iterdir()}
    if not goal[2]:
        check(
            written == {"Вложение — сверка 01.xlsx"} and not (folder / MAIL).exists(),
            "Создано лишнее письмо",
        )
        return result
    check(
        written == {"Вложение — сверка 01.xlsx", "Черновик сверки 01.eml"}
        and copied(folder, "Черновик сверки 01.eml", MAIL),
        "Письмо в папке",
    )
    data = (folder / MAIL).read_bytes()
    msg = BytesParser(policy=policy.default).parsebytes(data)
    check(
        not msg.defects
        and sorted(msg.keys())
        == ["Content-Type", "MIME-Version", "Subject", "X-Unsent"]
        and msg["X-Unsent"] == "1"
        and msg["Subject"] == "Сверка итогов таблицы"
        and len(list(msg.iter_parts())) == 2,
        "Адрес или формат",
    )
    body = msg.get_body(preferencelist=("plain",)).get_content()
    check(
        f"Сумма, ₽ — {ru(rows[-1][3])} (итог совпадает)." in body
        and all(
            s not in body
            for s in [
                "Заказов",
                "Объём",
                "@",
                "<",
                ">",
                *[r[0] for r in rows[1:-1]],
            ]
        ),
        "Лишние строки или неверный итог",
    )
    (part,) = msg.iter_attachments()
    raw = part.get_payload(decode=True)
    check(
        part.get_filename() == "Сверка.xlsx"
        and audit_bytes(raw) == {"Сверка": [r[:6] for r in cells]},
        "Формат вложения",
    )
    return {
        **result,
        "eml_sha256": sha(data),
        "attachment_sha256": sha(raw),
        "recipients": 0,
        "attachment_sheets": 1,
        "attachment_rows": len(indices),
    }


def replay(folder, goal, name):
    route = json.loads((folder / "route.json").read_bytes())
    items = route["events"]
    kinds = [e["kind"] for e in items]
    captures = [e["detail"] for e in items if e["kind"] == "frame"]
    decisions = [e["detail"] for e in items if e["kind"] == "policy"]
    check(route["captures"] == 2 and len(captures) == len(decisions) + 2, "Снимки")
    check(
        [f["capture"] for f in captures] == [True, True] + [False] * len(decisions),
        "Повторная сверка",
    )
    required = ["edge", "guided"] if name == "main" else []
    required += (
        ["frame"] * 3
        + ["goal", "policy"]
        + ["frame", "policy"] * (len(decisions) - 1)
        + ["checked"]
    )
    check(
        kinds == required
        and items[-1]["detail"] == {"embedded": goal[2], "source_unchanged": True},
        "Нет маркированного решения для каждого действия",
    )
    times = [ev["ms"] for ev in items]
    check(times == sorted(times), "Порядок кадров")
    check(
        [ev["detail"] for ev in items if ev["kind"] == "goal"] == [list(goal)],
        "Изменена цель",
    )
    if route["transport"].startswith("Win32"):
        check(route["print_window"] + route["wm_printclient"] == len(captures), "Win32")
    digest = hashlib.sha256()
    for i, ev in enumerate(items):
        if ev["kind"] == "frame":
            info = ev["detail"]
            check(
                info["stage"] in {"scan", "initial", "observed"}
                and info["file"] == f"{i:02}-{info['stage']}.png",
                "Имя снимка",
            )
            frame(folder / info["file"], (1120, 870), digest)
    ctrl = Controller()
    pages = []
    selected = 7
    moves = []
    for capture, observed in zip(captures[2:], decisions, strict=True):
        actual = ctrl.decision((folder / capture["file"]).read_bytes(), goal)
        check(
            all(
                actual[k] == observed[k]
                for k in ("frame", "action", "page", "read", "selected")
            ),
            "Изменилась классификация",
        )
        check(
            (list(actual["point"]) if actual["point"] else None) == observed["point"],
            "Не та точка",
        )
        check(
            abs(actual["score"] - observed["score"]) < 0.00001,
            "Не совпала оценка модели",
        )
        if actual["page"] == "table":
            check(actual["selected"] == selected, "После щелчка изменилось другое поле")
        action = actual["action"]
        if 3 <= action <= 5:
            selected ^= 1 << (action - 3)
        if action == 6:
            check(selected == goal[0], "Сохранены другие поля")
        moves.append(action)
        pages.append(actual["page"])
    check(
        moves[-1] == 0
        and moves.count(0) == 1
        and moves.count(1) == int(goal[1])
        and moves.count(8) == int(goal[2]),
        "Выход за цель",
    )
    minimum = (goal[0] ^ 7).bit_count() + 2 * goal[1] + 1 + 2 * goal[2]
    check(len(moves) == minimum + 1, "Лишние действия")
    return {
        "goal": goal,
        "transport": route["transport"],
        "screens": len(captures),
        "screens_sha256": digest.hexdigest(),
        "actions": moves,
        "pages": pages,
        "clicks": len(moves) - 1,
        "median_vision_ms": round(median(e["vision_ms"] for e in decisions), 3),
        "median_adapter_us": round(median(e["predict_us"] for e in decisions), 3),
        "elapsed_ms": times[-1],
    }


def local_requests(proof):
    # Намеренно отдельный список, чтобы сравнить границы двух компонентов.
    allowed = {
        "GET /mail",
        "GET /letter",
        "GET /files",
        "GET /table",
        "GET /report",
        "GET /draft",
        "GET /review",
        "GET /ui.js",
        "GET /ui.css",
        "GET /asset/draft",
        "POST /apply",
    }
    requests = proof.get("local_requests")
    check(
        isinstance(requests, dict)
        and requests.keys() <= allowed
        and all(type(n) is int and n > 0 for n in requests.values())
        and sum(requests.values()) == proof["requests"]
        and requests.get("GET /asset/draft") == 1
        and requests.get("POST /apply", 0) > 0,
        "Не подтверждён журнал локальных запросов браузера",
    )
    return requests


def verify(folder, *, isolation=False):
    report = json.loads(Path("reports/office-decide-train.json").read_bytes())
    weights = sha(MODEL.read_bytes())
    check(weights == report["sha256"], "Контрольная сумма модели")
    route = json.loads((folder / "route.json").read_bytes())
    proof = json.loads((folder / "Проверка.json").read_bytes())
    ticket = route["events"][0]["detail"]
    edge = browser(folder, proof, ticket)
    if isolation or "local_requests" in proof:
        edge["local_requests"] = local_requests(proof)
    rows, source = original(folder, proof, ticket)
    output = {}
    for name, goal in CASES.items():
        trial = folder if name == "main" else folder / name
        check(
            sha((trial / INPUT).read_bytes()) == source["eml_sha256"], "Входное письмо"
        )
        output[name] = {
            **replay(trial, goal, name),
            "result": outputs(trial, rows, name, goal),
        }
    return {
        "weights_sha256": weights,
        "browser": edge,
        "source": source,
        "branches": output,
        "main_ms": edge["elapsed_ms"]
        + edge["handoff_ms"]
        + output["main"]["elapsed_ms"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--require-isolation", action="store_true")
    args = p.parse_args()
    results = verify(args.folder, isolation=args.require_isolation)
    with (args.out or args.folder / "verified.json").open("x", encoding="utf8") as f:
        print(json.dumps(results, indent=2, ensure_ascii=False), file=f)
    print(results["main_ms"], [e["actions"] for e in results["branches"].values()])
