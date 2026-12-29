"""Проверить учебный переход из Edge в самостоятельную панель клиента."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

from bench.office_decide_verify import CASES, local_requests
from bench.office_envelope_verify import browser, frame, original, products
from bench.office_mail_verify import check, sha
from integrations.office.decide import MODEL, Controller


def verify(folder):
    route = json.loads((folder / "route.json").read_bytes())
    proof = json.loads((folder / "Проверка.json").read_bytes())
    events = route["events"]
    expected = ["edge", "goal"] + ["adapter", "frame"] * 7 + ["frame", "checked"]
    check(
        [e["kind"] for e in events] == expected, "Нарушена последовательность действий"
    )
    check(events[1]["detail"] == list(CASES["main"]), "Не совпадает цель")
    times = [e["ms"] for e in events]
    check(times == sorted(times), "Нарушен порядок времени")
    check(
        events[-1]["detail"]
        == {"embedded": True, "source_unchanged": True, "user_inputs": 0},
        "Не подтверждено завершение",
    )
    ticket = events[0]["detail"]
    first = browser(folder, proof, ticket)
    first["local_requests"] = local_requests(proof)
    rows, source = original(folder, proof, ticket)
    result = products(folder, rows)
    weights = sha(MODEL.read_bytes())
    check(
        weights
        == json.loads(Path("reports/office-decide-train.json").read_bytes())["sha256"],
        "Контрольная сумма модели",
    )
    policy = Controller()
    outer = hashlib.sha256()
    inner = hashlib.sha256()
    clicks = []
    shown = []
    for i, item in enumerate(events):
        info = item["detail"]
        if item["kind"] == "frame":
            name = "finished" if i == 16 else "shown"
            check(
                info == {"file": f"{i:02}-{name}.png", "stage": name, "capture": False},
                "Нет внешнего кадра",
            )
            frame(folder / info["file"], (1120, 870), outer)
        elif item["kind"] == "adapter":
            n = i // 2
            path = folder / f"input-{n:02}.png"
            frame(path, (1120, 870), inner)
            reply = policy.decision(path.read_bytes(), CASES["main"])
            check(
                all(
                    reply[k] == info[k]
                    for k in ("action", "page", "read", "selected", "frame")
                )
                and abs(reply["score"] - info["score"]) < 0.00001
                and (list(reply["point"]) if reply["point"] else None) == info["point"],
                "Снимок не подтверждает решение",
            )
            clicks.append(reply["action"])
            shown.append(item["ms"])
    check(clicks == [1, 2, 4, 6, 7, 8, 0], "Лишнее действие или неверная цель")
    check(
        all(b - a >= 330 for a, b in pairwise(shown)),
        "Команда не показана перед действием",
    )
    if route["transport"].startswith("Win32"):
        check(
            route["print_window"] + route["wm_printclient"] == 8, "Нужны снимки Win32"
        )
    return {
        "weights_sha256": weights,
        "browser": first,
        "source": source,
        "actions": clicks,
        "transport": route["transport"],
        "observations": 7,
        "observations_sha256": inner.hexdigest(),
        "visible_frames": 8,
        "visible_frames_sha256": outer.hexdigest(),
        "result": result,
        "desktop_ms": times[-1],
        "elapsed_ms": first["elapsed_ms"] + first["handoff_ms"] + times[-1],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    summary = verify(args.folder)
    with (args.out or args.folder / "verified.json").open(
        "x", encoding="utf8"
    ) as stream:
        print(json.dumps(summary, ensure_ascii=False, indent=2), file=stream)
    print(summary["elapsed_ms"], summary["actions"])
