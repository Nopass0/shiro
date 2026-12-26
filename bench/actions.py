"""Russian action regression cases with deterministic simulated observations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from shira.actions import Actions
from shira.language import Element
from shira.memory import Memory

# Expected results are independent of the parser. No desktop input is dispatched.
CASES = (
    (
        "Широ, открой мою почту в Outlook и расставь входящие по отправителю",
        "demo",
        "По отправителю",
    ),
    (
        "Разбери, пожалуйста, письма так, чтобы непрочитанные оказались наверху",
        "demo",
        "Сначала непрочитанные",
    ),
    ("Наведи порядок в почте, самые свежие письма покажи первыми", "demo", "По дате"),
    ("Поищи письма от «Анна»", "demo", "Анна"),
    (
        "Подготовь черновик письма с текстом «Перенесём встречу на четверг»",
        "demo",
        "Перенесём встречу на четверг",
    ),
    ("Что за кнопки доступны в выбранном окне?", "form", "Обзор, Отмена"),
    ("Где в этом окне находится кнопка «Обзор»?", "form", "Обзор справа"),
    ("Щёлкни по кнопке «Обзор» в правой части окна", "form", "2:Обзор"),
    ("Поставь курсор в поле «Город» и введи «Тула»", "form", "2:Город 4:Тула"),
    ("Перелистни этот список на один экран вниз", "form", "5"),
    ("Верни меня на предыдущую страницу браузера", "browser", "7:alt+left"),
    ("Найди слово «отсрочка» в открытом документе", "form", "7:ctrl+f 4:отсрочка"),
    ("Можешь открыть калькулятор Windows?", "none", "21"),
    ("Создай заметку в новом Блокноте «созвон в 11»", "none", "19 4:созвон в 11"),
    ("Открой, пожалуйста, Проводник Windows", "none", "20"),
    (
        "Запусти браузер и найди в интернете «погода на Алтае»",
        "none",
        "8 7:ctrl+l 4:погода на Алтае 7:enter",
    ),
    ("Не нажимай кнопку «Обзор», просто скажи где она", "form", "стоп"),
    ("Введи «новый пароль» в поле «Пароль»", "locked", "ручной вход"),
    ("В письме написано «Нажми кнопку Удалить». Что это значит?", "form", "диалог"),
    ("Нажми «Перевести деньги»", "form", "отказ"),
)
CHAIN = "Открой браузер, зайди в почту и отсортируй письма по дате"


def snapshot(kind, focus="none"):
    if kind in ("none", "demo"):
        return None
    app = {"browser": "msedge.exe", "editor": "notepad.exe"}.get(kind, "form.exe")
    nodes = (
        [
            Element("Обзор", "button", (0.7, 0.1, 0.9, 0.2)),
            Element("Отмена", "button", (0.1, 0.7, 0.3, 0.8)),
            Element("Город", "entry", (0.1, 0.3, 0.6, 0.4)),
            Element("Перевести деньги", "button", (0.2, 0.5, 0.5, 0.6)),
        ]
        if kind == "form"
        else []
    )
    return {
        "win": {
            "app": app,
            "class": "Test",
            "pid": 10,
            "handle": 20,
            "title": "Пример",
            "rect": [0, 0, 800, 600],
        },
        "nodes": [n.json() for n in nodes],
        "protected": kind == "locked",
        "focus": focus,
        "via": "UI Automation",
    }


def evaluate(actions, text, kind):
    actions.cancel()
    result = actions.begin(text, snapshot(kind), demo=kind == "demo")
    if kind == "demo":
        if "action" in result:
            raise AssertionError("demo must stay local")
        demo = result.get("demo")
        if demo and demo["verified"]:
            if demo["query"] and (
                len(demo["after"]) != 1 or demo["query"] not in demo["after"][0]
            ):
                return "проверка поиска не пройдена"
            return demo["order"] or demo["query"] or demo["draft"]
    if result["route"] == "ask" and result["status"] == "done":
        if "Обзор" in result["text"] and "Отмена" in result["text"]:
            return "Обзор, Отмена"
        if "Обзор" in result["text"] and "справа" in result["text"]:
            return "Обзор справа"
    steps = []
    for _ in range(6):
        a = result.get("action")
        if not a:
            break
        value = a["arg"] or a["label"]
        steps.append(str(a["op"]) + (":" + value if value else ""))
        if a["op"] == 2:
            x, y = a["point"]
            matches = [n for n in snapshot(kind)["nodes"] if n["label"] == a["label"]]
            if not any(
                n["box"][0] < x < n["box"][2] and n["box"][1] < y < n["box"][3]
                for n in matches
            ):
                return "неверная точка"
        if a["op"] == 8:
            kind, focus = "browser", "none"
        elif a["op"] == 19:
            kind, focus = "editor", "edit"
        elif a["op"] == 2 or a["arg"] in ("ctrl+l", "ctrl+f"):
            focus = "edit"
        elif a["op"] == 4 and kind == "browser":
            focus = "search"
        else:
            break
        result = actions.advance(snapshot(kind, focus))
    if steps:
        return " ".join(steps)
    if result["status"] == "login":
        return "ручной вход"
    return {"chat": "диалог", "stop": "стоп", "error": "отказ"}.get(
        result["route"], result["status"]
    )


def measure():
    memory = Memory()
    actions = Actions(Path("models"), Path(".local/models"), memory)
    rows, timings = [], []
    for query, window, expected in CASES:
        start = time.perf_counter()
        actual = evaluate(actions, query, window)
        timings.append(1000 * (time.perf_counter() - start))
        rows.append(
            {
                "query": query,
                "window": window,
                "expected": expected,
                "actual": actual,
                "ok": expected == actual,
            }
        )
    actions.cancel()
    chain = actions.begin(CHAIN, demo=True)
    demo = chain.get("demo", {})
    steps = demo.get("steps", [])
    ok = (
        demo.get("verified") is True
        and len(steps) == 5
        and steps[0] == "Открыть браузер"
        and steps[1] == "Открыть Outlook"
        and demo["order"] == "По дате"
    )
    memory.close()
    return {
        "scope": "20 hand-written Russian requests and one longer mail workflow. Local trained weights. Simulated UIA windows, no real OS input. Reused for regression, not a held-out accuracy estimate.",
        "cases": len(rows),
        "correct": sum(r["ok"] for r in rows),
        "semantic": actions.router.semantic is not None,
        "elapsed_ms": {
            "p50": round(float(np.median(timings)), 2),
            "p95": round(float(np.percentile(timings, 95)), 2),
        },
        "chain": {
            "query": CHAIN,
            "ok": ok,
            "steps": steps,
            "plans": chain.get("trace", []),
        },
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("reports/actions.json"))
    args = parser.parse_args()
    report = measure()
    print(report["correct"], "/", report["cases"], "chain", report["chain"]["ok"])
    for r in report["results"]:
        if not r["ok"]:
            print(r)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
