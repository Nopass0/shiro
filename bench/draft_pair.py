"""Counterbalanced end-to-end test of verified denoising on a two-thread CPU."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

from bench.first_word import trial
from shira.dialogue import Dialogue
from shira.draft_gate import Gate

# Independent of the corpus used for calibration. Orders are the 24
# permutations, giving every method six positions of each kind.
PROMPTS = (
    "Объясни, отчего запотевает стекло, если на него подышать.",
    "Как запомнить, что положил ключи в карман, а не оставил дома?",
    "Зачем маленькому кафе вести таблицу расходов?",
    "Запиши числа от девяти до двух по убыванию через запятую.",
    "Подскажи начало письма соседу с просьбой убрать велосипед из прохода.",
    "Какие три вещи взять на прогулку, если обещают дождь?",
    "Дай короткий пример того, как устранить двусмысленность в письме.",
    "Напиши одной фразой, как происходит смена дня и ночи.",
    "Нужен заголовок для отчёта о продажах груш в июне.",
    "Сравни квадрат и ромб двумя предложениями.",
    "Скажи, как проверить сумму чисел в первом столбце.",
    "Объясни бабушке, что такое видеосвязь, в двух фразах.",
    "Для чего чайной чашке ручка?",
    "Что случится, если не сохранить документ перед закрытием?",
    "Предложи три названия сказки про книжку и светлячка.",
    "Как по тени узнать высоту башни, зная свой рост?",
    "Как не забыть, с чего начать завтра утром?",
    "Дай синонимы к слову «надежный» через запятую.",
    "Составь задачу на сложение для первого класса.",
    "Произнеси дни недели в обратном порядке, начни с воскресенья.",
    "Почему тень от дерева меняет направление?",
    "Напиши вежливый ответ на приглашение на выставку.",
    "Почему чай в металлической кружке остывает быстро?",
    "Что проверить перед отправкой отчёта в другую организацию?",
)
MODES = ("direct", "idle", "two", "adaptive")


class Adaptive:
    def __init__(self, net):
        self.net = net
        self.gate = Gate("models/draft_gate.npz")

    def propose(self, history, logits, anchor, passes, min_conf):
        return self.gate.propose(self.net, history, logits, anchor)


def reduce_timings(rows):
    baseline = {r["index"]: r for r in rows if r["case"] == "direct"}
    summary = {}
    for label in MODES:
        group = [r for r in rows if r["case"] == label]
        equal = [r for r in group if r["reply"] == baseline[r["index"]]["reply"]]
        stats = {"equal_text": len(equal), "n": len(group)}
        for field in ("elapsed_ms", "cpu_ms", "first_utf8_ms", "first_phrase_ms"):
            valid = [r for r in equal if r[field] and baseline[r["index"]][field]]
            if not valid:
                continue
            stats[field] = {
                "median": round(statistics.median(r[field] for r in valid), 2),
                "paired_ratio": round(
                    statistics.median(
                        r[field] / baseline[r["index"]][field] for r in valid
                    ),
                    4,
                ),
                "wins": sum(r[field] < baseline[r["index"]][field] for r in valid),
            }
        for tag in ("tokens", "accepted", "proposed", "passes", "draft_ms"):
            stats[tag] = round(sum(r["trace"][tag] for r in group), 2)
        summary[label] = stats
    return summary


def run(a):
    rows = []
    direct = Dialogue(a.root, threads=a.threads, backend="cpu", verify=False)
    tested = Dialogue(a.root, threads=a.threads, backend="cpu", verify=True)
    net = tested.draft
    adaptive = Adaptive(net)
    try:
        for bot in (tested, direct):
            bot.warm(lambda: False)
            bot.generate("Сколько месяцев в году?", length=9, passes=0)
            bot.clear()
        for i, (q, order) in enumerate(
            zip(PROMPTS, itertools.permutations(MODES), strict=True)
        ):
            for label in order:
                bot = direct if label == "direct" else tested
                tested.draft = adaptive if label == "adaptive" else net
                bot.clear()
                bot.warm(lambda: False)
                passes = {"direct": 0, "idle": 0, "two": 2, "adaptive": 1}[label]
                row = trial(bot, q, passes, a.limit, 0.52, label, i)
                rows.append(row)
                a.output.write_text(
                    json.dumps(
                        {"threads": a.threads, "limit": a.limit, "rows": rows},
                        ensure_ascii=False,
                        indent=1,
                    )
                    + "\n"
                )
    finally:
        tested.close()
        direct.close()
    results = reduce_timings(rows)
    a.output.write_text(
        json.dumps(
            {"threads": a.threads, "limit": a.limit, "rows": rows, "results": results},
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--limit", type=int, default=44)
    p.add_argument("--threads", type=int, default=2)
    run(p.parse_args())
