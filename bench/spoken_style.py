"""Counterbalanced voice prompt comparison, each cold user turn with warm system prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from unittest.mock import patch

from bench.first_word import trial
from shira import conversation
from shira.dialogue import Dialogue
from shira.draft_data import chat_prompt

SYSTEM_NATURAL = (
    "Ты Широ, голосовая помощница на компьютере. Говори о себе в женском роде, обращайся на ты. "
    "Отвечай по-русски. Сразу дай конкретный ответ или готовый пример в одном-двух коротких предложениях. "
    "Говори простыми словами без разметки и эмодзи. Не выдумывай свои действия и личный опыт."
)
SYSTEM_SHORT = (
    "Ты — Широ, виртуальная помощница. Отвечай по-русски, естественно, на ты. "
    "Сначала короткий ответ по сути, затем важная подробность. "
    "Пиши как для чтения вслух. Не выдумывай о себе и своих действиях."
)
SYSTEM_DIRECT = (
    "Ты — Широ. Отвечай на русском языке, коротко и точно, без вступления. "
    "Если просят составить текст, сразу дай готовый вариант. Не используй смайлики и разметку. "
    "Ты программа на компьютере. Говори о себе в женском роде. Не придумывай свой опыт."
)
ORIG = conversation.render
STYLES = ("current", "natural", "short", "direct")
DEVELOP = (
    "как написать короткое поздравление для лучшего друга",
    "расскажи мне забавную историю про двух котят и клубок",
    "как вежливо напомнить знакомому про обещанную встречу",
    "объясни почему в горах чайник закипает быстрее",
    "что можно быстро приготовить из яиц и помидоров",
    "как лучше проверить расчёт в таблице если итог не совпал",
    "мне завтра выступать перед классом и я переживаю",
    "где стоит искать потерянную закладку в браузере",
    "почему горячая вода в термосе долго не остывает",
    "напиши короткую записку соседям что завтра до обеда будет шумно",
    "придумай название для детской книжки про облака и лето",
    "скажи как отличить просьбу от требования на примере",
    "почему голос в пустой комнате звучит по другому",
    "придумай простой пример чтобы объяснить разницу между площадью и периметром",
    "как по английски сказать я немного задержусь",
    "какое у тебя было любимое блюдо в детстве",
)
TRANSFER = (
    "придумай тёплую короткую фразу для открытки на новоселье",
    "составь вежливый отказ от приглашения на воскресный ужин",
    "сегодня я очень устал а ещё надо всё собрать в дорогу",
    "расскажи мини сказку про ежика который потерял свою тень",
    "посоветуй название для мастерской бумажных фонариков",
    "как объяснить ребёнку что такое дробь на примере яблока",
    "что делает кнопка отменить в текстовом редакторе",
    "тонет ли лёд в стакане воды и почему",
    "почему когда поезд трогается нас отклоняет назад",
    "как лучше ответить что я согласен но хочу уточнить цену",
    "придумай короткую смешную подпись к фото собаки в сапогах",
    "как поступить если я потерял карту банка",
    "подскажи как объяснить бабушке для чего нужен архив файлов",
    "подскажи как назвать папки чтобы они шли по месяцам в правильном порядке",
    "в какой стране ты была на каникулах прошлым летом",
    "как правильно произнести по английски я ищу вокзал",
    "зачем вытирают конденсат с окна",
    "как лучше сообщить коллеге что он прислал пустое вложение",
    "скажи как объяснить фразу медвежья услуга на одном примере",
    "придумай смешную концовку истории про ленивого будильника",
    "какой овощ можно добавить в омлет вместо помидоров",
    "я только что удалил важный документ куда сначала смотреть",
    "напиши короткое спасибо преподавателю который помог мне подготовиться к экзамену",
    "что за явление когда во время дождя видно радугу",
)


def styled(mode):
    if mode == "current":
        return ORIG
    system = {
        "natural": SYSTEM_NATURAL,
        "short": SYSTEM_SHORT,
        "direct": SYSTEM_DIRECT,
    }[mode]

    def render(text, context, history, cues):
        cue, query = conversation.split_delivery(text)
        if mode == "short":
            return chat_prompt(
                conversation.user(query), context, history, system=system
            ) + conversation.assistant(cue)
        if cue:
            query += "\nТон ответа — " + cue + "."
        return chat_prompt(query, context, history, system=system)

    return render


def summarize(rows):
    out = {}
    for mode in dict.fromkeys(x["case"] for x in rows):
        subset = [r for r in rows if r["case"] == mode]
        out[mode] = {
            "n": len(subset),
            **{
                k: statistics.median(r[k] for r in subset)
                for k in ("first_utf8_ms", "first_phrase_ms", "elapsed_ms", "cpu_ms")
                if all(r[k] is not None for r in subset)
            },
            "limits": sum(x["trace"]["stop"] == "limit" for x in subset),
            "tokens": sum(x["trace"]["tokens"] for x in subset),
            "empty": sum(not x["reply"] for x in subset),
        }
    return out


def run(args):
    cases = (DEVELOP if args.split == "dev" else TRANSFER)[: args.count]
    modes = tuple(args.modes)
    report = {
        "split": args.split,
        "modes": modes,
        "threads": args.threads,
        "limit": args.limit,
        "rows": [],
    }
    report["lock"] = hashlib.sha256(
        json.dumps(cases, ensure_ascii=False).encode("utf8")
    ).hexdigest()
    bot = Dialogue(
        args.root, Path("models"), threads=args.threads, backend="cpu", verify=False
    )
    args.dest.parent.mkdir(exist_ok=True, parents=True)
    saved = {}
    try:
        for i, query in enumerate(cases):
            # Rotate each mode into each position. One shared, frozen model.
            n = i % len(modes)
            for mode in modes[n:] + modes[:n]:
                render = styled(mode)
                with (
                    patch("shira.conversation.render", render),
                    patch("shira.dialogue.render", render),
                ):
                    bot.clear()
                    bot.prefix, bot.public_tokens = saved.get(mode, (None, None))
                    if mode not in saved:
                        if not bot.warm(lambda: False):
                            raise ValueError("no public prefix")
                        saved[mode] = (bot.prefix, bot.public_tokens)
                    result = trial(bot, query, 0, args.limit, 0.52, mode, i)
                    report["rows"].append(result)
                    print(i, mode, result["reply"], flush=True)
                    report["results"] = summarize(report["rows"])
                    args.dest.write_text(
                        json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf8",
                    )
    finally:
        bot.close()
    print(report["results"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=Path(".local/gguf"))
    p.add_argument("--split", choices=("dev", "transfer"), default="dev")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--modes", nargs="+", choices=STYLES, default=STYLES)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--limit", type=int, default=68)
    run(p.parse_args())
