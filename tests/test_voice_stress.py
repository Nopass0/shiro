"""The ё reader changes spoken Russian only, without a runtime analyser."""

import hashlib
from pathlib import Path

import numpy as np

from bench.voice_stress import CONTROL, prompts
from shira.articulation import ArticulatedFront
from shira.mel_diction import spelling
from shira.mel_stress import SHA256, SIZE, lookup, normalize, restored
from shira.pronounce import key

TABLE = Path("models/voice_stress.bin")


def test_mail_and_clipboard_preserve_explicit_pronunciation():
    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(TABLE)
    for raw, target in (
        ("Проверь почту в Gmail.", "джим+ейл"),
        ("В поиске Джимейл укажи дату.", "джим+ейл"),
        ("Скопируй в Gmail запрос.", "джим+ейл"),
        ("В Джи́мейл.", "дж+имейл"),
        ("Нажми на значок Дж+имейл.", "дж+имейл"),
        ("История буфера выключена.", "б+уфера"),
        ("Как вставить из буфера?", "б+уфера"),
        ("Удали историю буфера обмена.", "б+уфера"),
        ("Из системного буфера обмена.", "б+уфера"),
        ("История буфера́.", "буфер+а"),
        ("Значок буфер+а обмена.", "буфер+а"),
    ):
        assert target in front.stress(raw), raw
    for raw in ("Проверили вагонные буфера.", "Нужна история. Буфера нет."):
        front.contextual = False
        previous = front.stress(raw)
        front.contextual = True
        assert front.stress(raw) == previous
    assert ArticulatedFront().stress("Gmail.") == "джим+ейл."


def test_paged_index_is_sorted_and_optional(tmp_path):
    assert lookup(None) is None
    assert lookup(tmp_path / "missing") is None
    bad = tmp_path / "voice_stress.bin"
    bad.write_bytes(b"\0")
    assert lookup(bad) is None
    assert normalize("новый отчет.", None) == "новый отчет."
    table = lookup(TABLE)
    assert isinstance(table, np.memmap)
    assert table.flags.writeable is False
    assert hashlib.sha256(TABLE.read_bytes()).hexdigest() == SHA256
    assert table.shape == (SIZE,)
    assert np.all((table[1:] >> 6) > (table[:-1] >> 6))


def test_restoration_respects_collisions_and_ambiguity():
    t = lookup(TABLE)
    for word in (
        "отчёт",
        "отчётами",
        "чёрная",
        "ещё",
        "найдём",
        "жёлтый",
        "четвёртого",
        "подождём",
    ):
        assert restored(word.replace("ё", "е"), t) == word
        assert restored(word, t) == word
    for w in (
        "все",
        "села",
        "перед",
        "узнает",
        "открыть",
        "подальше",
        "текст",
        "уже",
        "нос",
        "затем",
        "е" * 65,
    ):
        assert restored(w, t) == w
    for j in (0, 1, 3, 6, 28, 63):
        fake = np.asarray([key("стена") | j], dtype="<u8")
        assert restored("стена", fake) == "стена"


def test_automatic_loading_no_external_data_needed(tmp_path):
    path = tmp_path / "accent.bin"
    before = ArticulatedFront(path)
    assert before.readings is None
    (tmp_path / "voice_stress.bin").write_bytes(TABLE.read_bytes())
    voice = ArticulatedFront(path)
    assert voice.readings is not None
    assert voice.stress("Отчет.") == "отчёт."
    assert voice.stress("Широ.") == "ш+иро."
    assert voice.stress("Я Ши́ро.") == "я ш+иро."
    assert voice.stress("Все письма.") == "все п+исьма."
    assert voice.stress("Открою почту.").endswith("п+очту.")
    assert voice.stress("Почту за честь.").startswith("почт+у ")
    assert voice.stress("Два часа.") == "два час+а."
    assert voice.stress("Восемь утра.").endswith("утр+а.")
    assert voice.stress("Три вечера.").endswith("в+ечера.")
    assert voice.stress("Все еще здесь?") == "всё ещё здесь?"
    assert voice.stress("Мы все еще здесь?") == "мы все ещё здесь?"
    assert voice.stress("Я была дома.").endswith("д+ома.")
    assert voice.stress("Два слова.") == "два сл+ова."
    assert voice.stress("У самого края.") == "у с+амого кр+ая."
    assert voice.stress("С края поля.") == "с кр+ая п+оля."
    assert voice.stress("В моем отчете.") == "в моём отчёте."
    for text in (
        "Мой отче́т.",
        "Отч+ет за май.",
        "В+се хорошо.",
        "т+акая",
        "Почт+у",
        "Пор+а",
        "П+ора",
        "Го́лоса",
        "0,5 × 3 = 1,5",
        "Пробел + Enter",
        "Я Ши́ро.",
        "Ctrl+Shift+Esc.",
        "Папка.xlsx",
        "Скриншот 1024×768",
        "В 13:05.",
        "Сюда 4 ГБ.",
        "На 3 процента.",
    ):
        assert voice.stress(text) == before.stress(text)


def test_authored_reading_targets_and_desired_non_changes():
    base = ArticulatedFront(".local/models/accent.bin")
    base.readings = None
    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(TABLE)
    for _, _, _, text, expected in prompts():
        output = spelling(front.stress(text))
        for target in expected:
            assert target in output
        assert output.replace("+", "").replace("ё", "е") == base.stress(text).replace(
            "+", ""
        ).replace("ё", "е")
    front.contextual = False  # Original restoration study excluded agreement.
    for text in CONTROL:
        assert front.stress(text) == base.stress(text)


def test_agreement_scoped_to_ambiguous_readings():
    from bench.voice_agreement import CHECK, CONTROLS, DEV, TOKEN, target

    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(TABLE)
    for ref in (line[-1] for line in (*DEV, *CHECK)):
        i, expected = target(ref)
        prompt = ref.replace("+", "").replace("ё", "е")
        text = spelling(front.stress(prompt))
        assert TOKEN.findall(text)[i] == expected, ref
    # Some CI environments do not ship the optional broad accent dictionary.
    # A safe rule must preserve the fallback in either case.
    for ref in CONTROLS:
        prompt = ref.replace("+", "")
        front.contextual = False
        previous = front.stress(prompt)
        front.contextual = True
        assert front.stress(prompt) == previous, ref


def test_plural_parts_and_train_genitive_without_crossing_manual_accents():
    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(TABLE)
    for raw, target in (
        ("На две части.", "ч+асти"),
        ("Эти части лежат рядом.", "ч+асти"),
        ("В верхней части экрана.", "ч+асти"),
        ("Соберём все части изображения.", "ч+асти"),
        ("По большей части.", "ч+асти"),
        ("Проверь номер поезда.", "п+оезда"),
        ("Время прибытия скорого поезда.", "п+оезда"),
        ("Остановка следующего поезда.", "п+оезда"),
        ("Номер поезда́.", "поезд+а"),
        ("Все част+и здесь.", "част+и"),
    ):
        assert target in front.stress(raw)
    for raw in (
        "Не части, пожалуйста.",
        "Сначала номер. Поезда приходят утром.",
        "Встречные поезда.",
        "В расписании все поезда.",
        "Прибытие. Какие поезда?",
        "Три поезда.",
    ):
        front.contextual = False
        reference = front.stress(raw)
        front.contextual = True
        assert front.stress(raw) == reference


def test_explicit_agreement_and_punctuation():
    front = ArticulatedFront(".local/models/accent.bin")
    front.readings = lookup(TABLE)
    for raw, word in [
        ("Какого цвета́ этот блок?", "цвет+а"),
        ("С какой стр+оки начнём?", "стр+оки"),
        ("С какой стро́ки начнём?", "стр+оки"),
        ("Сто́ит пешка.", "ст+оит"),
        ("Какого? Цвет+а.", "цвет+а."),
        ("Сперва выбираем дверной за́мок.", "з+амок"),
        ("Возьми к+ирку.", "к+ирку"),
    ]:
        assert word in front.stress(raw)
    for raw in (
        "С какой? Строки видны.",
        "Числа. Какого?",
        "Вставь ключ. Замок наверху.",
        "Там стоит. Сундук под лестницей.",
        "Слева видны реки и горы.",
        "Сколько стоит эта кирка?",
        "Сколько стоит сундук?",
        "Сколько же стоит дом?",
    ):
        front.contextual = False
        previous = front.stress(raw)
        front.contextual = True
        assert front.stress(raw) == previous, raw


def test_gate_or_collar_and_counted_nouns():
    from bench.voice_count import CHECK, RACE

    f = ArticulatedFront(".local/models/accent.bin")
    f.readings = lookup(TABLE)
    for _, _, t in (*RACE, *CHECK):
        output = f.stress(t)
        if "ворот" in t:
            assert "вор+от" in output, t
        if "шесть" in t:
            assert "ш+есть" in output, t
    for text in (
        "Финиш! Я прошла все 6 ворот!",
        "После этих ворот сверни направо.",
        "Пять ворот подряд.",
        "Половина ворот уже позади.",
        "После двух ворот остановись.",
        "Посмотри на петли широких ворот.",
    ):
        assert "вор+от" in f.stress(text), text
    for text in (
        "Подними ворот рубашки.",
        "Куртка с высоким воротом.",
        "За ворот пальто попал снег.",
        "У них ворот рубашки загнулся.",
        "Сколько? Ворот платья?",
        "Она поправила во́рот.",
        "У меня шесть.",
        "Сейчас бирюзовые ворота.",
        "А теперь янтарные ворота.",
        "У в+орот.",
        "У во́рот.",
    ):
        f.contextual = False
        previous = f.stress(text)
        f.contextual = True
        assert f.stress(text) == previous, text


def test_colour_grouping_gates_and_blossom():
    f = ArticulatedFront(".local/models/accent.bin")
    f.readings = lookup(TABLE)
    for line, wanted in (
        ("Сначала разложу детали по цвету.", "по цв+ету"),
        ("Подбери по тому же цвету.", "же цв+ету"),
        ("По этому яркому цвету.", "цв+ету"),
        ("Переходи к синему цвету.", "цв+ету"),
        ("Флажок подходит к цвету ворот.", "к цв+ету вор+от"),
        ("Выбор цвета ворот.", "цв+ета вор+от"),
        ("Смена цвета ворот.", "цв+ета вор+от"),
        ("Зависит от цвета ворот.", "цв+ета вор+от"),
        ("Сравни два цвета ворот.", "цв+ета вор+от"),
        ("Выбери мяч цвета ворот.", "цв+ета вор+от"),
        ("Какие цвета ворот нам выбрать?", "цвет+а вор+от"),
        ("Назови цвета ворот.", "цвет+а вор+от"),
        ("Все цвета ворот.", "цвет+а вор+от"),
        ("Цвета ворот изменились?", "цвет+а вор+от"),
        ("По цвету́.", "по цвет+у"),
        ("Изменение цвета́ ворот.", "цвет+а вор+от"),
        ("Назови цве́та во́рот.", "цв+ета в+орот"),
    ):
        assert wanted in f.stress(line), line
    for line in (
        "Я цвету весной.",
        "Вишни в цвету.",
        "В самом цвету.",
        "Пятью. Цвету.",
        "Какого цвета ворот рубашки?",
        "Какого цвета ворот куртки?",
        "Пальто с высоким воротом.",
        "По цвету́.",
    ):
        f.contextual = False
        previous = f.stress(line)
        f.contextual = True
        if "ворот " in line:
            assert "вор+от" not in f.stress(line)
        else:
            assert f.stress(line) == previous
