"""Speech front-end checks. All examples are local, no synthesis required."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from shira.pronounce import SYMBOLS, Pronouncer, chunks
from shira.ru_front import RussianFront, _cardinal

ACCENT = Path(".local/models/accent.bin")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Широ", "ш+иро."),
        ("ШИРО", "ш+иро."),
        ("Shiro!", "ш+иро!"),
        ("Ши́ро?", "ш+иро?"),
        ("Ш+иро.", "ш+иро."),
        ("Широ́", "шир+о."),
        ("ШИ́РО, Ш+иро и Широ.", "ш+иро, ш+иро и ш+иро."),
        ("По́лка, полка́.", "п+олка, полк+а."),
        ("+атлас, атл+ас", "+атлас, атл+ас."),
        ("Ёлка, ещё раз.", "ёлка, ещё раз."),
        ("+5 и 2+3=5", "плюс пять и два плюс три равно пять."),
        ("Отмена — F9", "отмена, эф девять."),
        ("Ctrl+Shift+S", "контрол плюс шифт плюс эс."),
        ("Ctrl+О", "контрол плюс о."),
        ("Win+W", "вин плюс даблъю."),
        ("Широ,   UI + ПК?", "ш+иро, ю ай плюс пэ ка?"),
        ("G8F6", "жэ восемь на эф шесть."),
        ("е2е4", "е два на е четыре."),
    ],
)
def test_explicit_accents_and_shortcuts_without_accent_file(raw, expected):
    front = RussianFront()
    assert front.stress(raw) == expected
    assert front.stress(expected) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Уже 1 окно, 2 окна.", "уже одно окно, два окна."),
        ("1 новое сообщение", "одно новое сообщение."),
        ("21 вкладка, 22 вкладки", "двадцать одна вкладка, двадцать две вкладки."),
        ("12 новых ошибок", "двенадцать новых ошибок."),
        ("Открой 1 строку", "открой одну строку."),
        ("Найди 1 фотографию.", "найди одну фотографию."),
        ("1 из 6", "один из шести."),
        ("До 600 символов", "до шестисот символов."),
        ("От 21 до 41 мс", "от двадцати одной до сорока одной миллисекунды."),
        ("Через 1 мин. и 5 сек.", "через одну минуту и пять секунд."),
        ("Через 1 минуту", "через одну минуту."),
        ("2 с пометкой", "два с пометкой."),
        ("1,2 с", "одна целая две десятых секунды."),
        ("0.05%", "ноль целых пять сотых процента."),
        ("1,01 ГБ", "одна целая одна сотая гигабайта."),
        (
            "21%, 22%, 11%",
            "двадцать один процент, двадцать два процента, одиннадцать процентов.",
        ),
        ("1, 2, 3.", "один, два, три."),
        ("№ 007", "номер ноль ноль семь."),
        ("Код 312", "код три один два."),
        (
            "1 234 567",
            "один миллион двести тридцать четыре тысячи пятьсот шестьдесят семь.",
        ),
        ("–5 и −8 °С", "минус пять и минус восемь градусов по цельсию."),
        ("Качество 8–96 кГц", "качество от восьми до девяноста шести килогерц."),
        ("1×2, 3x4", "один на два, три на четыре."),
        ("640 × 480", "шестьсот сорок на четыреста восемьдесят."),
        ("Задача 03 из 12", "задача ноль три из двенадцати."),
        ("Оценка 3/5", "оценка три из пяти."),
        ("Примеры 3/5", "примеры три из пяти."),
        ("2-я вкладка", "вторая вкладка."),
        ("до 3-й клетки", "до третьей клетки."),
        ("на 1-й этаж", "на первый этаж."),
        ("Перейди на 11-ю строчку", "перейди на одиннадцатую строчку."),
        ("23-е место", "двадцать третье место."),
        ("В 07:05, в 15:30.", "в семь ноль пять, в пятнадцать тридцать."),
        ("В 14:00.", "в четырнадцать часов."),
        ("Версия 1.20.03", "версия один точка двадцать точка ноль три."),
        ("Проверь WAV, JPEG и PNG", "проверь вэйв, джейпег и пи эн джи."),
        ("на ПК, т. е. локально", "на пэ ка, то есть локально."),
        ("Список и т. д. Дальше?", "список и так далее. дальше?"),
        ("3 мс   •   1.5 ГБ", "три миллисекунды, одна целая пять десятых гигабайта."),
        ("До 1 МиБ.", "до одного мебибайта."),
    ],
)
def test_spoken_spelling(raw, expected):
    assert RussianFront.normalize(raw) == expected


@pytest.mark.parametrize("letter", ["а", "о", "ё", "ы", "ю", "э", "я", "и", "у", "е"])
def test_every_stressed_vowel_survives_unicode_and_marker(letter):
    m = RussianFront(ACCENT)
    for source in ("б" + letter + "\u0301р", "б+" + letter + "р"):
        assert m.stress(source) == "б+" + letter + "р."


def test_marked_input_round_trips_the_encoder_and_sentence_boundaries():
    text = "Ши́ро, дождись 2-го хода! Успеешь? Открываю 1 PDF, затем 2 окна."
    front = RussianFront(ACCENT)
    normalized = front.stress(text)
    assert normalized == front.stress(normalized)
    assert len(chunks(normalized, limit=200)) == 3
    assert re.findall("[.!?,]", text) == re.findall("[.!?,]", normalized)
    ids = front.encode(text)
    assert ids.dtype == np.int64
    np.testing.assert_array_equal(ids[::2], 0)
    np.testing.assert_array_equal(ids[1::2], [SYMBOLS[c] for c in normalized])
    np.testing.assert_array_equal(ids, front.encode(normalized))


def test_table_and_no_table_outputs_respect_explicit_override():
    for front in (RussianFront(), RussianFront(ACCENT)):
        assert front.stress("п+исьма и два пи́сьма.").endswith("два п+исьма.")
        assert front.stress("Окна́") == "окн+а."
        assert "начал+а" in front.stress("Я начала.")
        assert "час+а" in front.stress("Два часа.")
        assert "окн+а" in front.stress("Два окна.")
        assert "письм+а" in front.stress("После письма.")
        assert front.stress("Ш+ир+о") == "ш+ир+о."
        assert front.stress("") == ""
        assert front.stress(". ?!\n") == ""
        assert front.encode("").tolist() == [0]


def test_digit_runs_and_grouped_quantities_are_not_unsafe_integer_parses():
    assert _cardinal(0) == "ноль"
    assert _cardinal(1_001_001) == "один миллион одна тысяча один"
    assert _cardinal(12_000_000_022, "f") == "двенадцать миллиардов двадцать две"
    for value in (-1, 10**12):
        with pytest.raises(ValueError):
            _cardinal(value)
    large = RussianFront.normalize("3" * 4600)
    assert large.count("три") == 4600


def test_plain_project_voice_corpus_is_byte_identical():
    original = Pronouncer(ACCENT)
    optional = RussianFront(ACCENT)
    records = Path("data/voice_phrases.tsv").read_text(encoding="utf-8").splitlines()
    for row in records:
        if row and not row.startswith("#"):
            raw = row.split("\t")[-1]
            assert optional.stress(raw) == original.stress(raw)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1 корзина", "одна корзина."),
        ("31 полка", "тридцать одна полка."),
        ("102 лампы", "сто две лампы."),
        ("82 карты", "восемьдесят две карты."),
        ("2 пути", "два пути."),
        ("2 или 3 шага", "два или три шага."),
        ("1 море", "одно море."),
        ("1 имя", "одно имя."),
        ("1 дерево", "одно дерево."),
        ("1 тыс. объектов", "одна тысяча объектов."),
        ("Нет данных о файле 8.png", "нет данных о файле восемь точка пи эн джи."),
        ("15 млрд ₽", "пятнадцать миллиардов рублей."),
        ("28 млн строк", "двадцать восемь миллионов строк."),
        ("Bf4", "слон на эф четыре."),
        ("Е3 — е6", "е три на е шесть."),
        ("а1 на h8", "а один на аш восемь."),
        ("1-й вопрос", "первый вопрос."),
        ("В 4-й строке", "в четвёртой строке."),
        ("Прошло 0,2 с.", "прошло ноль целых две десятых секунды."),
        ("Сессия 3, 08:19.", "сессия три, восемь девятнадцать."),
    ],
)
def test_combinations_outside_the_speech_probe(raw, expected):
    assert RussianFront.normalize(raw) == expected


def test_positive_signs_and_stress_markers_keep_separate_meanings():
    assert (
        RussianFront.normalize("Ш+иро: 4 + 2 = 6.")
        == "ш+иро: четыре плюс два равно шесть."
    )
    assert (
        RussianFront.normalize("+12 °С, +1%.")
        == "плюс двенадцать градусов по цельсию, плюс один процент."
    )
    # Result of normalization cannot invent read-aloud markers from hidden input.
    assert RussianFront.normalize("а\ue000б") == "а б."


def test_normalized_tokens_preserve_every_punctuation_boundary():
    value = RussianFront.normalize(
        "Ши́ро,  1.75%?  Да! Фотография 2.jpeg, затем 3.jpeg."
    )
    assert re.findall(r"[.,?!]", value) == [",", "?", "!", ",", "."]
    assert len(chunks(value, limit=200)) == 3
    assert not re.search(r"  | [.,!?]", value)


def test_program_names_and_shortcuts_are_pronounced_separately():
    from shira.ru_front import RussianFront

    for brand, reading in [
        ("Word", "ворд"),
        ("Excel", "экс+ель"),
        ("Outlook", "аутл+ук"),
        ("PowerPoint", "пауэрпойнт"),
        ("Ctrl+Home", "контрол плюс хоум"),
        ("Ctrl+PageDown", "контрол плюс пейдж даун"),
        ("Esc", "эск+ейп"),
    ]:
        assert RussianFront.normalize(brand) == reading + "."
