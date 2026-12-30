//! Запрос в уже открытом сравнении. За пределы формы уходит только набор
//! параметров. Даже запрос «в письмо» разрешает только просмотр черновика.
use super::{model::money, *};

pub(super) const MAX: i64 = 999_999_999_999_999;
pub(super) const HELP: &str =
    "Напиши «Разницы больше 100 ₽», «Нет во второй» или «В письмо только дубли».";
const NUMBER: &str = "Укажи неотрицательный порог цифрами и одну единицу, например 1 200,50 ₽.";

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Test {
    Left,
    Right,
    Duplicates,
    Unkeyed,
    Missing,
    AbsGt,
    AbsGe,
    RiseGt,
    DropGt,
}

#[derive(Clone, PartialEq, Eq, Debug, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Query {
    pub(super) test: Test,
    pub(super) draft: bool,
    pub(super) cutoff: Option<i64>,
    pub(super) unit: String,
}

#[derive(PartialEq, Eq, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Selection {
    pub(super) query: Query,
    pub(super) count: usize,
    differences: Vec<i64>,
}

fn strip<'a>(s: &'a str, options: &[&str]) -> Option<&'a str> {
    options
        .iter()
        .find_map(|p| s.strip_prefix(p))
        .map(|r| r.trim_start())
}

/// Целое прописью. Каждый разряд разрешён ровно один раз в убывающем
/// порядке. Незнакомые слова и повторы запрещают весь запрос.
fn spoken(s: &str) -> Option<i64> {
    if matches!(s, "ноль" | "нуля") {
        return Some(0);
    }
    let mut scale = 1000;
    let mut n = 0;
    let mut thousands = None;
    for w in s.split_whitespace() {
        let value = match w {
            "один" | "одна" | "одного" | "одной" => 1,
            "два" | "две" | "двух" => 2,
            "три" | "трех" => 3,
            "четыре" | "четырех" => 4,
            "пять" | "пяти" => 5,
            "шесть" | "шести" => 6,
            "семь" | "семи" => 7,
            "восемь" | "восьми" => 8,
            "девять" | "девяти" => 9,
            "десять" | "десяти" => 10,
            "одиннадцать" | "одиннадцати" => 11,
            "двенадцать" | "двенадцати" => 12,
            "тринадцать" | "тринадцати" => 13,
            "четырнадцать" | "четырнадцати" => 14,
            "пятнадцать" | "пятнадцати" => 15,
            "шестнадцать" | "шестнадцати" => 16,
            "семнадцать" | "семнадцати" => 17,
            "восемнадцать" | "восемнадцати" => 18,
            "девятнадцать" | "девятнадцати" => 19,
            "двадцать" | "двадцати" => 20,
            "тридцать" | "тридцати" => 30,
            "сорок" | "сорока" => 40,
            "пятьдесят" | "пятидесяти" => 50,
            "шестьдесят" | "шестидесяти" => 60,
            "семьдесят" | "семидесяти" => 70,
            "восемьдесят" | "восьмидесяти" => 80,
            "девяносто" | "девяноста" => 90,
            "сто" | "ста" => 100,
            "двести" | "двухсот" => 200,
            "триста" | "трехсот" => 300,
            "четыреста" | "четырехсот" => 400,
            "пятьсот" | "пятисот" => 500,
            "шестьсот" | "шестисот" => 600,
            "семьсот" | "семисот" => 700,
            "восемьсот" | "восьмисот" => 800,
            "девятьсот" | "девятисот" => 900,
            "тысяча" | "тысячу" | "тысячи" | "тысяч" if thousands.is_none() =>
            {
                if n == 0 && w == "тысяч" {
                    return None;
                }
                thousands = Some(n.max(1));
                n = 0;
                scale = 1000;
                continue;
            }
            _ => return None,
        };
        if value >= scale {
            return None;
        }
        n += value;
        scale = match value {
            100.. => 100,
            20.. => 10,
            _ => 1,
        };
    }
    (n > 0 || thousands.is_some()).then_some((thousands.unwrap_or_default() * 1000 + n) * 100)
}

pub(super) fn unit_word(label: &str) -> Option<&'static str> {
    Some(match label {
        "₽" | "руб" | "рубль" | "рубля" | "рублей" | "rub" => "₽",
        "€" | "евро" | "eur" => "€",
        "$" | "доллар" | "доллара" | "долларов" | "usd" => "$",
        "шт" | "штука" | "штуки" | "штук" => "шт",
        "л" | "литр" | "литра" | "литров" => "л",
        "кг" | "килограмм" | "килограмма" | "килограммов" => "кг",
        "ч" | "час" | "часа" | "часов" => "ч",
        "м" | "метр" | "метра" | "метров" | "метры" => "м",
        "см" | "сантиметр" | "сантиметра" | "сантиметров" | "сантиметры" => {
            "см"
        }
        "км" | "километр" | "километра" | "километров" | "километры" => {
            "км"
        }
        "мин" | "минута" | "минуты" | "минут" => "мин",
        "дн" | "день" | "дня" | "дней" | "дни" => "дн",
        _ => return None,
    })
}

fn parse_cutoff(s: &str) -> Option<(i64, &'static str)> {
    let (amount, label) =
        if let Some(sign) = s.chars().last().filter(|c| matches!(c, '₽' | '$' | '€')) {
            s.split_at(s.len() - sign.len_utf8())
        } else {
            s.rsplit_once(' ')?
        };
    let unit = unit_word(label)?;
    let number = amount.trim();
    if number.starts_with(['-', '+', '−']) {
        return None;
    }
    let cents = vision::amount::cents(number).or_else(|| spoken(number))?;
    (cents <= MAX && (unit != "шт" || cents % 100 == 0)).then_some((cents, unit))
}

impl Query {
    pub(super) fn parse(command: &str) -> Result<Option<Self>, &'static str> {
        let value = command.trim();
        if value.is_empty() {
            return Ok(None);
        }
        if value.chars().count() > 180 || value.chars().any(char::is_control) {
            return Err(HELP);
        }
        let folded = value.to_lowercase().replace('ё', "е");
        let line = folded.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut s = line.trim_end_matches(['.', '!']).trim();
        for intro in [
            "сверь две таблицы",
            "сверь два файла",
            "сравни две выгрузки",
            "сравни две таблицы",
            "сравни два файла",
            "сверь выгрузки",
            "сверь таблицы",
            "сравни файлы",
            "сверь файлы",
        ] {
            if let Some(tail) = s.strip_prefix(intro) {
                if tail.starts_with([',', '.', ' ', ':']) {
                    s = tail.trim_start_matches([',', '.', ' ', ':']);
                    s = s.strip_prefix("и ").unwrap_or(s);
                    break;
                }
            }
        }
        let letter = strip(
            s,
            &[
                "подготовь письмо если есть ",
                "подготовь письмо, если есть ",
                "подготовь черновик, если есть ",
                "подготовь черновик если есть ",
                "для письма ",
                "в письмо ",
                "в черновик ",
                "включи в письмо ",
            ],
        );
        let draft = letter.is_some();
        s = letter
            .or_else(|| {
                strip(
                    s,
                    &[
                        "покажи, ",
                        "покажи ",
                        "найди ",
                        "выбери ",
                        "оставь ",
                        "сверь ",
                    ],
                )
            })
            .unwrap_or(s);
        let only = s.strip_prefix("только ");
        s = only.unwrap_or(s);
        s = strip(
            s,
            &[
                "те позиции, которых ",
                "позиции, которых ",
                "позиции которых ",
                "что ",
                "чего ",
            ],
        )
        .unwrap_or(s);
        let (test, cutoff, unit) = match s {
            "нет во второй"
            | "нет во второй таблице"
            | "нет во второй выгрузке"
            | "нет во втором файле"
            | "только в первой"
            | "есть только в первой" => (Test::Left, None, ""),
            "в первой" | "в первой таблице" | "в первом файле" if only.is_some() => {
                (Test::Left, None, "")
            }
            "нет в первой"
            | "нет в первой таблице"
            | "нет в первой выгрузке"
            | "нет в первом файле"
            | "только во второй"
            | "есть только во второй" => (Test::Right, None, ""),
            "во второй" | "во второй таблице" | "во втором файле" if only.is_some() => {
                (Test::Right, None, "")
            }
            "дубли"
            | "дубли ключей"
            | "дубликаты"
            | "повторы"
            | "повторные ключи"
            | "дубликаты ключей" => (Test::Duplicates, None, ""),
            "без кода" | "без ключа" | "строки без ключа" | "строки без кода" | "пустые ключи" => {
                (Test::Unkeyed, None, "")
            }
            "нет числа" | "строки без числа" | "пропущенные числа" | "пары без числа" => {
                (Test::Missing, None, "")
            }
            _ => {
                let (test, value) = if let Some(r) = strip(
                    s,
                    &[
                        "разница ",
                        "разницы ",
                        "расхождение ",
                        "расхождения ",
                        "разницы по строкам ",
                        "отклонения ",
                    ],
                ) {
                    let r = strip(r, &["по строкам ", "по строке ", "по модулю "]).unwrap_or(r);
                    if let Some(number) = strip(r, &["больше ", "свыше ", "более ", "выше ", "> "])
                    {
                        (Test::AbsGt, number)
                    } else if let Some(number) =
                        strip(r, &["от ", "не меньше ", "не менее ", "минимум ", ">= "])
                    {
                        (Test::AbsGe, number)
                    } else {
                        return Err(HELP);
                    }
                } else if let Some(r) = strip(
                    s,
                    &[
                        "рост больше ",
                        "рост свыше ",
                        "увеличение больше ",
                        "выросло больше чем на ",
                    ],
                ) {
                    (Test::RiseGt, r)
                } else if let Some(r) = strip(
                    s,
                    &[
                        "снижение больше ",
                        "снижение свыше ",
                        "падение больше ",
                        "уменьшение больше ",
                    ],
                ) {
                    (Test::DropGt, r)
                } else {
                    return Err(HELP);
                };
                let (n, unit) = parse_cutoff(value).ok_or(NUMBER)?;
                if n == 0 && test == Test::AbsGe {
                    return Err("Для любого расхождения задай «Разницы больше 0» и единицу.");
                }
                (test, Some(n), unit)
            }
        };
        Ok(Some(Query {
            test,
            cutoff,
            unit: unit.to_owned(),
            draft,
        }))
    }

    pub(super) fn label(&self) -> String {
        let what = match self.test {
            Test::Left => "Отсутствует во второй таблице",
            Test::Right => "Отсутствует в первой таблице",
            Test::Duplicates => "Повторяющиеся ключи",
            Test::Unkeyed => "Строки без ключа",
            Test::Missing => "Пары без числа",
            Test::AbsGt => "Модуль разницы больше",
            Test::AbsGe => "Модуль разницы не меньше",
            Test::RiseGt => "Рост больше",
            Test::DropGt => "Снижение больше",
        };
        if self.cutoff.is_some() {
            format!("{what} {} {}", money(self.cutoff), self.unit)
        } else {
            what.to_owned()
        }
    }

    pub(super) fn category(&self) -> usize {
        match self.test {
            Test::Left => 2,
            Test::Right => 3,
            Test::Duplicates => 4,
            Test::Unkeyed => 5,
            Test::Missing => 6,
            _ => 1,
        }
    }

    fn accepts(&self, difference: i64) -> bool {
        let Some(n) = self.cutoff else { return false };
        match self.test {
            Test::AbsGt => difference.unsigned_abs() > n as u64,
            Test::AbsGe => difference.unsigned_abs() >= n as u64,
            Test::RiseGt => difference > n,
            Test::DropGt => difference < -n,
            _ => false,
        }
    }

    pub(super) fn units_match(&self, a: &Option<String>, b: &Option<String>) -> bool {
        self.cutoff.is_none() || [a, b].iter().all(|v| v.as_deref() == Some(&self.unit))
    }
}

impl Selection {
    pub(super) fn validate(&self, expected: &Query, data: &model::Summary) -> bool {
        if &self.query != expected || self.count > data.review {
            return false;
        }
        let row_class = expected.category();
        let count = if row_class == 1 {
            if data.unit != expected.unit
                || data.unit_confirmed
                || self.differences.len() != data.counts[1]
                || self.differences.iter().any(|v| {
                    *v == 0 || v.unsigned_abs() > MAX as u64 || data.unit == "шт" && v % 100 != 0
                })
            {
                return false;
            }
            if data.counts[2..].iter().sum::<usize>() == 0
                && data.totals[2] != Some(self.differences.iter().sum::<i64>())
            {
                return false;
            }
            self.differences
                .iter()
                .filter(|v| expected.accepts(**v))
                .count()
        } else {
            if !self.differences.is_empty() {
                return false;
            }
            data.counts[row_class]
        };
        if count != self.count || data.sample.len() != count.min(10) {
            return false;
        }
        let mut selected = self.differences.iter().filter(|v| expected.accepts(**v));
        data.sample.iter().all(|row| {
            if row[1] != model::STATES[row_class] {
                return false;
            }
            if row_class != 1 {
                return row[6].is_empty();
            }
            let (Some(left), Some(right), Some(delta)) = (
                vision::amount::cents(&row[4]),
                vision::amount::cents(&row[5]),
                vision::amount::cents(&row[6]),
            ) else {
                return false;
            };
            selected.next().copied() == Some(delta)
                && right - left == delta
                && expected.accepts(delta)
        })
    }
}
