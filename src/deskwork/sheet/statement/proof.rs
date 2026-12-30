//! Сверка значений из трёх независимых источников. Снимок видит только
//! процесс одноразового просмотра, исходные суммы остаются у клиента.
use super::*;

const MAX_CENTS: i64 = 999_999_999_999_999;
const HEADERS: [&str; 3] = ["Было", "По строкам", "Разница"];

#[derive(Deserialize, Debug, Clone, Copy, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(in crate::deskwork::sheet) enum Cell {
    Amount { cents: i64 },
    Blank {},
    Uncertain {},
}

/// Значение с двумя дробными цифрами. Здесь нет неоднозначных сокращений
/// из голосового ввода, округления или приближённого сравнения с ответом.
pub(super) fn parse(text: &str) -> Option<Cell> {
    if text == "—" {
        return Some(Cell::Blank {});
    }
    if !(4..=22).contains(&text.chars().count()) {
        return None;
    }
    let value = text.replace(['\u{a0}', '\u{202f}'], " ");
    let unsigned = value.strip_prefix(['-', '−']).unwrap_or(&value);
    let (whole, frac) = unsigned.rsplit_once([',', '.'])?;
    if frac.len() != 2 || !frac.bytes().all(|c| c.is_ascii_digit()) || whole.is_empty() {
        return None;
    }
    let decimal = unsigned.as_bytes()[whole.len()];
    let digits = if let Some(sep) = whole.bytes().find(|c| !c.is_ascii_digit()) {
        if !matches!(sep, b' ' | b',' | b'.') || sep == decimal {
            return None;
        }
        let mut groups = whole.split(sep as char);
        if !(1..=3).contains(&groups.next()?.len()) || !groups.all(|g| g.len() == 3) {
            return None;
        }
        whole.replace(sep as char, "")
    } else {
        whole.to_owned()
    };
    if digits.len() > 13
        || !digits.bytes().all(|c| c.is_ascii_digit())
        || digits.len() > 1 && digits.starts_with('0')
    {
        return None;
    }
    let mut cents = digits.parse::<i64>().ok()? * 100 + frac.parse::<i64>().ok()?;
    if unsigned.len() != value.len() {
        if cents == 0 {
            return None;
        }
        cents = -cents;
    }
    Some(Cell::Amount { cents })
}

pub(super) fn number(n: i64) -> String {
    let sign = if n < 0 { "−" } else { "" };
    format!("{sign}{},{:02}", n.abs() / 100, n.abs() % 100)
}

fn label(value: Cell) -> String {
    match value {
        Cell::Amount { cents } => number(cents),
        Cell::Blank {} => "прочерк".into(),
        Cell::Uncertain {} => "не прочитано".into(),
    }
}

#[derive(Debug)]
pub(in crate::deskwork::sheet) struct Check {
    pub(in crate::deskwork::sheet) matched: usize,
    pub(in crate::deskwork::sheet) unclear: usize,
    pub(in crate::deskwork::sheet) different: usize,
    pub(in crate::deskwork::sheet) total: usize,
    pub(super) attempts: u8,
    pub(in crate::deskwork::sheet) first: Option<String>,
}

impl Check {
    pub(super) fn empty(rows: usize) -> Self {
        let total = rows * 3;
        Self {
            matched: 0,
            unclear: total,
            different: 0,
            total,
            attempts: 0,
            first: None,
        }
    }

    pub(in crate::deskwork::sheet) fn confirmed(&self) -> bool {
        self.total != 0 && self.matched == self.total
    }

    pub(super) fn show(&self, ui: &mut Ui) {
        let amount = format!("{} из {}", self.matched, self.total);
        if self.confirmed() {
            ui.label(title(
                format!("В браузере совпало {amount} ячеек"),
                15.,
                MINT,
            ));
            ui.label(text("Проверены значения и прочерки на момент просмотра. Названия столбцов проверь отдельно.", 13., MUTE));
        } else {
            ui.label(title("Проверь отчёт вручную", 15., AMBER));
            ui.label(text(
                format!(
                    "Совпало {amount} ячеек. Не прочитано {}. Расхождений {}.",
                    self.unclear, self.different
                ),
                14.,
                INK,
            ));
            if let Some(first) = &self.first {
                ui.label(text(first, 13., AMBER));
            }
        }
        if self.attempts == 2 {
            ui.label(text(
                "Для повторного чтения я увеличила страницу до 150 %.",
                13.,
                LILAC,
            ));
        }
    }
}

pub(in crate::deskwork::sheet) fn compare(
    expected: &[[String; 4]],
    cells: &[[Cell; 3]],
) -> Result<Check, String> {
    use Cell::*;
    if expected.is_empty() || expected.len() > 40 {
        return Err(VERIFY.into());
    }
    let mut result = Check::empty(expected.len());
    if cells.len() != expected.len() {
        result.first =
            Some("Не удалось сопоставить все строки. Отдельные совпадения не засчитаны.".into());
        return Ok(result);
    }
    result.unclear = 0;
    for (index, ([_, prior, sum, diff], row)) in expected.iter().zip(cells).enumerate() {
        let target = [
            parse(prior).ok_or(VERIFY)?,
            parse(sum).ok_or(VERIFY)?,
            parse(diff).ok_or(VERIFY)?,
        ];
        // Сумма и разность перепроверяются даже при полном совпадении OCR.
        match target {
            [Blank {}, Amount { .. }, Blank {}] => {}
            [Amount { cents: a }, Amount { cents: b }, Amount { cents: gap }] if b - a == gap => {}
            _ => return Err(VERIFY.into()),
        }
        for ((col, seen), want) in row.iter().enumerate().zip(target) {
            if let Amount { cents } = *seen {
                if !(-MAX_CENTS..=MAX_CENTS).contains(&cents) {
                    return Err(VERIFY.into());
                }
            }
            if want == *seen {
                result.matched += 1;
                continue;
            }
            let important = if matches!(seen, Uncertain {}) {
                result.unclear += 1;
                false
            } else {
                result.different += 1;
                result.different == 1
            };
            if result.first.is_none() || important {
                result.first = Some(format!(
                    "Строка {}, «{}». По книге {}, в окне {}.",
                    index + 1,
                    HEADERS[col],
                    label(want),
                    label(*seen)
                ));
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn amount(cents: i64) -> Cell {
        Cell::Amount { cents }
    }
    fn expected() -> Vec<[String; 4]> {
        vec![
            ["Расходы, ₽", "1 020,63", "1 010,12", "−10,51"].map(str::to_owned),
            ["Остатки, шт", "—", "0,00", "—"].map(str::to_owned),
            ["Недостача, ₽", "-0.01", "-0.01", "0.00"].map(str::to_owned),
        ]
    }
    fn readings() -> Vec<[Cell; 3]> {
        vec![
            [amount(102063), amount(101012), amount(-1051)],
            [Cell::Blank {}, amount(0), Cell::Blank {}],
            [amount(-1), amount(-1), amount(0)],
        ]
    }

    #[test]
    fn proof_values_are_fixed_point_with_unambiguous_groups() {
        let samples = [
            "12045,80",
            "12 045,80",
            "12\u{a0}045,80",
            "12\u{202f}045,80",
            "12.045,80",
            "12,045.80",
            "12045.80",
        ];
        for text in samples {
            assert_eq!(parse(text), Some(amount(1204580)), "{text}");
            for sign in ["-", "−"] {
                assert_eq!(parse(&format!("{sign}{text}")), Some(amount(-1204580)));
            }
        }
        assert_eq!(parse("9 999 999 999 999,99"), Some(amount(MAX_CENTS)));
        for text in [
            "-0.00",
            "−0,00",
            "10 000 000 000 000,00",
            "02,00",
            "0,0",
            " 1.00",
            "1,23,456.12",
            "12 001.122,00",
            "12,001,00",
            "5.000",
            "0 001,01",
            "− 1,00",
            "-1,00 руб",
            "−5, 00",
            "1 23,45",
            "3+30,00",
            "0,00\n",
            "+2,55",
            "12\u{200b}000,01",
        ] {
            assert_eq!(parse(text), None, "{text}");
        }
    }

    #[test]
    fn proof_uncertain_omission_and_sign_loss_never_confirm() {
        let expected = expected();
        let mut rows = readings();
        assert!(compare(&expected, &rows).unwrap().confirmed());
        let lost = compare(&expected, &rows[1..]).unwrap();
        assert!(!lost.confirmed() && lost.matched == 0 && lost.unclear == 9);
        rows[0][1] = Cell::Uncertain {};
        rows[0][2] = amount(1051);
        rows[1][0] = amount(0);
        let out = compare(&expected, &rows).unwrap();
        assert!(!out.confirmed());
        assert_eq!((out.matched, out.unclear, out.different), (6, 1, 2));
        let first = out.first.unwrap();
        assert!(first.contains("−10,51") && first.contains("«Разница»"));
        rows[0][1] = amount(i64::MIN);
        assert!(compare(&expected, &rows).is_err());
        let mut expected = expected;
        // Совпала каждая цифра, но не выполнилось равенство.
        expected[0][2] = "1 010,13".into();
        let mut rows = readings();
        rows[0][1] = amount(101013);
        assert!(compare(&expected, &rows).is_err());
    }

    #[test]
    fn proof_cell_wire_does_not_silently_coerce_or_ignore_a_value() {
        for raw in [
            r#"{"kind":"amount"}"#,
            r#"{"kind":"blank","cents":0}"#,
            r#"{"kind":"amount","cents":0.01}"#,
            r#"{"kind":"amount","cents":1,"text":"name"}"#,
            r#"{"kind":"uncertain","cents":5}"#,
        ] {
            assert!(serde_json::from_str::<Cell>(raw).is_err(), "{raw}");
        }
        assert_eq!(
            serde_json::from_str::<Cell>(r#"{"kind":"amount","cents":-1}"#).unwrap(),
            amount(-1)
        );
    }

    #[test]
    fn proof_manual_consent_is_only_needed_after_an_unsuccessful_attempt() {
        let mut review = Review::default();
        assert!(!review.blocked());
        review.check = Some(Check::empty(2));
        assert!(review.blocked());
        review.manual = true;
        assert!(!review.blocked());
        review.manual = false;
        review.check = Some(compare(&expected(), &readings()).unwrap());
        assert!(!review.blocked());
    }
}
