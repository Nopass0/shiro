//! Explicit role selection for a read-only document preview.
//! The localized request travels only as a hint. Exact-label and route
//! sessions never adopt this role, even if a user types the same words.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum FormRole {
    Amount,
    Row,
    Compare,
    Text,
    Edit,
    Select,
    Check,
    Radio,
    Button,
}

impl FormRole {
    pub(super) const ALL: [Self; 9] = [
        Self::Amount,
        Self::Row,
        Self::Compare,
        Self::Text,
        Self::Edit,
        Self::Select,
        Self::Check,
        Self::Radio,
        Self::Button,
    ];

    pub(super) fn item(self) -> &'static str {
        match self {
            Self::Amount => "Сумма",
            Self::Row => "Строка",
            Self::Compare => "Сверка",
            Self::Text => "Надпись",
            Self::Edit => "Поле",
            Self::Select => "Список",
            Self::Check => "Флажок",
            Self::Radio => "Переключатель",
            Self::Button => "Кнопка",
        }
    }
    pub(super) fn example(self) -> &'static str {
        match self {
            Self::Amount => "Например, 1 482,00",
            Self::Row => "Заявка 17781 или Расчет 80969 | 1518",
            Self::Compare => "Пакет 12345 | 15.03.2026 | 1 482,00",
            Self::Text => "Например, Дело 837-Б",
            Self::Edit => "Например, Редактор",
            Self::Select => "Например, Версия",
            Self::Check => "Например, Оставить пометки",
            Self::Radio => "Например, Буклет",
            Self::Button => "Например, Уточнить",
        }
    }
    pub(super) fn accepts(self, source: &str) -> bool {
        match self {
            Self::Amount => source == "paper-amount",
            Self::Row => source == "list-row",
            Self::Compare => source == "paper-compare",
            Self::Text => source == "paper-text",
            Self::Edit => source == "paper-edit",
            Self::Select => source == "paper-select",
            Self::Check => matches!(source, "paper-check-on" | "paper-check-off"),
            Self::Radio => matches!(source, "paper-radio-on" | "paper-radio-off"),
            Self::Button => source == "paper-button",
        }
    }
    pub(super) fn instruction(self, label: &str) -> String {
        format!("На форме {} «{label}»", self.item().to_lowercase())
    }
    pub(super) fn valid(self, input: &str) -> bool {
        if !super::frame::valid_query(input) || input.contains(['«', '»', '"']) {
            return false;
        }
        if self == Self::Compare {
            return comparison(input).is_some();
        }
        if self == Self::Row {
            let Some((word, digits)) = input.split_once(' ') else {
                return false;
            };
            if let Some((number, folder)) = digits.split_once(" | ") {
                return (3..=16).contains(&word.chars().count())
                    && (word.bytes().all(|c| c.is_ascii_alphabetic())
                        || word.chars().all(|c| matches!(c, 'А'..='я' | 'Ё' | 'ё')))
                    && (3..=8).contains(&number.len())
                    && (2..=8).contains(&folder.len())
                    && number
                        .bytes()
                        .chain(folder.bytes())
                        .all(|c| c.is_ascii_digit())
                    && !super::frame::forbidden(word)
                    && !super::frame::forbidden(input);
            }
            return (2..=24).contains(&word.chars().count())
                && word
                    .chars()
                    .all(|c| c.is_ascii_alphabetic() || ('А'..='я').contains(&c))
                && (3..=9).contains(&digits.len())
                && digits.bytes().all(|d| d.is_ascii_digit())
                && (word.chars().count() == 2 || !super::frame::forbidden(word))
                && !super::frame::forbidden(input);
        }
        if self != Self::Amount {
            return !super::frame::forbidden(input);
        }
        // Two decimal places must be present. This branch never grants
        // permission for numeric strings in the click or transfer modes.
        let input = input.strip_prefix(['+', '-']).unwrap_or(input);
        let amount = input
            .strip_suffix(['₽', '$', '€'])
            .unwrap_or(input)
            .trim_end();
        let Some((integer, cents)) = amount.split_once([',', '.']) else {
            return false;
        };
        if cents.len() != 2
            || !cents.bytes().all(|b| b.is_ascii_digit())
            || integer.trim() != integer
        {
            return false;
        }
        let mut groups = integer.split_whitespace();
        let Some(head) = groups.next() else {
            return false;
        };
        head.bytes().all(|b| b.is_ascii_digit())
            && groups
                .all(|g| head.len() <= 3 && g.len() == 3 && g.bytes().all(|b| b.is_ascii_digit()))
    }
}

/// Accept only a complete record typed by the user. Both calendar
/// formats are unambiguous, so a day/month reversal cannot be inferred.
pub(super) fn comparison(value: &str) -> Option<&str> {
    let mut fields = value.split(" | ");
    let (key, date, amount) = (fields.next()?, fields.next()?, fields.next()?);
    if fields.next().is_some()
        || !FormRole::Row.valid(key)
        || !FormRole::Amount.valid(amount)
        || amount.chars().filter(|c| c.is_ascii_digit()).count() > 11
        || date.len() != 10
        || !date.is_ascii()
    {
        return None;
    }
    let (y, m, d) = if &date[2..3] == "." && &date[5..6] == "." {
        (&date[6..], &date[3..5], &date[..2])
    } else if &date[4..5] == "-" && &date[7..8] == "-" {
        (&date[..4], &date[5..7], &date[8..])
    } else {
        return None;
    };
    if ![y, m, d]
        .iter()
        .all(|n| n.bytes().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    let year = y.parse::<u32>().ok()?;
    let month = m.parse::<u32>().ok()?;
    let day = d.parse::<u32>().ok()?;
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => return None,
    };
    (year > 0 && (1..=max_day).contains(&day)).then_some(key)
}
