//! Explicit role selection for a read-only document preview.
//! The localized request travels only as a hint. Exact-label and route
//! sessions never adopt this role, even if a user types the same words.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum FormRole {
    Amount,
    Row,
    Text,
    Edit,
    Select,
    Check,
    Radio,
    Button,
}

impl FormRole {
    pub(super) const ALL: [Self; 8] = [
        Self::Amount,
        Self::Row,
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
            Self::Row => "Например, Заявка 17781",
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
        if self == Self::Row {
            let Some((word, digits)) = input.split_once(' ') else {
                return false;
            };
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
