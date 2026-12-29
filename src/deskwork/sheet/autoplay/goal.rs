//! Цель задаётся тремя токенами. В интерфейсе видны только конкретные
//! показатели и два необязательных действия. Пустая маска недопустима.
use crate::deskwork::plan::{Plan, Request};
use crate::theme::*;
use egui::Ui;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::deskwork) struct Goal {
    fields: u8,
    inspect: bool,
    mail: bool,
    pub(super) request: Option<Request>,
}

impl Default for Goal {
    fn default() -> Self {
        Self::REVIEW
    }
}

impl Goal {
    pub(in crate::deskwork) const REVIEW: Self = Self {
        fields: 5,
        inspect: true,
        mail: true,
        request: None,
    };
    #[cfg(test)]
    pub(in crate::deskwork) const BOOK: Self = Self {
        fields: 3,
        inspect: false,
        mail: false,
        request: None,
    };
    #[cfg(test)]
    pub(in crate::deskwork) const AMOUNT: Self = Self {
        fields: 4,
        inspect: true,
        mail: true,
        request: None,
    };

    pub(in crate::deskwork) const COLUMNS: [&'static str; 3] = ["Заказы", "Объём", "Сумма, ₽"];
    pub(in crate::deskwork) const INSPECT: &'static str = "Показать сводку из письма";
    pub(in crate::deskwork) const MAIL: &'static str = "Подготовить черновик";

    pub(in crate::deskwork) fn tokens(self) -> (u8, bool, bool) {
        (self.fields, self.inspect, self.mail)
    }

    pub(in crate::deskwork) fn from_plan(plan: Plan) -> Self {
        Self {
            fields: plan.fields,
            inspect: plan.inspect,
            mail: plan.mail,
            request: Some(plan.request()),
        }
    }

    pub(super) fn resolved(mut self, mail: bool) -> Self {
        self.mail = mail;
        self
    }

    pub(in crate::deskwork) fn name(self) -> String {
        let fields = match self.fields {
            1 => "Только заказы",
            2 => "Только объём",
            3 => "Заказы и объём",
            4 => "Только сумма",
            5 => "Заказы и сумма",
            6 => "Объём и сумма",
            7 => "Заказы, объём и сумма",
            _ => "Выбери показатели",
        };
        let note = self.request.is_some_and(|r| r.document);
        let output = match (self.mail, note) {
            (true, true) => "книга, записка и черновик",
            (false, true) => "книга и записка",
            (true, false) => "книга и черновик",
            (false, false) => "только книга",
        };
        format!("{fields} · {output}")
    }

    pub(in crate::deskwork) fn controls(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(text("Сверить", 14., MUTE));
            for (i, name) in Self::COLUMNS.iter().enumerate() {
                let bit = 1 << i;
                let mut flag = self.fields & bit != 0;
                let response = ui
                    .add_enabled_ui(self.fields != bit, |ui| {
                        ui.checkbox(&mut flag, text(*name, 14., INK))
                    })
                    .inner;
                if response.changed() && self.fields != bit {
                    self.fields ^= bit;
                }
                response.on_disabled_hover_text("Для сверки нужен хотя бы один показатель.");
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.checkbox(&mut self.inspect, text(Self::INSPECT, 14., INK));
            ui.checkbox(&mut self.mail, text(Self::MAIL, 14., INK));
        });
        ui.label(title(self.name(), 15., MINT));
        let message = if self.mail {
            "В книгу войдут все строки и выбранные итоги. В черновике будут только итоги без получателя."
        } else {
            "В книгу войдут все строки и выбранные итоги. Дополнительного письма не будет."
        };
        ui.label(text(
            format!(
                "После Edge Ши́ро сама нажмёт кнопки учебной панели. {message} Остановка по F9."
            ),
            13.,
            MUTE,
        ));
    }
}
