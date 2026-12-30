//! Сопоставление в памяти текущей формы. Пользователь обучает модель после
//! просмотра результата. Перенос остаётся отдельной подсказкой для проверки.

use super::memory::{Columns, Mapping, Memory, Profiles, Transfer};
use super::*;

#[derive(Default)]
pub(super) struct Example {
    weights: Profiles,
    proposal: Transfer,
    can_add: bool,
    before: Option<[[Option<usize>; 2]; 2]>,
}

pub(super) fn columns(value: &Pick) -> Columns<'_> {
    Columns {
        headers: &value.view.headers,
        units: &value.view.units,
    }
}

impl Example {
    pub(super) fn present(&self) -> bool {
        self.count() > 0
    }
    pub(super) fn count(&self) -> usize {
        self.weights.count()
    }
    pub(super) fn reset(&mut self) {
        self.proposal = Transfer::Empty;
        self.before = None;
        self.can_add = false;
    }
    pub(super) fn may_extend(&self) -> bool {
        self.can_add && self.count() == 1
    }
    pub(super) fn preserve_eligibility(&mut self, can_add: bool) {
        self.can_add = can_add;
    }
    pub(super) fn proposal(&self) -> Option<Mapping> {
        self.proposal.mapping()
    }
    pub(super) fn mixed(&self) -> Option<Mapping> {
        if let Transfer::SameTaskOnly(pair, _) = self.proposal {
            return Some(pair);
        }
        None
    }
    pub(super) fn status(&self) -> Option<String> {
        match self.proposal {
            Transfer::Uncertain(mask) if mask != 15 => {
                let mut notes = vec![];
                for (i, number) in ["первой", "второй"].iter().enumerate() {
                    let which = match (mask >> (2 * i)) & 3 {
                        1 => "ключ",
                        2 => "показатель",
                        3 => "ключ и показатель",
                        _ => continue,
                    };
                    notes.push(format!("{which} в {number} таблице"));
                }
                Some(format!("Проверь {}.", notes.join(", ")))
            }
            Transfer::Conflict => Some("Примеры предлагают разные поля. Выбери вручную.".into()),
            _ => None,
        }
    }
    pub(super) fn applied(&self) -> bool {
        self.before.is_some()
    }
    pub(super) fn can_learn(a: &Pick, b: &Pick, preview: &Preview) -> bool {
        !a.implicit()
            && !b.implicit()
            && a.fields().is_some()
            && b.fields().is_some()
            && !preview.data.unit_confirmed
            && !preview.data.unit.is_empty()
            && (preview.data.counts[0] + preview.data.counts[1] > 0)
    }
}

impl Panel {
    fn can_modify_example(&self) -> bool {
        self.expanded
            && !self.active()
            && !self.voice.pending()
            && !self.global.stopped()
            && self.saved.is_none()
    }
    fn live(&self) -> Option<[&Pick; 2]> {
        if !self.can_modify_example() {
            return None;
        }
        let [a, b] = self
            .slots
            .each_ref()
            .map(|v| v.as_ref()?.loaded.as_ref().ok());
        Some([a?, b?])
    }

    pub(super) fn learn(&mut self) {
        self.learn_example(false);
    }

    pub(super) fn learn_example(&mut self, add: bool) {
        if !self.can_modify_example() {
            return;
        }
        let [Some(a), Some(b)] = self
            .slots
            .each_ref()
            .map(|v| v.as_ref()?.loaded.as_ref().ok())
        else {
            return;
        };
        let Some(preview) = &self.preview else {
            return;
        };
        if !Example::can_learn(a, b, preview) {
            return;
        }
        let Some(chosen) = a.fields().zip(b.fields()).map(|(x, y)| [x, y]) else {
            return;
        };
        let input = [columns(a), columns(b)];
        if add {
            self.message = if self.example.may_extend() && self.example.weights.add(input, chosen) {
                self.example.reset();
                "Запомнила второй вариант. Оба действуют до выхода из сравнения.".into()
            } else {
                "Второй вариант не добавлен. Проверь похожие поля или замени первый пример.".into()
            };
            return;
        }
        let model = Memory::train(input, chosen);
        if let Some(model) = model {
            self.example = Example {
                weights: Profiles::one(model),
                ..Default::default()
            };
            self.message =
                "Запомнила выбор до выхода из сравнения. Перетащи две новые копии.".into();
        } else {
            self.message =
                "Похожие названия мешают запомнить выбор. Проверь единицы и уточни заголовки."
                    .into();
        }
    }
    // Вычислять повторно только при получении других заголовков, не на каждом кадре.
    pub(super) fn propose(&mut self) {
        self.example.reset();
        let Some([a, b]) = self.live() else {
            return;
        };
        self.example.proposal = self.example.weights.inspect([columns(a), columns(b)]);
        self.example.can_add = matches!(self.example.proposal, Transfer::Uncertain(_));
    }

    pub(super) fn accept_example(&mut self) {
        self.apply_example(false);
    }

    pub(super) fn apply_example(&mut self, confirmed_same_task: bool) {
        if confirmed_same_task != self.example.mixed().is_some() {
            return;
        }
        let Some(offer) = self.example.proposal.after_confirmation() else {
            return;
        };
        if self.preview.is_some() || self.example.applied() {
            return;
        }
        let Some([a, b]) = self.live() else {
            return;
        };
        if self.example.weights.inspect([columns(a), columns(b)]) != self.example.proposal {
            self.example.reset();
            return;
        }
        let before = [a.chosen, b.chosen];
        self.changed_columns();
        self.example.before = Some(before);
        self.update_fields(offer.map(|x| x.map(Some)));
    }

    pub(super) fn forget(&mut self) {
        let previous = self.example.before.take();
        self.example = Example::default();
        if let Some(previous) = previous.filter(|_| self.saved.is_none()) {
            self.changed_columns();
            self.update_fields(previous);
        }
        self.message = "Заголовки и настройки подсказки забыты.".into();
    }
    fn update_fields(&mut self, selection: [[Option<usize>; 2]; 2]) {
        for (slot, pair) in self.slots.iter_mut().zip(selection) {
            if let Some(pick) = slot.as_mut().and_then(|s| s.loaded.as_mut().ok()) {
                pick.chosen = pair;
            }
        }
    }
}
