//! Сопоставление в памяти текущей формы. Пользователь обучает модель после
//! просмотра результата. Перенос остаётся отдельной подсказкой для проверки.

use super::memory::{Columns, Mapping, Memory};
use super::*;

#[derive(Default)]
pub(super) struct Example {
    weights: Option<Box<Memory>>,
    proposal: Option<Mapping>,
    before: Option<[[Option<usize>; 2]; 2]>,
}

fn columns(value: &Pick) -> Columns<'_> {
    Columns {
        headers: &value.view.headers,
        units: &value.view.units,
    }
}

impl Example {
    pub(super) fn present(&self) -> bool {
        self.weights.is_some()
    }
    pub(super) fn reset(&mut self) {
        self.proposal = None;
        self.before = None;
    }
    pub(super) fn proposal(&self) -> Option<Mapping> {
        self.proposal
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
    fn live(&self) -> Option<[&Pick; 2]> {
        if !self.expanded
            || self.active()
            || self.voice.pending()
            || self.global.stopped()
            || self.saved.is_some()
        {
            return None;
        }
        let [a, b] = self
            .slots
            .each_ref()
            .map(|v| v.as_ref()?.loaded.as_ref().ok());
        Some([a?, b?])
    }

    pub(super) fn learn(&mut self) {
        let Some([a, b]) = self.live() else {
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
        let model = Memory::train([columns(a), columns(b)], chosen);
        if let Some(model) = model {
            self.example = Example {
                weights: Some(Box::new(model)),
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
        self.example.proposal = None;
        let Some(memory) = self.example.weights.as_ref() else {
            return;
        };
        let Some([a, b]) = self.live() else {
            return;
        };
        self.example.proposal = memory.predict([columns(a), columns(b)]);
    }

    pub(super) fn accept_example(&mut self) {
        let Some(offer) = self.example.proposal else {
            return;
        };
        if self.preview.is_some() || self.example.applied() {
            return;
        }
        let Some([a, b]) = self.live() else {
            return;
        };
        let Some(weights) = self.example.weights.as_ref() else {
            return;
        };
        if weights.predict([columns(a), columns(b)]) != Some(offer) {
            self.example.proposal = None;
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
