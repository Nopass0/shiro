//! Краткосрочная адаптация к явно подтверждённому сокращению списка.
//! Здесь нет чтения файлов, кликов или доступа к содержимому строк.
use super::*;
use crate::theme::AMBER;
use egui::Label;
mod transfer;
pub(in crate::deskwork::sheet) use transfer::Ticket;

const D: usize = 256;
type Features = [f32; D];
type Key = [u8; 32];

fn digest(text: &str) -> Key {
    Sha256::digest(text.as_bytes()).into()
}

fn command(phrase: &str) -> Option<String> {
    let (text, limited) = split_scope(phrase).ok()?;
    if limited || text.starts_with("итоги ") {
        return None;
    }
    let normal = ["сверь ", "проверь ", "отметь ", "выбери "]
        .iter()
        .find_map(|s| text.strip_prefix(s))
        .unwrap_or(&text);
    (!normal.is_empty()).then(|| normal.to_owned())
}

fn key(view: &Overview, id: usize) -> Option<Key> {
    let c = view.columns.iter().find(|c| c.index == id && c.bad == 0)?;
    let text = c.name.trim().to_lowercase().replace('ё', "е");
    if text.is_empty() {
        return None;
    }
    Some(digest(&format!("{}\0{}", c.amount_unit, text)))
}

// Подпись и единица кодируются детерминированной проекцией. Биты SHA
// служат только воспроизводимым источником знаков, а не защитой данных.
// ||x||² = 256 / 16² = 1.
fn features(view: &Overview, id: usize) -> Option<Features> {
    let hash = key(view, id)?;
    Some(std::array::from_fn(|i| {
        if hash[i / 8] & (1 << (i % 8)) == 0 {
            -1. / 16.
        } else {
            1. / 16.
        }
    }))
}

fn dot(w: &Features, x: &Features) -> f32 {
    w.iter().zip(x).map(|(a, b)| a * b).sum()
}

#[derive(PartialEq)]
struct Evidence {
    scope: Key,
    request: Key,
    predicted: Vec<usize>,
}

impl Evidence {
    fn build(query: &str, plan: &Check) -> Option<Self> {
        if plan.only_differences || !(2..=40).contains(&plan.selected.len()) {
            return None;
        }
        let mut labels = plan
            .selected
            .iter()
            .map(|id| key(&plan.view, *id))
            .collect::<Option<Vec<_>>>()?;
        labels.sort_unstable();
        if labels.windows(2).any(|w| w[0] == w[1]) {
            return None;
        }
        let mut h = Sha256::new();
        h.update(digest(&command(query)?));
        for label in labels {
            h.update(label);
        }
        let request: Key = h.finalize_reset().into();
        h.update(request);
        h.update(plan.view.sha256.as_bytes());
        h.update((plan.view.sheet as u64).to_le_bytes());
        Some(Self {
            scope: h.finalize().into(),
            request,
            predicted: plan.selected.clone(),
        })
    }

    fn narrowed(&self, selected: &[usize]) -> bool {
        !selected.is_empty()
            && selected.len() < self.predicted.len()
            && selected.windows(2).all(|w| w[0] < w[1])
            && selected.iter().all(|id| self.predicted.contains(id))
    }
}

struct Model {
    scope: Key,
    request: Key,
    weights: Box<Features>,
}

impl Model {
    fn learn(example: &Evidence, plan: &Check) -> Option<Self> {
        if !example.narrowed(&plan.selected) || plan.only_differences {
            return None;
        }
        let mut model = Self {
            scope: example.scope,
            request: example.request,
            weights: Box::new([0.; D]),
        };
        // Passive-Aggressive для единичного вектора. Один шаг проекции
        // минимально изменяет веса, чтобы добиться запаса y·wᵀx ≥ 1.
        let samples = example
            .predicted
            .iter()
            .map(|id| {
                Some((
                    features(&plan.view, *id)?,
                    if plan.selected.contains(id) {
                        1_f32
                    } else {
                        -1_f32
                    },
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        for _ in 0..12 {
            for (x, y) in &samples {
                let loss = (1. - y * dot(&model.weights, x)).max(0.);
                for (w, f) in model.weights.iter_mut().zip(x) {
                    *w += loss * y * f;
                }
            }
            if samples
                .iter()
                .all(|(x, y)| y * dot(&model.weights, x) >= 0.94)
            {
                break;
            }
        }
        // При недостаточном разделении никогда не выдаём совет.
        (model.recommend(example, &plan.view)? == plan.selected).then_some(model)
    }
    fn recommend(&self, evidence: &Evidence, view: &Overview) -> Option<Vec<usize>> {
        if self.scope != evidence.scope {
            return None;
        }
        let mut ids = Vec::new();
        for id in &evidence.predicted {
            let score = dot(&self.weights, &features(view, *id)?);
            if !score.is_finite() || score.abs() < 0.9 {
                return None;
            }
            if score > 0. {
                ids.push(*id);
            }
        }
        evidence.narrowed(&ids).then_some(ids)
    }
}

#[derive(Default)]
pub(super) struct Adapt {
    current: Option<Evidence>,
    model: Option<Model>,
    pending: Option<Vec<usize>>,
    transfer: transfer::State,
}

impl Adapt {
    pub(super) fn invalidate(&mut self) {
        self.current = None;
        self.pending = None;
    }
    pub(super) fn observe(&mut self, query: &str, plan: &Check) {
        self.invalidate();
        let incoming = self.transfer.incoming.take();
        if let Some(evidence) = Evidence::build(query, plan) {
            if let Some(invite) = incoming {
                let agreed = invite.agreed;
                self.model = invite.accept(&evidence, plan);
                self.transfer.imported = self.model.as_ref().map(|_| agreed);
                if self.transfer.imported.is_none() {
                    self.reject();
                }
            }
            self.pending = self
                .model
                .as_ref()
                .and_then(|m| m.recommend(&evidence, &plan.view));
            self.current = Some(evidence);
        } else if incoming.is_some() {
            self.reject();
        }
    }
    fn apply(&mut self, query: &str, plan: &mut Check) -> bool {
        let next = self.pending.take();
        let basis = Evidence::build(query, plan);
        let ready =
            if let (Some(basis), Some(ids), Some(model)) = (basis, next, self.model.as_ref()) {
                if !self.expired()
                    && self.current.as_ref() == Some(&basis)
                    && model.recommend(&basis, &plan.view).as_ref() == Some(&ids)
                {
                    plan.selected = ids;
                    true
                } else {
                    false
                }
            } else {
                false
            };
        self.invalidate();
        ready
    }
    pub(super) fn ui(
        &mut self,
        ui: &mut Ui,
        query: &str,
        plan: &mut Check,
        status: &mut String,
    ) -> bool {
        self.report(ui);
        if plan.only_differences {
            self.invalidate();
        }
        if self.pending.is_some() && Evidence::build(query, plan) != self.current {
            self.pending = None;
        }
        let mut apply = false;
        let mut dismiss = false;
        let mut train = false;
        if let Some(ids) = &self.pending {
            let labels = plan
                .view
                .columns
                .iter()
                .filter(|c| plan.selected.contains(&c.index) && !ids.contains(&c.index))
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>()
                .join(" · ");
            ui.add_space(3.);
            let message = if self.transfer.imported.is_some() {
                transfer::preview(plan, ids)
            } else {
                format!("По прошлой правке можно исключить «{labels}».")
            };
            ui.add(Label::new(text(&message, 14., AMBER)).wrap());
            ui.horizontal_wrapped(|ui| {
                apply = key_button(ui, "Применить правку");
                dismiss = key_button(ui, "Оставить все отметки");
            });
        } else if self
            .current
            .as_ref()
            .is_some_and(|b| b.narrowed(&plan.selected))
        {
            ui.horizontal_wrapped(|ui| {
                train = key_button(ui, "Обучить на правке");
                ui.label(text(
                    "По умолчанию до закрытия таблицы. Подсказка требует подтверждения.",
                    12.,
                    MUTE,
                ));
            });
        }
        let mut forget = false;
        if self.model.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(text(
                    if self.transfer.imported.is_some() {
                        "Правка из прошлой таблицы"
                    } else {
                        "Правка в памяти этой таблицы"
                    },
                    13.,
                    MINT,
                ));
                forget = key_button(ui, "Забыть правку");
            });
            self.transfer.outgoing_ui(ui, plan, self.pending.is_none());
        } else if self.transfer.incoming.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(text("Для переноса повтори запрос по снимку.", 13., MINT));
                forget = key_button(ui, "Отменить перенос");
            });
        }
        if forget {
            *self = Self::default();
            *status = "Правка удалена из памяти. Отметки оставлены.".into();
        } else if dismiss {
            if self.transfer.imported.is_some() {
                *self = Self::default();
            }
            self.invalidate();
            *status = "Все текущие отметки сохранены.".into();
        } else if apply {
            *status = if self.apply(query, plan) {
                "Правка применена. Проверь отметки."
            } else {
                "Выбор изменился. Правка не применена."
            }
            .into();
        } else if train {
            let model = self.current.as_ref().and_then(|b| Model::learn(b, plan));
            if let Some(m) = model {
                self.invalidate();
                self.transfer = transfer::State::default();
                self.model = Some(m);
                *status = "Учла правку. Сними отметки и повтори запрос, чтобы проверить подсказку."
                    .into();
            } else {
                *status = "Не удалось надёжно запомнить правку. Проверь выбор.".into();
            }
        }
        self.pending.is_none()
    }
}

fn key_button(ui: &mut Ui, label: &str) -> bool {
    crate::theme::key(ui, label, false)
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_correction.rs"]
mod tests;
