//! A short, user-authored list of exact captions. It contains no window
//! handles, permissions, source pixels, executable expressions or system input.
use super::{frame, practice, watch_capture, Frame, Halt, Target};
use std::time::{Duration, Instant};

pub(super) const MAX_STEPS: usize = 10;
pub(super) const MAX_TEXT: usize = MAX_STEPS * 300;
const MAX_OPTIONS: usize = 3;

// A reference only reuses an exact caption supplied by the user. It
// cannot carry pixels, OCR, window identity, a command, or a click grant.
enum Step {
    Literal(Vec<String>),
    Transfer(usize),
}

#[derive(Default)]
pub(super) struct Route {
    pub text: String,
    steps: Vec<Step>,
    choices: [usize; MAX_STEPS],
    observed: usize,
    reviewed: usize,
    pub needs_review: bool,
}

fn parse(text: &str) -> Result<Vec<Step>, String> {
    if text.chars().count() > MAX_TEXT {
        return Err("Сократи список до десяти коротких строк.".into());
    }
    let mut steps = Vec::new();
    for line in text.trim().lines() {
        let n = steps.len() + 1;
        if n > MAX_STEPS {
            return Err("В маршруте может быть до десяти шагов.".into());
        }
        if let Some(token) = line.trim().strip_prefix('@') {
            let source = token
                .parse::<usize>()
                .ok()
                .filter(|n| n.to_string() == token)
                .and_then(|n| n.checked_sub(1))
                .filter(|&i| matches!(steps.get(i), Some(Step::Literal(_))));
            match source {
                Some(i) => steps.push(Step::Transfer(i)),
                None => {
                    return Err(format!(
                        "Шаг {n}. Выбери более ранний шаг с самой подписью."
                    ))
                }
            }
            continue;
        }
        let mut options = Vec::new();
        for option in line.split('|') {
            let label = option.trim();
            if options.len() >= MAX_OPTIONS || label.starts_with('@') || !frame::valid_query(label)
            {
                return Err(format!(
                    "Шаг {n}. Нужна полная подпись или до трёх вариантов через «|»."
                ));
            }
            if frame::forbidden(label) && !practice::open(label) {
                return Err(format!(
                    "Шаг {n} требует ручного управления. Убери его из списка."
                ));
            }
            if options
                .iter()
                .any(|q: &String| q.to_lowercase() == label.to_lowercase())
            {
                return Err(format!("Шаг {n}. Убери повторяющуюся подпись."));
            }
            options.push(label.to_owned());
        }
        steps.push(Step::Literal(options));
    }
    if steps.len() < 2 {
        return Err("Введи от двух до десяти шагов. Каждый с новой строки.".into());
    }
    for (i, step) in steps.iter().enumerate() {
        let Step::Literal(choices) = step else {
            continue;
        };
        if choices.iter().any(|label| practice::open(label))
            && (i + 1 != steps.len()
                || !matches!(&steps[i - 1], Step::Literal(options) if options.iter().all(|label| practice::plain_file(label))))
        {
            return Err(
                "Открытие допустимо только в конце после простого имени учебного TXT без пути."
                    .into(),
            );
        }
    }
    Ok(steps)
}

impl Route {
    pub fn plan(&mut self) -> Result<(), String> {
        let steps = parse(&self.text)?;
        self.steps = steps;
        self.choices.fill(0);
        self.observed = 0;
        self.reviewed = 0;
        self.needs_review = false;
        Ok(())
    }

    pub fn edit(&mut self) {
        *self = Self {
            text: std::mem::take(&mut self.text),
            ..Self::default()
        };
    }
    pub fn len(&self) -> usize {
        self.steps.len()
    }
    pub fn done(&self) -> usize {
        self.observed + self.reviewed
    }
    pub fn complete(&self) -> bool {
        self.len() > 0 && self.done() == self.len()
    }
    pub fn options(&self, i: usize) -> &[String] {
        match self.steps.get(i) {
            Some(Step::Literal(choices)) => choices,
            _ => &[],
        }
    }
    pub fn source(&self, i: usize) -> Option<usize> {
        match self.steps.get(i) {
            Some(Step::Transfer(from)) => Some(*from),
            _ => None,
        }
    }
    pub fn label(&self, i: usize) -> Option<&str> {
        let slot = self.source(i).unwrap_or(i);
        self.options(slot)
            .get(self.selection(slot))
            .map(String::as_str)
    }
    // Append a reference in the draft. Validate the complete route before
    // accepting it, including limits and the final practice-open restriction.
    pub fn append_transfer(&mut self, source: usize) -> Result<(), String> {
        if self.len() != 0 || source >= MAX_STEPS {
            return Err("Сначала открой список для редактирования.".into());
        }
        let text = format!("{}\n@{}", self.text.trim_end(), source + 1);
        parse(&text)?;
        self.text = text;
        Ok(())
    }
    pub fn selection(&self, i: usize) -> usize {
        self.choices.get(i).copied().unwrap_or(0)
    }
    pub fn select(&mut self, i: usize, option: usize) -> bool {
        if i < self.done() || self.needs_review || option >= self.options(i).len() {
            return false;
        }
        let changed = self.choices[i] != option;
        self.choices[i] = option;
        changed
    }
    pub fn goal(&self) -> Option<&str> {
        self.label(self.done())
    }
    pub fn receipt(&mut self, change: Change) {
        if !self.needs_review && self.goal().is_some() {
            if change == Change::Stable {
                self.observed += 1;
            } else {
                self.needs_review = true;
            }
        }
    }
    pub fn review(&mut self, effected: bool) {
        if self.needs_review && self.goal().is_some() {
            self.needs_review = false;
            self.reviewed += usize::from(effected);
        }
    }
    pub fn progress(&self) -> String {
        let status = if self.complete() {
            "Список пройден".into()
        } else {
            format!("Шаг {} из {}", self.done() + 1, self.len())
        };
        format!(
            "{status}   ·   Кадр изменился {}   ·   Проверено вручную {}",
            self.observed, self.reviewed
        )
    }
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub(super) enum Change {
    Stable,
    Unclear,
    Detached,
}

// A changed, stable frame is only evidence of a visible response. The
// software cannot infer whether the intended business operation succeeded.
fn visible_change(bounds: frame::Bounds, before: &Frame, first: &Frame, second: &Frame) -> bool {
    if before.client != first.client
        || before.client != second.client
        || before.rgb.dimensions() != first.rgb.dimensions()
        || before.rgb.dimensions() != second.rgb.dimensions()
    {
        return false;
    }
    let Some([l, t, r, b]) = before.region(bounds) else {
        return false;
    };
    let mut changed = 0;
    let mut unstable = 0;
    for y in t..b {
        for x in l..r {
            let old = before.rgb.get_pixel(x, y);
            let a = first.rgb.get_pixel(x, y);
            let z = second.rgb.get_pixel(x, y);
            if (0..3).any(|c| a[c].abs_diff(z[c]) > 17) {
                unstable += 1;
            } else if (0..3).any(|c| old[c].abs_diff(a[c]) > 24 && old[c].abs_diff(z[c]) > 24) {
                changed += 1;
            }
        }
    }
    // A blinking caret, a repaint elsewhere in the app and a moving
    // caption cannot count as a stable response to this specific click.
    let area = (r - l) * (b - t);
    unstable <= (area / 200).clamp(1, 24) && changed >= (area / 12).clamp(48, 160)
}

pub(super) fn verify(t: &Target, before: &Frame, bounds: frame::Bounds, stop: &Halt) -> Change {
    let at = Instant::now();
    let mut prev = None;
    for _ in 0..4 {
        if stop.stopped() || at.elapsed() > Duration::from_millis(1100) {
            break;
        }
        std::thread::sleep(Duration::from_millis(115));
        if stop.stopped() {
            break;
        }
        let Ok(frame) = watch_capture(t, stop) else {
            return Change::Detached;
        };
        if prev
            .as_ref()
            .is_some_and(|first| visible_change(bounds, before, first, &frame))
        {
            return Change::Stable;
        }
        prev = Some(frame);
    }
    Change::Unclear
}

#[cfg(test)]
#[path = "../../tests/watch/route.rs"]
mod tests;
