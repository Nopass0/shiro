//! Параметры модели встроены в исполняемый файл. Изменить решение
//! внешним файлом, реестром или вводом конфигурации нельзя.
use super::repair::{self, Candidate};

#[path = "rank_frozen.rs"]
mod model;
use model::{GAP, LIMIT, WEIGHTS};

#[path = "rank_seen.rs"]
mod seen;

fn logit(item: &Candidate) -> f32 {
    item.input.iter().zip(WEIGHTS).map(|(x, w)| x * w).sum()
}

pub(super) fn propose(body: &str, names: &[&str]) -> Option<Candidate> {
    let mut candidates = repair::candidates(body, names);
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| logit(b).total_cmp(&logit(a)));
    let mut rows = candidates.into_iter();
    let best = rows.next()?;
    let p = logit(&best);
    if !p.is_finite() || p < LIMIT || best.distance == 0 {
        return None;
    }
    if rows.any(|item| item.query != best.query && p - logit(&item) < GAP) {
        return None;
    }
    if !seen::ALLOWED.contains(&(best.heard.as_str(), best.suggested)) {
        return None;
    }
    Some(best)
}
