//! Решение по фактически распакованному письму. Файлов и имён из запроса нет.
use super::*;

pub(super) struct Branch {
    pub(super) goal: Goal,
    pub(super) outcome: String,
    pub(super) note: Option<Vec<u8>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Note {
    body: String,
    sha256: String,
    fields: u8,
    totals: [u64; 3],
}

impl Task {
    pub(super) fn prepare(&self, view: &Overview) -> Result<Branch, String> {
        let mut branch = Branch {
            goal: self.goal,
            outcome: String::new(),
            note: None,
        };
        let Some(job) = self.goal.request else {
            return Ok(branch);
        };
        let doc = view.document.as_ref().ok_or(BLOCKED)?;
        if !doc.matches(view) || !job.matches(&doc.title, &view.headers[0]) {
            return Err(
                "Проект или группировка не совпали с подтверждённым заданием. Запись отменена."
                    .into(),
            );
        }
        let mut totals = [0u64; 3];
        for row in &doc.rows {
            for (slot, value) in totals.iter_mut().zip(&row[1..]) {
                *slot = slot
                    .checked_add(value.parse().map_err(|_| BLOCKED)?)
                    .ok_or(BLOCKED)?;
            }
        }
        if let Some(rule) = job.condition {
            let (mail, why) = rule.evaluate(totals);
            branch.goal = self.goal.resolved(mail);
            branch.outcome = why;
        }
        if job.document {
            self.check()?;
            let fields = self.goal.tokens().0;
            let input = serde_json::to_vec(
                &json!({"project":job.project,"group":job.group,"rows":doc.rows,"fields":fields}),
            )
            .map_err(|_| INVALID)?;
            let raw = compute(Engine::Note, &self.root, input, &self.cancel, &self.global)?;
            if raw.len() > 100_000 {
                return Err(INVALID.into());
            }
            let note: Note = serde_json::from_slice(&raw).map_err(|_| INVALID)?;
            if note.totals != totals || note.fields != fields {
                return Err(INVALID.into());
            }
            branch.note = Some(payload(note.body, note.sha256, 64 * 1024)?);
        }
        Ok(branch)
    }
}
