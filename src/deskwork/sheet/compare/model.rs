use super::*;

pub(super) const STATES: [&str; 7] = [
    "Совпало",
    "Разные значения",
    "Только в первой",
    "Только во второй",
    "Дубликат",
    "Нет ключа",
    "Нет числа",
];
use super::condition::MAX;

pub(super) fn money(value: Option<i64>) -> String {
    let Some(value) = value else {
        return "—".into();
    };
    let mut parts = vec![];
    let mut n = value.unsigned_abs() / 100;
    while n > 999 {
        parts.push(format!("{:03}", n % 1000));
        n /= 1000;
    }
    parts.push(n.to_string());
    parts.reverse();
    format!(
        "{}{},{:02}",
        if value < 0 { "−" } else { "" },
        parts.join(" "),
        value.unsigned_abs() % 100
    )
}

#[derive(Deserialize, PartialEq, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Metadata {
    pub(super) sha256: String,
    pub(super) tabs: Vec<String>,
    pub(super) tab: usize,
    pub(super) codec: String,
    pub(super) headers: Vec<String>,
    pub(super) sample: Vec<Vec<String>>,
    pub(super) rows: usize,
    pub(super) footer: bool,
    pub(super) units: Vec<Option<String>>,
    pub(super) suggest_key: Option<usize>,
    pub(super) suggest_value: Option<usize>,
}
fn safe(value: &str, limit: usize) -> bool {
    plain(value,limit) && !value.contains(['\t','\r','\n']) && !value.chars().any(|c|matches!(c,'\u{200b}'..='\u{200f}'|'\u{202a}'..='\u{202e}'|'\u{2066}'..='\u{2069}'|'\u{feff}'))
}
fn unit(name: &str) -> bool {
    name.is_empty() || condition::unit_word(name) == Some(name)
}
impl Metadata {
    fn valid(&self, source: &Snapshot, tab: usize) -> bool {
        let n = self.headers.len();
        self.sha256 == source.digest()
            && self.tab == tab
            && tab < self.tabs.len()
            && self.tabs.len() <= 5
            && self
                .tabs
                .iter()
                .all(|s| !s.trim().is_empty() && safe(s, 31))
            && safe(&self.codec, 100)
            && (2..=40).contains(&n)
            && self
                .headers
                .iter()
                .all(|s| !s.trim().is_empty() && safe(s, 80))
            && self.units.len() == n
            && self.units.iter().flatten().all(|s| unit(s))
            && (1..=4094).contains(&self.rows)
            && self.sample.len() == self.rows.min(2)
            && self
                .sample
                .iter()
                .all(|r| r.len() == n && r.iter().all(|s| safe(s, 80)))
            && [self.suggest_key, self.suggest_value]
                .into_iter()
                .flatten()
                .all(|i| i < n)
    }
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Blob {
    data: String,
    sha256: String,
}

#[derive(Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(super) struct Summary {
    pub(super) counts: [usize; 7],
    pub(super) unit: String,
    pub(super) unit_confirmed: bool,
    pub(super) totals: [Option<i64>; 3],
    pub(super) prior: [Option<i64>; 2],
    pub(super) sample: Vec<[String; 7]>,
    pub(super) review: usize,
    pub(super) subset: Option<Selection>,
    output: Blob,
    audit: Option<Blob>,
}
impl Summary {
    pub(super) fn body(&self, footer: [bool; 2]) -> Letter {
        if let Some(s) = &self.subset {
            let reason = if s.query.category() == 1 {
                "Разницы по условию"
            } else {
                STATES[s.query.category()]
            };
            return Letter {
                subject: "Просьба проверить отобранные записи".into(),
                body: format!(
                    "Здравствуйте!\n\nПрошу сверить записи из двух выгрузок. Условие отбора — {}.\n{} — {}.\n\nВо вложении указано только количество. Исходные строки остаются у меня.",
                    s.query.label(), reason, s.count,
                ),
            };
        }
        let mut lines = vec![
            "Здравствуйте!\n".to_owned(),
            "Прошу проверить расхождения между двумя выгрузками.".to_owned(),
        ];
        for (i, &n) in self.counts.iter().enumerate().skip(1) {
            if n > 0 {
                lines.push(format!("{} — {n}.", STATES[i]));
            }
        }
        for (i, present) in footer.into_iter().enumerate() {
            if present && (self.totals[i].is_none() || self.prior[i] != self.totals[i]) {
                lines.push(format!(
                    "Требует проверки итог {} выгрузки.",
                    if i == 0 {
                        "первой"
                    } else {
                        "второй"
                    }
                ));
            }
        }
        lines.push(
            "\nВо вложении — число записей по каждой причине. Исходные строки остаются у меня."
                .into(),
        );
        Letter {
            subject: "Расхождения между двумя выгрузками".into(),
            body: lines.join("\n"),
        }
    }
    fn valid(&self, files: &[Metadata], confirmed: bool, query: Option<&Query>) -> bool {
        if files.len() != 2
            || !unit(&self.unit)
            || self.unit_confirmed && !confirmed
            || self.counts.iter().any(|n| *n > 8188)
            || self
                .totals
                .iter()
                .chain(self.prior.iter())
                .flatten()
                .any(|v| v.unsigned_abs() > MAX as u64)
        {
            return false;
        }
        let [a, b, delta] = self.totals;
        let paired = self.counts[0] + self.counts[1] + self.counts[6];
        let missing = files
            .iter()
            .enumerate()
            .filter(|(i, f)| {
                f.footer && (self.totals[*i].is_none() || self.prior[*i] != self.totals[*i])
            })
            .count();
        let count: usize = self.counts.iter().sum();
        paired + count == files[0].rows + files[1].rows
            && paired + self.counts[2] <= files[0].rows
            && paired + self.counts[3] <= files[1].rows
            && files
                .iter()
                .enumerate()
                .all(|(i, f)| f.footer || self.prior[i].is_none())
            && delta == a.zip(b).map(|(x, y)| y - x)
            && self.review == count - self.counts[0] + missing
            && match (&self.subset, query) {
                (Some(s), Some(q)) => {
                    (s.count > 0 && q.draft) == self.audit.is_some() && s.validate(q, self)
                }
                (None, None) => {
                    (self.review > 0) == self.audit.is_some() && self.sample.len() == count.min(10)
                }
                _ => false,
            }
            && self
                .sample
                .iter()
                .all(|r| STATES.contains(&r[1].as_str()) && r.iter().all(|s| safe(s, 120)))
    }
    pub(super) fn reasons(&self) -> impl Iterator<Item = (&'static str, usize)> + '_ {
        STATES.into_iter().zip(self.counts).filter(|(_, n)| *n > 0)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    ok: bool,
    files: Vec<Metadata>,
    comparison: Option<Summary>,
    suggestion: Option<[[usize; 2]; 2]>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Layout {
    pub(super) tab: usize,
    pub(super) csv: Csv,
}

impl Layout {
    fn wire(&self, source: &Snapshot, bytes: Vec<u8>) -> serde_json::Value {
        json!({
            "kind":source.kind(),"sheet":self.tab,
            "data":STANDARD.encode(bytes),
            "encoding":if self.csv.legacy{"cp1251"}else{"auto"},"separator":self.csv.separator.wire()
        })
    }
}

#[derive(Clone)]
pub(super) struct Pick {
    pub(super) source: Snapshot,
    pub(super) view: Metadata,
    pub(super) layout: Layout,
    pub(super) chosen: [Option<usize>; 2],
}

impl Pick {
    pub(super) fn fields(&self) -> Option<[usize; 2]> {
        let [Some(key), Some(value)] = self.chosen else {
            return None;
        };
        (key != value
            && key < self.view.headers.len()
            && value < self.view.headers.len()
            && self.view.units[value].is_some())
        .then_some([key, value])
    }
    pub(super) fn implicit(&self) -> bool {
        self.fields()
            .and_then(|[_, i]| self.view.units[i].as_deref())
            .is_none_or(str::is_empty)
    }
}

fn invoke(
    root: &Path,
    value: serde_json::Value,
    stop: &Halt,
    global: &Halt,
    tabs: Option<&mut Vec<String>>,
) -> Result<Reply, String> {
    let line = serde_json::to_vec(&value).map_err(|_| INVALID)?;
    drop(value);
    let out = compute(Engine::Compare, root, line, stop, global)?;
    if out.len() > SIZE as usize {
        return Err(INVALID.into());
    }
    let raw: serde_json::Value = serde_json::from_slice(&out).map_err(|_| INVALID)?;
    if raw["ok"] == false {
        if let Some(names) = tabs {
            if let Ok(options) = serde_json::from_value::<Vec<String>>(raw["sheets"].clone()) {
                if (2..=5).contains(&options.len())
                    && options.iter().all(|s| !s.trim().is_empty() && safe(s, 31))
                {
                    *names = options;
                }
            }
        }
        return Err(raw["error"]
            .as_str()
            .filter(|v| safe(v, 240))
            .unwrap_or(INVALID)
            .to_owned());
    }
    let reply: Reply = serde_json::from_value(raw).map_err(|_| INVALID)?;
    if !reply.ok {
        return Err(INVALID.into());
    }
    Ok(reply)
}

pub(super) fn load(
    root: &Path,
    source: Snapshot,
    layout: Layout,
    stop: &Halt,
    global: &Halt,
    tabs: &mut Vec<String>,
) -> Result<Pick, String> {
    if source.kind() == "eml" {
        return Err("Выбери CSV или XLSX. Письмо здесь не подходит.".into());
    }
    let raw = source.read(stop)?;
    let mut reply = invoke(
        root,
        json!({"files":[layout.wire(&source,raw)],"mapping":null,"confirm_unit":false}),
        stop,
        global,
        Some(tabs),
    )?;
    let view = reply.files.pop().ok_or(INVALID)?;
    if !reply.files.is_empty()
        || reply.comparison.is_some()
        || reply.suggestion.is_some()
        || !view.valid(&source, layout.tab)
    {
        return Err(INVALID.into());
    }
    source.read(stop)?;
    Ok(Pick {
        source,
        layout,
        chosen: [view.suggest_key, view.suggest_value],
        view,
    })
}

pub(super) struct Preview {
    pub(super) destination: Snapshot,
    pub(super) data: Summary,
    pub(super) footer: [bool; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Discrepancy {
    pub(super) prior: Option<i64>,
    pub(super) total: Option<i64>,
}

impl Preview {
    pub(super) fn discrepancies(&self) -> [Option<Discrepancy>; 2] {
        std::array::from_fn(|i| {
            let prior = self.data.prior[i];
            let total = self.data.totals[i];
            (self.footer[i] && (total.is_none() || prior != total))
                .then_some(Discrepancy { prior, total })
        })
    }
}

pub(super) fn suggest(
    root: &Path,
    picks: [Pick; 2],
    stop: &Halt,
    global: &Halt,
) -> Result<[[usize; 2]; 2], String> {
    let [mut a, mut b] = picks;
    a.source.paired(&b.source)?;
    let files = [
        a.layout.wire(&a.source, a.source.read(stop)?),
        b.layout.wire(&b.source, b.source.read(stop)?),
    ];
    let reply = invoke(
        root,
        json!({"files":files,"mapping":"suggest","confirm_unit":false}),
        stop,
        global,
        None,
    )?;
    if reply.comparison.is_some() || reply.files != [a.view.clone(), b.view.clone()] {
        return Err(INVALID.into());
    }
    let fields = reply.suggestion.ok_or(INVALID)?;
    for (pick, pair) in [&mut a, &mut b].into_iter().zip(fields) {
        pick.chosen = pair.map(Some);
        if pick.fields() != Some(pair) {
            return Err(INVALID.into());
        }
        pick.source.read(stop)?;
    }
    if !(a.implicit() || b.implicit()) && a.view.units[fields[0][1]] != b.view.units[fields[1][1]] {
        return Err(INVALID.into());
    }
    Ok(fields)
}

pub(super) fn compare(
    root: &Path,
    picks: [Pick; 2],
    confirmed: bool,
    query: Option<Query>,
    stop: &Halt,
    global: &Halt,
) -> Result<Preview, String> {
    let [a, b] = picks;
    let destination = a.source.paired(&b.source)?;
    let mapping = [a.fields().ok_or(INVALID)?, b.fields().ok_or(INVALID)?];
    if (a.implicit() || b.implicit()) && !confirmed {
        return Err("Проверь, что показатели измерены в одних единицах.".into());
    }
    let files = [
        a.layout.wire(&a.source, a.source.read(stop)?),
        b.layout.wire(&b.source, b.source.read(stop)?),
    ];
    let mut packet = json!({"files":files,"mapping":mapping,"confirm_unit":confirmed});
    if let Some(q) = query.as_ref() {
        if !q.units_match(&a.view.units[mapping[0][1]], &b.view.units[mapping[1][1]]) {
            return Err(
                "Для числового условия укажи ту же единицу в обоих заголовках и в запросе.".into(),
            );
        }
        packet["condition"] = json!(q);
    }
    let reply = invoke(root, packet, stop, global, None)?;
    let data = reply.comparison.ok_or(INVALID)?;
    let footer = [a.view.footer, b.view.footer];
    if reply.suggestion.is_some()
        || data.unit_confirmed != (a.implicit() || b.implicit())
        || [&a, &b].iter().zip(mapping).any(|(p, [_, i])| {
            p.view.units[i]
                .as_ref()
                .is_none_or(|u| !u.is_empty() && u != &data.unit)
        })
        || !data.valid(&reply.files, confirmed, query.as_ref())
        || reply.files != [a.view, b.view]
    {
        return Err(INVALID.into());
    }
    a.source.read(stop)?;
    b.source.read(stop)?;
    Ok(Preview {
        destination,
        data,
        footer,
    })
}

pub(super) struct Saved {
    pub(super) book: Published,
    pub(super) discrepancies: [Option<Discrepancy>; 2],
    pub(super) draft: Option<(Letter, Vec<u8>)>,
    pub(super) preview: bool,
    pub(super) message: Option<PathBuf>,
    pub(super) selection: Option<(bool, usize)>,
}

impl Preview {
    pub(super) fn save(self, stop: &Halt, global: &Halt) -> Result<Saved, String> {
        let discrepancies = self.discrepancies();
        let letter = self.data.body(self.footer);
        let raw = self.data.output;
        let file = payload(raw.data, raw.sha256, 2 << 20)?;
        let draft = if let Some(item) = self.data.audit {
            let audit = payload(item.data, item.sha256, AUDIT_LIMIT)?;
            if !letter.valid() {
                return Err(INVALID.into());
            }
            Some((letter, audit))
        } else {
            None
        };
        let book = self.destination.save(&file, stop, global)?;
        let selection = self.data.subset.as_ref().map(|s| (s.query.draft, s.count));
        Ok(Saved {
            book,
            discrepancies,
            draft,
            preview: selection.is_some()
                && self
                    .data
                    .subset
                    .is_some_and(|s| s.query.draft && s.count > 0),
            message: None,
            selection,
        })
    }
}
impl Saved {
    pub(super) fn write(mut self, stop: &Halt, global: &Halt) -> Result<Self, String> {
        let (letter, audit) = self.draft.as_ref().ok_or(INVALID)?;
        if !self.preview || self.message.is_some() {
            return Err(INVALID.into());
        }
        self.message = Some(self.book.save_draft(letter, audit, false, stop, global)?);
        self.preview = false;
        Ok(self)
    }
}
