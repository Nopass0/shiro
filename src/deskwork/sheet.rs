//! Сверка явно выбранных локальных копий. Подпроцесс
//! получает байты по каналу. Путь и право записи остаются у клиента.
use crate::file_copy::sheet::folder::{Catalog, Item, Undo};
use crate::{
    desktop::Halt,
    file_copy::sheet::{Letter, Published, Snapshot, AUDIT_LIMIT},
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use egui::Context;
use serde::Deserialize;
use serde_json::json;
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub(super) mod autoplay;
mod compare;
mod draft;
mod folder;
mod lesson;
mod outbox;
mod panel;
mod spoken;
mod statement;
mod vision;
use draft::Report;

const INVALID: &str =
    "Не удалось подтвердить расчёт. Проверь таблицу или распакуй приложение заново.";
const TOO_MANY: &str = "Перетащи один локальный файл CSV, XLSX или EML.";
const STALE: &str = "Файл или его содержимое изменилось. Открой таблицу заново.";
const SIZE: u64 = 3_200_000;

#[derive(Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Column {
    index: usize,
    name: String,
    #[serde(default)]
    amount_unit: String,
    present: usize,
    bad: usize,
    examples: Vec<usize>,
    total: String,
    before: String,
    delta: String,
    state: String,
}

#[derive(Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Overview {
    ok: bool,
    sha256: String,
    sheets: Vec<String>,
    sheet: usize,
    codec: String,
    row_count: usize,
    has_total: bool,
    headers: Vec<String>,
    sample: Vec<Vec<String>>,
    columns: Vec<Column>,
    #[serde(default)]
    png_attachment: bool,
    document: Option<lesson::Document>,
    output: Option<String>,
    output_sha256: Option<String>,
    audit: Option<String>,
    audit_sha256: Option<String>,
    audit_columns: Option<Vec<usize>>,
}

struct Artifacts {
    book: Vec<u8>,
    audit: Vec<u8>,
    audit_columns: Vec<usize>,
}

fn payload(wire: String, digest: String, limit: usize) -> Result<Vec<u8>, String> {
    let bytes = STANDARD.decode(wire).map_err(|_| INVALID)?;
    use sha2::{Digest, Sha256};
    if !bytes.starts_with(b"PK\x03\x04")
        || bytes.len() > limit
        || crate::local::sha256_hex(Sha256::digest(&bytes).into()) != digest
    {
        return Err(INVALID.into());
    }
    Ok(bytes)
}

fn plain(s: &str, n: usize) -> bool {
    s.chars().count() <= n
        && !s
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'))
}
impl Overview {
    fn parse(
        input: &[u8],
        data: &Snapshot,
        tab: usize,
        selected: &[usize],
    ) -> Result<(Self, Option<Artifacts>), String> {
        if input.len() > SIZE as usize {
            return Err(INVALID.into());
        }
        let raw: serde_json::Value = serde_json::from_slice(input).map_err(|_| INVALID)?;
        if raw["ok"] == false {
            let msg = raw["error"]
                .as_str()
                .filter(|s| plain(s, 240))
                .unwrap_or(INVALID);
            return Err(msg.into());
        }
        let mut reply: Self = serde_json::from_value(raw).map_err(|_| INVALID)?;
        let n = reply.headers.len();
        let count = reply.row_count;
        if !reply.ok
            || reply.sha256 != data.digest()
            || reply.png_attachment && (data.kind() != "eml" || reply.document.is_some())
            || data.kind() == "eml"
                && !["EML · CSV · ", "EML · XLSX · "]
                    .iter()
                    .any(|p| reply.codec.starts_with(p))
            || reply.sheet != tab
            || tab >= reply.sheets.len()
            || reply.sheets.len() > 5
            || !reply.sheets.iter().all(|s| plain(s, 31))
            || !(2..=40).contains(&n)
            || !reply.headers.iter().all(|s| plain(s, 80))
            || !plain(&reply.codec, 120)
            || !(1..=4094).contains(&count)
            || reply.sample.len() != count.min(4)
            || !reply
                .sample
                .iter()
                .all(|row| row.len() == n && row.iter().all(|s| plain(s, 75)))
            || reply.columns.is_empty()
            || reply.columns.len() > n
            || reply
                .document
                .as_ref()
                .is_some_and(|doc| data.kind() != "eml" || !doc.matches(&reply))
            || !reply
                .columns
                .windows(2)
                .all(|cols| cols[0].index < cols[1].index)
            || !reply.columns.iter().all(|c| {
                c.index < n
                    && c.name == reply.headers[c.index]
                    && matches!(c.amount_unit.as_str(), "" | "₽" | "€" | "$" | "шт")
                    && c.present > 0
                    && c.present.checked_add(c.bad) == Some(count)
                    && c.examples.len() == c.bad.min(5)
                    && c.examples.iter().all(|i| (2..=count + 1).contains(i))
                    && c.total.is_empty() == (c.bad > 0)
                    && [&c.state, &c.before, &c.total, &c.delta]
                        .iter()
                        .all(|s| plain(s, 80))
            })
            || !selected
                .iter()
                .all(|j| reply.columns.iter().any(|c| c.index == *j && c.bad == 0))
        {
            return Err(INVALID.into());
        }
        let book = match (
            reply.output.take(),
            reply.output_sha256.take(),
            reply.audit.take(),
            reply.audit_sha256.take(),
            reply.audit_columns.take(),
            selected.is_empty(),
        ) {
            (None, None, None, None, None, true) => None,
            (Some(wire), Some(digest), Some(audit), Some(sha), Some(audit_columns), false)
                if digest != sha =>
            {
                Some(Artifacts {
                    audit_columns,
                    book: payload(wire, digest, 2 * 1024 * 1024)?,
                    audit: payload(audit, sha, AUDIT_LIMIT)?,
                })
            }
            _ => return Err(INVALID.into()),
        };
        Ok((reply, book))
    }
}

struct Check {
    source: Snapshot,
    view: Overview,
    csv: Csv,
    selected: Vec<usize>,
    only_differences: bool,
}
impl Check {
    fn diff_count(&self) -> usize {
        self.view
            .columns
            .iter()
            .filter(|c| self.selected.contains(&c.index) && c.state == "Расхождение")
            .count()
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
struct Csv {
    legacy: bool,
    separator: CsvDelimiter,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum CsvDelimiter {
    #[default]
    Auto,
    Semicolon,
    Comma,
    Tab,
}

impl CsvDelimiter {
    fn wire(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Semicolon => ";",
            Self::Comma => ",",
            Self::Tab => "\t",
        }
    }
}

struct Candidate {
    source: Snapshot,
    sheet: usize,
    names: Vec<String>,
}

enum Action {
    Pick,
    List(Option<PathBuf>),
    Select(Item),
    Toggle(Undo),
    Dropped(PathBuf),
    Download(super::edge::Download),
    Lesson(super::edge::Download),
    Recheck(Snapshot, usize),
    // Переход из сопоставления двух таблиц только по явному подтверждению.
    ReviewCopy(Snapshot, usize),
    Destination(Check, bool),
    Save(Check),
    Draft(Report),
    Reopen(Undo),
    PairWindows(outbox::View, Option<Undo>),
    Statement(Report, statement::Step),
}
enum Outcome {
    Empty,
    Directory(Catalog),
    Renamed(Undo),
    Drafted(PathBuf, PathBuf, Undo),
    Revisit(Candidate, String),
    Ready(Check),
    Saved(Report),
    Reviewed(Report, Result<(), String>),
    Written(PathBuf, PathBuf),
    Pair(outbox::View, Option<Undo>),
}

enum Engine {
    Totals,
    ExtractPicture,
    Statement,
    Browser,
    Proof,
    PairWindows(PathBuf),
    Receipt,
    Note,
    Compare,
    Choices,
    Decision,
}

fn command(engine: Engine, root: &Path) -> Result<Command, String> {
    let python = super::edge::python(root).ok_or(INVALID)?;
    let mut cmd = Command::new(python);
    cmd.current_dir(root).env_clear().arg("-I");
    let entry = match engine {
        Engine::PairWindows(scratch) => outbox::command(&mut cmd, scratch),
        Engine::Statement => {
            cmd.arg("-S");
            "integrations.office.statement"
        }
        Engine::Browser | Engine::Proof => {
            if matches!(engine, Engine::Browser) {
                cmd.arg("-S");
            } else {
                for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
                    cmd.env(key, "1");
                }
            }
            statement::browser_env(&mut cmd);
            "integrations.office.statement_browser"
        }
        Engine::Totals | Engine::Note | Engine::Compare | Engine::ExtractPicture => {
            cmd.arg("-S");
            if matches!(engine, Engine::ExtractPicture) {
                "integrations.office.envelope"
            } else if matches!(engine, Engine::Note) {
                "integrations.office.note"
            } else if matches!(engine, Engine::Compare) {
                "integrations.office.reconcile"
            } else {
                "integrations.office.totals"
            }
        }
        Engine::Choices | Engine::Decision | Engine::Receipt => {
            for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
                cmd.env(key, "1");
            }
            if matches!(engine, Engine::Receipt) {
                "integrations.office.receipt"
            } else if matches!(engine, Engine::Decision) {
                "integrations.office.decide"
            } else {
                "integrations.office.choices"
            }
        }
    };
    cmd.args(["-X","utf8","-B","-u","-c",
            "import sys, runpy; sys.path.insert(0, '.'); runpy.run_module(sys.argv.pop(1),run_name='__main__')",entry])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        for k in ["SYSTEMROOT", "WINDIR"] {
            if let Some(value) = std::env::var_os(k) {
                cmd.env(k, value);
            }
        }
        cmd.creation_flags(0x0800_0000);
    }
    Ok(cmd)
}

fn compute(
    engine: Engine,
    root: &Path,
    mut input: Vec<u8>,
    stop: &Halt,
    global: &Halt,
) -> Result<Vec<u8>, String> {
    stop.check()?;
    global.check()?;
    let native = matches!(&engine, Engine::PairWindows(_));
    let mut child = command(engine, root)?.spawn().map_err(|_| INVALID)?;
    input.push(b'\n');
    let result = (|| -> Result<Vec<u8>, String> {
        let mut stdin = child.stdin.take().ok_or(INVALID)?;
        let stdout = child.stdout.take().ok_or(INVALID)?;
        let transfer = thread::Builder::new()
            .name("table-pipe".into())
            .spawn(move || -> std::io::Result<Vec<u8>> {
                stdin.write_all(&input)?;
                drop(stdin);
                drop(input);
                let mut bytes = vec![];
                stdout.take(SIZE + 1).read_to_end(&mut bytes)?;
                Ok(bytes)
            })
            .map_err(|_| INVALID)?;
        let started = Instant::now();
        loop {
            stop.check()?;
            global.check()?;
            if native && started.elapsed() > Duration::from_secs(42) {
                return Err("Не дождалась обоих окон LibreOffice. Сверь вложения вручную.".into());
            }
            if !native && started.elapsed() > Duration::from_secs(25) {
                return Err("Проверка заняла больше 25 секунд. Выбери таблицу поменьше.".into());
            }
            if let Some(status) = child.try_wait().map_err(|_| INVALID)? {
                if !status.success() {
                    return Err(INVALID.into());
                }
                let reply = transfer.join().map_err(|_| INVALID)?.map_err(|_| INVALID)?;
                stop.check()?;
                global.check()?;
                return Ok(reply);
            }
            thread::sleep(Duration::from_millis(12));
        }
    })();
    if result.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    result
}

fn perform(
    root: &Path,
    action: Action,
    csv: Csv,
    stop: &Halt,
    global: &Halt,
) -> Result<Outcome, String> {
    stop.check()?;
    global.check()?;
    let only_differences = matches!(&action,Action::Save(plan) if plan.only_differences);
    let training = matches!(&action, Action::Lesson(_))
        || matches!(&action, Action::Save(plan) if plan.view.document.is_some());
    let (source, bytes, sheet, selected, prior) = match action {
        Action::List(path) => {
            let path = match path {
                Some(root) => root,
                None => match crate::local::choose(true)? {
                    Some(root) => root,
                    None => return Ok(Outcome::Empty),
                },
            };
            return Ok(Outcome::Directory(Catalog::list(path, stop, global)?));
        }
        Action::Select(entry) => {
            let (source, raw) = entry.open(stop)?;
            (source, raw, 0, vec![], None)
        }
        Action::Toggle(receipt) => return Ok(Outcome::Renamed(receipt.toggle(stop, global)?)),
        Action::Reopen(receipt) => {
            let raw = receipt.read_pair(stop, global)?;
            let letter = outbox::inspect(root, &raw, None, stop, global)?;
            if receipt.read_pair(stop, global)? != raw {
                return Err(STALE.into());
            }
            return Ok(Outcome::Pair(letter, Some(receipt)));
        }
        Action::PairWindows(mut view, receipt) => {
            view.verify_windows(root, receipt.as_ref(), stop, global)?;
            return Ok(Outcome::Pair(view, receipt));
        }
        Action::Statement(mut report, step) => {
            let checked = statement::advance(root, &mut report, step, stop, global);
            return Ok(Outcome::Reviewed(report, checked));
        }
        Action::Draft(report) => {
            let (file, undo) = report.write(stop, global)?;
            return Ok(if let Some(receipt) = undo {
                Outcome::Drafted(report.book.path(), file, receipt)
            } else {
                Outcome::Written(report.book.path(), file)
            });
        }
        Action::Download(receipt) | Action::Lesson(receipt) => {
            let (source, raw) = Snapshot::load(receipt.path, stop)?;
            if source.kind() != "eml" || source.digest() != receipt.digest {
                return Err("Скачанное письмо изменилось. Запусти учебный сеанс заново.".into());
            }
            (source, raw, 0, vec![], None)
        }
        Action::Pick | Action::Dropped(_) => {
            let path = match action {
                Action::Dropped(path) => path,
                _ => match crate::local::choose(false)? {
                    Some(path) => path,
                    None => return Ok(Outcome::Empty),
                },
            };
            stop.check()?;
            global.check()?;
            if crate::local::directory(&path) {
                return Ok(Outcome::Directory(Catalog::list(path, stop, global)?));
            }
            let (source, raw) = Snapshot::load(path, stop)?;
            (source, raw, 0, vec![], None)
        }
        Action::Recheck(source, tab) => {
            let raw = source.read(stop)?;
            (source, raw, tab, vec![], None)
        }
        Action::ReviewCopy(source, tab) => {
            // Путь не открывает новое разрешение. Сверяем идентичность,
            // содержимое и отдельно выбираем свободное имя обратимой папки.
            let target = source.direct_output(true, stop, global)?;
            let raw = target.read(stop)?;
            (target, raw, tab, vec![], None)
        }
        Action::Destination(mut plan, separate) => {
            if plan.csv != csv || plan.view.document.is_some() {
                return Err(STALE.into());
            }
            plan.source = plan.source.direct_output(separate, stop, global)?;
            return Ok(Outcome::Ready(plan));
        }
        Action::Save(plan) => {
            if plan.csv != csv || plan.selected.is_empty() {
                return Err(STALE.into());
            }
            let raw = plan.source.read(stop)?;
            (
                plan.source,
                raw,
                plan.view.sheet,
                plan.selected,
                Some(plan.view),
            )
        }
    };
    if !training && source.kind() == "eml" && prior.is_none() && Letter::is_pair(&bytes) {
        let preview = outbox::inspect(root, &bytes, Some(source.clone()), stop, global)?;
        source.read(stop)?;
        global.check()?;
        return Ok(Outcome::Pair(preview, None));
    }
    let input = serde_json::to_vec(&json!({
        "kind":source.kind(),"encoding":if csv.legacy {"cp1251"} else {"auto"},
        "separator": csv.separator.wire(), "audit": !selected.is_empty(),"differences":only_differences,
        "training_document":training,
        "sheet":sheet,"selected":&selected,"data":STANDARD.encode(bytes)
    }))
    .map_err(|_| INVALID)?;
    let output = compute(Engine::Totals, root, input, stop, global)?;
    if prior.is_none() && output.len() < 4096 {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Problem {
            ok: bool,
            error: String,
            #[serde(default)]
            sheets: Vec<String>,
            #[serde(default)]
            retry_csv: bool,
        }
        if let Ok(problem) = serde_json::from_slice::<Problem>(&output) {
            if !problem.ok
                && plain(&problem.error, 240)
                && ((source.kind() == "csv" || source.kind() == "eml" && problem.retry_csv)
                    && problem.sheets.is_empty()
                    || matches!(source.kind(), "xlsx" | "eml")
                        && !problem.retry_csv
                        && (2..=5).contains(&problem.sheets.len())
                        && sheet < problem.sheets.len()
                        && problem
                            .sheets
                            .iter()
                            .all(|s| !s.trim().is_empty() && plain(s, 31)))
            {
                source.read(stop)?;
                global.check()?;
                return Ok(Outcome::Revisit(
                    Candidate {
                        source,
                        sheet,
                        names: problem.sheets,
                    },
                    problem.error,
                ));
            }
        }
    }
    let (view, book) = Overview::parse(&output, &source, sheet, &selected)?;
    if view.document.is_some() != training {
        return Err(INVALID.into());
    }
    match (prior, book) {
        (None, None) => {
            source.read(stop)?;
            global.check()?;
            Ok(Outcome::Ready(Check {
                source,
                view,
                csv,
                selected: vec![],
                only_differences: false,
            }))
        }
        (Some(before), Some(files)) if view == before => {
            let expected: Vec<_> = selected
                .iter()
                .copied()
                .filter(|id| {
                    !only_differences
                        || view
                            .columns
                            .iter()
                            .any(|c| c.index == *id && c.state == "Расхождение")
                })
                .collect();
            if files.audit_columns != expected {
                return Err(INVALID.into());
            }
            let book = source.save(&files.book, stop, global)?;
            Ok(Outcome::Saved(Report::new(
                book,
                &view,
                &files.audit_columns,
                files.audit,
                only_differences,
            )))
        }
        _ => Err(STALE.into()),
    }
}

#[derive(Default)]
pub(super) struct Sheet {
    pub(super) expanded: bool,
    // Частное поле создаётся только из проверенного учебного письма.
    // Не принимает документы снаружи и не запускает внешние приложения.
    training_only: bool,
    root: PathBuf,
    global: Halt,
    stop: Halt,
    job: Option<JoinHandle<Result<Outcome, String>>>,
    writing: bool,
    drafting: bool,
    windows: bool,
    reporting: Option<statement::Step>,
    spoken: spoken::Spoken,
    csv: Csv,
    retry: Option<Candidate>,
    pair: compare::Panel,
    folder: folder::Panel,
    preview: Option<Check>,
    vision: vision::Selection,
    transfer: Option<vision::Ticket>,
    receiving: bool,
    lesson: lesson::Panel,
    saved: Option<Report>,
    editor_ctx: Option<Context>,
    written: Option<(PathBuf, PathBuf)>,
    outbox: Option<outbox::View>,
    status: String,
    next: Option<PathBuf>,
}

impl Sheet {
    fn forget_transfer(&mut self) {
        self.transfer = None;
        self.receiving = false;
    }
    fn collect_transfer(&mut self) {
        if self.receiving {
            self.forget_transfer();
        }
        if let Some(plan) = self.preview.as_ref() {
            self.transfer = self.vision.take_transfer(plan);
        }
        self.receiving = self.transfer.is_some();
    }
    fn clear_editors(&mut self) {
        self.outbox = None;
        self.vision.clear();
        self.lesson = lesson::Panel::default();
        if let Some(ctx) = self.editor_ctx.take() {
            draft::clear_editors(&ctx);
        }
    }
    pub(super) fn active(&self) -> bool {
        self.job.is_some() || self.vision.busy() || self.pair.active()
    }
    pub(super) fn stop(&mut self) {
        self.stop.stop();
        self.spoken.enabled = false;
        self.spoken.next = None;
        self.folder.clear();
        self.pair.clear();
        self.forget_transfer();
        self.clear_editors();
        self.preview = None;
        self.retry = None;
        self.csv = Csv::default();
        self.saved = None;
        self.written = None;
        self.next = None;
        self.status.clear();
        self.expanded = false;
    }

    fn start(&mut self, ctx: &Context, action: Action) {
        if self.job.is_some() || self.global.stopped() {
            return;
        }
        if self.training_only
            && !matches!(
                &action,
                Action::Lesson(_) | Action::Save(_) | Action::Draft(_)
            )
        {
            self.stop();
            return;
        }
        self.spoken.next = None;
        self.folder.step(&action);
        let next = match &action {
            Action::Save(plan) => self.vision.next_step(plan),
            _ => vision::Next::Manual,
        };
        match &action {
            Action::Pick => self.collect_transfer(),
            Action::Save(plan) => {
                self.transfer = self.vision.take_transfer(plan);
                self.receiving = false;
            }
            Action::Lesson(_)
            | Action::Download(_)
            | Action::ReviewCopy(..)
            | Action::Destination(_, _)
            | Action::List(_)
            | Action::Select(_)
            | Action::Toggle(_) => self.forget_transfer(),
            Action::Recheck(_, _) if self.retry.is_none() => self.forget_transfer(),
            _ => (),
        }
        self.clear_editors();
        self.preview = None;
        self.retry = None;
        if matches!(
            action,
            Action::Pick
                | Action::List(_)
                | Action::Select(_)
                | Action::Dropped(_)
                | Action::Download(_)
                | Action::Lesson(_)
        ) {
            self.csv = Csv::default();
        }
        self.saved = None;
        self.written = None;
        self.status.clear();
        self.next = None;
        self.writing = matches!(action, Action::Save(_));
        self.drafting = matches!(action, Action::Draft(_));
        self.windows = matches!(action, Action::PairWindows(_, _));
        self.reporting = match &action {
            Action::Statement(_, step) => Some(step.clone()),
            _ => None,
        };
        if self.training_only {
            // Все записи связаны с тем же отзывным разрешением. У нового
            // этапа нет права возобновить остановленное задание.
            if self.stop.stopped() {
                self.stop();
                return;
            }
        } else {
            self.stop.renew();
        }
        let (root, stop, global, csv) = (
            self.root.clone(),
            self.stop.clone(),
            self.global.clone(),
            self.csv,
        );
        let repaint = ctx.clone();
        let run = thread::Builder::new()
            .name("shiro-table".into())
            .spawn(move || {
                let ret = match perform(&root, action, csv, &stop, &global) {
                    Ok(Outcome::Saved(mut report)) if !stop.stopped() && !global.stopped() => {
                        // Книга уже записана. Даже при сбое предпросмотра не
                        // теряем путь к результату и возможность отменить.
                        if let Some(statement::Step::Prepare) = report.after_save(next) {
                            let review = statement::advance(
                                &root,
                                &mut report,
                                statement::Step::Prepare,
                                &stop,
                                &global,
                            );
                            Ok(Outcome::Reviewed(report, review))
                        } else {
                            Ok(Outcome::Saved(report))
                        }
                    }
                    other => other,
                };
                repaint.request_repaint();
                ret
            });
        match run {
            Ok(job) => self.job = Some(job),
            Err(_) => {
                self.status = INVALID.into();
                self.forget_transfer();
            }
        }
    }

    pub(super) fn accept_download(
        &mut self,
        ctx: &Context,
        file: super::edge::Download,
        guided: bool,
    ) {
        if !self.active() {
            self.expanded = true;
            self.start(
                ctx,
                if guided {
                    Action::Lesson(file)
                } else {
                    Action::Download(file)
                },
            );
        }
    }

    fn drop_input(&mut self, ctx: &Context, files: &[egui::DroppedFile]) {
        self.folder.clear();
        if self.active() || !matches!(files, [one] if one.path.is_some()) {
            self.forget_transfer();
        } else {
            self.collect_transfer();
        }
        self.clear_editors();
        self.expanded = true;
        self.preview = None;
        self.retry = None;
        self.csv = Csv::default();
        self.saved = None;
        self.written = None;
        self.next = None;
        self.stop.stop();
        let [single] = files else {
            self.status = TOO_MANY.into();
            return;
        };
        let Some(path) = single.path.clone() else {
            self.status = TOO_MANY.into();
            return;
        };
        if self.active() {
            self.next = Some(path);
            self.status = "Жду остановки предыдущей проверки…".into();
        } else {
            self.start(ctx, Action::Dropped(path));
        }
    }

    pub(super) fn update(&mut self, root: &Path, halt: &Halt, ctx: &Context) {
        self.pair.poll(ctx, root, halt);
        self.vision.maintain(ctx);
        if let Some(ticket) = self.transfer.as_ref() {
            if !ticket.active() || halt.stopped() || !self.expanded || self.root != root {
                self.forget_transfer();
            } else {
                ctx.request_repaint_after(Duration::from_secs(1));
            }
        }
        if let Some(job) = &self.job {
            ctx.request_repaint_after(Duration::from_millis(70));
            if !job.is_finished() {
                return;
            }
            let finished = self.job.take().unwrap().join();
            if !self.stop.stopped() && !self.global.stopped() && self.expanded {
                match finished {
                    Ok(Ok(Outcome::Empty)) => self.forget_transfer(),
                    Ok(Ok(Outcome::Directory(list))) => {
                        self.forget_transfer();
                        self.folder.show(list);
                    }
                    Ok(Ok(Outcome::Renamed(receipt))) => {
                        self.folder.receipt = Some(receipt);
                        self.folder.moved = true;
                    }
                    Ok(Ok(Outcome::Drafted(book, message, receipt))) => {
                        self.spoken.next = Some(spoken::Cue::Draft);
                        self.written = Some((book, message));
                        self.folder.receipt = Some(receipt);
                    }
                    Ok(Ok(Outcome::Pair(view, receipt))) => {
                        self.forget_transfer();
                        self.folder.clear();
                        self.folder.receipt = receipt;
                        self.spoken.next = view.notification();
                        self.outbox = Some(view);
                    }
                    Ok(Ok(Outcome::Ready(plan))) => {
                        if plan.view.document.is_some() {
                            self.vision.begin_lesson();
                        } else if plan.source.from_folder() {
                            if let Some(command) = self.folder.take_command() {
                                self.vision.begin_folder(command);
                            }
                        } else if self.receiving {
                            if let Some(ticket) = self.transfer.take() {
                                self.status=if self.vision.offer_transfer(&plan,ticket){
                                    "Заголовки совпали. Повтори запрос по окну, чтобы проверить правку."
                                }else{
                                    "Перенос отменён. Для него нужны одинаковые заголовки, единицы и формат."
                                }.into();
                            }
                        }
                        self.forget_transfer();
                        self.preview = Some(plan);
                    }
                    Ok(Ok(Outcome::Revisit(file, problem))) => {
                        self.retry = Some(file);
                        self.status = problem;
                    }
                    Ok(Ok(Outcome::Saved(report))) => {
                        self.spoken.next = Some(spoken::Cue::Book);
                        self.folder.receipt = report.book.undo();
                        self.saved = Some(report);
                    }
                    Ok(Ok(Outcome::Reviewed(report, result))) => {
                        self.spoken.next = match self.reporting.as_ref() {
                            Some(step) if result.is_ok() => report.statement.cue(step),
                            None if self.writing && result.is_ok() => Some(spoken::Cue::Book),
                            _ => None,
                        };
                        self.folder.receipt = report.book.undo();
                        self.status = result.err().unwrap_or_default();
                        self.saved = Some(report);
                    }
                    Ok(Ok(Outcome::Written(book, message))) => {
                        self.spoken.next = Some(spoken::Cue::Draft);
                        self.written = Some((book, message));
                    }
                    Ok(Err(err)) => {
                        self.forget_transfer();
                        self.status = err;
                    }
                    Err(_) => {
                        self.forget_transfer();
                        self.status = INVALID.into();
                    }
                }
            }
            self.writing = false;
            self.drafting = false;
            self.windows = false;
            self.reporting = None;
            self.folder.listing = false;
            self.folder.moving = false;
        }
        self.global = halt.clone();
        if self.root != root {
            self.spoken.enabled = false;
            self.spoken.next = None;
            self.clear_editors();
            self.folder.clear();
            self.root = root.to_owned();
            self.preview = None;
            self.retry = None;
            self.saved = None;
            self.written = None;
            self.next = None;
        }
        if self.expanded && !halt.stopped() {
            if let Some(file) = self.next.take() {
                self.start(ctx, Action::Dropped(file));
            }
        }
    }
}
impl Drop for Sheet {
    fn drop(&mut self) {
        if !self.training_only || self.job.is_some() {
            self.stop.stop();
        }
        if self.windows {
            if let Some(job) = self.job.take() {
                let _ = job.join();
            }
        }
    }
}
#[cfg(test)]
#[path = "../../tests/deskwork/mail.rs"]
mod mail;
#[cfg(test)]
pub(super) use mail::run_envelope;
#[cfg(test)]
#[path = "../../tests/deskwork/sheet.rs"]
mod tests;
