//! Отчёт только по подтверждённым пользователем столбцам. Просмотр в
//! приложении, сохранение и отдельное окно браузера требуют разных действий.
use super::*;
use crate::file_copy::sheet::STATEMENT;
use crate::theme::*;
use egui::{Grid, ScrollArea, Ui};
use sha2::{Digest, Sha256};

pub(super) mod proof;
mod receipt;

const VERIFY: &str = "Числа или названия столбцов не подтверждены. Новый отчёт не записан.";
const VIEW:&str="Не удалось открыть локальный просмотр. Проверь установку Edge или Chrome. Отчёт остался в папке.";
const UNCLEAR: &str = "Не удалось проверить цифры в окне. Сверь их вручную или попробуй снова.";

#[derive(Clone)]
pub(super) enum Step {
    Prepare,
    Save,
    View(Halt),
    Proof(Halt),
    Receipt(receipt::Action),
}
impl Step {
    pub(super) fn status(&self) -> &'static str {
        match self {
            Self::Prepare => "Сверяю суммы по сохранённой книге…",
            Self::Save => "Проверяю и сохраняю отчёт Word…",
            Self::View(_) => "Локальный просмотр в отдельном окне браузера",
            Self::Proof(_) => "Перепроверяю видимые числа сводки с книгой…",
            Self::Receipt(action) => action.status(),
        }
    }
}

#[derive(Default)]
pub(super) struct Review {
    expected: Vec<[String; 4]>,
    showing: bool,
    ready: Option<Word>,
    check: Option<proof::Check>,
    receipt: receipt::Review,
    manual: bool,
    invalid: bool,
    #[cfg(test)]
    pub(super) capture: Option<(String, Vec<u8>)>,
}

struct Word {
    data: Vec<u8>,
    lines: [String; 2],
    verified: Binding,
}

// Данные, на которых уже выполнена полная сверка книги перед показом.
// Никаких путей, снимков или дополнительных копий книги.
#[derive(PartialEq)]
struct Binding {
    source: String,
    audit: String,
    rows: usize,
    only_differences: bool,
}

impl Binding {
    fn new(source: &str, audit: &[u8], rows: usize, only_differences: bool) -> Self {
        Self {
            source: source.to_owned(),
            audit: digest(audit),
            rows,
            only_differences,
        }
    }
}

impl Review {
    pub(super) fn cue(&self, step: &Step) -> Option<spoken::Cue> {
        use spoken::Cue;
        if self.invalid {
            return None;
        }
        match step {
            Step::Save => Some(Cue::Word),
            Step::Proof(close) if !close.stopped() => self.check.as_ref().map(|check| {
                if check.confirmed() {
                    Cue::Browser
                } else if check.different != 0 {
                    Cue::Disagree
                } else {
                    Cue::ReadAgain
                }
            }),
            Step::Receipt(action)
                if !matches!(action, receipt::Action::Devices | receipt::Action::Rows) =>
            {
                self.receipt.cue()
            }
            _ => None,
        }
    }
    pub(super) fn current(&self, t: Option<&crate::desktop::Target>) -> bool {
        self.receipt.current(t)
    }
    pub(super) fn new(columns: &[&Column], selected: &[usize]) -> Self {
        let value = |s: &str| {
            if s.is_empty() {
                "—".into()
            } else {
                s.to_owned()
            }
        };
        Self {
            receipt: receipt::Review::new(columns, selected),
            expected: selected
                .iter()
                .filter_map(|id| columns.iter().find(|c| c.index == *id))
                .map(|c| {
                    [
                        c.name.clone(),
                        value(&c.before),
                        c.total.clone(),
                        value(&c.delta),
                    ]
                })
                .collect(),
            ..Default::default()
        }
    }
    pub(super) fn visible(&self) -> bool {
        self.showing && self.ready.is_some()
    }
    pub(super) fn open(&mut self) -> Option<Step> {
        self.showing = true;
        self.receipt.leave();
        self.ready.is_none().then_some(Step::Prepare)
    }
    pub(super) fn can_compare(&self) -> bool {
        self.receipt.available()
    }
    pub(super) fn allow_picture(&mut self, allow: bool) {
        self.receipt.picture = allow && self.receipt.available();
    }
    pub(super) fn has_picture(&self) -> bool {
        self.receipt.picture
    }
    pub(super) fn compare(&mut self) -> Option<Step> {
        if !self.can_compare() {
            return None;
        }
        self.showing = true;
        self.receipt.enter();
        self.ready.is_none().then_some(Step::Prepare)
    }
    pub(super) fn blocked(&self) -> bool {
        self.invalid
            || self.receipt.blocked()
            || !self.manual && self.check.as_ref().is_some_and(|v| !v.confirmed())
    }
    pub(super) fn attachment(
        &self,
        saved_book: &str,
        audit: &[u8],
        rows: usize,
        different: bool,
    ) -> Result<&[u8], String> {
        let word = self.ready.as_ref().ok_or(VERIFY)?;
        if self.blocked()
            || self.visible()
            || word.verified != Binding::new(saved_book, audit, rows, different)
        {
            return Err(VERIFY.into());
        }
        Ok(&word.data)
    }
    #[cfg(test)]
    pub(super) fn reviewed(&self) -> Option<[usize; 4]> {
        self.check
            .as_ref()
            .map(|c| [c.matched, c.unclear, c.different, c.attempts.into()])
    }
    pub(super) fn acknowledge(&mut self, ui: &mut Ui) {
        if self.invalid {
            ui.label(text(
                "Файлы не подтверждены. Выбери исходник заново или повтори сверку.",
                14.,
                AMBER,
            ));
            return;
        }
        self.receipt.acknowledge(ui);
        if let Some(check) = self.check.as_ref().filter(|v| !v.confirmed()) {
            check.show(ui);
            ui.checkbox(
                &mut self.manual,
                text(
                    "Цифры проверены вручную. Можно подготовить письмо.",
                    14.,
                    INK,
                ),
            );
        }
    }
}

fn digest(data: &[u8]) -> String {
    crate::local::sha256_hex(Sha256::digest(data).into())
}

fn prepare(root: &Path, report: &Report, stop: &Halt, global: &Halt) -> Result<Word, String> {
    let saved = if report.statement.has_picture() {
        report.book.read_mail_book(stop, global)?
    } else {
        report.book.read_result(stop, global)?
    };
    let input = serde_json::to_vec(&json!({
        "book":STANDARD.encode(&saved),
        "audit":STANDARD.encode(&report.audit),
        "count":report.rows,
        "different":report.only_differences,
    }))
    .map_err(|_| VERIFY)?;
    let source = digest(&saved);
    drop(saved);
    let output = compute(Engine::Statement, root, input, stop, global)?;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Check {
        source: String,
        audit: String,
        body: String,
        sha256: String,
        rows: Vec<[String; 4]>,
        lines: [String; 2],
    }
    let checked: Check = serde_json::from_slice(&output).map_err(|_| VERIFY)?;
    if checked.source != source
        || checked.audit != digest(&report.audit)
        || checked.rows != report.statement.expected
        || checked
            .lines
            .iter()
            .any(|v| v.trim().is_empty() || !plain(v, 410) || v.chars().any(char::is_control))
        || report.only_differences
            && checked
                .rows
                .iter()
                .any(|v| matches!(v[3].as_str(), "—" | "0,00"))
    {
        return Err(VERIFY.into());
    }
    Ok(Word {
        data: payload(checked.body, checked.sha256, AUDIT_LIMIT)?,
        lines: checked.lines,
        verified: Binding::new(&source, &report.audit, report.rows, report.only_differences),
    })
}

pub(super) fn advance(
    root: &Path,
    report: &mut Report,
    step: Step,
    stop: &Halt,
    global: &Halt,
) -> Result<(), String> {
    stop.check()?;
    global.check()?;
    if !report.statement.showing || report.statement.expected.is_empty() {
        return Err(VERIFY.into());
    }
    let Some(group) = report.book.undo() else {
        if !report.statement.has_picture() || !report.statement.receipt.visible() {
            return Err(VERIFY.into());
        }
        return match step {
            Step::Prepare if report.statement.ready.is_none() => {
                report.statement.ready = Some(prepare(root, report, stop, global)?);
                Ok(())
            }
            Step::Receipt(action) => receipt::run(root, report, action, stop, global),
            _ => Err(VERIFY.into()),
        };
    };
    if group.has_draft() || group.undone() {
        return Err(VERIFY.into());
    }
    match step {
        Step::Receipt(action) => receipt::run(root, report, action, stop, global)?,
        Step::Prepare => {
            if report.statement.ready.is_some() || group.has_statement() {
                return Err(VERIFY.into());
            }
            report.statement.ready = Some(prepare(root, report, stop, global)?);
        }
        Step::Save => {
            let word = report.statement.ready.as_ref().ok_or(VERIFY)?;
            if group.has_statement() {
                return Err(VERIFY.into());
            }
            // Связываем просмотренный результат с теми же байтами книги.
            let current = prepare(root, report, stop, global)?;
            if current.data != word.data || current.lines != word.lines {
                return Err(VERIFY.into());
            }
            report.book.save_statement(&word.data, stop, global)?;
        }
        Step::Proof(close) => {
            // При новой попытке прежнее подтверждение сразу теряет силу.
            report.statement.check = Some(proof::Check::empty(report.statement.expected.len()));
            report.statement.manual = false;
            report.statement.invalid = true;
            let word = report.statement.ready.as_ref().ok_or(VERIFY)?;
            let current = prepare(root, report, stop, global)?;
            if current.data != word.data || current.lines != word.lines {
                return Err(VERIFY.into());
            }
            let data = report.book.read_statement(&word.data, stop, global)?;
            if close.stopped() {
                report.statement.invalid = false;
                return close.check();
            }
            let result = display(root, &data, stop, global, &close, true);
            // Файл мог измениться, пока браузер показывал его снимок.
            report.book.read_statement(&word.data, stop, global)?;
            report.statement.invalid = false;
            close.check()?;
            let (_, proof) = result.map_err(|_| UNCLEAR)?;
            let (rows, attempts) = proof.ok_or(UNCLEAR)?;
            let mut checked = proof::compare(&report.statement.expected, &rows)?;
            checked.attempts = attempts;
            close.check()?;
            report.statement.check = Some(checked);
        }
        Step::View(close) => {
            let word = report.statement.ready.as_ref().ok_or(VIEW)?;
            let verify = || report.book.read_statement(&word.data, stop, global);
            let viewed = (|| {
                let data = verify()?;
                let result = display(root, &data, stop, global, &close, false);
                verify()?;
                Ok::<_, String>(result)
            })();
            if viewed.is_err() {
                report.statement.invalid = true;
                report.statement.check = None;
                report.statement.manual = false;
            }
            let (result, _) = viewed??;
            #[cfg(test)]
            {
                report.statement.capture = result;
            }
            #[cfg(not(test))]
            {
                let _ = result;
            }
        }
    }
    Ok(())
}

pub(super) fn browser_env(cmd: &mut Command) {
    // Без переноса секретов, прокси, путей к внешним модулям и адресов
    // существующих сеансов. Браузер получит новый профиль на время просмотра.
    #[cfg(windows)]
    let names = [
        "TEMP",
        "TMP",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "LOCALAPPDATA",
        "APPDATA",
        "USERPROFILE",
        "SYSTEMDRIVE",
        "ProgramData",
    ];
    #[cfg(not(windows))]
    let names = ["HOME", "TMPDIR", "DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR"];
    for name in names {
        if let Some(value) = std::env::var_os(name) {
            cmd.env(name, value);
        }
    }
}

type Capture = Option<(String, Vec<u8>)>;
type Seen = Option<(Vec<[proof::Cell; 3]>, u8)>;

fn display(
    root: &Path,
    data: &[u8],
    stop: &Halt,
    global: &Halt,
    close: &Halt,
    proof: bool,
) -> Result<(Capture, Seen), String> {
    stop.check()?;
    global.check()?;
    close.check()?;
    // Байты снимка разрешены только тестам на вымышленных данных.
    // В рабочем режиме из браузера передаются либо числа, либо квитанция.
    let capture = cfg!(test) && !proof;
    #[cfg(test)]
    let visible = proof || std::env::var("SHIRO_OFFICE_REPORT").as_deref() == Ok("1");
    #[cfg(not(test))]
    let visible = true;
    let mut wire = serde_json::to_vec(
        &json!({"body":STANDARD.encode(data),"capture":capture,"visible":visible,"proof":proof}),
    )
    .map_err(|_| VIEW)?;
    wire.push(b'\n');
    let mut browser = command(
        if proof {
            Engine::Proof
        } else {
            Engine::Browser
        },
        root,
    )?;
    #[cfg(test)]
    browser
        .env("SHIRO_REPORT_STAGES", "1")
        .stderr(Stdio::inherit());
    let mut child = browser.spawn().map_err(|_| VIEW)?;
    let run = (|| {
        let mut stdin = child.stdin.take().ok_or(VIEW)?;
        let stdout = child.stdout.take().ok_or(VIEW)?;
        let limit = if capture { SIZE } else { 16384 };
        let output = thread::Builder::new()
            .name("shiro-local-report".into())
            .spawn(move || -> std::io::Result<Vec<u8>> {
                let mut bytes = vec![];
                stdout.take(limit + 1).read_to_end(&mut bytes)?;
                Ok(bytes)
            })
            .map_err(|_| VIEW)?;
        // Ровно один пакет. Закрытие stdin отменяет ожидание и закрывает
        // окно через его личный канал, в том числе при завершении клиента.
        if stop.stopped() || global.stopped() || close.stopped() {
            return Err(VIEW.into());
        }
        stdin.write_all(&wire).map_err(|_| VIEW)?;
        let mut signal = Some(stdin);
        let start = Instant::now();
        let mut closing = None;
        let deadline = Duration::from_secs(if capture || proof { 48 } else { 240 });
        loop {
            if stop.stopped() || global.stopped() || close.stopped() || start.elapsed() > deadline {
                signal.take();
                let time = closing.get_or_insert_with(Instant::now);
                if time.elapsed() > Duration::from_secs(12) {
                    return Err(VIEW.into());
                }
            }
            if let Some(result) = child.try_wait().map_err(|_| VIEW)? {
                drop(signal);
                let raw = output.join().map_err(|_| VIEW)?.map_err(|_| VIEW)?;
                stop.check()?;
                global.check()?;
                if close.stopped() {
                    return Ok((None, None));
                }
                if !result.success() || raw.len() as u64 > limit || proof && closing.is_some() {
                    return Err(VIEW.into());
                }
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Opened {
                    sha256: String,
                    version: String,
                    image: Option<String>,
                    visible: bool,
                    cells: Option<Vec<[proof::Cell; 3]>>,
                    attempts: Option<u8>,
                }
                let reply: Opened = serde_json::from_slice(&raw).map_err(|_| VIEW)?;
                if reply.sha256 != digest(data)
                    || !plain(&reply.version, 96)
                    || reply.image.is_some() != capture
                    || reply.cells.is_some() != proof
                    || reply.attempts.is_some() != proof
                    || reply.attempts.is_some_and(|n| !(1..=2).contains(&n))
                    || reply.cells.as_ref().is_some_and(|v| v.len() > 40)
                    || reply.visible != visible
                {
                    return Err(VIEW.into());
                }
                return match reply.image {
                    None => Ok((None, reply.cells.zip(reply.attempts))),
                    Some(encoded) => {
                        let png = STANDARD.decode(encoded).map_err(|_| VIEW)?;
                        if !png.starts_with(b"\x89PNG\r\n\x1a\n") || png.len() > 2 << 20 {
                            return Err(VIEW.into());
                        }
                        Ok((Some((reply.version, png)), None))
                    }
                };
            }
            thread::sleep(Duration::from_millis(25));
        }
    })();
    if run.is_err() {
        let _ = child.kill();
        let _ = child.wait();
    }
    run
}

pub(super) fn panel(
    report: &mut Report,
    ui: &mut Ui,
    feedback: &mut spoken::Spoken,
) -> Option<Step> {
    if report.statement.receipt.visible() {
        return receipt::panel(report, ui, feedback);
    }
    let mut request = None;
    let word = report.statement.ready.as_ref()?;
    let written = report.book.undo()?.has_statement();
    card(PANEL,14).show(ui,|ui|{
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui|{
            ui.label(title("Сверка итогов таблицы",18.,INK));
            badge(ui,if written{"DOCX сохранён"}else{"До сохранения"},MINT,TURQ);
            if key(ui,"К письму и книге",false){report.statement.showing=false;}
        });
        ui.add_space(6.);
        ui.label(text(&word.lines[0],14.,INK));
        ui.label(text(&word.lines[1],13.,MUTE));
        if report.statement.invalid {
            ui.label(text("Не удалось подтвердить файлы. Повтори сверку или выбери исходник заново.",14.,AMBER));
        } else if let Some(check)=&report.statement.check {
            ui.add_space(6.);
            check.show(ui);
        }
        ui.add_space(9.);
        ui.label(title(if report.only_differences{"Только расхождения"}else{"Все выбранные показатели"},15.,MINT));
        ScrollArea::both().auto_shrink([false,true]).id_salt("word-totals")
            .max_height(240.).show(ui,|ui|{
                Grid::new("word-ledger").striped(true).min_col_width(92.).max_col_width(220.).spacing([15.,8.]).show(ui,|ui|{
                    for label in ["Показатель","Было","По строкам","Разница"]{
                        ui.label(title(label,14.,LILAC));
                    }
                    ui.end_row();
                    for values in &report.statement.expected{
                        for (i,s) in values.iter().enumerate(){
                            ui.label(text(s,14.,if i==3 && s!="—" && s!="0,00"{AMBER}else{INK}));
                        }
                        ui.end_row();
                    }
                });
            });
        ui.add_space(6.);
        ui.label(text("В отчёте останутся названия столбцов и итоги. Данные отдельных строк, путь и адреса из письма не включены.",13.,MUTE));
        ui.label(text("Проверь названия столбцов. В них могут быть личные сведения.",13.,AMBER));
        ui.label(text(report.book.path().with_file_name(STATEMENT).display().to_string(),13.,LILAC));
        ui.add_space(6.);
        if written{
            ui.label(text("Edge или Chrome откроет отчёт в отдельном временном профиле без доступа страницы к сети. Просмотр длится до трёх минут.",13.,INK));
            ui.label(text("Только при проверке я прочитаю цифры со снимка этой страницы. Снимок не сохранится. Окно закроется после сверки.",13.,MUTE));
            ui.horizontal_wrapped(|ui|{
                if primary(ui,"Открыть в браузере"){request=Some(Step::View(Halt::default()));}
                if key(ui,"Проверить цифры в браузере",false){request=Some(Step::Proof(Halt::default()));}
            });
        }else if primary(ui,"Сохранить отчёт DOCX"){request=Some(Step::Save);}
        ui.label(text("Чтобы добавить отчёт, вернись к письму и отметь «Приложить отчёт Word к сводке». Отправки нет.",13.,MINT));
    });
    if report.statement.showing {
        request
    } else {
        None
    }
}
