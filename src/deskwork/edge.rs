//! One interactive practice run in a clean, visible Edge instance. One frame,
//! one grant. The child chooses operations and cannot direct the desktop.
//! No window handles, text input, URLs or shell fragments cross this boundary.
use super::local;
use super::sheet::autoplay::{Goal, Preview};
use crate::{desktop::Halt, theme::*};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use egui::{self, *};
use serde::Deserialize;
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
    thread,
    time::{Duration, Instant},
};

const MAX: u32 = 100;
const FRAME: [usize; 2] = [544, 340];
const LIMIT: u64 = 900_001;
const ERROR: &str = "Сеанс прерван. Проверь, что Edge установлен и сборка распакована полностью.";
const STOPPED: &str = "Сеанс остановлен. Следующий шаг не разрешён.";
const TITLE: &str = "Учебная смена в Edge";

#[derive(Deserialize)]
#[serde(tag = "event", rename_all = "lowercase", deny_unknown_fields)]
enum Packet {
    Begin {
        n: u32,
        folder: String,
    },
    Action {
        n: u32,
        kind: String,
        xy: Option<[u32; 2]>,
        preview: String,
    },
    Finish {
        ok: bool,
        steps: u32,
        checked: u32,
        total: u32,
        download: bool,
        download_sha256: Option<String>,
        reviewed: bool,
        corrected: u32,
        injected: bool,
    },
}

struct Screen {
    n: u32,
    label: &'static str,
    xy: Option<[u32; 2]>,
    image: ColorImage,
}
enum Event {
    Begin(String),
    Screen(Screen),
    Finish {
        ok: bool,
        checked: u32,
        corrected: u32,
        download_sha256: Option<String>,
    },
}

pub(super) struct Download {
    pub(super) path: PathBuf,
    pub(super) digest: String,
}

pub(super) enum Next {
    Review(Download, bool),
    Training(Preview),
}

fn valid_folder(name: &str) -> bool {
    name.strip_prefix("office-web-").is_some_and(|s| {
        s.len() == 8
            && s.bytes()
                .all(|x| x.is_ascii_lowercase() || x.is_ascii_digit() || x == b'_')
    })
}

fn result_root() -> Option<PathBuf> {
    #[cfg(windows)]
    let parent = PathBuf::from(std::env::var_os("LOCALAPPDATA")?);
    #[cfg(not(windows))]
    let parent = std::env::temp_dir();
    if !local::directory(&parent) {
        return None;
    }
    Some(parent.join("Shiro").join("OfficePractice"))
}

fn parse(line: &[u8], expected: u32, typo: bool) -> Option<Event> {
    if line.len() as u64 > LIMIT || !line.ends_with(b"\n") {
        return None;
    }
    match serde_json::from_slice(line).ok()? {
        Packet::Begin { n: 0, folder } if expected == 0 && valid_folder(&folder) => {
            Some(Event::Begin(folder))
        }
        Packet::Action {
            n,
            kind,
            xy,
            preview,
        } if n == expected && (1..=MAX).contains(&n) => {
            let label = match (kind.as_str(), xy) {
                ("click", Some([0..=1279, 0..=799])) => "Щелчок",
                ("scroll", Some([0..=1279, 0..=799])) => "Прокрутка",
                ("type", None) => "Ввод текста",
                ("key", None) => "Клавиатура",
                _ => return None,
            };
            let bytes = STANDARD.decode(preview).ok()?;
            let (w, h) = (FRAME[0] as u32, FRAME[1] as u32);
            if bytes.get(0..16)? != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
                || bytes[16..].get(..4)? != w.to_be_bytes()
                || bytes[20..].get(..4)? != h.to_be_bytes()
            {
                return None;
            }
            let mut reader = image::ImageReader::with_format(
                std::io::Cursor::new(bytes),
                image::ImageFormat::Png,
            );
            let mut limits = image::Limits::default();
            limits.max_image_width = Some(w);
            limits.max_image_height = Some(h);
            limits.max_alloc = Some(4 * 1024 * 1024);
            reader.limits(limits);
            let pixels = reader.decode().ok()?.into_rgb8();
            if pixels.dimensions() != (w, h) {
                return None;
            }
            Some(Event::Screen(Screen {
                n,
                label,
                xy,
                image: ColorImage::from_rgb(FRAME, pixels.as_raw()),
            }))
        }
        Packet::Finish {
            ok,
            steps,
            checked,
            total,
            download,
            download_sha256,
            reviewed,
            corrected,
            injected,
        } if expected > 0
            && steps == expected - 1
            && steps <= MAX
            && total == 10
            && checked <= total
            && corrected <= steps
            && download == download_sha256.is_some()
            && download_sha256.as_ref().is_none_or(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            })
            && (!injected || typo)
            && (!ok
                || (steps > 0
                    && checked == total
                    && reviewed
                    && download
                    && (!typo || (injected && corrected == 1)))) =>
        {
            Some(Event::Finish {
                ok,
                checked,
                corrected,
                download_sha256,
            })
        }
        _ => None,
    }
}

fn read_pipe(output: impl Read, events: SyncSender<Option<Event>>, typo: bool, ctx: Context) {
    let mut reader = BufReader::new(output);
    for expected in 0..=MAX + 1 {
        let mut line = Vec::new();
        let len = reader
            .by_ref()
            .take(LIMIT + 1)
            .read_until(b'\n', &mut line)
            .unwrap_or(0);
        let event = if len > 0 {
            parse(&line, expected, typo)
        } else {
            None
        };
        let done = matches!(event, None | Some(Event::Finish { .. }));
        if events.send(event).is_err() {
            break;
        }
        ctx.request_repaint();
        if done {
            break;
        }
    }
}

pub(super) fn python(root: &Path) -> Option<PathBuf> {
    if !root.join("integrations/office/desktop.py").is_file() {
        return None;
    }
    let packed = root.join("runtime/python.exe");
    if packed.is_file() {
        return Some(packed);
    }
    #[cfg(debug_assertions)]
    {
        let dev = root.join(if cfg!(windows) {
            ".venv/Scripts/python.exe"
        } else {
            ".venv/bin/python"
        });
        if dev.is_file() {
            return Some(dev);
        }
    }
    None
}

struct Job {
    child: std::process::Child,
    events: Receiver<Option<Event>>,
    halt: Halt,
    since: Instant,
    ending: Option<Instant>,
    response: Option<(bool, u32, u32)>,
    grant: Option<u32>,
    stopped: bool,
    failed: bool,
}
impl Job {
    fn start(
        root: &Path,
        seed: u32,
        typo: bool,
        record: bool,
        rapid: bool,
        halt: Halt,
        ctx: Context,
    ) -> Option<Self> {
        if seed > i32::MAX as u32 || halt.stopped() {
            return None;
        }
        let mut cmd = Command::new(python(root)?);
        cmd.current_dir(root)
            .args([
                "-X",
                "utf8",
                "-B",
                "-u",
                "-m",
                "integrations.office.desktop",
                "--seed",
            ])
            .arg(seed.to_string())
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .env_remove("RUNPOD_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if typo {
            cmd.arg("--typo");
        }
        if record {
            cmd.arg("--record");
        }
        if rapid {
            cmd.arg("--rapid");
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn().ok()?;
        let output = child.stdout.take()?;
        let (tx, events) = mpsc::sync_channel(1);
        if thread::Builder::new()
            .name("shiro-edge".into())
            .spawn(move || read_pipe(output, tx, typo, ctx))
            .is_err()
        {
            child.stdin.take();
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        Some(Self {
            child,
            events,
            halt,
            since: Instant::now(),
            ending: None,
            response: None,
            grant: None,
            stopped: false,
            failed: false,
        })
    }

    fn close(&mut self) {
        self.grant = None;
        self.ending.get_or_insert_with(Instant::now);
        self.child.stdin.take();
    }

    fn stop(&mut self) {
        self.stopped = true;
        self.close();
    }
    fn fail(&mut self) {
        self.failed = true;
        self.close();
    }
    fn release(&mut self) {
        if self.halt.stopped() {
            self.stop();
            return;
        }
        if let Some(n) = self.grant.take() {
            if !self
                .child
                .stdin
                .as_mut()
                .is_some_and(|pipe| writeln!(pipe, "ok {n}").is_ok())
            {
                self.fail()
            }
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.close();
        // The only owner of an outstanding job is the application itself.
        // On shutdown stdin must be closed even if the final frame is pending.
        let _ = self.child.try_wait();
    }
}

pub(super) struct Practice {
    root: PathBuf,
    halt: Halt,
    job: Option<Job>,
    seed: u32,
    typo: bool,
    record: bool,
    rapid: bool,
    guided: bool,
    automatic: bool,
    target: Goal,
    once: Option<Goal>,
    continue_once: bool,
    pub(super) expanded: bool,
    folder: Option<PathBuf>,
    digest: Option<String>,
    steps: u32,
    label: &'static str,
    status: String,
    done: bool,
    xy: Option<[u32; 2]>,
    frame: Option<TextureHandle>,
}
impl Default for Practice {
    fn default() -> Self {
        Self {
            root: PathBuf::new(),
            halt: Halt::default(),
            job: None,
            seed: 576983278,
            typo: true,
            record: false,
            rapid: false,
            guided: false,
            automatic: false,
            target: Goal::default(),
            once: None,
            continue_once: false,
            expanded: false,
            folder: None,
            digest: None,
            steps: 0,
            label: "",
            status: String::new(),
            done: false,
            xy: None,
            frame: None,
        }
    }
}
impl Practice {
    #[cfg(test)]
    pub(super) fn lab_observation(&self) -> (u32, &str, Option<Download>) {
        (self.steps, &self.status, self.download())
    }
    #[cfg(test)]
    pub(super) fn lab_seed(&mut self, seed: u32) {
        assert!(!self.active() && !self.expanded && self.folder.is_none());
        self.seed = seed;
    }
    pub(super) fn seed(&self) -> u32 {
        self.seed
    }
    pub(super) fn start_plan(&mut self, ctx: &Context, plan: super::plan::Plan) {
        if self.active() || self.halt.stopped() || !self.available() {
            return;
        }
        self.expanded = true;
        self.seed = plan.seed;
        self.typo = true;
        self.rapid = true;
        self.record = false;
        #[cfg(test)]
        if std::env::var("SHIRO_OFFICE_PLAN").as_deref() == Ok("1") {
            self.record = true;
        }
        self.automatic = true;
        self.guided = false;
        self.target = Goal::from_plan(plan);
        self.begin(ctx);
        // Задача выдаётся ровно один раз и не попадает в настройки следующей.
        self.target = Goal::default();
    }
    pub(super) fn selected_goal(&self) -> Option<Goal> {
        (self.automatic && !self.guided).then_some(self.target)
    }
    pub(super) fn attach(&mut self, root: &Path, halt: &Halt) {
        if self.job.is_none() {
            if self.root != root {
                self.root = root.to_path_buf();
            }
            self.halt = halt.clone();
        }
    }
    pub(super) fn available(&self) -> bool {
        self.root.is_absolute() && python(&self.root).is_some()
    }
    pub(super) fn active(&self) -> bool {
        self.job.is_some()
    }
    pub(super) fn stop(&mut self) {
        self.continue_once = false;
        self.once = None;
        self.guided = false;
        self.automatic = false;
        if let Some(j) = self.job.as_mut() {
            j.stop();
            self.status = "Останавливаю учебный браузер…".into();
        }
    }
    fn begin(&mut self, ctx: &Context) {
        if self.active() {
            return;
        }
        self.done = false;
        self.digest = None;
        self.frame = None;
        self.xy = None;
        self.folder = None;
        self.steps = 0;
        self.label = "Запуск";
        self.job = Job::start(
            &self.root,
            self.seed,
            self.typo,
            self.record,
            self.rapid,
            self.halt.clone(),
            ctx.clone(),
        );
        self.once = self.selected_goal().filter(|_| self.active());
        self.continue_once = self.active() && (self.guided || self.once.is_some());
        self.guided = false;
        self.automatic = false;
        self.status = if self.active() {
            "Открываю отдельное окно Edge…"
        } else {
            ERROR
        }
        .into();
        ctx.request_repaint();
    }
    pub(super) fn poll(&mut self, ctx: &Context) {
        let Some(j) = self.job.as_mut() else { return };
        ctx.request_repaint_after(Duration::from_millis(24));
        if j.halt.stopped() {
            j.stop()
        }
        if j.since.elapsed() > Duration::from_secs(330) {
            j.fail()
        }
        if j.ending.is_none() {
            j.release();
            match j.events.try_recv() {
                Ok(Some(Event::Begin(folder))) => {
                    let path = result_root().map(|p| p.join(folder));
                    if path.as_deref().is_some_and(local::directory) {
                        self.folder = path;
                        j.grant = Some(0);
                        self.status = "Проверяю учебные письма и вложения…".into();
                    } else {
                        j.fail()
                    }
                }
                Ok(Some(Event::Screen(screen))) => {
                    self.steps = screen.n;
                    self.label = screen.label;
                    self.xy = screen.xy;
                    if let Some(texture) = self.frame.as_mut() {
                        texture.set(screen.image, TextureOptions::LINEAR);
                    } else {
                        self.frame = Some(ctx.load_texture(
                            "edge-practice",
                            screen.image,
                            TextureOptions::LINEAR,
                        ));
                    }
                    // Render the proposal before granting it on the next UI tick.
                    self.status = "F9 останавливает сеанс и закрывает учебное окно.".into();
                    j.grant = Some(screen.n);
                }
                Ok(Some(Event::Finish {
                    ok,
                    checked,
                    corrected,
                    download_sha256,
                })) => {
                    self.digest = download_sha256;
                    j.response = Some((ok, checked, corrected));
                    j.close();
                    self.status = "Проверяю сохранённые файлы…".into();
                }
                Err(TryRecvError::Empty) => {}
                _ => j.fail(),
            }
        }
        if let Some(t) = j.ending {
            if t.elapsed() > Duration::from_secs(22) {
                let _ = j.child.kill();
                j.failed = true;
            }
            let status = match j.child.try_wait() {
                Ok(None) => return,
                Ok(Some(code)) => code.success(),
                _ => false,
            };
            self.status = if j.stopped {
                STOPPED.into()
            } else if !j.failed {
                match j.response {
                    Some((ok, checked, corrected)) if ok && status => {
                        self.done = true;
                        let r = if corrected == 1 {
                            " Опечатка исправлена."
                        } else {
                            ""
                        };
                        format!(
                            "Все {checked} проверок пройдены.{r} Черновик сохранён без отправки."
                        )
                    }
                    Some((false, checked, _)) => {
                        format!("Пройдено {checked} из 10 проверок. Сеанс не завершён.")
                    }
                    _ => ERROR.into(),
                }
            } else {
                ERROR.into()
            };
            self.job = None;
        }
    }

    pub(super) fn welcome(&mut self, ui: &mut Ui, free: bool, outline: &mut bool) {
        if !self.available() {
            return;
        }
        card(PANEL, 14).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                badge(ui, "Edge", LILAC, PLUM);
                ui.label(title("Смена в браузере", 16., INK));
                if ui
                    .add_enabled_ui(free, |ui| key(ui, "Посмотреть задание", false))
                    .inner
                {
                    self.expanded = true;
                }
                if ui
                    .add_enabled_ui(free, |ui| key(ui, "Задать словами", false))
                    .inner
                {
                    *outline = true;
                }
            });
            ui.label(text(
                "По кадрам окна найти письмо, проверить таблицу и подготовить ответ с вложениями.",
                13.,
                MUTE,
            ));
        });
        ui.add_space(4.);
    }

    fn download(&self) -> Option<Download> {
        if self.active() || !self.done {
            return None;
        }
        let folder = self.folder.as_ref()?;
        if folder.parent()? != result_root()? || !valid_folder(folder.file_name()?.to_str()?) {
            return None;
        }
        Some(Download {
            path: folder.join("Загруженный черновик.eml"),
            digest: self.digest.clone()?,
        })
    }

    fn follow_up(&mut self, can_read: bool) -> Option<(Download, Option<Goal>)> {
        if self.active() || !std::mem::take(&mut self.continue_once) {
            return None;
        }
        let once = self.once.take();
        if !self.expanded || !can_read || self.halt.stopped() {
            return None;
        }
        let receipt = self.download()?;
        self.expanded = false;
        self.frame = None;
        Some((receipt, once))
    }

    pub(super) fn ui(&mut self, ui: &mut Ui, ready: bool, can_read: bool) -> Option<Next> {
        if let Some((receipt, target)) = self.follow_up(can_read) {
            return Some(if let Some(goal) = target {
                Next::Training(Preview::start(
                    ui.ctx(),
                    self.root.clone(),
                    receipt,
                    goal,
                    self.halt.clone(),
                ))
            } else {
                Next::Review(receipt, true)
            });
        }
        let active = self.active();
        let mut next = None;
        ScrollArea::vertical().id_salt("work-edge-details").auto_shrink([false,false]).show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                ui.label(title(TITLE,19.,INK));
                if !active && key(ui,"К заданиям",false){
                    self.frame=None;
                    self.expanded=false;
                    self.stop();
                }
            });
            ui.add_space(4.);
            card(PANEL,14).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.label(text("Ши́ро откроет отдельное окно Edge с вымышленной почтой. По изображению найдёт вложения, составит таблицу, сводку и черновик ответа.",14.,INK));
                ui.label(text("Аккаунт не нужен. Отправки писем нет. Папка сеанса останется на этом компьютере.",13.,MUTE));
                if !active{
                    ui.add_space(5.);
                    ui.horizontal_wrapped(|ui|{
                        ui.label(text("Задание",13.,MUTE));
                        ui.add(DragValue::new(&mut self.seed).range(0..=i32::MAX as u32));
                        ui.checkbox(&mut self.typo,text("Проверить опечатку",13.,MUTE))
                            .on_hover_text("Изменить одну цифру в учебной сумме. Ши́ро должна заметить ошибку.");
                        ui.checkbox(&mut self.record,text("Сохранить кадры",13.,MUTE))
                            .on_hover_text("Только учебное окно и действия, до 100 шагов");
                        ui.checkbox(&mut self.rapid,text("Быстрый темп",13.,MUTE))
                            .on_hover_text("Сократить паузу между шагами до 50 мс. Подтверждение каждого действия клиентом и остановка по F9 сохранятся.");
                    });
                    if ui.checkbox(&mut self.guided,text("После загрузки открыть сводку и проверить заказы, объём и сумму по снимку",13.,MUTE))
                        .on_hover_text("Только для следующего учебного письма. Новую книгу и ответ сохраняешь ты.").changed(){
                        self.automatic=false;
                    }
                    if can_read && self.root.join("models/office_decide.npz").is_file() && self.root.join("integrations/office/decide.py").is_file(){
                        if ui.checkbox(&mut self.automatic,text("Разрешить Ши́ро самостоятельно сохранить учебные результаты",14.,LILAC)).changed(){
                            self.guided=false;
                        }
                        if self.automatic{
                            self.target.controls(ui);
                        }
                    }else{self.automatic=false;}
                }
                ui.horizontal_wrapped(|ui|{
                    if !active{
                        if ui.add_enabled_ui(ready,|ui|primary(ui, if self.folder.is_none(){"Запустить в Edge"}else{"Начать заново"})).inner{
                            self.begin(ui.ctx());
                        }
                        if let Some(path)=&self.folder{
                            if key(ui,"Папка сеанса",false) {
                                if let Err(e)=local::folder(path){self.status=e;}
                            }
                        }
                        if let Some(receipt)=self.download(){
                            if ui.add_enabled_ui(can_read,|ui|key(ui,"Сверить вложение",false)).inner{
                                self.stop();
                                next=Some(Next::Review(receipt,false));
                                self.frame=None;
                                self.expanded=false;
                            }
                        }
                    }else{
                        if key(ui,"Остановить    F9",false){self.stop();}
                        ui.label(text("При сворачивании Ши́ро останавливается.",12.,MUTE));
                    }
                });
            });
            if !self.status.is_empty(){
                ui.add_space(6.);
                card(BAR,11).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui|{
                        if self.steps>0{badge(ui,&format!("Шаг {}",self.steps),MINT,TURQ);}
                        if self.active() {ui.label(title(self.label,14.,INK));}
                        else if self.done {ui.label(title("Готово",14.,MINT));}
                    });
                    ui.label(text(&self.status,13.,if active || self.done{INK}else{AMBER}));
                    if let Some(t)=self.frame.as_ref(){
                        let w=ui.available_width().min(640.);
                        let size=vec2(w,w*340./544.);
                        let response=ui.add(egui::Image::new((t.id(),size)));
                        if let Some([x,y])=self.xy{
                            let p=response.rect.min+vec2((x as f32+0.5)*size.x/1280.,(y as f32+0.5)*size.y/800.);
                            let pen=ui.painter().with_clip_rect(response.rect);
                            pen.circle_stroke(p,8.,Stroke::new(4_f32,Color32::WHITE));
                            pen.circle_stroke(p,8.,Stroke::new(2_f32,rgb(206,59,26)));
                            pen.circle_filled(p,2.,rgb(206,59,26));
                        }
                        ui.label(text("Последний кадр перед действием. Кружок показывает точку нажатия или прокрутки.",12.,MUTE));
                    }
                });
            }
        });
        next
    }
}

#[cfg(test)]
#[path = "../../tests/deskwork/edge.rs"]
mod tests;
