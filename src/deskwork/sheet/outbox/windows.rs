//! Независимое чтение окон по отдельному действию пользователя.
use super::*;
use crate::file_copy::sheet::folder::scratch::Scratch;
use statement::proof::{compare, Cell, Check};

const READ: &str =
    "Окна не удалось проверить. Убедись, что LibreOffice открывается, и попробуй снова.";
const STALE: &str = "Письмо изменилось. Открой черновик заново, чтобы повторить сверку.";
const MAX: usize = 5;
const BUTTON: &str = "Сравнить в LibreOffice";

#[cfg(windows)]
fn installed() -> bool {
    use ::windows::Win32::UI::Shell::{SHGetFolderPathW, CSIDL_PROGRAM_FILES};
    let mut buf = [0u16; 260];
    if unsafe { SHGetFolderPathW(None, CSIDL_PROGRAM_FILES as i32, None, 0, &mut buf) }.is_err() {
        return false;
    }
    let Some(end) = buf.iter().position(|v| *v == 0) else {
        return false;
    };
    let Ok(path) = String::from_utf16(&buf[..end]) else {
        return false;
    };
    let base = PathBuf::from(path).join("LibreOffice").join("program");
    crate::local::directory(&base)
        && ["soffice.exe", "soffice.bin", "mergedlo.dll"]
            .iter()
            .all(|file| {
                std::fs::symlink_metadata(base.join(file))
                    .is_ok_and(|m| m.is_file() && crate::local::ordinary(&m))
            })
}
#[cfg(not(windows))]
fn installed() -> bool {
    false
}

fn available(root: &Path) -> bool {
    #[cfg(all(test, windows))]
    let enabled = std::env::var("SHIRO_TEST_APPS").as_deref() == Ok("1")
        && std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true");
    #[cfg(not(all(test, windows)))]
    let enabled = false;
    (enabled || installed())
        && [
            "integrations/office/pair_check.py",
            "models/office_pair_digits.npz",
            "models/window_numbers.onnx",
        ]
        .iter()
        .all(|file| root.join(file).is_file())
}

pub(in crate::deskwork::sheet) fn command(cmd: &mut Command, scratch: PathBuf) -> &'static str {
    cmd.env("SHIRO_PAIR_TEMP", &scratch);
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
        cmd.env(key, "1");
    }
    #[cfg(all(test, windows))]
    if std::env::var("SHIRO_TEST_APPS").as_deref() == Ok("1")
        && std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true")
    {
        for key in [
            "GITHUB_ACTIONS",
            "RUNNER_TEMP",
            "CALC_PROGRAM",
            "RUNNER_OS",
            "SHIRO_PAIR_TRANSFER",
        ] {
            if let Some(value) = std::env::var_os(key) {
                cmd.env(key, value);
            }
        }
        return "bench.office_native_client";
    }
    "integrations.office.pair_check"
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    summary: String,
    report: String,
    calc: Vec<[Cell; 3]>,
    writer: Vec<[Cell; 3]>,
}

struct Seen {
    calc: Check,
    writer: Check,
}

impl Seen {
    fn confirmed(&self) -> bool {
        self.calc.confirmed() && self.writer.confirmed()
    }
    fn read(result: &[u8], checked: &Checked) -> Result<Self, String> {
        let result: Response = serde_json::from_slice(result).map_err(|_| READ)?;
        if result.summary != checked.summary
            || result.report != checked.report
            || result.writer.len() > 40
            || result.calc.len() > 40
        {
            return Err(READ.into());
        }
        Ok(Self {
            calc: compare(&checked.rows, &result.calc).map_err(|_| READ)?,
            writer: compare(&checked.rows, &result.writer).map_err(|_| READ)?,
        })
    }
}

pub(super) struct Review {
    offered: bool,
    long: bool,
    result: Option<Result<Seen, String>>,
}
impl Review {
    pub(super) fn new(root: &Path, rows: usize) -> Self {
        Self {
            offered: available(root),
            long: rows > MAX,
            result: None,
        }
    }
    pub(super) fn panel(&self, ui: &mut Ui) -> bool {
        if !self.offered {
            return false;
        }
        if self.long {
            ui.label(text(
                "В окнах LibreOffice я сверяю до пяти показателей за раз. Здесь больше строк.",
                13.,
                MUTE,
            ));
            return false;
        }
        let mut clicked = false;
        card(ROW,12).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            if let Some(result)=&self.result{
                match result{
                    Ok(seen)=>{
                        if seen.confirmed(){
                            ui.label(title("Суммы совпали в обоих окнах",15.,MINT));
                        }else{
                            ui.label(title("Нужна ручная сверка",15.,AMBER));
                        }
                        for (name,check) in [("Calc",&seen.calc),("Writer",&seen.writer)] {
                            let info=format!("{name}    ·    Совпало {} из {}    ·    Не прочитано {}    ·    Расхождений {}",check.matched,check.total,check.unclear,check.different);
                            ui.label(text(info,13.,INK));
                            if let Some(line)=check.first.as_ref(){ui.label(text(line,13.,AMBER));}
                        }
                        ui.label(text("Сверены числа и прочерки на момент просмотра. Названия проверь отдельно.",13.,MUTE));
                    }
                    Err(why)=>{ui.label(text(why,14.,AMBER));}
                }
            }
            ui.label(text("Открою временные копии вложений в Calc и Writer. Прочитаю цифры с экрана и закрою оба окна.",13.,MUTE));
            clicked = key(ui,BUTTON,false);
        });
        ui.add_space(6.);
        clicked
    }
}

impl View {
    fn current(
        &self,
        receipt: Option<&Undo>,
        stop: &Halt,
        global: &Halt,
    ) -> Result<Vec<u8>, String> {
        stop.check()?;
        global.check()?;
        let raw = match (self.source.as_ref(), receipt) {
            (Some(source), None) if source.kind() == "eml" => source.read(stop)?,
            (None, Some(group)) => group.read_pair(stop, global)?,
            _ => return Err(STALE.into()),
        };
        if digest(&raw) != self.raw_hash {
            return Err(STALE.into());
        }
        Ok(raw)
    }

    pub(in crate::deskwork::sheet) fn verify_windows(
        &mut self,
        root: &Path,
        receipt: Option<&Undo>,
        stop: &Halt,
        global: &Halt,
    ) -> Result<(), String> {
        self.windows.result = None;
        if !self.windows.offered || self.windows.long || !available(root) {
            return Err(READ.into());
        }
        let initial = self.current(receipt, stop, global)?;
        let (_, audit, word) = Letter::pair(&initial).map_err(|_| STALE)?;
        if digest(&audit) != self.checked.summary || digest(&word) != self.checked.report {
            return Err(STALE.into());
        }
        let input = serde_json::to_vec(
            &json!({"summary":STANDARD.encode(&audit),"report":STANDARD.encode(&word)}),
        )
        .map_err(|_| READ)?;
        let result = (|| {
            let scratch = Scratch::create()?;
            let bytes = compute(
                Engine::PairWindows(scratch.path().to_owned()),
                root,
                input,
                stop,
                global,
            );
            scratch.remove()?;
            Seen::read(&bytes.map_err(|_| READ)?, &self.checked)
        })();
        if self.current(receipt, stop, global)? != initial {
            return Err(STALE.into());
        }
        self.windows.result = Some(result);
        Ok(())
    }
    pub(in crate::deskwork::sheet) fn notification(&self) -> Option<spoken::Cue> {
        use spoken::Cue;
        self.windows.result.as_ref().map(|r| match r {
            Ok(seen) if seen.confirmed() => Cue::Browser,
            Ok(seen) if seen.calc.different + seen.writer.different > 0 => Cue::Disagree,
            _ => Cue::ReadAgain,
        })
    }
    #[cfg(test)]
    pub(in crate::deskwork::sheet) fn app_result(&self) -> Option<[[usize; 3]; 2]> {
        let pair = self.windows.result.as_ref()?.as_ref().ok()?;
        Some([&pair.calc, &pair.writer].map(|v| [v.matched, v.unclear, v.different]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked() -> Checked {
        Checked {
            summary: "book".into(),
            report: "docx".into(),
            count: 5,
            different: false,
            rows: vec![
                ["Печать", "3,00", "2,99", "−0,01"].map(str::to_owned),
                ["Тара", "—", "0,00", "—"].map(str::to_owned),
            ],
        }
    }

    fn line(n: i64) -> serde_json::Value {
        json!({"kind":"amount","cents":n})
    }
    fn blank() -> serde_json::Value {
        json!({"kind":"blank"})
    }
    fn reply() -> serde_json::Value {
        let numbers = json!([
            [line(300), line(299), line(-1)],
            [blank(), line(0), blank()]
        ]);
        json!({"summary":"book","report":"docx","calc":numbers,"writer":numbers})
    }
    fn see(record: serde_json::Value, checked: &Checked) -> Result<Seen, String> {
        Seen::read(&serde_json::to_vec(&record).unwrap(), checked)
    }

    #[test]
    fn sheet_pair_identity_bounds_and_cross_read_fail_closed() {
        let expected = checked();
        let valid = see(reply(), &expected).unwrap();
        assert!(valid.confirmed() && valid.writer.matched == 6 && valid.calc.matched == 6);
        for field in ["summary", "report", "other"] {
            let mut wire = reply();
            wire[field] = json!("changed");
            assert!(see(wire, &expected).is_err());
        }
        let mut wrong = reply();
        wrong["writer"][0][2] = line(1);
        wrong["calc"][1][0] = line(0);
        let seen = see(wrong, &expected).unwrap();
        assert!(!seen.confirmed() && seen.writer.different == 1 && seen.calc.different == 1);
        assert!(seen.writer.first.unwrap().contains("−0,01"));
        let mut clipped = reply();
        clipped["writer"] = json!([]);
        clipped["calc"][0][1] = json!({"kind":"uncertain"});
        let unclear = see(clipped, &expected).unwrap();
        assert!(!unclear.confirmed() && unclear.calc.unclear == 1 && unclear.writer.unclear == 6);
        let mut bad = reply();
        bad["writer"][0][2] = line(i64::MAX);
        assert!(see(bad, &expected).is_err());
        let mut stale = checked();
        stale.rows[0][3] = "0,01".into();
        assert!(see(reply(), &stale).is_err());
    }

    #[test]
    fn sheet_pair_external_read_requires_local_permission_and_stops_before_spawn() {
        let mut v = View {
            checked: checked(),
            note: Letter::default(),
            source: None,
            raw_hash: String::new(),
            windows: Review {
                offered: false,
                long: false,
                result: Some(Ok(see(reply(), &checked()).unwrap())),
            },
        };
        let halt = Halt::default();
        assert_eq!(v.notification(), Some(spoken::Cue::Browser));
        assert!(v.verify_windows(Path::new(""), None, &halt, &halt).is_err());
        assert_eq!(v.notification(), None);
        assert!(v.current(None, &halt, &halt).is_err());
        assert!(Review::new(Path::new(""), MAX + 1).long);
        v.windows.offered = true;
        let stopped = Halt::default();
        stopped.stop();
        assert!(v.current(None, &stopped, &halt).is_err());
        assert!(v.current(None, &halt, &stopped).is_err());
    }
}
