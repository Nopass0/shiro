//! Один непрерывный диалог с контроллером. Координаты даёт только OCR.
//! Путь, объект Sheet и разрешения до процесса принятия решений не доходят.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader},
    process::Child,
};

pub(in crate::deskwork::sheet) const ACTIONS: [&str; 9] = [
    "Готово",
    "Открыть сводку",
    "Вернуться к выбору",
    "Заказов",
    "Объём",
    "Сумма, ₽",
    "Сохранить новый XLSX",
    "Подготовить письмо",
    "Сохранить черновик EML",
];

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(in crate::deskwork::sheet) struct Answer {
    pub(super) frame: String,
    pub(in crate::deskwork::sheet) action: usize,
    pub(in crate::deskwork::sheet) page: String,
    pub(in crate::deskwork::sheet) selected: u8,
    pub(super) score: f32,
    pub(in crate::deskwork::sheet) point: Option<[u32; 2]>,
    pub(in crate::deskwork::sheet) read: bool,
    pub(in crate::deskwork::sheet) vision_ms: f32,
    pub(super) predict_us: f32,
}

pub(in crate::deskwork::sheet) struct Policy {
    child: Child,
    tx: SyncSender<Vec<u8>>,
    rx: Receiver<Vec<u8>>,
}
impl Drop for Policy {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Policy {
    pub(in crate::deskwork::sheet) fn start(root: &Path) -> Result<Self, String> {
        let child = command(Engine::Decision, root)?
            .spawn()
            .map_err(|_| UNAVAILABLE)?;
        let (tx, requests) = mpsc::sync_channel::<Vec<u8>>(1);
        let (answers, rx) = mpsc::sync_channel(1);
        let mut policy = Self { child, tx, rx };
        let mut input = policy.child.stdin.take().ok_or(UNAVAILABLE)?;
        let mut output = BufReader::new(policy.child.stdout.take().ok_or(UNAVAILABLE)?);
        thread::Builder::new()
            .name("shiro-office-pipe".into())
            .spawn(move || {
                for line in requests {
                    if input.write_all(&line).is_err() || input.flush().is_err() {
                        break;
                    }
                    let mut response = vec![];
                    let mut limited = (&mut output).take(2048);
                    if limited.read_until(b'\n', &mut response).is_err()
                        || !response.ends_with(b"\n")
                        || answers.send(response).is_err()
                    {
                        break;
                    }
                }
            })
            .map_err(|_| UNAVAILABLE)?;
        Ok(policy)
    }

    pub(in crate::deskwork::sheet) fn decide(
        &self,
        png: &[u8],
        goal: (u8, bool, bool),
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Answer, String> {
        self.ask(png, goal, false, check)
    }

    pub(super) fn retry_check(
        &self,
        png: &[u8],
        goal: (u8, bool, bool),
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Answer, String> {
        self.ask(png, goal, true, check)
    }
    fn ask(
        &self,
        png: &[u8],
        goal: (u8, bool, bool),
        retry: bool,
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Answer, String> {
        check()?;
        if png.len() > 1_000_000 {
            return Err(BLOCKED.into());
        }
        let mut packet = json!({"png":STANDARD.encode(png),"goal":goal});
        if retry {
            packet["retry_check"] = json!(true);
        }
        let mut line = serde_json::to_vec(&packet).map_err(|_| INVALID)?;
        line.push(b'\n');
        self.tx.try_send(line).map_err(|_| UNAVAILABLE)?;
        let response = receive(&self.rx, check)?;
        let answer: Answer = serde_json::from_slice(&response).map_err(|_| BLOCKED)?;
        if answer.action >= ACTIONS.len()
            || answer.frame != crate::local::sha256_hex(Sha256::digest(png).into())
            || !(0.95..=1.).contains(&answer.score)
            || !(0.0..=20_000.).contains(&answer.vision_ms)
            || !(0.0..=20_000_000.).contains(&answer.predict_us)
        {
            return Err(BLOCKED.into());
        }
        Ok(answer)
    }
}
