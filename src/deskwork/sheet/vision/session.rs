//! Один процесс OCR на открытую таблицу. Между запросами остаются веса,
//! но не кэш результатов. По достижении лимита процесс закрывается.
use super::*;
use std::{
    io::{BufRead, BufReader},
    process::{Child, ChildStdin, ChildStdout},
    sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender},
};

const TOTAL: Duration = Duration::from_secs(25);
const IDLE: Duration = Duration::from_secs(18);
const MAX_REQUESTS: usize = 32;
const MAX_REPLY: usize = 16384;
const PREFIX: usize = 65;

#[derive(Clone)]
pub(super) struct Reader {
    jobs: Option<SyncSender<Job>>,
}

struct Job {
    data: Vec<u8>,
    stop: Halt,
    global: Halt,
    reply: SyncSender<Result<Vec<u8>, String>>,
}

impl Reader {
    pub(super) fn new(root: &Path) -> Self {
        let (tx, rx) = mpsc::sync_channel(1);
        let root = root.to_owned();
        let start = thread::Builder::new()
            .name("shiro-ocr".into())
            .spawn(move || serve(&root, rx, IDLE));
        Self {
            jobs: start.ok().map(|_| tx),
        }
    }
    pub(super) fn read(
        &self,
        data: Vec<u8>,
        stop: &Halt,
        global: &Halt,
    ) -> Result<Vec<u8>, String> {
        stop.check()?;
        global.check()?;
        if data.is_empty() || data.len() >= 12 * 1024 * 1024 || data.contains(&b'\n') {
            return Err(UNAVAILABLE.into());
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.jobs
            .as_ref()
            .ok_or(UNAVAILABLE)?
            .try_send(Job {
                data,
                stop: stop.clone(),
                global: global.clone(),
                reply: tx,
            })
            .map_err(|_| UNAVAILABLE)?;
        let result = rx
            .recv_timeout(TOTAL + Duration::from_secs(1))
            .map_err(|_| UNAVAILABLE)??;
        stop.check()?;
        global.check()?;
        Ok(result)
    }
}

struct Service {
    child: Child,
    channel: Option<(ChildStdin, BufReader<ChildStdout>)>,
    count: usize,
}

impl Service {
    fn open(root: &Path) -> Result<Self, String> {
        let child = command(Engine::Choices, root)?
            .arg("--session")
            .spawn()
            .map_err(|_| UNAVAILABLE)?;
        let mut session = Self {
            child,
            channel: None,
            count: 0,
        };
        session.channel = Some((
            session.child.stdin.take().ok_or(UNAVAILABLE)?,
            BufReader::new(session.child.stdout.take().ok_or(UNAVAILABLE)?),
        ));
        Ok(session)
    }
    fn run(&mut self, data: Vec<u8>, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
        stop.check()?;
        global.check()?;
        let started = Instant::now();
        let (mut stdin, mut stdout) = self.channel.take().ok_or(UNAVAILABLE)?;
        let task = thread::Builder::new()
            .name("shiro-ocr-pipe".into())
            .spawn(move || {
                let expected = crate::local::sha256_hex(Sha256::digest(&data).into());
                stdin.write_all(&data).ok()?;
                stdin.write_all(b"\n").ok()?;
                stdin.flush().ok()?;
                drop(data);
                let mut response = Vec::new();
                (&mut stdout)
                    .take((PREFIX + MAX_REPLY + 2) as u64)
                    .read_until(b'\n', &mut response)
                    .ok()?;
                let body = decode(&response, &expected)?;
                Some((stdin, stdout, body))
            })
            .map_err(|_| UNAVAILABLE)?;
        while !task.is_finished() {
            stop.check()?;
            global.check()?;
            if started.elapsed() >= TOTAL {
                return Err(UNAVAILABLE.into());
            }
            thread::sleep(Duration::from_millis(4));
        }
        let (stdin, stdout, reply) = task.join().ok().flatten().ok_or(UNAVAILABLE)?;
        // Невалидная строка завершает сеанс Python. Не оставляем
        // следующему запросу пустой или уже закрытый канал.
        let packet =
            serde_json::from_slice::<serde_json::Value>(&reply).map_err(|_| UNAVAILABLE)?;
        let reason = packet["reason"].as_str().ok_or(UNAVAILABLE)?;
        if reason == "invalid" || !packet["hits"].is_array() {
            return Err(UNAVAILABLE.into());
        }
        self.channel = Some((stdin, stdout));
        self.count += 1;
        stop.check()?;
        global.check()?;
        Ok(reply)
    }
}

fn decode(line: &[u8], expected: &str) -> Option<Vec<u8>> {
    let content = line.strip_suffix(b"\n")?;
    let reply = content
        .strip_prefix(expected.as_bytes())?
        .strip_prefix(b" ")?;
    if reply.is_empty()
        || reply.len() > MAX_REPLY
        || reply.contains(&b'\n')
        || reply.contains(&b'\r')
    {
        return None;
    }
    Some(reply.to_vec())
}

impl Drop for Service {
    fn drop(&mut self) {
        // При подвисшем чтении завершение дочернего процесса закрывает
        // и канал в потоке обмена. Ожидание выполняется вне потока GUI.
        self.channel = None;
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

fn serve(root: &Path, rx: Receiver<Job>, idle: Duration) {
    let mut running = None;
    loop {
        let event = if running.is_some() {
            rx.recv_timeout(idle)
        } else {
            rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
        };
        let job = match event {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => {
                running = None;
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        let result = (|| -> Result<Vec<u8>, String> {
            job.stop.check()?;
            job.global.check()?;
            if running.is_none() {
                running = Some(Service::open(root)?);
            }
            running
                .as_mut()
                .ok_or(UNAVAILABLE)?
                .run(job.data, &job.stop, &job.global)
        })();
        if result.is_err()
            || running
                .as_ref()
                .is_some_and(|service| service.count >= MAX_REQUESTS)
        {
            running = None;
        }
        if job.reply.send(result).is_err() {
            running = None;
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/deskwork/sheet_session.rs"]
mod tests;
