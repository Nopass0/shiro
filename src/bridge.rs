//! Two private, bounded pipes. A stalled generator cannot hold the audio pipe.
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        mpsc::{self, Receiver, SyncSender},
        Arc,
    },
    thread,
};

#[derive(Clone)]
pub struct Sender {
    tx: SyncSender<Value>,
}
impl Sender {
    pub fn send(&self, obj: Value) -> bool {
        self.tx.try_send(obj).is_ok()
    }
}

pub struct Worker {
    child: Child,
    pub sender: Sender,
    pub rx: Receiver<Value>,
}

pub fn root() -> PathBuf {
    let here = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    if here.join("runtime/python.exe").is_file() {
        return here;
    }
    #[cfg(debug_assertions)]
    if let Ok(repo) = std::env::current_dir() {
        if repo.join("shira").is_dir() {
            return repo;
        }
    }
    here
}

pub type Hook = Arc<dyn Fn(&Value) -> bool + Send + Sync>;

impl Worker {
    pub fn open(
        root: &Path,
        audio: bool,
        hook: Option<Hook>,
        repaint: egui::Context,
    ) -> Result<Self, String> {
        let packed = root.join("runtime/python.exe");
        let local = packed.is_file();
        let interp = if local {
            packed
        } else if cfg!(windows) {
            root.join(".venv/Scripts/python.exe")
        } else {
            root.join(".venv/bin/python")
        };
        if !interp.is_file() {
            return Err(
                "Не найден локальный движок. Распакуй весь архив Shiro в одну папку.".into(),
            );
        }
        let mut cmd = Command::new(interp);
        cmd.current_dir(root)
            .args([
                "-X",
                "utf8",
                "-B",
                "-u",
                "-m",
                if audio {
                    "shira.audio_worker"
                } else {
                    "shira.worker"
                },
            ])
            .args([
                "--base",
                if local { "base" } else { ".local/models" },
                "--models",
                "models",
            ])
            .env("OMP_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("TOKENIZERS_PARALLELISM", "false")
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .env_remove("RUNPOD_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        if !audio {
            cmd.args(["--gguf", if local { "gguf" } else { ".local/gguf" }]);
            #[cfg(test)]
            if std::env::var_os("SHIRO_LAB_PLAYBACK").is_some() {
                cmd.arg("--ephemeral");
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Не удалось запустить локальный процесс. {e}"))?;
        let mut output = child.stdin.take().unwrap();
        let mut input = BufReader::new(child.stdout.take().unwrap());
        let (tx, requests) = mpsc::sync_channel::<Value>(if audio { 40 } else { 16 });
        let (results, rx) = mpsc::sync_channel(128);
        thread::spawn(move || {
            let mut packet = Vec::with_capacity(8192);
            while let Ok(obj) = requests.recv() {
                packet.clear();
                if serde_json::to_writer(&mut packet, &obj).is_err() {
                    break;
                }
                packet.push(b'\n');
                if output.write_all(&packet).is_err() || output.flush().is_err() {
                    break;
                }
                if packet.capacity() > 1_048_576 {
                    packet = Vec::with_capacity(8192);
                }
            }
        });
        thread::spawn(move || {
            let mut buf = Vec::with_capacity(16384);
            loop {
                buf.clear();
                let n = input.read_until(b'\n', &mut buf);
                if !matches!(n, Ok(1..=2_097_152)) {
                    break;
                }
                if let Ok(value) = serde_json::from_slice::<Value>(&buf) {
                    if hook.as_ref().is_some_and(|f| f(&value)) {
                        continue;
                    }
                    if results.send(value).is_err() {
                        return;
                    }
                    repaint.request_repaint();
                }
            }
            let _ = results.try_send(json!({"event":"exit","audio":audio}));
            repaint.request_repaint();
        });
        Ok(Self {
            child,
            sender: Sender { tx },
            rx,
        })
    }
    pub fn send(&self, obj: Value) -> bool {
        self.sender.send(obj)
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.send(json!({"cmd":"quit"}));
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}
