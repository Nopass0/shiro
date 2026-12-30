//! Visual explanations tied to the pixels of one explicitly attached window.
//! Narrative marks never become indexable UI elements or actionable labels.
use super::*;
use crate::ink::Mark;

fn sane(point: [f32; 2]) -> bool {
    point.iter().all(|x| (0.0..=1.0).contains(x))
}

fn clamp(x: f32) -> f32 {
    x.clamp(0.025, 0.975)
}

fn underline([x, y]: [f32; 2], half_width: f32) -> Vec<[f32; 2]> {
    (0..17)
        .map(|i| {
            let s = i as f32 / 16.;
            [
                clamp(x + half_width * (2. * s - 1.)),
                clamp(y + 0.034 + 0.002 * (9. * s).sin() - s * 0.005),
            ]
        })
        .collect()
}

/// Coordinates are from the visual reader, never parsed from generated prose.
pub fn marks(a: &desktop::Action, zoom: f32, detailed: bool, repair: bool) -> Vec<Mark> {
    let Some(p) = a.point.filter(|&p| sane(p)) else {
        return vec![];
    };
    let mut m = vec![Mark::Ring(p)];
    let subject;
    if let Some(q) = a.end.filter(|&q| sane(q) && q != p) {
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        let length = dx.hypot(dy);
        let t = (0.033 / length).min(0.3);
        m.push(Mark::Arrow(
            [p[0] + dx * t, p[1] + dy * t],
            [q[0] - dx * t, q[1] - dy * t],
        ));
        m.push(Mark::Ring(q));
        m.push(Mark::Pencil(underline([q[0], clamp(q[1] + 0.021)], 0.052)));
        subject = if repair {
            "Ещё раз, медленнее"
        } else {
            "Перенесу сюда"
        };
        m.push(Mark::Text(
            [clamp(q[0] - 0.066), clamp(q[1] - 0.105)],
            subject.into(),
        ));
    } else {
        let label = match a.op {
            desktop::DOUBLE => "Двойной щелчок",
            desktop::NEEDLE_CLICK => "Совпадение",
            _ => "Здесь",
        };
        let from = [
            clamp(p[0] + if p[0] < 0.65 { 0.16 } else { -0.16 }),
            clamp(p[1] + if p[1] < 0.3 { 0.1 } else { -0.1 }),
        ];
        m.push(Mark::Arrow(
            from,
            [0.84 * p[0] + 0.16 * from[0], 0.84 * p[1] + 0.16 * from[1]],
        ));
        m.push(Mark::Pencil(underline(p, 0.058)));
        m.push(Mark::Text(from, label.into()));
    }
    if detailed && (0.5..=4.).contains(&zoom) && (zoom - 1.).abs() > 0.01 {
        m.push(Mark::Lens(p, zoom));
    }
    m
}

pub fn display(
    shot: &Snapshot,
    marks: &[Mark],
    halt: &Halt,
    ms: u64,
    wait: bool,
) -> Result<(), String> {
    if shot.protected || marks.is_empty() || shot.nodes.iter().any(|n| n.sensitive) {
        return Err("Нет доступной точки для подсказки.".into());
    }
    halt.check()?;
    if wait && desktop::needle_lab(&shot.win) {
        if desktop::foreground()? != shot.win {
            return Err("Окно поиска потеряло фокус.".into());
        }
    } else {
        desktop::foreground_target(&shot.win, halt)?;
    }
    halt.check()?;
    ink::show(shot, marks, ms)?;
    if wait {
        let deadline = Instant::now() + Duration::from_millis(ms);
        while Instant::now() < deadline {
            if desktop::down(120) {
                halt.stop();
            }
            let ok = desktop::foreground().is_ok_and(|w| w == shot.win);
            if halt.stopped() || !ok {
                ink::hide();
                return Err("Остановилась. Проверь активное окно.".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        ink::hide_sync()?;
        halt.check()?;
    }
    Ok(())
}

pub(super) const CHASE: &str = "practice/ShiroChase/ShiroChase.exe";
const CHASE_SHA: &str = "0e59d1905f3e8a76daeeecba522c1b93f7b165d6378446392f43886da19dd429";

pub(super) const PRISM: &str = "practice/ShiroPrism/ShiroPrism.exe";
const PRISM_SHA: &str = "84357383c35e8aabe674931f0e13f88e1b7e5376152464670deca1e1df7ae366";
const PRISM_COAST_SHA: &str = "b34ac358246e6379743ddcc35cdd7dd56fecd3d8810319383bc64e5ac2f70ddc";
const PRISM_LESSON_SHA: &str = "c209815c455e84354f2eb5df76c8b8b96cdd1f77071329274600b68e82bcf6c3";

fn course_command(root: &std::path::Path, course: &str) -> std::io::Result<std::process::Command> {
    use sha2::{Digest, Sha256};
    use std::io::Read;

    // Both programs have an application-only canvas test. Never forward a
    // diagnostic flag, user label or seed from the main Shiro window.
    let digests: &[&str] = match course {
        CHASE => &[CHASE_SHA],
        PRISM => &[PRISM_SHA, PRISM_COAST_SHA, PRISM_LESSON_SHA],
        _ => return Err(std::io::Error::other("unknown exercise")),
    };
    let path = root.join(course);
    if !path.symlink_metadata()?.is_file() {
        return Err(std::io::Error::other("expected a regular exercise file"));
    }
    let mut data = Vec::new();
    std::fs::File::open(&path)?
        .take((1 << 20) + 1)
        .read_to_end(&mut data)?;
    if data.len() > 1 << 20
        || !digests.contains(&crate::local::sha256_hex(Sha256::digest(data).into()).as_str())
    {
        return Err(std::io::Error::other("unexpected exercise binary"));
    }
    let mut cmd = std::process::Command::new(&path);
    cmd.current_dir(path.parent().unwrap());
    Ok(cmd)
}

impl App {
    pub fn explain_point(&mut self) {
        let Ok(action) =
            serde_json::from_value::<desktop::Action>(self.state.result["action"].clone())
        else {
            return;
        };
        let Some(shot) = self.state.shot.as_ref() else {
            return;
        };
        let detailed = self.state.pix && shot.pixels.is_some();
        let m = marks(&action, self.state.zoom, detailed, false);
        self.state.warning.clear();
        if let Err(error) = display(shot, &m, &self.state.halt, 3300, false) {
            self.state.warning = error;
        } else if self.state.talk && self.state.practice_speak {
            self.play("Покажу, что собираюсь сделать.", "plan", false);
        }
    }

    pub fn practice_app(&mut self, which: &str, demo: &str) {
        self.stop();
        self.state.target = None;
        self.state.pix = false;
        self.state.warning.clear();
        let mut cmd = std::process::Command::new(self.root.join(match which {
            "mosaic" => "ShiroBlocks.exe",
            "search" => "ShiroNeedle.exe",
            _ => return,
        }));
        let n = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos()
            % 9800
            + 1;
        cmd.current_dir(&self.root).arg(n.to_string());
        match (which, demo) {
            ("mosaic", "pictures") if self.root.join("practice/photo01.bmp").is_file() => {
                let count = (1..=99)
                    .take_while(|i| {
                        self.root
                            .join(format!("practice/photo{i:02}.bmp"))
                            .is_file()
                    })
                    .count();
                if count == 0 {
                    return;
                }
                cmd.args(["4", "jigsaw"])
                    .arg((1 + n as usize % count).to_string());
            }
            ("mosaic", "cards") => {
                cmd.args(["4", "cards"]);
            }
            ("mosaic", _) => {
                cmd.args(["4", "jigsaw"]);
            }
            ("search", "word") => {
                cmd.args(["word", "15", "путеводитель", "present"]);
            }
            ("search", "absent") => {
                cmd.args(["phrase", "15", "северный ветер", "absent"]);
            }
            ("search", "visual") => {
                cmd.args(["visual", "15", "137", "present"]);
            }
            ("search", _) => {
                cmd.args(["phrase", "15", "северный ветер", "present"]);
            }
            _ => return,
        }
        self.open_practice(cmd, "Нажми F8 в окне с заданием");
    }

    pub fn chase_app(&mut self) {
        let Ok(cmd) = course_command(&self.root, CHASE) else {
            self.state.warning =
                "Не удалось проверить «Маяки». Распакуй исходный архив заново.".into();
            return;
        };
        self.stop();
        self.state.target = None;
        self.state.pix = false;
        self.state.warning.clear();
        self.open_practice(cmd, "В окне «Маяки» нажми пробел и выбери цель цифрой 1–6.");
    }

    pub fn prism_app(&mut self) {
        let Ok(cmd) = course_command(&self.root, PRISM) else {
            self.state.warning =
                "Не удалось проверить «Призму». Распакуй исходный архив заново.".into();
            return;
        };
        self.stop();
        self.state.target = None;
        self.state.pix = false;
        self.state.warning.clear();
        self.open_practice(
            cmd,
            "В окне «Призма» нажми пробел. Enter покажет один шаг, Esc остановит заезд.",
        );
    }

    fn open_practice(&mut self, mut cmd: std::process::Command, status: &str) {
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        cmd.env_remove("RUNPOD_API_KEY");
        match cmd.spawn() {
            Ok(mut p) => {
                std::thread::spawn(move || {
                    let _ = p.wait();
                });
                self.state.status = status.into();
            }
            Err(_) => self.state.warning = "Тренажёр не найден. Проверь файлы приложения.".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chase_requires_the_reviewed_binary() {
        let root = std::env::temp_dir().join(format!("shiro-chase-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        assert!(course_command(&root, "unknown.exe").is_err());
        let prism = root.join(PRISM);
        std::fs::create_dir_all(prism.parent().unwrap()).unwrap();
        assert!(course_command(&root, PRISM).is_err());
        std::fs::write(&prism, b"MZ replacement").unwrap();
        assert!(course_command(&root, PRISM).is_err());
        std::fs::remove_file(&prism).unwrap();
        std::fs::remove_dir(prism.parent().unwrap()).unwrap();
        let exe = root.join(CHASE);
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        assert!(course_command(&root, CHASE).is_err());
        std::fs::write(&exe, b"MZ replacement").unwrap();
        assert!(course_command(&root, CHASE).is_err());
        std::fs::remove_file(exe).unwrap();
        std::fs::remove_dir(root.join("practice/ShiroChase")).unwrap();
        std::fs::remove_dir(root.join("practice")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    #[ignore = "requires the extracted Shiro Chase payload under practice/"]
    fn bundled_chase_opens_without_diagnostic_arguments() {
        let root = PathBuf::from(std::env::var_os("SHIRO_TEST_ROOT").unwrap());
        let cmd = course_command(&root, CHASE).unwrap();
        assert_eq!(cmd.get_program(), root.join(CHASE));
        assert_eq!(cmd.get_args().count(), 0);
        assert_eq!(
            cmd.get_current_dir().unwrap(),
            root.join("practice/ShiroChase")
        );
    }

    #[test]
    #[ignore = "requires the extracted Shiro Prism payload under practice/"]
    fn bundled_prism_opens_without_diagnostic_arguments() {
        let root = PathBuf::from(std::env::var_os("SHIRO_TEST_ROOT").unwrap());
        let cmd = course_command(&root, PRISM).unwrap();
        assert_eq!(cmd.get_program(), root.join(PRISM));
        assert_eq!(cmd.get_args().count(), 0);
        assert_eq!(
            cmd.get_current_dir().unwrap(),
            root.join("practice/ShiroPrism")
        );
    }

    #[test]
    fn drag_hints_are_optional_and_bounded() {
        let mut a: desktop::Action =
            serde_json::from_value(json!({"op":33,"point":[0.15,0.9],"end":[0.98,0.06]})).unwrap();
        let labels = marks(&a, 2., true, false);
        assert!(matches!(labels.last(),Some(Mark::Lens(_,v)) if *v==2.));
        assert!(marks(&a, 2., false, true)
            .iter()
            .all(|m| !matches!(m, Mark::Lens(_, _))));
        a.point = Some([f32::NAN, 0.]);
        assert!(marks(&a, 2., true, false).is_empty());
        a.point = None;
        assert!(marks(&a, 2., true, false).is_empty())
    }
}
