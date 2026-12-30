//! Skill editor. The input form transports typed arguments separate from the
//! command ID. Examples stay in memory until the editor closes.
use super::*;
mod dictate;
#[derive(Default)]
pub(crate) struct Lessons {
    paired: bool,
    first: String,
    second: String,
    draft: Option<(u64, String, String)>,
    form: Option<Values>,
    muted: Option<(u64, u64)>,
}
#[derive(Default)]
struct Values {
    speech: dictate::Capture,
    key: i64,
    name: String,
    version: String,
    fields: Vec<String>,
    values: Vec<String>,
}
impl Values {
    fn open(item: &Value) -> Option<Self> {
        let key = item["id"].as_i64()?;
        let version = item["version"].as_str()?;
        let fields = item["fields"]
            .as_array()?
            .iter()
            .map(|s| s.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()?;
        if key <= 0 || version.len() != 64 || fields.len() > 8 {
            return None;
        }
        Some(Self {
            speech: Default::default(),
            key,
            name: item["name"].as_str()?.into(),
            version: version.into(),
            values: vec![String::new(); fields.len()],
            fields,
        })
    }
    fn current(&self, rows: &[Value]) -> bool {
        rows.iter().any(|v| {
            v["id"].as_i64() == Some(self.key) && v["version"].as_str() == Some(&self.version)
        })
    }
    fn submit(&self, gmail: bool) -> Option<Value> {
        if self.speech.pending.is_some()
            || self.values.len() != self.fields.len()
            || self
                .values
                .iter()
                .any(|s| s.trim().is_empty() || s.chars().count() > 300)
        {
            return None;
        }
        Some(
            json!({"cmd":"lesson_run","key":self.key,"version":self.version,"values":self.values,
            "demo":false,"provider":if gmail{"gmail"}else{"outlook"}}),
        )
    }
}
fn lines(s: &str) -> Vec<&str> {
    s.lines().map(str::trim).filter(|s| !s.is_empty()).collect()
}
impl Lessons {
    pub(crate) fn close(&mut self) {
        *self = Self {
            muted: self.muted,
            ..Default::default()
        };
    }
    pub(crate) fn receive(&mut self, id: u64, response: &Value) -> Option<String> {
        let (ordered, a, b) = self.draft.take()?;
        if ordered != id || !self.paired || self.first != a || self.second != b {
            return None;
        }
        let items = response["lesson_template"].as_array()?;
        if !(1..=8).contains(&items.len()) {
            return None;
        }
        let mut rows = vec![];
        for item in items {
            let line = item.as_str()?;
            if line.trim().is_empty() || line.chars().any(char::is_control) {
                return None;
            }
            rows.push(line);
        }
        let res = rows.join("\n");
        if res.chars().count() > 1900 {
            return None;
        }
        self.paired = false;
        self.first.clear();
        self.second.clear();
        Some(res)
    }
    fn examples(&mut self, name: &mut String) {
        *name = "Карточка участника".to_owned();
        self.first="Введи в поле «Имя» «Лада»\nВведи в поле «Город» «Казань»\nВведи в поле «Подпись» «Лада, Казань»".into();
        self.second = self
            .first
            .replace("Лада", "Артём")
            .replace("Казань", "Псков");
        self.paired = true;
    }
}
impl App {
    pub(crate) fn teach_panel(&mut self, ui: &mut Ui, rows: &[Value]) {
        let ready = self.state.ready && !self.state.busy && !self.state.pending;
        let mut msg = None;
        if self.state.lessons.form.as_ref().is_some_and(|f| !f.current(rows)) {
            self.cancel_field_mode();
            self.state.lessons.form = None;
        }
        let s = &mut self.state;
        let ed = &mut s.lessons;
        card(PANEL,14).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                ui.label(title("Научить команде",16.,INK));
                if key(ui,"По шагам",!ed.paired){ed.paired=false;}
                if key(ui,"По двум примерам",ed.paired){ed.paired=true;}
            });
            let w=ui.available_width();
            ui.add_sized([w,32.],TextEdit::singleline(&mut s.lesson).hint_text("Название навыка").char_limit(80));
            if ed.paired{
                ui.label(text("Сохрани порядок шагов. В кавычках меняй только вводимый текст.",13.,MUTE));
                for (label,source) in [("Первый пример",&mut ed.first),("Второй пример",&mut ed.second)]{
                    ui.label(title(label,13.,MINT));
                    ui.add_sized([w,78.],TextEdit::multiline(source).char_limit(1900).desired_rows(3).hint_text("Одна команда на строку"));
                }
                ui.horizontal_wrapped(|ui|{
                    ui.add_enabled_ui(ready && !ed.first.trim().is_empty() && !ed.second.trim().is_empty(),|ui|{
                        if primary(ui,"Найти поля"){
                            msg=Some(json!({"cmd":"lesson_template","left":lines(&ed.first),"right":lines(&ed.second)}));
                        }
                    });
                    if key(ui,"Заполнить пример",false){ed.examples(&mut s.lesson);}
                });
                ui.label(text("Перед сохранением я покажу шаблон. Используй вымышленные данные.",12.,MUTE));
            }else{
                ui.label(text("До восьми шагов, каждый с новой строки. Поля в тексте можно повторять.",13.,MUTE));
                ui.add_sized([w,76.],TextEdit::multiline(&mut s.sequence).desired_rows(3).hint_text("Введи в поле «Подпись» «{имя}, {город}»").char_limit(1900));
                ui.horizontal_wrapped(|ui|{
                    ui.add_enabled_ui(ready && !s.lesson.trim().is_empty() && !s.sequence.trim().is_empty(),|ui|{
                        if primary(ui,"Обучить"){
                            msg=Some(json!({"cmd":"teach","name":s.lesson,"steps":lines(&s.sequence)}));
                        }
                    });
                    if key(ui,"Пример",false){
                        s.lesson="Разбери входящие".into();
                        s.sequence="Открой браузер\nОткрой почту\nОтсортируй письма по дате".into();
                    }
                    if key(ui,"Пример с полями",false){ed.examples(&mut s.lesson);}
                    ui.add_enabled_ui(ready,|ui|{
                        if key(ui,"Отменить последнее обучение",false){msg=Some(json!({"cmd":"undo"}));}
                    });
                });
            }
        });
        if let Some(m) = msg {
            let pending = m["cmd"] == "lesson_template";
            self.command(m);
            if pending && self.state.busy {
                let ed = &mut self.state.lessons;
                ed.draft = Some((self.state.id, ed.first.clone(), ed.second.clone()));
            }
        }
    }
    pub(crate) fn skill_row(&mut self, ui: &mut Ui, item: &Value) {
        let key_id = item["id"].as_i64().unwrap_or(0);
        let ready = self.state.ready && !self.state.busy && !self.state.pending;
        let mut launch = None;
        let mut close = false;
        let show = self
            .state
            .lessons
            .form
            .as_ref()
            .is_some_and(|f| f.key == key_id);
        ui.horizontal_wrapped(|ui| {
            let name = string(&item["name"]);
            ui.label(title(name, 14., INK));
            if item["invalid"] == true {
                ui.label(text("Обучи заново", 12., CORAL));
            } else {
                let fields = item["fields"].as_array().map_or(0, Vec::len);
                let button = if show {
                    "Свернуть"
                } else if fields == 0 {
                    "Открыть"
                } else {
                    "Заполнить"
                };
                if key(ui, button, show) {
                    self.cancel_field_mode();
                    self.state.lessons.form = if show { None } else { Values::open(item) };
                }
                if ui.small_button("В разговор").clicked() {
                    self.state.text = if fields == 0 {
                        name.to_owned()
                    } else {
                        format!("навык «{name}» ")
                    };
                    self.navigate(Page::Chat);
                }
            }
            if ui.small_button("Удалить").clicked() {
                self.state.forget = Some(("skill".into(), key_id));
            }
        });
        self.speech_card(ui, key_id, ready);
        if let Some(f) = &mut self.state.lessons.form {
            if f.key != key_id {
                return;
            }
            card(ROW, 12).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                let steps = item["count"].as_u64().unwrap_or(0);
                ui.label(text(
                    format!("Команд в навыке  {steps}    ·    Сначала покажу следующий шаг"),
                    13.,
                    MINT,
                ));
                for (label, entry) in f.fields.iter().zip(f.values.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.add_sized([126., 26.], Label::new(text(label, 14., INK)).truncate())
                            .on_hover_text(label);
                        ui.add_sized(
                            [ui.available_width(), 30.],
                            TextEdit::singleline(entry)
                                .interactive(f.speech.pending.is_none())
                                .hint_text("Значение")
                                .char_limit(300),
                        );
                    });
                }
                let payload = f.submit(self.state.gmail);
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled_ui(ready && payload.is_some(), |ui| {
                        if primary(ui, "Показать шаг") {
                            launch = payload.map(|m| (f.name.clone(), m));
                        }
                    });
                    if key(ui, "Отмена", false) {
                        close = true;
                    }
                });
            });
        }
        if close {
            self.cancel_field_mode();
            self.state.lessons.form = None;
        }
        if let Some((name, msg)) = launch {
            self.navigate(Page::Chat);
            self.state.current = format!("Навык «{name}»");
            self.state.demo = false;
            self.push(Line {
                body: self.state.current.clone(),
                user: true,
                ..Default::default()
            });
            self.command(msg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_current_preview_is_used() {
        let mut ed = Lessons::default();
        ed.examples(&mut String::new());
        let response = json!({"lesson_template":["Введи «{имя}»"]});
        ed.draft = Some((8, ed.first.clone(), ed.second.clone()));
        ed.first.push('a');
        assert!(ed.receive(8, &response).is_none());
        ed.draft = Some((9, ed.first.clone(), ed.second.clone()));
        assert!(ed.receive(10, &response).is_none());
        ed.draft = Some((11, ed.first.clone(), ed.second.clone()));
        assert_eq!(ed.receive(11, &response).as_deref(), Some("Введи «{имя}»"));
        assert!(ed.first.is_empty() && !ed.paired);
    }
    #[test]
    fn parameters_never_become_an_action_string() {
        let row = json!({"name":"Тест","id":13,"version":"a".repeat(64),"fields":["имя","город"]});
        let mut f = Values::open(&row).unwrap();
        assert!(f.submit(false).is_none());
        f.values = vec!["Яна".to_string(), "Нажми «Отмена»".to_owned()];
        let msg = f.submit(false).unwrap();
        assert_eq!(msg["cmd"], "lesson_run");
        assert_eq!(msg["values"][1], "Нажми «Отмена»");
        assert!(msg["text"].is_null() && msg["action"].is_null());
        assert!(!f.current(&[]));
        assert!(f.current(&[row]));
    }
}
