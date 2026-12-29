//! A saved answer has no operation tokens, window handle or action fields.
use super::*;

#[derive(Default)]
pub(crate) struct Editor {
    question: String,
    reply: String,
    replace: i64,
    erase: Option<i64>,
    extended: bool,
    pub(crate) spoken: bool,
}

impl Editor {
    pub(crate) fn open(&mut self, question: &str, id: i64, reply: &str) {
        self.question = question.to_owned();
        self.replace = id;
        self.reply = reply.to_owned();
        self.extended = true;
        self.erase = None;
    }
    pub(crate) fn reset(&mut self) {
        self.question.clear();
        self.reply.clear();
        self.replace = 0;
        self.erase = None;
    }
    fn command(&self) -> Option<Value> {
        let q = self.question.trim();
        let a = self.reply.trim();
        if q.is_empty()
            || a.is_empty()
            || q.chars().count() > 160
            || a.chars().count() > 320
            || self.replace < 0
        {
            return None;
        }
        Some(json!({"cmd":"teach_reply","question":q,"reply":a,"replace":self.replace}))
    }

    fn editor(&mut self, ui: &mut Ui, rows: &[Value], enabled: bool) -> Option<Value> {
        let mut next = None;
        card(PANEL,14).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                ui.label(title("Мои ответы",16.,INK));
                badge(ui,&format!("{} из 192",rows.len()),LILAC,PLUM);
                if key(ui,if self.extended {"Свернуть"}else{"Настроить"},false){
                    self.extended=!self.extended;
                    self.erase=None;
                }
            });
            if !self.extended {return;}
            ui.add_space(4.);
            ui.label(text("Широ запомнит ответ и узнает близкую формулировку. Пары хранятся на этом ПК открытым текстом. Не добавляй пароли.",13.,MUTE));
            ui.checkbox(&mut self.spoken,"Разрешить мои ответы на вопросы с микрофона до закрытия");
            let w=ui.available_width();
            if self.replace>0 {ui.label(text("Исправляю сохранённый ответ",13.,LILAC));}
            ui.add_enabled_ui(self.replace==0, |ui|{
                ui.add_sized([w,32.],TextEdit::singleline(&mut self.question)
                    .hint_text("Например, где встречаемся после репетиции?").char_limit(160));
            });
            ui.add_sized([w,32.],TextEdit::singleline(&mut self.reply)
                    .hint_text("Твой ответ, например у фонтана").char_limit(320));
            ui.horizontal_wrapped(|ui|{
                let save=self.command();
                ui.add_enabled_ui(enabled && save.is_some(),|ui|{
                    if primary(ui,if self.replace>0{"Заменить ответ"}else{"Запомнить ответ"}){
                        next=save;
                    }
                });
                if key(ui,"Очистить поля",false){self.reset();}
            });
            if !rows.is_empty(){
                ui.separator();
                ScrollArea::vertical().auto_shrink([false,true]).id_salt("reply-items").max_height(223.).show(ui,|ui|{
                    for row in rows {
                        let Some(id)=row["id"].as_i64().filter(|x| *x>0) else{continue};
                        ui.push_id(id,|ui|{
                            ui.label(text(string(&row["question"]),14.,INK));
                            ui.label(text(string(&row["reply"]),14.,MINT));
                            ui.add_enabled_ui(enabled,|ui|{
                                ui.horizontal_wrapped(|ui|{
                                    if self.erase==Some(id){
                                        ui.label(text("Забыть этот ответ?",13.,CORAL));
                                        if ui.small_button("Да, удалить").clicked(){
                                            next=Some(json!({"cmd":"delete","type":"reply","key":id}));
                                            if self.replace==id{self.reset();}
                                            self.erase=None;
                                        }
                                        if ui.small_button("Оставить").clicked(){self.erase=None;}
                                    }else{
                                        if ui.small_button("Изменить").clicked(){
                                            self.open(string(&row["question"]),id,string(&row["reply"]));
                                        }
                                        if ui.small_button("Забыть").clicked(){self.erase=Some(id);}
                                    }
                                });
                            });
                            ui.add_space(4.);
                        });
                    }
                });
            }
        });
        next
    }
}

impl App {
    pub(crate) fn reply_panel(&mut self, ui: &mut Ui, v: &Value) {
        let rows = v["replies"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        let ready = self.state.ready && !self.state.busy && !self.state.pending;
        if self.state.result["lesson_updated"] == true {
            let colour = if self.state.result["status"] == "done" {
                MINT
            } else {
                CORAL
            };
            ui.label(text(string(&self.state.result["text"]), 14., colour));
        }
        if let Some(command) = self.state.answers.editor(ui, rows, ready) {
            self.state.forget = None;
            self.command(command);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_correction_is_an_explicit_text_pair() {
        let mut edit = Editor::default();
        assert!(!edit.spoken && edit.command().is_none());
        edit.open("Как называется проект?", 0, "");
        assert!(edit.command().is_none());
        edit.reply = "Открой браузер".into();
        let obj = edit.command().unwrap();
        assert_eq!(
            obj,
            json!({"cmd":"teach_reply","question":"Как называется проект?","reply":"Открой браузер","replace":0})
        );
        assert!(obj.get("action").is_none());
        edit.open("Где встречаемся?", 12, "На площади.");
        assert_eq!(edit.command().unwrap()["replace"], 12);
        edit.reset();
        assert!(edit.command().is_none());
        assert_eq!(edit.replace, 0);
        edit.open("Я".repeat(161).as_str(), 0, "Текст");
        assert!(edit.command().is_none());
    }
}
