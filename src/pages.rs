use super::*;
const REQUEST: &str = "Открой браузер, зайди в почту и отсортируй письма по дате";

impl App {
    pub fn entry(&mut self, ui: &mut Ui) {
        let mut fire = false;
        let active = matches!(self.page, Page::Chess | Page::Reflex);
        let hint = if active {
            "Команда для игры"
        } else if self.page == Page::Desk && self.state.demo {
            "Команда для учебной почты"
        } else {
            "Спроси или опиши задачу…"
        };
        card(PANEL, 9)
            .stroke(Stroke::new(1_f32, EDGE))
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.set_max_height(39.);
                    let w = ui.available_width();
                    let id = ui.id().with("message");
                    ui.add_space(6.);
                    let res = ui.add_sized(
                        [(w - 162.).max(150.), 32.],
                        TextEdit::singleline(&mut self.state.text)
                            .char_limit(4096)
                            .id(id)
                            .font(font(15., false))
                            .frame(false)
                            .hint_text(text(hint, 14., FAINT)),
                    );
                    if res.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                        fire = true;
                        ui.memory_mut(|m| m.request_focus(id));
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        fire |= ui
                            .add_sized(
                                [119., 36.],
                                Button::new(title(
                                    if self.page == Page::Desk && self.state.demo {
                                        "Проверить"
                                    } else {
                                        "Отправить"
                                    },
                                    13.,
                                    BG,
                                ))
                                .fill(MINT)
                                .stroke(Stroke::NONE)
                                .corner_radius(10),
                            )
                            .on_hover_cursor(CursorIcon::PointingHand)
                            .clicked();
                    });
                });
            });
        if fire {
            let q = std::mem::take(&mut self.state.text);
            if chess::looks_like_move(&q) && self.page == Page::Chat {
                self.navigate(Page::Chess);
            }
            self.ask(&q, self.page == Page::Desk && self.state.demo);
        }
    }

    fn plan_controls(&mut self, ui: &mut Ui) {
        let v = self.state.result.clone();
        if v["status"] == "confirm" {
            card(PLUM, 14).show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(title("Жду подтверждения шага", 15., INK));
                ui.label(text(string(&v["text"]), 14., INK));
                let a = &v["action"];
                if let Some(point) = a["point"].as_array() {
                    if point.len() == 2 {
                        ui.label(text(
                            format!(
                                "{}   ·   X {:.1}%    Y {:.1}%   ·   {}",
                                string(&a["label"]),
                                percent(&point[0]) * 100.,
                                percent(&point[1]) * 100.,
                                string(&a["proof"])
                            ),
                            12.,
                            LILAC,
                        ));
                    }
                }
                if let Some(t) = &self.state.target {
                    ui.label(text(format!("Окно   ·   {}", t.app), 12., MUTE));
                }
                ui.horizontal_wrapped(|ui| {
                    if primary(ui, "Подтвердить    F10") {
                        self.approve();
                    }
                    if key(ui, "Отменить    F9", false) {
                        self.stop();
                    }
                });
            });
        }
        if let Some(options) = v["choices"].as_array() {
            if v["route"] != "memory" {
                ui.checkbox(
                    &mut self.state.learn,
                    "Запомнить выбор после успешной проверки",
                );
            }
            for (i, label) in options.iter().enumerate() {
                if ui
                    .add(
                        Button::new(text(format!("{}    {}", i + 1, string(label)), 14., INK))
                            .wrap(),
                    )
                    .clicked()
                {
                    self.command(json!({"cmd":"choose","index":i,"learn":self.state.learn}));
                }
            }
        }
        if let Some(k) = v["forget"].as_u64() {
            ui.horizontal(|ui| {
                if key(ui, "Удалить заметку", false) {
                    self.command(json!({"cmd":"forget","key":k}));
                }
                if key(ui, "Оставить", false) {
                    self.stop();
                }
            });
        }
    }

    pub fn chat(&mut self, ui: &mut Ui) {
        let busy = self.state.busy;
        let w = ui.available_width();
        let h = (ui.available_height() - 105.).max(180.);
        let empty = self.state.lines.is_empty();
        ui.allocate_ui_with_layout(vec2(w, h), Layout::top_down(Align::Min), |ui| {
            ScrollArea::vertical()
                .max_height(h)
                .stick_to_bottom(!empty)
                .auto_shrink([false, false])
                .id_salt("conversation")
                .show(ui, |ui| {
                    if empty {
                        ui.vertical_centered(|ui| {
                            let r = (h * 0.20).clamp(58., 108.);
                            ui.add_space(((h - 2.5 * r - 190.) * 0.35).max(5.));
                            let (a, _) =
                                ui.allocate_exact_size(vec2(2.7 * r, 2.6 * r), Sense::hover());
                            orb(
                                ui,
                                a.center(),
                                r,
                                self.volume(),
                                self.clock.elapsed().as_secs_f32(),
                            );
                            ui.label(title("Привет, я Широ", 26., INK));
                            ui.label(text("Напиши мне или включи микрофон.", 15., MUTE));
                            ui.add_space(14.);
                        });
                        let mut fire = None;
                        ui.columns(3, |cols| {
                            for (i, kind, a, b) in [
                                (0, 2, "Разобрать почту", "Проверить на примере"),
                                (1, 1, "Услышать голос", "Подобрать интонацию"),
                                (2, 4, "Сыграть партию", "Белыми или чёрными"),
                            ] {
                                let u = &mut cols[i];
                                let (r, res) = u.allocate_exact_size(
                                    vec2(u.available_width(), 104.),
                                    Sense::click(),
                                );
                                let res = res.on_hover_cursor(CursorIcon::PointingHand);
                                let p = u.painter();
                                p.rect_filled(r, 14., if res.hovered() { ROW } else { PANEL });
                                icon(p, r.min + vec2(24., 24.), kind, [MINT, LILAC, AMBER][i]);
                                p.text(
                                    r.min + vec2(15., 42.),
                                    Align2::LEFT_TOP,
                                    a,
                                    font(15., true),
                                    INK,
                                );
                                p.text(
                                    r.min + vec2(15., 69.),
                                    Align2::LEFT_TOP,
                                    b,
                                    font(12., false),
                                    MUTE,
                                );
                                if res.clicked() {
                                    fire = Some(i);
                                }
                            }
                        });
                        if let Some(n) = fire {
                            match n {
                                0 => {
                                    self.navigate(Page::Desk);
                                    self.ask(REQUEST, true);
                                }
                                1 => self.navigate(Page::Voice),
                                _ => self.navigate(Page::Chess),
                            }
                        }
                    } else {
                        let mut play = None;
                        for (i, line) in self.state.lines.iter().enumerate() {
                            ui.push_id(i, |ui| {
                                let color = if line.user { PLUM } else { PANEL };
                                ui.with_layout(
                                    Layout::top_down(if line.user {
                                        Align::Max
                                    } else {
                                        Align::Min
                                    }),
                                    |ui| {
                                        card(color, 14).show(ui, |ui| {
                                            ui.set_max_width((w * 0.76 - 12.).max(225.));
                                            ui.label(title(
                                                if line.user { "Ты" } else { "Широ" },
                                                12.,
                                                if line.user { LILAC } else { MINT },
                                            ));
                                            ui.add(
                                                Label::new(text(&line.body, 15.5, INK))
                                                    .wrap()
                                                    .selectable(true),
                                            );
                                            if !line.user {
                                                ui.horizontal_wrapped(|ui| {
                                                    if ui.small_button("Слушать").clicked() {
                                                        play = Some(line.clone());
                                                    }
                                                    if !line.info.is_empty() {
                                                        ui.label(text(&line.info, 11., MUTE));
                                                    }
                                                });
                                            }
                                        });
                                    },
                                );
                                ui.add_space(4.);
                            });
                        }
                        if let Some(l) = play {
                            self.play(&l.body, &l.recording, true);
                        }
                        if busy || !self.state.status.is_empty() {
                            ui.add(
                                Label::new(text(
                                    if self.state.status.is_empty() {
                                        "Смотрю…"
                                    } else {
                                        &self.state.status
                                    },
                                    15.,
                                    MINT,
                                ))
                                .wrap(),
                            );
                        }
                        self.plan_controls(ui);
                    }
                });
        });
        ui.add_space(1.);
        ui.horizontal(|ui| {
            if !self.state.partial.is_empty() {
                ui.label(text(&self.state.partial, 13., MINT));
            } else if !self.state.listening_for.is_empty() {
                ui.label(text(&self.state.listening_for, 12., MUTE));
            } else if let Some(t) = &self.state.target {
                ui.label(text(format!("Окно  ·  {}", t.app), 12., MINT));
            } else if let Some(ev) = self.state.events.front() {
                ui.label(text(ev, 12., MUTE));
            } else {
                ui.label(text("Перебей голосом или нажми F9", 12., FAINT));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !empty && ui.small_button("Очистить диалог").clicked() {
                    self.stop();
                    self.state.lines.clear();
                    self.state.status.clear();
                    self.command(json!({"cmd":"clear"}));
                    self.state.busy = false;
                }
            });
        });
        self.entry(ui);
    }

    pub fn desk(&mut self, ui: &mut Ui) {
        let h = (ui.available_height() - 76.).max(200.);
        ui.allocate_ui_with_layout(vec2(ui.available_width(),h),Layout::top_down(Align::Min),|ui|{
   ScrollArea::vertical().id_salt("tasks").max_height(h).auto_shrink([false,false]).show(ui,|ui|{
    ui.horizontal_wrapped(|ui|{
     for(on,label)in [(false,"Окно Windows"),(true,"Учебная почта")]{
      if key(ui,label,on==self.state.demo)&&self.state.demo!=on{
       self.stop();self.state.status.clear();self.state.current.clear();self.state.demo=on;
      }
     }
     ui.add_space(5.);
     if key(ui,"Outlook",!self.state.gmail){self.state.gmail=false;}
     if key(ui,"Gmail",self.state.gmail){self.state.gmail=true;}
    });
    ui.add_space(3.);
    if self.state.demo{
     ui.label(text("Изолированный пример с пятью письмами. Твой почтовый ящик не подключается.",13.,MUTE));
     ui.horizontal_wrapped(|ui|{
      for (l,q)in[("По дате",REQUEST),("По отправителю","Отсортируй письма по отправителю"),("Непрочитанные","Сначала покажи непрочитанные письма"),("Найти письмо","Найди в почте «проект»")]{
       if key(ui,l,false){self.ask(q,true);}
      }
     });
    }else{
     card(PANEL,15).show(ui,|ui|{
      ui.set_min_width(ui.available_width());
      let chosen=self.state.target.as_ref().map(|t|t.app.clone()).unwrap_or_default();
      if chosen.is_empty(){
       ui.label(title("Подключить одно окно",17.,INK));
       ui.label(text("Открой нужное приложение, нажми F8 и вернись сюда. Дай задачу текстом или голосом. Перед каждым действием я покажу следующий шаг.",14.,MUTE));
      }else{
       ui.horizontal(|ui|{
        badge(ui,&chosen,MINT,TURQ);
        if key(ui,"Отключить",false){self.stop();self.state.target=None;self.state.pix=false;}
       });
      }
      if ui.checkbox(&mut self.state.pix,"Разрешить снимок выбранного окна для распознавания надписей").changed()&& !self.state.pix{self.stop();}
      ui.label(text("F8  Выбрать окно      F9  Стоп      F10  Разрешить один шаг",12.,MINT));
     });
     ui.horizontal_wrapped(|ui|{
      for q in ["Что в этом окне?","Открой блокнот","Нажми «Сохранить»","Продолжи"]{
       if key(ui,q,false){self.ask(q,false);}
      }
     });
    }
    let v=self.state.result.clone();
    if self.state.busy{ui.label(text("Проверяю…",15.,MINT));}
    if !self.state.current.is_empty()&&v.is_object(){
     ui.add_space(3.);
     ui.label(title(&self.state.current,16.,INK));
    }
    if let Some(steps)=v["steps"].as_array().filter(|v|!v.is_empty()){
     card(PANEL,14).show(ui,|ui|{
      ui.set_min_width(ui.available_width());
      ui.horizontal(|ui|{ui.label(title("План",15.,INK));ui.with_layout(Layout::right_to_left(Align::Center),|ui|{
       if v["demo"]["verified"]==true{badge(ui,"Проверено",MINT,TURQ);}
       ui.label(text(string(&v["info"]),12.,FAINT));
      });});
      for (n,s) in steps.iter().take(12).enumerate(){
       ui.horizontal(|ui|{
        ui.label(title(format!("{:02}",n+1),12.,if v["demo"]["verified"]==true{MINT}else{LILAC}));
        ui.label(text(string(s),13.5,INK));
       });
      }
     });
    }
    if v["demo"].is_object(){
     ui.columns(2,|cols|{
      for (n,k,label) in [(0,"before","До"),(1,"after","После")]{
       card(if n==0{BAR}else{TURQ},14).show(&mut cols[n],|ui|{
        ui.set_min_width(ui.available_width());
        ui.label(title(label,14.,if n==0{MUTE}else{MINT}));
        if let Some(a)=v["demo"][k].as_array(){for row in a{ui.label(text(string(row).replace('●',"•"),12.5,INK));}}
       });
      }
     });
    }
    if v["status"]!="confirm"&&!string(&v["text"]).is_empty(){ui.label(text(string(&v["text"]),14.,MUTE));}
    self.plan_controls(ui);
    if !self.state.events.is_empty(){
     ui.add_space(5.);ui.label(title("Звуки за последние секунды",14.,INK));
     for line in &self.state.events{ui.label(text(line,12.,MUTE));}
    }
   });
  });
        self.entry(ui);
    }

    pub fn memory(&mut self, ui: &mut Ui) {
        let v = self.state.notes.clone();
        ScrollArea::vertical().auto_shrink([false,false]).id_salt("memscroll").show(ui,|ui|{
   ui.label(text("На диске остаются сохранённые тобой заметки, навыки и подтверждённые исправления. Аудиозаписи разговоров не сохраняются.",13.,MUTE));
   ui.add_space(4.);
   ui.horizontal_wrapped(|ui|{
    for (k,label)in [("notes","Заметки"),("skills","Навыки"),("updates","Исправления")]{
     badge(ui,&format!("{}    {}",label,v["stats"][k].as_u64().unwrap_or(0)),MINT,TURQ);
    }
   });
   ui.add_space(5.);
   card(PANEL,14).show(ui,|ui|{
    ui.set_min_width(ui.available_width());
    ui.label(title("Запомнить",16.,INK));
    ui.horizontal(|ui|{
     let w=ui.available_width();
     ui.add_sized([w-138.,34.],TextEdit::singleline(&mut self.state.remember).hint_text("Например, встречаемся по пятницам в семь").char_limit(600));
     if primary(ui,"Сохранить")&&!self.state.remember.trim().is_empty(){
      self.command(json!({"cmd":"save","body":self.state.remember}));
     }
    });
   });
   card(PANEL,14).show(ui,|ui|{
    ui.set_min_width(ui.available_width());
    ui.label(title("Научить команде",16.,INK));
    ui.label(text("Одна команда на строку, до восьми шагов. Для параметра используй {текст}.",13.,MUTE));
    let w=ui.available_width();
    ui.add_sized([w,32.],TextEdit::singleline(&mut self.state.lesson).hint_text("Название навыка").char_limit(80));
    ui.add_sized([w,56.],TextEdit::multiline(&mut self.state.sequence).hint_text("Открой браузер\nОткрой почту").char_limit(1900));
    ui.horizontal_wrapped(|ui|{
     if primary(ui,"Обучить")&&!self.state.lesson.trim().is_empty(){
      let lines=self.state.sequence.lines().map(str::trim).filter(|s|!s.is_empty()).collect::<Vec<_>>();
      self.command(json!({"cmd":"teach","name":self.state.lesson,"steps":lines}));
     }
     if key(ui,"Пример",false){self.state.lesson="Разбери входящие".into();self.state.sequence="Открой браузер\nОткрой почту\nОтсортируй письма по дате".into();}
     if key(ui,"Отменить последнее обучение",false){self.command(json!({"cmd":"undo"}));}
    });
   });
   let last=string(&self.state.result["text"]);
   if !last.is_empty(){ui.label(text(last,14.,MINT));}
   ui.add_space(5.);
   if let Some((typ,id))=self.state.forget.clone(){
    ui.horizontal_wrapped(|ui|{
     ui.label(text(format!("Удалить запись №{id}?"),14.,CORAL));
     if key(ui,"Удалить",false){self.command(json!({"cmd":"delete","type":typ,"key":id}));self.state.forget=None;}
     if key(ui,"Оставить",false){self.state.forget=None;}
    });
   }
   for (k,label,typ,field)in [("skills","Навыки","skill","name"),("notes","Заметки","note","body")]{
    ui.horizontal(|ui|{
     ui.label(title(label,16.,INK));
     if k=="notes"{
      if ui.add(TextEdit::singleline(&mut self.state.query).hint_text("Найти заметку").char_limit(120)).changed(){self.notes();}
     }
    });
    if let Some(rows)=v[k].as_array().filter(|a|!a.is_empty()){
     for item in rows{
      let id=item["id"].as_i64().unwrap_or(0);
      ui.horizontal_wrapped(|ui|{
       ui.label(text(format!("№{id}"),12.,MUTE));
       if ui.small_button("Удалить").clicked(){self.state.forget=Some((typ.into(),id));}
       let value=string(&item[field]);
       if k=="skills"&&ui.small_button("В разговор").clicked(){self.state.text=value.to_string();self.navigate(Page::Chat);}
       ui.label(text(value,14.,INK));
      });
     }
    }else{ui.label(text("Пока пусто",13.,FAINT));}
    ui.add_space(4.);
   }
  });
    }
}
