use super::*;
use crate::theme::*;
use egui::{ComboBox, Key, Label, Modifiers, Ui};
use model::money;

fn short(ui: &mut Ui, value: impl Into<String>, width: f32) {
    let value = value.into();
    ui.add_sized(
        [width, 20.],
        Label::new(text(value.clone(), 13., INK)).truncate(),
    )
    .on_hover_text(&value);
}

fn choose_column(ui: &mut Ui, pick: &mut Pick, n: usize) -> bool {
    let mut selected = pick.chosen[n];
    ui.label(text(["Ключ", "Показатель"][n], 13., MUTE));
    let width = ui.available_width().clamp(115., 198.);
    ComboBox::from_id_salt(("pair-column", n))
        .width(width)
        .truncate()
        .selected_text(
            selected
                .map(|i| pick.view.headers[i].as_str())
                .unwrap_or("Выбрать…"),
        )
        .show_ui(ui, |ui| {
            for (i, label) in pick.view.headers.iter().enumerate() {
                ui.selectable_value(&mut selected, Some(i), label);
            }
        });
    let changed = pick.chosen[n] != selected;
    pick.chosen[n] = selected;
    changed
}

fn slot_view(
    ui: &mut Ui,
    index: usize,
    entry: Option<&mut Slot>,
    edited: &mut bool,
) -> Option<Task> {
    let mut task = None;
    let buttons = ["Выбрать первый файл", "Выбрать второй файл"];
    card(PANEL, 11).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            badge(ui, ["1", "2"][index], MINT, TURQ);
            if key(ui, buttons[index], false) {
                task = Some(Task::Choose(index));
            }
            if let Some(slot) = entry.as_ref() {
                let path = slot.source.path();
                ui.add(
                    Label::new(title(
                        path.file_name().unwrap_or_default().to_string_lossy(),
                        14.,
                        INK,
                    ))
                    .truncate(),
                )
                .on_hover_text(path.to_string_lossy());
            } else {
                ui.label(text(
                    if index == 0 {
                        "Результат сохранится рядом с этим файлом."
                    } else {
                        "Можно выбрать другой формат и порядок столбцов."
                    },
                    13.,
                    MUTE,
                ));
            }
        });
        let Some(slot) = entry else {
            return;
        };
        ui.horizontal_wrapped(|ui| {
            let mut reload = false;
            if let Ok(pick) = &slot.loaded {
                ui.label(text(
                    format!(
                        "{}   ·   Строк {}{}",
                        pick.view.codec,
                        pick.view.rows,
                        if pick.view.footer {
                            "   ·   Есть итог"
                        } else {
                            ""
                        }
                    ),
                    13.,
                    MUTE,
                ));
            }
            if slot.source.kind() == "csv" {
                reload = panel::csv_controls(ui, &mut slot.layout.csv);
            } else if slot.tabs.len() > 1 {
                ui.label(text("Лист", 13., MUTE));
                if let Some(changed) = panel::sheet_controls(ui, &slot.tabs, slot.layout.tab) {
                    reload = true;
                    slot.layout.tab = changed;
                }
            }
            if reload {
                task = Some(Task::Reload(
                    index,
                    slot.source.clone(),
                    slot.layout,
                    slot.tabs.clone(),
                ));
            }
        });
        match &mut slot.loaded {
            Err(msg) => {
                ui.label(text(&*msg, 14., AMBER));
            }
            Ok(pick) => {
                ui.horizontal_wrapped(|ui| {
                    for n in 0..2 {
                        *edited |= choose_column(ui, pick, n);
                    }
                    if let Some([k, v]) = pick.fields() {
                        let example = &pick.view.sample[0];
                        short(
                            ui,
                            format!("{}   ·   {}", example[k], example[v]),
                            ui.available_width().clamp(120., 230.),
                        );
                    } else if pick.chosen.iter().all(Option::is_some) {
                        ui.label(text(
                            "Выбери разные поля и простую единицу измерения.",
                            13.,
                            AMBER,
                        ));
                    }
                });
            }
        }
    });
    task
}

fn comparison(ui: &mut Ui, preview: &Preview, follow: &mut Option<review::Request>) -> bool {
    let mut save = false;
    card(PANEL,13).show(ui,|ui|{
        ui.set_min_width(ui.available_width());
        let summary=&preview.data;
        if let Some(s)=summary.subset.as_ref(){
            ui.horizontal_wrapped(|ui|{
                ui.label(title(format!("По условию — {}",s.count),16.,MINT));
                ui.label(text(s.query.label(),14.,INK));
            });
            if s.count==0 {
                ui.label(text("Для выбранного условия совпадений нет. Письмо не требуется. Полная сверка доступна ниже.",13.,AMBER));
            } else if s.query.draft {
                ui.label(text("После сохранения книги покажу черновик. В письме будут условие и число строк. Отправки нет.",13.,MINT));
            } else {
                ui.label(text("Подходящие строки — на листе «Отбор». Полная сверка остаётся в той же книге.",13.,MUTE));
            }
        }
        ui.horizontal_wrapped(|ui|{
            ui.label(title(if summary.subset.is_some(){"Все строки"}else{"Итоги по строкам"},16.,INK));
            badge(ui,if summary.unit.is_empty(){"Одинаковые единицы"}else{&summary.unit},MINT,TURQ);
            if summary.review>0 {ui.label(title(format!("Всего замечаний — {}",summary.review),15.,AMBER));}
            else{ui.label(title("Расхождений нет",15.,MINT));}
        });
        ui.horizontal_wrapped(|ui|{
            for (i,&amount) in summary.totals.iter().enumerate(){
                ui.label(text(["Первая","Вторая","Вторая минус первая"][i],13.,MUTE));
                ui.label(title(money(amount),15.,if i==2&&amount!=Some(0){AMBER}else{INK}));
            }
        });
        if summary.totals[2].is_none(){ui.label(text("Пропущенное или нераспознанное число не заменяю нулём. Неполный итог скрыт.",13.,AMBER));}
        *follow=review::offer(ui,preview.discrepancies());
        ui.horizontal_wrapped(|ui|{
            for (name,count) in summary.reasons(){
                ui.label(text(format!("{name} — {count}"),13.,if name=="Совпало"{MINT}else{INK}));
            }
        });
        let out=preview.destination.output();
        ui.horizontal_wrapped(|ui|{
            save=primary(ui,"Сохранить сопоставление");
            let name=out.file_name().unwrap_or_default().to_string_lossy();
            ui.add(Label::new(text(format!("В папке «Сверка Shiro»   ·   {name}"),13.,MUTE)).truncate()).on_hover_text(out.to_string_lossy());
        });
        ui.label(text("Новая книга содержит ключи, номера строк, оба значения и разницы. Повторные ключи показаны отдельно.",13.,MUTE));
        if summary.sample.is_empty(){return}
        ui.add_space(3.);
        let width=ui.available_width();
        let units=[0.21,0.25,0.18,0.18,0.18];
        let widths=units.map(|t|t*(width-4.*ui.spacing().item_spacing.x).max(400.));
        egui::ScrollArea::horizontal().id_salt("pair-details").show(ui,|ui|{
            ui.horizontal(|ui|{
                for (name,w) in ["Ключ","Результат","Первая","Вторая","Разница"].into_iter().zip(widths){
                    ui.add_sized([w,20.],Label::new(text(name,13.,MUTE)).truncate());
                }
            });
            for row in summary.sample.iter(){
                ui.horizontal(|ui|{
                    for (index,w) in [0,1,4,5,6].into_iter().zip(widths){
                        let v=row[index].as_str();
                        let display=if v.is_empty(){"—"}else{v};
                        ui.add_sized([w,20.],Label::new(text(display,13.,INK)).truncate()).on_hover_text(format!("Строки в выгрузках — {} и {}. Значение — {display}",row[2],row[3]));
                    }
                });
            }
        });
        ui.label(text(if summary.subset.is_some(){"Показано до десяти строк, подходящих под условие."}else{"Показаны первые десять результатов или меньше. Сначала идут расхождения."},12.,MUTE));
    });
    save
}

fn finished(ui: &mut Ui, saved: &mut Saved, message: &mut String) -> (bool, bool) {
    let path = saved.book.path();
    let mut more = false;
    let mut write = false;
    card(TURQ, 13).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(title(
            if saved.message.is_some() {
                "Книга и черновик проверены"
            } else {
                "Новая книга проверена"
            },
            17.,
            MINT,
        ));
        ui.label(text(
            format!(
                "Сверка Shiro   ·   {}",
                path.file_name().unwrap_or_default().to_string_lossy()
            ),
            14.,
            INK,
        ))
        .on_hover_text(path.to_string_lossy());
        if let Some(path) = saved.message.as_ref() {
            ui.label(text(
                format!(
                    "На диске   ·   {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                ),
                14.,
                INK,
            ));
        }
        ui.horizontal_wrapped(|ui| {
            if key(ui, "Показать папку", false) {
                if let Some(dir) = path.parent() {
                    if let Err(error) = crate::local::folder(dir) {
                        *message = error;
                    }
                }
            }
            more = key(ui, "К сравнению", false);
            if saved.draft.is_some()
                && saved.message.is_none()
                && !saved.preview
                && saved.book.destination().is_some()
            {
                saved.preview = primary(ui, "Подготовить письмо");
            }
        });
        if saved.draft.is_none() {
            ui.label(text(
                match saved.selection {
                    Some((_, 0)) => {
                        "Условию не подошла ни одна строка. Сохранена полная сверка, письма нет."
                    }
                    Some(_) => "В книгу добавлен лист «Отбор». В запросе нет просьбы о письме.",
                    None => "Расхождений нет. Письмо с итогами проверки не требуется.",
                },
                14.,
                INK,
            ));
        } else if saved.message.is_none() && saved.book.destination().is_none() {
            ui.label(text("В папке закончились свободные имена писем.", 14., INK));
        }
    });
    if saved.preview {
        if let Some((letter, _)) = &saved.draft {
            card(PANEL,14).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui|{
                    ui.label(title("Черновик письма",16.,INK));
                    badge(ui,"Без отправки",MINT,TURQ);
                    ui.label(text("Получателя нет",13.,MUTE));
                });
                ui.label(title(&letter.subject,15.,INK));
                ui.label(text(&letter.body,14.,INK));
                ui.label(text(if saved.selection.is_some(){"Во вложении «Сверка.xlsx» — только категория и число строк. Условие отбора есть в тексте письма."}else{"Вложение «Сверка.xlsx» содержит только причины и число записей. В нём нет кодов, сумм, имён файлов и исходных строк."},14.,MINT));
                ui.horizontal_wrapped(|ui|{
                    write=primary(ui,"Сохранить черновик EML");
                    if key(ui,"Свернуть",false){saved.preview=false;}
                });
            });
        }
    }
    (more, write)
}

impl Panel {
    pub(in crate::deskwork::sheet) fn ui(&mut self, ui: &mut Ui, free: bool) -> bool {
        if !self.expanded {
            return false;
        }
        // На узких окнах строка отбора и весь лист проверки должны быть
        // достижимы. При переходе к книге и письму начинаем с заголовка.
        egui::ScrollArea::vertical()
            .id_salt((
                "pair-screen",
                self.saved.is_some(),
                self.preview.is_some(),
                self.active(),
                self.example.count(),
                self.review.is_some(),
            ))
            .min_scrolled_height(0.)
            .auto_shrink([false, false])
            .show(ui, |ui| self.contents(ui, free))
            .inner
    }
    fn contents(&mut self, ui: &mut Ui, free: bool) -> bool {
        let ctx = ui.ctx().clone();
        let mut close = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
        let open = ctx.input_mut(|i| i.consume_key(Modifiers::CTRL, Key::O));
        ui.horizontal_wrapped(|ui| {
            close |= key(ui, "Назад", false);
            ui.label(title("Сравнение двух выгрузок", 19., INK));
            badge(ui, "Локально", MINT, TURQ);
            if self.example.present()
                && free
                && !self.active()
                && !self.voice.pending()
                && key(ui, "Забыть выбор", false)
            {
                self.forget();
            }
            if self.example.count() == 2 {
                ui.label(text("Два примера", 13., MINT));
            }
            if self.active() {
                ui.spinner();
                ui.label(text(self.progress, 13., MUTE));
            }
        });
        if close {
            if self.review.take().is_none() {
                self.clear();
            }
            return true;
        }
        if free {
            let dropped = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .take(3)
                    .map(|f| egui::DroppedFile {
                        path: f.path.clone(),
                        ..Default::default()
                    })
                    .collect::<Vec<_>>()
            });
            if !dropped.is_empty() {
                self.load_drop(&ctx, &dropped);
            } else if open && !self.active() {
                self.start(&ctx, Task::Choose(self.choose_slot()));
            }
        }
        if !self.message.is_empty() {
            ui.label(text(&self.message, 14., AMBER));
        }
        if self.active() || !free {
            self.review = None;
            return true;
        }
        if self.review.is_some() {
            self.confirmation(ui);
            return true;
        }
        let mut task = None;
        if let Some(saved) = self.saved.as_mut() {
            let (more, write) = finished(ui, saved, &mut self.message);
            if more {
                self.reset();
            } else if write {
                let saved = self.saved.take().unwrap();
                self.start(&ctx, Task::Write(saved));
            } else {
                self.review = review::offer(ui, saved.discrepancies);
            }
            return true;
        }
        ui.label(text("Перетащи две копии до 1 МиБ каждая. Ctrl+O заполняет свободное место, затем заменяет первый файл.",13.,MUTE));
        let mut edit = false;
        for (index, slot) in self.slots.iter_mut().enumerate() {
            let change = ui
                .push_id(index, |ui| slot_view(ui, index, slot.as_mut(), &mut edit))
                .inner;
            task = change.or(task);
            ui.add_space(3.);
        }
        if task.is_some() {
            self.reset();
        } else if edit {
            self.changed_columns();
        }
        let [Some(a), Some(b)] = self
            .slots
            .each_ref()
            .map(|s| s.as_ref().and_then(|slot| slot.loaded.as_ref().ok()))
        else {
            if let Some(task) = task {
                self.start(&ctx, task);
            }
            ui.label(text("Сопоставление идёт по точному ключу. Для кодов с нулями в начале выбирай текстовый столбец. Регистр и пробелы важны.",13.,MUTE));
            return true;
        };
        if self.voice.pending() {
            ctx.request_repaint_after(Duration::from_millis(200));
            ui.horizontal_wrapped(|ui| {
                ui.label(text(
                    "Слушаю. Назови показатели или условие, например «В письмо только дубли».",
                    14.,
                    MINT,
                ));
                if key(ui, "Прервать диктовку", false) {
                    self.cancel_voice()
                }
            });
            return true;
        }
        self.editor = Some(ctx.clone());
        let request = filter(
            ui,
            &mut self.request,
            a,
            b,
            &mut self.preview,
            &mut self.message,
            &mut self.voice,
        );
        if self.voice.pending() {
            self.forget_editor();
            ctx.request_repaint();
            return true;
        }
        if let Ok(goal) = &request {
            if let Some([i, j]) = goal.fields {
                let apply = card(TURQ, 10)
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        if goal.inverted {
                            ui.label(title(
                                "Сначала назван второй файл. Проверь порядок ниже",
                                15.,
                                AMBER,
                            ));
                        } else if goal.approximate {
                            ui.label(title(
                                "Похожие названия. Проверь оба показателя",
                                15.,
                                AMBER,
                            ));
                        } else {
                            ui.label(title("Показатели по запросу", 15., MINT));
                        }
                        ui.label(text(
                            format!(
                                "1   {}     ·     2   {}",
                                a.view.headers[i], b.view.headers[j]
                            ),
                            14.,
                            INK,
                        ));
                        ui.horizontal_wrapped(|ui| {
                            let apply = key(ui, "Выбрать показатели", false);
                            ui.label(text(
                                "Ключи останутся прежними. Сравнение запускается отдельно.",
                                13.,
                                MUTE,
                            ));
                            apply
                        })
                        .inner
                    })
                    .inner;
                if apply {
                    self.apply_intent(goal);
                    ctx.request_repaint();
                }
                return true;
            }
        }
        if self.preview.is_none() && task.is_none() && self.example.present() {
            if self.example.applied() {
                ui.label(text(
                    "Применён прошлый выбор. Сверь названия с примерами значений перед расчётом.",
                    13.,
                    MINT,
                ));
            } else if let Some(proposed) = self.example.proposal().or(self.example.mixed()) {
                let different = self.example.mixed().is_some();
                let apply=card(if different {PANEL} else {TURQ},10).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    if different {
                        ui.label(title("Поля из двух примеров. Это одна и та же сверка?",15.,AMBER));
                    } else {
                        ui.label(title("По прошлому выбору",15.,MINT));
                    }
                    for (i,pick) in [a,b].into_iter().enumerate(){
                        let [k,v]=proposed[i];
                        ui.label(text(format!("{}   Ключ «{}»   ·   Показатель «{}»",i+1,pick.view.headers[k],pick.view.headers[v]),14.,INK));
                    }
                    let matches=[a,b].into_iter().zip(proposed).all(|(p,x)|p.fields()==Some(x));
                    if matches && !different {
                        ui.label(text("Эти поля уже выбраны. Проверь их на примерах выше.",13.,MUTE));
                        false
                    }else{
                        ui.horizontal_wrapped(|ui|{
                            let apply=key(ui,if different {"Да, выбрать эти поля"} else {"Применить выбор"},false);
                            ui.label(text("Изменю четыре поля. Сравнение и сохранение запускаются отдельно.",13.,MUTE));
                            apply
                        }).inner
                    }
                }).inner;
                if apply {
                    if different {
                        self.apply_example(true);
                    } else {
                        self.accept_example();
                    }
                    ctx.request_repaint();
                    return true;
                }
            } else if !self.suggested && !edit {
                ui.label(text(
                    "Не переношу прошлый выбор. Проверь единицы и подбери поля в этой паре.",
                    13.,
                    MUTE,
                ));
                if let Some(reason) = self.example.status() {
                    ui.label(text(reason, 14., AMBER));
                }
            }
        }
        if self.preview.is_none()
            && task.is_none()
            && self.root.join("models/office_pair.json").is_file()
        {
            ui.horizontal_wrapped(|ui| {
                if self.suggested {
                    badge(ui, "Подсказка модели", MINT, TURQ);
                    ui.label(text(
                        "Проверь ключ и показатель в обеих таблицах. Можно изменить выбор.",
                        13.,
                        INK,
                    ));
                } else {
                    if key(ui, "Подобрать по данным", false) {
                        task = Some(Task::Suggest(Box::new([a.clone(), b.clone()])));
                    }
                    ui.label(text(
                        "Модель ищет совпадения по строкам. Текущий выбор может измениться.",
                        13.,
                        MUTE,
                    ));
                }
            });
        }
        if let (Some([_, i]), Some([_, j])) = (a.fields(), b.fields()) {
            if a.implicit() || b.implicit() {
                if ui.checkbox(&mut self.confirmed,text("Проверил единицы измерения. Оба столбца используют одинаковый масштаб.",14.,INK)).changed(){self.preview=None;}
            }
            let same = a.implicit() || b.implicit() || a.view.units[i] == b.view.units[j];
            if !same {
                ui.label(text(
                    "Единицы измерения различаются. Укажи сопоставимые столбцы.",
                    14.,
                    AMBER,
                ));
            } else if self.preview.is_none() && task.is_none() {
                ui.horizontal_wrapped(|ui| {
                    let enabled = self.example.mixed().is_none()
                        && request.is_ok()
                        && (!(a.implicit() || b.implicit()) || self.confirmed);
                    if ui
                        .add_enabled_ui(enabled, |ui| primary(ui, "Сравнить строки"))
                        .inner
                    {
                        task = Some(Task::Compare(
                            Box::new([a.clone(), b.clone()]),
                            self.confirmed,
                            request.ok().and_then(|goal| goal.query),
                        ));
                    }
                    ui.label(text(
                        "Проверь выбранные заголовки. Регистр и нули в начале ключа важны.",
                        13.,
                        MUTE,
                    ));
                });
            }
        }
        if let Some(result) = &self.preview {
            if comparison(ui, result, &mut self.review) {
                task = self.preview.take().map(Task::Save);
            } else if example::Example::can_learn(a, b, result) {
                let (add, replace) = ui.horizontal_wrapped(|ui| {
                    let add = self.example.may_extend() && key(ui, "Запомнить второй вариант", false);
                    let label = match self.example.count() {
                        0 => "Запомнить выбор",
                        1 => "Заменить выбор",
                        _ => "Заменить оба примера"
                    };
                    let replace = key(ui, label, false);
                    let notice = "Только до выхода из сравнения. Учту заголовки и единицы, без значений строк.";
                    ui.label(text(notice,13.,MUTE));
                    (add, replace)
                }).inner;
                if add || replace {
                    if add {
                        self.learn_example(true);
                    } else {
                        self.learn();
                    }
                    ctx.request_repaint();
                }
            }
        }
        if let Some(task) = task {
            self.start(&ctx, task);
        }
        true
    }
}

fn filter(
    ui: &mut Ui,
    field: &mut String,
    a: &Pick,
    b: &Pick,
    preview: &mut Option<Box<Preview>>,
    message: &mut String,
    voice: &mut dictate::Voice,
) -> Result<intent::Intent, &'static str> {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        let width = ui.available_width();
        let speak = field.is_empty() && voice.visible() && preview.is_none();
        let id = egui::Id::new("shiro-pair-condition");
        let input = ui.add(
            egui::TextEdit::singleline(field)
                .char_limit(512)
                .id(id)
                .hint_text("Сравни цену и тариф. В письмо только разницы больше 100 ₽")
                .desired_width((width - if speak { 183. } else { 117. }).max(220.)),
        );
        changed |= input.changed();
        if input.clicked() {
            input.request_focus();
        }
        if !field.is_empty() && key(ui, "Очистить", false) {
            field.clear();
            ui.ctx().memory_mut(|m| m.surrender_focus(id));
            ui.ctx()
                .data_mut(|data| data.remove::<egui::text_edit::TextEditState>(id));
            changed = true;
        } else if speak
            && field.is_empty()
            && !changed
            && ui
                .add_enabled_ui(voice.ready(), |ui| key(ui, "Сказать условие", false))
                .inner
        {
            voice.arm(a, b);
            message.clear();
        }
    });
    let fields = a.fields().zip(b.fields());
    let query = intent::interpret(field, [a, b]).and_then(|goal| {
        if let (None, Some(q), Some(([_, i], [_, j]))) = (goal.fields, &goal.query, fields) {
            if !q.units_match(&a.view.units[i], &b.view.units[j]) {
                return Err("Для порога нужна та же явная единица в обоих заголовках.");
            }
        }
        Ok(goal)
    });
    match query.as_ref() {
        Ok(intent::Intent { query: Some(q), .. }) => {
            let mode = if q.draft {
                "Если есть строки, покажу черновик."
            } else {
                "Только книга."
            };
            ui.label(text(format!("{}   ·   {mode}", q.label()), 13., MINT));
        }
        Err(error) => {
            ui.label(text(*error, 13., AMBER));
        }
        Ok(intent::Intent {
            query: None,
            fields: None,
            ..
        }) if preview.is_none() => {
            ui.horizontal_wrapped(|ui| {
                ui.label(text("Примеры", 12., MUTE));
                for (label, example) in [
                    ("Порог", "В письмо только разницы больше 100 ₽"),
                    ("Нет во второй", "Покажи, чего нет во второй таблице"),
                    ("Дубли", "В письмо только дубли"),
                ] {
                    if ui.link(label).clicked() {
                        *field = example.to_owned();
                        changed = true;
                    }
                }
            });
        }
        _ => (),
    }
    if changed {
        *preview = None;
        message.clear();
        ui.ctx().request_repaint();
        return Err(condition::HELP);
    }
    query
}
