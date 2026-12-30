use super::*;
use crate::theme::*;
use egui::*;

fn short(ui: &mut Ui, value: impl Into<String>, color: Color32) {
    let s = value.into();
    ui.add(Label::new(text(s.clone(), 13., color)).truncate())
        .on_hover_text(s);
}

fn value(v: &str) -> &str {
    if v.is_empty() {
        "—"
    } else {
        v
    }
}

pub(super) fn csv_controls(ui: &mut Ui, current: &mut Csv) -> bool {
    let previous = *current;
    ui.label(text("Разделитель", 13., MUTE));
    let label = |sep| match sep {
        CsvDelimiter::Auto => "Авто",
        CsvDelimiter::Semicolon => "Точка с запятой",
        CsvDelimiter::Comma => "Запятая",
        CsvDelimiter::Tab => "Табуляция",
    };
    ComboBox::from_id_salt("csv-separator")
        .width(155.)
        .selected_text(label(current.separator))
        .show_ui(ui, |ui| {
            for sep in [
                CsvDelimiter::Auto,
                CsvDelimiter::Semicolon,
                CsvDelimiter::Comma,
                CsvDelimiter::Tab,
            ] {
                ui.selectable_value(&mut current.separator, sep, label(sep));
            }
        });
    ui.checkbox(&mut current.legacy, text("Windows-1251", 13., INK));
    *current != previous
}

pub(super) fn sheet_controls(ui: &mut Ui, tabs: &[String], chosen: usize) -> Option<usize> {
    let mut tab = chosen;
    ComboBox::from_id_salt("sheet-picker")
        .width(ui.available_width().min(210.))
        .truncate()
        .selected_text(&tabs[chosen])
        .show_ui(ui, |ui| {
            for (n, name) in tabs.iter().enumerate() {
                ui.selectable_value(&mut tab, n, name);
            }
        });
    (tab != chosen).then_some(tab)
}

fn worth_summing(name: &str) -> bool {
    let name = name.to_lowercase();
    [
        "сумм",
        "итог",
        "стоим",
        "расход",
        "платёж",
        "платеж",
        "заказов",
        "объём",
        "объем",
        "выручк",
        "кол-во",
        "количеств",
        "приход",
        "продаж",
        "доход",
        "возврат",
        "amount",
        "quantity",
        "total",
    ]
    .iter()
    .any(|part| name.contains(part))
}

impl Sheet {
    pub(in crate::deskwork) fn available(&self) -> bool {
        self.root.is_absolute()
            && self.root.join("integrations/office/totals.py").is_file()
            && super::super::edge::python(&self.root).is_some()
    }
    pub(in crate::deskwork) fn welcome(&mut self, ui: &mut Ui, free: bool) {
        if !self.available() {
            return;
        }
        card(PANEL, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                badge(ui, "Свой файл", MINT, TURQ);
                ui.label(title("Суммы и расхождения", 16., INK));
                if ui
                    .add_enabled_ui(free, |ui| primary(ui, "Сверить таблицу"))
                    .inner
                {
                    self.expanded = true;
                }
                if free
                    && self.root.join("integrations/office/reconcile.py").is_file()
                    && key(ui, "Сравнить два файла", false)
                {
                    self.pair.open();
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled_ui(free && !self.active(), |ui| key(ui, "Из папки", false))
                    .inner
                {
                    self.expanded = true;
                    self.start(ui.ctx(), Action::List(None));
                }
                ui.label(text(
                    "Перетащи папку, CSV, XLSX или EML. Открыть файл — Ctrl+O.",
                    13.,
                    MUTE,
                ));
            });
        });
        ui.add_space(4.);
    }
    pub(in crate::deskwork) fn ui(&mut self, ui: &mut Ui, free: bool) -> bool {
        let free = free && !self.training_only;
        if !self.available() && !self.expanded {
            return false;
        }
        let ctx = ui.ctx().clone();
        let two = !self.expanded
            && free
            && !self.active()
            && ctx.input(|i| i.raw.dropped_files.len() == 2);
        if two && self.root.join("integrations/office/reconcile.py").is_file() {
            self.pair.open();
        }
        if !self.training_only && self.pair.ui(ui, free) {
            if free && !self.active() && !self.global.stopped() {
                if let Some((source, tab, csv)) = self.pair.take_confirmed() {
                    self.stop();
                    self.expanded = true;
                    self.csv = csv;
                    self.start(&ctx, Action::ReviewCopy(source, tab));
                }
            }
            return true;
        }
        let dropped = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .take(2)
                .map(|v| DroppedFile {
                    path: v.path.clone(),
                    ..Default::default()
                })
                .collect::<Vec<_>>()
        });
        let hover = ctx.input(|i| !i.raw.hovered_files.is_empty());
        let open = ctx.input_mut(|i| i.consume_key(Modifiers::CTRL, Key::O));
        if !dropped.is_empty() && free {
            self.drop_input(&ctx, &dropped);
        } else if open && free && self.job.is_none() {
            self.expanded = true;
            self.start(&ctx, Action::Pick);
        }
        if !self.expanded {
            return false;
        }
        let close = ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape));
        let mut back = close && !self.lesson.visible();
        if close {
            self.lesson.close();
        }
        let mut pick = false;
        let mut save = false;
        let mut draft = false;
        let mut destination = None;
        let mut document = None;
        let mut change = None;
        let mut folder_action = None;
        let active = self.job.is_some();
        ui.horizontal_wrapped(|ui| {
            back |= key(ui, "Назад", false);
            ui.label(title("Сверка таблицы", 19., INK));
            if self.training_only {
                badge(ui, "Локально", MINT, TURQ);
            } else {
                ui.checkbox(&mut self.spoken.enabled,text("Голос",13.,INK))
                    .on_hover_text("Коротко сообщать о сверке и сохранении. Нужен включённый голос Ши́ро. Без чтения имён и сумм.");
            }
            pick = ui
                .add_enabled_ui(free && !active, |ui| {
                    key(ui, "Выбрать файл    Ctrl+O", false)
                })
                .inner;
            if free && !active && key(ui, "Из папки", false) {
                folder_action = Some(Action::List(None));
            }
        });
        if back {
            self.stop();
            return true;
        }
        if let Some(browse) = folder_action.take() {
            self.start(&ctx, browse);
            return true;
        }
        if pick {
            self.start(&ctx, Action::Pick);
            return true;
        }
        ui.add_space(5.);
        if !self.status.is_empty() {
            ui.label(text(&self.status, 14., AMBER));
        }
        if self.transfer.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label(text(
                    "В памяти одна правка для следующей таблицы",
                    13.,
                    MINT,
                ));
                if key(ui, "Отменить перенос", false) {
                    self.forget_transfer();
                }
            });
        }
        if active {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(text(
                    if self.folder.listing {
                        "Проверяю список файлов в выбранной папке…"
                    } else if self.folder.moving {
                        "Сверяю файлы и имя папки перед переносом…"
                    } else if self.drafting {
                        "Проверяю источник, книгу и письмо с вложением…"
                    } else if self.windows {
                        "Читаю временные окна Calc и Writer. Они закроются сами…"
                    } else if let Some(request) = self.reporting.as_ref() {
                        request.status()
                    } else if self.writing {
                        "Проверяю данные повторно и сохраняю новую книгу…"
                    } else {
                        "Читаю только выбранную таблицу…"
                    },
                    14.,
                    MINT,
                ));
                if let Some(statement::Step::View(close) | statement::Step::Proof(close)) =
                    self.reporting.as_ref()
                {
                    if key(ui, "Закрыть просмотр", false) {
                        close.stop();
                    }
                }
                if key(ui, "Остановить    F9", false) {
                    self.stop();
                }
            });
            return true;
        }
        if self.folder.has_catalog() {
            if let Some(action) = self
                .folder
                .choose(ui, self.root.join("models/office_choice.npz").is_file())
            {
                self.start(&ctx, action);
            }
            return true;
        }
        if hover {
            self.vision.cancel();
        }
        self.vision.banner(ui);
        let mut navigation = vision::Navigate::default();
        if let Some(plan) = self.preview.as_mut() {
            if !hover && plan.view.columns.len() > 8 && !plan.selected.is_empty() {
                navigation = self.vision.navigate(ui, plan);
                if plan.selected.is_empty() {
                    self.status.clear();
                }
            }
        }
        let reviewing = self.vision.sweeping();
        let version = self
            .preview
            .as_ref()
            .map(|p| (p.source.digest(), p.view.sheet));
        let statement = self.saved.as_ref().is_some_and(|r| r.statement.visible());
        let screen_id = if statement {
            "sheet-statement"
        } else {
            "sheet-view"
        };
        ScrollArea::vertical().id_salt((screen_id,version)).animated(false).enable_scrolling(!reviewing).auto_shrink([false,false]).show(ui,|ui|{
            if hover {
                card(TURQ,14).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Отпусти один файл для новой сверки",16.,MINT));
                });
                return;
            }
            if self.folder.receipt.is_some() && !statement && !self.saved.as_ref().is_some_and(|report|report.preview) {
                folder_action=self.folder.actions(ui,&mut self.status);
                if self.folder.confirm || self.folder.moved || folder_action.is_some()
                    || self.saved.is_none() && self.written.is_none() && self.outbox.is_none(){return;}
            }
            if let Some(view)=self.outbox.as_ref(){
                if view.ui(ui) && !self.training_only {
                    if let Some(view)=self.outbox.take(){
                        folder_action=Some(Action::PairWindows(view,self.folder.receipt.clone()));
                    }
                }
                return;
            }
            if let Some((path,mail))=self.written.as_ref(){
                card(TURQ,15).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Книга и черновик проверены",17.,MINT));
                    ui.label(text(draft::shown(path,self.training_only),14.,INK));
                    if self.folder.receipt.as_ref().is_some_and(|r|r.includes_word()) {
                        ui.label(text("В письме «Sverka.xlsx» и «Otchet.docx». Для повторной проверки перетащи EML сюда.",14.,MINT));
                        if let Some(group)=self.folder.receipt.as_ref(){
                            if !self.training_only && key(ui,"Сверить оба вложения",false){
                                folder_action=Some(Action::Reopen(group.clone()));
                            }
                        }
                    } else if self.folder.receipt.as_ref().is_some_and(|r|r.has_statement()) {
                        ui.label(text("Отчёт Word сохранён рядом. В письмо он не вложен.",14.,MINT));
                    }
                    ui.label(text(draft::shown(mail,self.training_only),14.,INK));
                    ui.label(text("Отправки не было. Адресат не задан. Исходный файл не изменён.",13.,INK));
                    if key(ui,"Показать папку",false) && !self.training_only {
                        if let Some(folder)=path.parent(){
                            self.status=crate::local::folder(folder).err().unwrap_or_default();
                        }
                    }
                });
                return;
            }
            if let Some(report)=self.saved.as_mut(){
                draft=report.ui(ui,&mut self.status,self.training_only,&mut document,&mut self.spoken);
                self.editor_ctx=(report.preview || report.statement.visible()).then(||ctx.clone());
                return;
            }
            if let Some(file) = self.retry.as_ref() {
                card(PANEL,15).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    short(ui,file.source.path().display().to_string(),LILAC);
                    ui.horizontal_wrapped(|ui| {
                        if file.names.is_empty() {
                            if csv_controls(ui, &mut self.csv) {
                                change = Some((file.source.clone(), file.sheet));
                            }
                        } else {
                            ui.label(text("Выбери другой лист",14.,INK));
                            if let Some(tab) = sheet_controls(ui, &file.names, file.sheet) {
                                change = Some((file.source.clone(), tab));
                            }
                        }
                    });
                    ui.label(text("При смене настроек заново проверю тот же файл. После редактирования открой его ещё раз.",13.,MUTE));
                });
                return;
            }
            let Some(plan)=self.preview.as_mut() else {
                card(PANEL,18).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Перетащи сюда CSV, XLSX или EML",18.,INK));
                    ui.label(text("Выбери один файл до 1 МиБ с локального диска. Оригинал останется без изменений.",14.,MUTE));
                    ui.label(text("Для отчёта Word выбери «Отдельная папка с отменой» перед сохранением книги.",13.,MINT));
                    ui.label(text("Из письма можно прочитать одну таблицу CSV или XLSX в Base64. В исходном черновике Ши́ро с двумя вложениями можно сверить сводку и отчёт Word.",13.,MUTE));
                    ui.add_space(9.);
                    ui.label(title("Что будет проверено",15.,MINT));
                    ui.label(text("Ши́ро покажет суммы по столбцам, пропущенные числа и отклонения от строки «Итого». Ты выберешь, какие столбцы включить в новую книгу.",14.,INK));
                    ui.add_space(7.);
                    ui.label(text("Нужны заголовки в первой строке, до 4 094 строк и 40 столбцов. Для CSV подходят разделители «точка с запятой», «запятая» и табуляция.",13.,MUTE));
                    ui.label(text("Понимаю 1 230,50 ₽ и 1230.50. До двух знаков после запятой. Пропуски не заменяю нулём.",13.,MUTE));
                    ui.add_space(6.);
                    ui.label(text("По умолчанию CSV читается как UTF-8 или UTF-16 с отметкой порядка байтов. После выбора файла можно указать Windows-1251.",12.,MUTE));
                });
                return;
            };
            let v=&plan.view;
            card(PANEL,12).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                if v.document.is_some(){
                    self.lesson.link(ui,v,self.vision.busy());
                }else{
                    short(ui,plan.source.path().display().to_string(),LILAC);
                }
                let from_mail=plan.source.kind()=="eml";
                let is_csv=plan.source.kind()=="csv" || from_mail && v.codec.starts_with("EML · CSV · ");
                ui.horizontal_wrapped(|ui|{
                    ui.label(text(format!("{}   ·   Строк данных — {}",v.codec,v.row_count),13.,INK));
                    if v.sheets.len()>1 {
                        if let Some(tab) = sheet_controls(ui, &v.sheets, v.sheet) {
                            change=Some((plan.source.clone(),tab));
                        }
                    }else if !is_csv{
                        ui.label(text(format!("Лист «{}»",v.sheets[v.sheet]),13.,MUTE));
                    }
                    if is_csv && csv_controls(ui, &mut self.csv){
                        change=Some((plan.source.clone(),v.sheet));
                    }
                });
                if v.document.is_some(){
                    ui.label(text("Вложение «Таблица.xlsx». Проверяю столбцы по снимку этого окна. Сохранение только по кнопке.",13.,MUTE));
                } else if v.png_attachment {
                    ui.label(text("В письме есть PNG. После записи книги можно отдельно сверить сумму. Снимок пока не открыт.",13.,MINT));
                }else if from_mail {
                    ui.label(text("Читаю только таблицу из письма. В новый черновик не перенесу адреса, тему и текст письма.",13.,MUTE));
                }
                ui.label(text(if v.has_total{"Разница = сумма строк − прежний итог. Пропущенные значения требуют сверки."}else{"Итоговая строка не найдена. Считаю все строки после заголовка."},13.,MUTE));
            });
            ui.add_space(3.);
            ui.horizontal_wrapped(|ui|{
                let v=&plan.view;
                ui.label(title("Какие суммы включить",15.,INK));
                if key(ui,"Предложить",false){
                    self.vision.cancel();
                    plan.selected=v.columns.iter().filter(|x|x.bad==0 && worth_summing(&x.name)).map(|x|x.index).collect();
                    self.status=if plan.selected.is_empty(){"По заголовкам неясно, какие столбцы складывать. Отметь их вручную.".into()}else{String::new()};
                }
                if v.columns.len()<=8 && !plan.selected.is_empty() && key(ui,"Снять отметки",false){self.vision.cancel();plan.selected.clear();self.status.clear();}
                if free && v.document.is_none() && self.root.join("models/office_choice.npz").is_file() {
                    self.vision.column_button(ui,plan);
                }
            });
            let heading=ui.next_widget_position();
            let request=self.vision.controls(ui,&self.root,plan.selected.is_empty());
            let by_amount=self.vision.with_amounts();
            let mut focus=match navigation{
                vision::Navigate::Query=>Some(heading),
                _=>None
            };
            let mut rows=vision::Rows::default();
            let v=&plan.view;
            for c in &v.columns{
                card(PANEL,9).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    let mut marked=plan.selected.contains(&c.index);
                    let color=match c.state.as_str(){"Расхождение"|"Нет итога"|"Итог не число"=>AMBER,"Совпало" if !by_amount=>MINT,_ if c.bad!=0=>CORAL,_=>LILAC};
                    ui.horizontal_wrapped(|ui|{
                        let box_response=ui.add_enabled(c.bad==0,Checkbox::new(&mut marked,text(&c.name,15.,INK)));
                        rows.record(ui,c.index,&box_response);
                        if navigation==vision::Navigate::Column(c.index){focus=Some(box_response.rect.center());}
                        if box_response.changed(){
                            self.vision.manual();
                            plan.selected.retain(|x|*x!=c.index);
                            if marked {plan.selected.push(c.index);plan.selected.sort_unstable();}
                            self.status.clear();
                        }
                        ui.add_space(7.);
                        ui.label(text(&c.state,13.,color));
                        if c.bad==0{
                            // Сотые не нужны для проверенных целых количеств.
                            // U+2212 отсутствует в нашем жирном шрифте.
                            let shown=c.total.replace('−',"-");
                            let shown=if by_amount && c.amount_unit=="шт" {
                                shown.strip_suffix(",00").unwrap_or(&shown).replace(' ',"")
                            } else { shown };
                            let number=ui.label(title(shown,16.,MINT));
                            if by_amount {
                                rows.include_total(ui,&number);
                            }
                            if v.has_total{
                                ui.label(text(format!("Было {}    Разница {}",value(&c.before),value(&c.delta)),13.,MUTE));
                            }
                        }
                    });
                    if c.bad>0{
                        let rows=c.examples.iter().map(|i|i.to_string()).collect::<Vec<_>>().join(", ");
                        ui.label(text(format!("Нет числа в {} из {} строк. Проверь строки {}.",c.bad,v.row_count,rows),13.,CORAL));
                    }
                });
            }
            if let Some(status)=self.vision.tick(ui,rows,request,&self.root,&self.global,plan){
                self.status=status;
            }
            let can_save=self.vision.feedback(ui,plan,&mut self.status);
            let mut preview=self.vision.next_step(plan);
            let differences=plan.diff_count();
            let v=&plan.view;
            ui.add_space(5.);
            if navigation==vision::Navigate::Save{
                focus=Some(ui.next_widget_position());
            }
            if let Some(point)=focus{
                ui.scroll_to_rect(Rect::from_center_size(point,vec2(2.,38.)),Some(Align::Center));
            }
            card(ROW,12).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                if v.document.is_some(){
                    short(ui,format!("Сверка Shiro   /   {}",plan.source.output().file_name().unwrap_or_default().to_string_lossy()),LILAC);
                }else{
                    short(ui,plan.source.output().display().to_string(),LILAC);
                }
                if plan.source.from_folder(){
                    let selected=v.columns.iter().filter(|x|plan.selected.contains(&x.index))
                        .map(|x|format!("{} — {}",x.name,x.total)).collect::<Vec<_>>();
                    if !selected.is_empty(){
                        ui.label(text(selected.join("    ·    "),14.,MINT));
                    }
                }
                ui.label(text("В новую книгу войдут значения выбранного листа и отдельный лист сравнения. Оформление и формулы не переносятся. Существующие файлы останутся на месте.",13.,MUTE));
                ui.horizontal_wrapped(|ui|{
                    if let Some(mut separate)=plan.source.direct_mode(){
                        let response=ui.add_enabled_ui(can_save && change.is_none(),|ui|
                            ui.checkbox(&mut separate,text("Отдельная папка с отменой",14.,INK))).inner;
                        if response.changed(){ destination=Some(separate); }
                        response.on_hover_text("Позволит сохранить и приложить Word. Прочитаю только выбранный файл. Папка появится после сохранения XLSX.");
                    }
                    let filter=if self.vision.wants_word(){"В отчёт только расхождения"}else{"В письмо только расхождения"};
                    if ui.checkbox(&mut plan.only_differences,text(filter,14.,INK)).changed(){
                        self.vision.revoke_preview();
                        preview=vision::Next::Manual;
                        self.status.clear();
                    }
                    if plan.only_differences {
                        let n=differences;
                        let label=if n==0{"Расхождений нет. Сохраню только книгу.".into()}else{format!("В сводке будет столбцов — {n}. Пропуски не включены.")};
                        ui.label(text(label,13.,if n==0{AMBER}else{MINT}));
                    }
                });
                match preview{
                    vision::Next::Word(_) => {
                        ui.label(text("После сохранения покажу отчёт. Запись DOCX по отдельной кнопке.",13.,MINT));
                    }
                    vision::Next::Show(_) => {
                        ui.label(text("После сохранения покажу черновик. Запись письма по отдельной кнопке.",13.,MINT));
                    }
                    vision::Next::Unknown => {
                        ui.label(text("Не все итоги или подписи удалось подтвердить. Предпросмотра не будет.",13.,AMBER));
                    }
                    _ => ()
                }
                ui.horizontal_wrapped(|ui|{
                    save=ui.add_enabled_ui(can_save && !plan.selected.is_empty() && change.is_none() && destination.is_none(),|ui|primary(ui,"Сохранить новый XLSX")).inner;
                    ui.label(text(format!("Выбрано столбцов — {}",plan.selected.len()),13.,INK));
                });
            });
            ui.collapsing("Первые строки исходной таблицы",|ui|{
                ScrollArea::horizontal().id_salt("table-sample").show(ui,|ui|{
                    Grid::new("sheet-grid").striped(true).min_col_width(86.).show(ui,|ui|{
                        for h in &v.headers{ui.label(title(h,13.,LILAC));}
                        ui.end_row();
                        for row in &v.sample{
                            for cell in row {ui.label(text(value(cell),13.,INK));}
                            ui.end_row();
                        }
                    });
                });
            });
        });
        if let Some(plan) = self.preview.as_ref() {
            self.lesson.show(&ctx, &plan.view);
        }
        if let Some(toggle) = folder_action {
            self.start(&ctx, toggle);
        } else if let Some((source, tab)) = change {
            self.start(&ctx, Action::Recheck(source, tab));
        } else if let Some(separate) = destination {
            if let Some(plan) = self.preview.take() {
                self.start(&ctx, Action::Destination(plan, separate));
            }
        } else if let Some(step) = document {
            if let Some(report) = self.saved.take() {
                self.start(&ctx, Action::Statement(report, step));
            }
        } else if draft {
            if let Some(report) = self.saved.take() {
                self.start(&ctx, Action::Draft(report));
            }
        } else if save {
            if let Some(plan) = self.preview.take() {
                self.start(&ctx, Action::Save(plan));
            }
        }
        true
    }
}
