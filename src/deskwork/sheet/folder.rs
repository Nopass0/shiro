//! Список без обхода вложенных каталогов. Текст фильтра и команда остаются
//! в памяти этой панели до открытия, смены источника или отмены.
use super::*;
use crate::theme::*;
use egui::*;

mod voice;
pub(super) use voice::{optional_preview, Requested};

#[derive(Default)]
pub(super) struct Panel {
    dictation: voice::Dictation,
    catalog: Option<Catalog>,
    selected: Option<usize>,
    filter: String,
    query: String,
    editing: Option<Context>,
    pub(super) listing: bool,
    pub(super) moving: bool,
    pub(super) receipt: Option<Undo>,
    pub(super) confirm: bool,
    pub(super) moved: bool,
}

fn id(tag: &str) -> Id {
    Id::new(("shiro-sheet-files", tag))
}

fn label(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

fn path_label(ui: &mut Ui, path: &Path) {
    let s = path.display().to_string();
    ui.add(Label::new(text(s.clone(), 13., LILAC)).truncate())
        .on_hover_text(s);
}

impl Panel {
    pub(super) fn clear(&mut self) {
        self.finish();
        *self = Self::default();
    }

    fn finish(&mut self) {
        self.dictation = Default::default();
        if let Some(ctx) = self.editing.take() {
            for tag in ["filter", "command"] {
                ctx.memory_mut(|m| m.surrender_focus(id(tag)));
                ctx.data_mut(|d| d.remove::<egui::text_edit::TextEditState>(id(tag)));
            }
        }
        self.catalog = None;
        self.filter.clear();
        self.selected = None;
    }

    pub(super) fn step(&mut self, action: &Action) {
        match action {
            Action::List(_) => {
                self.clear();
                self.listing = true;
            }
            Action::Select(_) => self.finish(),
            Action::Toggle(_) => {
                self.moving = true;
                self.confirm = false;
            }
            Action::Save(_)
            | Action::Reopen(_)
            | Action::PairWindows(_, _)
            | Action::Draft(_)
            | Action::Statement(_, _)
            | Action::Recheck(_, _) => self.confirm = false,
            _ => self.clear(),
        }
    }

    pub(super) fn has_catalog(&self) -> bool {
        self.catalog.is_some()
    }

    pub(super) fn show(&mut self, listing: Catalog) {
        self.clear();
        self.catalog = Some(listing);
    }
    pub(super) fn take_command(&mut self) -> Option<String> {
        let cmd = std::mem::take(&mut self.query);
        (!cmd.trim().is_empty()).then(|| cmd.trim().to_owned())
    }

    pub(super) fn choose(&mut self, ui: &mut Ui, vision: bool) -> Option<Action> {
        let set = self.catalog.as_ref()?;
        self.editing = Some(ui.ctx().clone());
        let mut next = None;
        ScrollArea::vertical().id_salt("catalog-page").auto_shrink([false,false]).show(ui,|ui|{
            card(PANEL,12).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui|{
                    badge(ui,"Один файл",MINT,TURQ);
                    ui.label(title("Выбери таблицу или письмо",17.,INK));
                });
                path_label(ui,&set.root);
                ui.label(text("Пока вижу только список. Прочитаю один файл после подтверждения.",14.,MUTE));
                let filter=ui.add(TextEdit::singleline(&mut self.filter).id(id("filter")).desired_width(f32::INFINITY)
                    .char_limit(100).hint_text("Поиск по имени или расширению"));
                if filter.changed(){
                    self.dictation.changed_source(&mut self.query);
                    self.selected=None;
                }
                let needle=self.filter.trim().to_lowercase();
                let items=set.items.iter().enumerate().filter(|(_,e)|e.name().to_lowercase().contains(&needle)).collect::<Vec<_>>();
                ui.horizontal_wrapped(|ui|{
                    ui.label(text(format!("Найдено {} из {}",items.len(),set.items.len()),13.,MINT));
                    if key(ui,"Обновить список",false){next=Some(Action::List(Some(set.root.clone())));}
                });
                ScrollArea::vertical().id_salt(("files",&needle)).auto_shrink([false,true]).max_height(177.).show(ui,|ui|{
                    if items.is_empty(){ui.label(text("Совпадений нет. Проверь название.",14.,AMBER));}
                    for (n,entry) in items {
                        let chosen=self.selected==Some(n);
                        ui.push_id(n,|ui|{
                            ui.horizontal(|ui|{
                                let name=entry.name();
                                let width=(ui.available_width()-105.).max(110.);
                                let row=ui.add_sized([width,28.],Button::new(text(name,14.,if chosen{MINT}else{INK}))
                                    .fill(if chosen{TURQ}else{ROW}).truncate());
                                if row.clicked(){
                                    if self.selected != Some(n) {
                                        self.dictation.changed_source(&mut self.query);
                                    }
                                    self.selected=Some(n);
                                }
                                row.on_hover_text(name);
                                ui.label(text(format!("{} Б",entry.bytes()),12.,MUTE));
                            });
                        });
                    }
                });
            });
            ui.add_space(5.);
            card(ROW,12).show(ui,|ui|{
                ui.set_min_width(ui.available_width());
                if vision {
                    self.dictation.controls(ui, set, &mut self.filter, &mut self.query, &mut self.selected);
                    if self.dictation.awaiting_correction() {
                        return;
                    }
                }
                let item=self.selected.and_then(|i|set.items.get(i));
                if let Some(one)=item{
                    ui.label(text(format!("Файл «{}»",one.name()),14.,MINT));
                }else{
                    ui.label(text("Выбери один файл в списке выше.",14.,MUTE));
                }
                if vision{
                    ui.label(title("Что сверить по снимку окна",15.,INK));
                    if ui.add(TextEdit::singleline(&mut self.query).id(id("command")).desired_width(f32::INFINITY)
                        .char_limit(220).hint_text("Например, «Сверь выручку и возвраты»")).changed(){
                        self.dictation.reset();
                    }
                    ui.label(text("Оставь поле пустым для ручного выбора столбцов.",13.,MUTE));
                }
                let clause = optional_preview(&self.query);
                match &clause {
                    Ok(Some((_,Requested::Word))) => {
                        ui.label(text("При разнице покажу отчёт по расхождениям после сохранения XLSX. Документ Word и просмотр в браузере — по отдельным кнопкам.",13.,MINT));
                    }
                    Ok(Some((_,Requested::Letter))) => {
                        ui.label(text("При числовой разнице покажу черновик после сохранения XLSX. Вложу только расхождения. Запись письма по отдельной кнопке.",13.,MINT));
                    }
                    Ok(None) => {
                        ui.label(text("Результат попадёт в новую папку только после нажатия «Сохранить новый XLSX». Исходник останется на месте.",13.,MUTE));
                    }
                    Err(_) => {
                        ui.label(text("Не разобрала условие. Пример — «Проверь доход. При разнице покажи черновик».",13.,AMBER));
                    }
                }
                let button=if self.query.trim().is_empty(){"Открыть выбранный файл"}else{"Открыть и сверить по окну"};
                if ui.add_enabled_ui(item.is_some() && !self.dictation.busy() && clause.is_ok(),|ui|primary(ui,button)).inner {
                    next=item.cloned().map(Action::Select);
                }
            });
        });
        next
    }

    pub(super) fn actions(&mut self, ui: &mut Ui, status: &mut String) -> Option<Action> {
        let item = self.receipt.as_ref()?;
        let mut action = None;
        let undo = !item.undone();
        let verb = if undo {
            "Отменить сохранение"
        } else {
            "Вернуть результат"
        };
        let title_text = if self.moved {
            if undo {
                "Результат восстановлен"
            } else {
                "Сохранение отменено"
            }
        } else {
            "Отмена с сохранением файлов"
        };
        card(PANEL,12).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                ui.label(title(title_text,15.,if self.moved{MINT}else{INK}));
                if !self.confirm && key(ui,verb,false){self.confirm=true;status.clear();}
                if self.moved && key(ui,"Показать папку",false){
                    *status=crate::local::folder(item.current()).err().unwrap_or_default();
                }
            });
            path_label(ui,item.current());
            let what=match (item.has_statement(),item.has_draft()){
                (true,true)=>"книга, отчёт и черновик",
                (false,true)=>"книга и черновик",
                (true,false)=>"книга и отчёт",
                (false,false)=>"книга",
            };
            if self.confirm{
                ui.label(text(format!(
                    "Содержимое папки — {what}. Переименовать «{}» в «{}»?",label(item.current()), label(item.destination())),14.,INK));
                ui.label(text("Файлы не удаляются. Если содержимое изменилось или новое имя занято, остановлюсь.",13.,AMBER));
                ui.horizontal_wrapped(|ui|{
                    if primary(ui,"Подтвердить перенос"){action=Some(Action::Toggle(item.clone()));}
                    if key(ui,"Оставить как есть",false){self.confirm=false;}
                });
            }else {
                ui.label(text("Отмена меняет имя папки без удаления файлов. Вернуть её можно здесь до закрытия проверки.",13.,MUTE));
            }
        });
        ui.add_space(5.);
        action
    }
}

impl Drop for Panel {
    fn drop(&mut self) {
        self.finish();
    }
}
