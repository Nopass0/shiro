//! По умолчанию в письме только сводка выбранных столбцов.
//! Редактирование не меняет вложения и исходную книгу.
use super::*;
use crate::theme::*;
use egui::*;

pub(super) fn editor_ids() -> [Id; 2] {
    [Id::new("local-audit-subject"), Id::new("local-audit-body")]
}

pub(super) fn clear_editors(ctx: &Context) {
    // История Ctrl+Z у TextEdit привязана к виджету и без очистки
    // переживает замену строк в приложении.
    for id in editor_ids().into_iter().chain([
        Id::new("external-amount-title"),
        Id::new("external-amount-code"),
    ]) {
        ctx.memory_mut(|m| m.surrender_focus(id));
        ctx.data_mut(|data| data.remove::<egui::text_edit::TextEditState>(id));
    }
}

pub(super) fn shown(path: &Path, training: bool) -> String {
    if training {
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    } else {
        path.display().to_string()
    }
}

pub(super) struct Report {
    pub(super) book: Published,
    pub(super) audit: Vec<u8>,
    pub(super) letter: Letter,
    pub(super) details: bool,
    pub(super) include_word: bool,
    pub(super) only_differences: bool,
    pub(super) preview: bool,
    pub(super) statement: statement::Review,
    headers: Vec<String>,
    pub(super) rows: usize,
    labels: Vec<String>,
}

fn line(c: &Column) -> String {
    let remark = match c.state.as_str() {
        "Расхождение" => format!("было {}, разница {}", c.before, c.delta),
        "Нет итога" => "прежний итог отсутствовал".into(),
        "Итог не число" => "прежний итог не удалось прочитать".into(),
        "Совпало" => "итог совпадает".into(),
        _ => "сумма строк".into(),
    };
    format!("{} — {} ({remark}).", c.name, c.total)
}

impl Report {
    /// Оба вида предпросмотра используют один допуск. Расхождение
    /// пересчитано после OCR и независимо при подготовке отдельной книги.
    pub(super) fn after_save(&mut self, action: vision::Next) -> Option<statement::Step> {
        let n = match action {
            vision::Next::Show(n) | vision::Next::Word(n) => n,
            _ => return None,
        };
        if n == 0
            || self.book.undo().is_none()
            || !self.only_differences
            || self.details
            || self.labels.len() != n
            || self.preview
            || self.statement.visible()
            || (matches!(action, vision::Next::Show(_)) && self.statement.blocked())
        {
            return None;
        }
        if matches!(action, vision::Next::Word(_)) {
            return self.statement.open();
        }
        self.preview = self.book.destination().is_some();
        None
    }

    pub(super) fn new(
        book: Published,
        view: &Overview,
        selected: &[usize],
        audit: Vec<u8>,
        only_differences: bool,
    ) -> Self {
        let mut columns: Vec<_> = view
            .columns
            .iter()
            .filter(|c| selected.contains(&c.index))
            .collect();
        let mut statement = statement::Review::new(&columns, selected);
        statement.allow_picture(view.png_attachment);
        columns.sort_by_key(|c| match c.state.as_str() {
            "Расхождение" => 0,
            "Итог не число" | "Нет итога" => 1,
            _ => 2,
        });
        let labels = columns.iter().map(|c| c.name.clone()).collect();
        let mut body = if only_differences {
            format!("Здравствуйте!\n\nВо вложении только расхождения с прежними итогами. Столбцов с расхождением — {}.\n", columns.len())
        } else {
            format!("Здравствуйте!\n\nВо вложении сводка по таблице. Строк данных — {}. Проверено столбцов — {}.\n",view.row_count,columns.len())
        };
        if columns
            .iter()
            .any(|c| !c.delta.is_empty() && c.delta != "0,00")
        {
            body.push_str("Разница рассчитана как сумма строк минус прежний итог.\n");
        }
        body.push('\n');
        for c in columns.iter().take(8) {
            body.push_str(&line(c));
            body.push('\n');
        }
        if columns.len() > 8 {
            body.push_str("Остальные столбцы приведены на листе «Сверка».\n");
        }
        body.push_str("\nПожалуйста, проверьте результаты перед использованием.");
        Self {
            book,
            audit,
            letter: Letter {
                subject: if only_differences {
                    "Расхождения в итогах таблицы"
                } else {
                    "Сверка итогов таблицы"
                }
                .into(),
                body,
            },
            details: false,
            include_word: false,
            only_differences,
            preview: false,
            statement,
            headers: view.headers.clone(),
            rows: view.row_count,
            labels,
        }
    }

    pub(super) fn write(
        &self,
        stop: &Halt,
        global: &Halt,
    ) -> Result<(PathBuf, Option<Undo>), String> {
        if self.only_differences && (self.details || self.labels.is_empty()) {
            return Err("Для письма нужны только отмеченные числовые расхождения.".into());
        }
        if self.statement.blocked() {
            return Err("Перед подготовкой письма сверь цифры отчёта.".into());
        }
        if !self.preview {
            return Err("Открой предпросмотр письма и проверь вложение.".into());
        }
        let word = if self.include_word {
            if self.details || !self.book.undo().is_some_and(|u| u.has_statement()) {
                return Err(
                    "Сначала сохрани проверенный отчёт Word. Он доступен только вместе со сводкой."
                        .into(),
                );
            }
            Some(self.statement.attachment(
                &self.book.digest(),
                &self.audit,
                self.rows,
                self.only_differences,
            )?)
        } else {
            None
        };
        self.book
            .save_with_undo(&self.letter, &self.audit, self.details, word, stop, global)
    }
    pub(super) fn ui(
        &mut self,
        ui: &mut Ui,
        status: &mut String,
        training: bool,
        request: &mut Option<statement::Step>,
        feedback: &mut spoken::Spoken,
    ) -> bool {
        if self.statement.visible() && !training {
            *request = statement::panel(self, ui, feedback);
            return false;
        }
        let mut create = false;
        card(TURQ, 13).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(title("Новая книга сохранена и проверена", 17., MINT));
            ui.label(text(shown(&self.book.path(), training), 14., INK));
            ui.label(text(
                "Данные и сверка находятся на отдельных листах. Исходный файл не изменён.",
                13.,
                INK,
            ));
            self.statement.acknowledge(ui);
            ui.horizontal_wrapped(|ui| {
                if key(ui, "Показать папку", false) && !training {
                    if let Some(folder) = self.book.path().parent() {
                        *status = crate::local::folder(folder).err().unwrap_or_default();
                    }
                }
                if !self.preview
                    && !self.labels.is_empty()
                    && self.book.destination().is_some()
                    && ui
                        .add_enabled_ui(!self.statement.blocked(), |ui| {
                            primary(ui, "Подготовить письмо")
                        })
                        .inner
                {
                    self.preview = true;
                }
                if !training && !self.labels.is_empty() {
                    if let Some(receipt) = self.book.undo() {
                        let button = if receipt.has_statement() {
                            "Показать отчёт Word"
                        } else {
                            "Проверить отчёт Word"
                        };
                        if key(ui, button, false) {
                            *request = self.statement.open();
                            clear_editors(ui.ctx());
                        }
                    }
                    let picture = self.statement.has_picture();
                    if !self.preview
                        && self.statement.can_compare()
                        && (picture || self.book.undo().is_some())
                        && key(
                            ui,
                            if picture {
                                "Сверить PNG из письма"
                            } else {
                                "Сверить со снимком"
                            },
                            false,
                        )
                    {
                        *request = self.statement.compare();
                        clear_editors(ui.ctx());
                    }
                }
            });
        });
        if self.only_differences && self.labels.is_empty() {
            ui.label(text("В выбранных столбцах нет числовых расхождений с прежними итогами. Пропуски не сравнивались. Письмо и отчёт не подготовлены.",14.,MINT));
            return false;
        }
        let Some(out) = self.book.destination() else {
            ui.label(text(
                "Нет свободного имени для черновика. Файлы в папке оставлены без изменений.",
                13.,
                AMBER,
            ));
            return false;
        };
        if !self.preview {
            ui.label(text("Письмо можно сохранить в файл без адресата и отправки. Сначала покажу текст и состав вложения.",13.,MUTE));
            return false;
        }
        ui.add_space(3.);
        let [subject_id, body_id] = editor_ids();
        card(PANEL,12).show(ui,|ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(title("Черновик письма",16.,INK));
                badge(ui,"Без отправки",MINT,TURQ);
                ui.label(text("Получатель не задан",13.,MUTE));
            });
            ui.add_space(3.);
            ui.add(TextEdit::singleline(&mut self.letter.subject).id(subject_id).desired_width(f32::INFINITY)
                .hint_text("Тема письма").char_limit(125));
            ui.add_space(3.);
            ScrollArea::vertical().id_salt("mail-body").max_height(198.).auto_shrink([false,true]).show(ui,|ui|{
                ui.add(TextEdit::multiline(&mut self.letter.body).id(body_id)
                    .desired_width(f32::INFINITY).desired_rows(6).hint_text("Текст письма").char_limit(3000));
            });
            ui.add_space(4.);
            if self.only_differences {
                self.details=false;
                badge(ui,"Только расхождения",MINT,TURQ);
            } else {
                ui.checkbox(&mut self.details,text("Включить весь обработанный лист",14.,INK));
            }
            if !training && self.book.undo().is_some_and(|u| u.has_statement()){
                if self.details { self.include_word=false; }
                ui.add_enabled_ui(!self.details,|ui|{
                    ui.checkbox(&mut self.include_word,text("Приложить отчёт Word к сводке",14.,INK));
                });
                if self.details {
                    ui.label(text("Чтобы добавить Word, убери исходные строки из письма.",13.,AMBER));
                }
            }
            let label=if self.include_word {"Sverka.xlsx"}else{Published::filename(self.details)};
            if self.details {
                ui.label(text(format!("Вложение «{label}» содержит сводку и все строки выбранного листа. Строк данных — {}. Включены даже неотмеченные столбцы.",self.rows),14.,AMBER));
                ui.label(text(self.headers.join("  ·  "),13.,AMBER));
            } else {
                if self.include_word {
                    ui.label(text("Второе вложение «Otchet.docx» содержит те же итоги и названия показателей.",14.,MINT));
                }
                let description=if self.only_differences {
                    "Только столбцы с числовыми расхождениями. Без совпадений, пропусков и исходных строк."
                }else{
                    "Названия, суммы, расхождения и число значений. Без исходных строк."
                };
                ui.label(text(format!("Вложение «{label}». {description}"),14.,MINT));
                ui.label(text(self.labels.join("  ·  "),13.,INK));
            }
            ui.label(text("Проверь текст и названия столбцов. Они могут содержать личные данные.",13.,MUTE));
            ui.label(text(shown(out, training),13.,LILAC));
            let valid=self.letter.valid();
            if !valid {
                ui.label(text("Введи тему и текст без управляющих символов.",13.,AMBER));
            }
            ui.horizontal_wrapped(|ui| {
                create=ui.add_enabled_ui(valid && !self.statement.blocked(),|ui|primary(ui,"Сохранить черновик EML")).inner;
                if key(ui,"Свернуть",false) {
                    clear_editors(ui.ctx());
                    self.preview=false;
                    self.details=false;
                    self.include_word=false;
                    create=false;
                }
            });
        });
        create
    }
}
