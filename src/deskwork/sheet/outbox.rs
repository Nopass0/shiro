//! Повторная сверка готового письма. Вложенные документы не извлекаются
//! на диск. Проверка вложений не подтверждает текст письма или его автора.
use super::*;
use crate::theme::*;
use egui::{Grid, ScrollArea, Ui};
use sha2::{Digest, Sha256};

const ERROR:&str="Не удалось сверить два вложения. Проверь, что выбран исходный черновик Ши́ро со сводкой и отчётом Word.";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checked {
    summary: String,
    report: String,
    different: bool,
    count: usize,
    rows: Vec<[String; 4]>,
}

pub(super) struct View {
    pub(super) note: Letter,
    checked: Checked,
}

fn digest(data: &[u8]) -> String {
    crate::local::sha256_hex(Sha256::digest(data).into())
}

pub(super) fn inspect(root: &Path, raw: &[u8], stop: &Halt, global: &Halt) -> Result<View, String> {
    stop.check()?;
    global.check()?;
    // Даже у заново открытого EML тело и тема не покидают Rust.
    let (note, audit, word) = Letter::pair(raw).map_err(|_| ERROR)?;
    let input = serde_json::to_vec(&json!({
        "summary":STANDARD.encode(&audit),
        "report":STANDARD.encode(&word)
    }))
    .map_err(|_| ERROR)?;
    let result = compute(Engine::Statement, root, input, stop, global)?;
    let checked: Checked = serde_json::from_slice(&result).map_err(|_| ERROR)?;
    if checked.summary != digest(&audit)
        || checked.report != digest(&word)
        || !(1..=4094).contains(&checked.count)
        || !(1..=40).contains(&checked.rows.len())
        || checked
            .rows
            .iter()
            .flatten()
            .any(|s| s.trim().is_empty() || !plain(s, 80) || s.chars().any(char::is_control))
    {
        return Err(ERROR.into());
    }
    Ok(View { note, checked })
}

impl View {
    pub(super) fn ui(&self, ui: &mut Ui) {
        let values = &self.checked;
        card(TURQ,12).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                ui.label(title("Сводка и отчёт совпадают",17.,MINT));
                badge(ui,"Только чтение",MINT,TURQ);
            });
            ui.label(text("Sverka.xlsx   +   Otchet.docx     ·     Получатель не задан",14.,INK));
            ui.label(text(format!("{}     ·     Строк в расчёте — {}",if values.different{"Только расхождения"}else{"Выбранные показатели"},values.count),13.,LILAC));
            ScrollArea::both().auto_shrink([false,true]).max_height(192.).id_salt("outbox-numbers").show(ui,|ui|{
                Grid::new("outbox-totals").striped(true).min_col_width(82.).max_col_width(217.).spacing([15.,8.]).show(ui,|ui|{
                    for name in ["Показатель","Было","По строкам","Разница"]{ui.label(title(name,14.,INK));}
                    ui.end_row();
                    for row in &values.rows{
                        for (i,v) in row.iter().enumerate(){
                            ui.label(text(v,14.,if i==3 && v!="—" && v!="0,00"{AMBER}else{INK}));
                        }
                        ui.end_row();
                    }
                });
            });
            ui.label(text("Проверены суммы в двух вложениях и арифметика разницы. Для пересчёта по строкам открой исходник.",13.,MUTE));
        });
        ui.add_space(6.);
        card(PANEL, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(title("Тема и текст из файла", 16., INK));
            ui.label(text(
                "Сверь их отдельно. Текст не исполняется. Никуда не отправлено.",
                13.,
                MUTE,
            ));
            ui.label(text(&self.note.subject, 15., MINT));
            ScrollArea::vertical()
                .id_salt("outbox-body")
                .auto_shrink([false, true])
                .max_height(204.)
                .show(ui, |ui| {
                    ui.label(text(&self.note.body, 14., INK));
                });
        });
    }
}
