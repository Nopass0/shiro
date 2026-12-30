//! Предпросмотр учебного или выбранного счёта хранится только в сеансе.
//! Окно получает вырезки. Ни денежного числа, ни ответа «совпало»
//! в этом протоколе нет. Нажатие выбирает подпись для повторного OCR.
use super::*;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    label: String,
    crop: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    source: String,
    rows: Vec<Row>,
}

pub(super) struct Selection {
    source: String,
    label: String,
    pixels: String,
}

fn pixels(image: &ColorImage) -> String {
    let mut h = Sha256::new();
    h.update(image.width().to_le_bytes());
    h.update(image.height().to_le_bytes());
    for value in &image.pixels {
        h.update(value.to_array());
    }
    crate::local::sha256_hex(h.finalize().into())
}

impl Selection {
    pub(super) fn check(
        &self,
        source: &str,
        label: &str,
        preview: &ColorImage,
    ) -> Result<(), String> {
        if self.source != source || self.label != label || self.pixels != pixels(preview) {
            return Err("При повторном чтении строка изменилась. Выбери её заново.".into());
        }
        Ok(())
    }
}

struct Entry {
    label: String,
    image: ColorImage,
    texture: Option<TextureHandle>,
}

#[derive(Default)]
pub(super) struct Menu {
    source: String,
    items: Vec<Entry>,
}

impl Menu {
    fn parse(raw: &[u8], source: String) -> Result<Self, String> {
        if raw.len() > 732_000 {
            return Err(BAD_READ.into());
        }
        let reply: Reply = serde_json::from_slice(raw).map_err(|_| BAD_READ)?;
        if reply.source != source || reply.rows.len() > 6 {
            return Err(BAD_READ.into());
        }
        let mut out = Vec::<Entry>::new();
        for row in reply.rows {
            let label = row.label;
            if !(3..=45).contains(&label.chars().count())
                || !label.split([' ', '-']).all(|s| {
                    !s.is_empty()
                        && s.chars()
                            .all(|c| matches!(c,'A'..='Z'|'a'..='z'|'А'..='я'|'Ё'|'ё'))
                })
                || out
                    .iter()
                    .any(|e| e.label.to_lowercase() == label.to_lowercase())
            {
                return Err(BAD_READ.into());
            }
            out.push(Entry {
                label,
                image: preview(&row.crop)?,
                texture: None,
            });
        }
        Ok(Self { source, items: out })
    }
    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    pub(super) fn show(&mut self, ui: &mut Ui) -> Option<Selection> {
        if self.items.is_empty() {
            return None;
        }
        let mut click = None;
        ui.label(text(
            "До шести строк с валютой. Выбери подпись или фрагмент, затем повтори чтение.",
            13.,
            MUTE,
        ));
        for (i, entry) in self.items.iter_mut().enumerate() {
            ui.push_id(("payment-row", i), |ui| {
                ui.horizontal_wrapped(|ui| {
                    let label = key(ui, &entry.label, false);
                    let texture = entry.texture.get_or_insert_with(|| {
                        ui.ctx().load_texture(
                            "payment-line",
                            entry.image.clone(),
                            TextureOptions::LINEAR,
                        )
                    });
                    let size = texture.size_vec2();
                    let fit = (ui.available_width().max(168.) / size.x)
                        .min(36. / size.y)
                        .min(1.);
                    let image =
                        egui::Image::new((texture.id(), size * fit)).sense(egui::Sense::click());
                    let selected = ui
                        .add(image)
                        .on_hover_cursor(egui::CursorIcon::PointingHand)
                        .clicked();
                    if label || selected {
                        click = Some(i);
                    }
                });
            });
        }
        let item = self.items.get(click?)?;
        Some(Selection {
            source: self.source.clone(),
            label: item.label.clone(),
            pixels: pixels(&item.image),
        })
    }
}

impl Review {
    pub(super) fn select(&mut self, pick: Selection, feedback: &mut spoken::Spoken) {
        self.edited(feedback);
        if self.picture && self.mode == Mode::Document && self.row_code().is_none() {
            self.label.clone_from(&pick.label);
            self.pick = Some(pick);
        }
    }
}

fn inspect(root: &Path, report: &Report, stop: &Halt, global: &Halt) -> Result<Menu, String> {
    let frame = attachment(root, report, stop, global)?;
    let source = digest(&frame);
    let data = serde_json::to_vec(&json!({"mode":"amount-rows","image":STANDARD.encode(&frame)}))
        .map_err(|_| BAD_IMAGE)?;
    drop(frame);
    let raw = compute(Engine::Receipt, root, data, stop, global).map_err(|_| BAD_READ)?;
    Menu::parse(&raw, source)
}

pub(super) fn load(
    root: &Path,
    report: &mut Report,
    stop: &Halt,
    global: &Halt,
) -> Result<(), String> {
    let state = &report.statement.receipt;
    if !state.picture || state.mode != Mode::Document || state.row_code().is_some() {
        return Err(BAD_READ.into());
    }
    report.statement.invalid = true;
    check_files(report, stop, global)?;
    let result = inspect(root, report, stop, global);
    stop.check()?;
    global.check()?;
    check_files(report, stop, global)?;
    report.statement.invalid = false;
    let state = &mut report.statement.receipt;
    match result {
        Ok(menu) if !menu.is_empty() => state.menu = menu,
        Ok(_) => {
            state.reason = "Не вижу отдельных строк с валютой. Можно ввести подпись вручную.".into()
        }
        Err(why) => state.reason = why,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invoice_click_is_a_suggestion_bound_to_source_name_and_pixels() {
        let image = ColorImage::new([8, 4], egui::Color32::WHITE);
        let mut pick = Selection {
            source: "A".into(),
            label: "К оплате".into(),
            pixels: pixels(&image),
        };
        assert!(pick.check("A", "К оплате", &image).is_ok());
        assert!(pick.check("A", "Итого", &image).is_err());
        assert!(pick.check("B", "К оплате", &image).is_err());
        assert!(pick
            .check(
                "A",
                "К оплате",
                &ColorImage::new([4, 8], egui::Color32::WHITE)
            )
            .is_err());
        pick.pixels = "B".into();
        assert!(pick.check("A", "К оплате", &image).is_err());
        let mut r = Review {
            picture: true,
            attempted: true,
            checked_by_user: true,
            ..Review::default()
        };
        let mut feedback = spoken::Spoken::default();
        r.select(pick, &mut feedback);
        assert!(r.blocked() && r.result.is_none() && r.pick.is_some());
        assert_eq!(r.query(), "К оплате");
        r.edited(&mut feedback);
        assert!(r.pick.is_none() && r.blocked());
    }

    #[test]
    fn invoice_rows_reject_numbers_and_unrequested_data() {
        for item in [
            json!({"source":"B","rows":[]}),
            json!({"source":"A","cents":1250,"rows":[]}),
            json!({"source":"A","rows":[{"label":"Итого","answer":true,"crop":""}]}),
            json!({"source":"A","rows":[{"label":"Цена 12","crop":""}]}),
            json!({"source":"A","rows":[{"label":"Итого\nСчёт","crop":""}]}),
        ] {
            assert!(Menu::parse(&serde_json::to_vec(&item).unwrap(), "A".into()).is_err());
        }
    }
}
