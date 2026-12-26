use super::*;
use crate::theme::*;
use egui::{
    vec2, Align2, ColorImage, Id, Pos2, Rect, ScrollArea, Sense, Stroke, StrokeKind, TextEdit,
    TextureOptions, Ui,
};
pub(super) const SEARCH: &str = "watch-visible-label";

fn preview(image: &Frame) -> ColorImage {
    let (w, h) = image.rgb.dimensions();
    let step = w.max(h).div_ceil(1152) as usize;
    if step <= 1 {
        return ColorImage::from_rgb([w as usize, h as usize], image.rgb.as_raw());
    }
    let size = [(w as usize).div_ceil(step), (h as usize).div_ceil(step)];
    let mut dst = ColorImage::new(size, BG);
    for (target, source) in dst.pixels.chunks_exact_mut(size[0]).zip(
        image
            .rgb
            .as_raw()
            .chunks_exact(w as usize * 3)
            .step_by(step),
    ) {
        for (out, p) in target.iter_mut().zip(source.chunks_exact(3).step_by(step)) {
            *out = egui::Color32::from_rgb(p[0], p[1], p[2]);
        }
    }
    dst
}

impl Session {
    fn paint(&mut self, ui: &mut Ui, h: f32) {
        ui.horizontal_wrapped(|ui| {
            badge(ui, "СМОТРЮ", MINT, TURQ);
            ui.label(title(format!("«{}»", self.goal), 15., INK));
            ui.label(text(
                format!("{}   ·   F9 для остановки", self.win.app),
                13.,
                MUTE,
            ));
        });
        let Some(img) = self.latest.as_ref() else {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(text("Получаю первый кадр…", 14., MUTE));
            });
            return;
        };
        let ready = img.at.elapsed() <= FRESH;
        let hit = if self.clicked.is_some() {
            ui.label(text("Сверяю окно перед единственным кликом…", 14., MINT));
            None
        } else if !ready {
            ui.label(text("Жду свежий кадр. Нажатие отключено.", 14., AMBER));
            None
        } else if let Some(proof) = &self.evidence {
            match &proof.answer {
                Answer::Found(hit) => {
                    ui.label(title(
                        format!(
                            "Подпись найдена   ·   {:.0}%   ·   F10 нажмёт один раз",
                            hit.score * 100.
                        ),
                        15.,
                        MINT,
                    ));
                    Some(hit.bounds)
                }
                Answer::Blocked(note) => {
                    ui.label(text(*note, 14., AMBER));
                    None
                }
                Answer::Absent => {
                    ui.label(text(
                        "Видимой цели пока нет. Продолжаю смотреть.",
                        14.,
                        MUTE,
                    ));
                    None
                }
            }
        } else {
            ui.label(text("Ищу полную подпись. Клик недоступен.", 14., MUTE));
            None
        };
        let fps = self.frames as f32 / self.began.elapsed().as_secs_f32().max(0.25);
        let ocr = if let Some(proof) = &self.evidence {
            format!("OCR {} мс   ·   ответ {} мс", proof.ocr_ms, proof.round_ms)
        } else if let Some(req) = &self.pending {
            format!("запрос {} мс", req.sent.elapsed().as_millis())
        } else {
            "ожидание".into()
        };
        ui.label(text(
            format!(
                "{fps:.1} кадр/с   ·   захват {} мс   ·   {ocr}",
                img.capture_ms
            ),
            13.,
            MUTE,
        ));
        if self
            .texture
            .as_ref()
            .is_none_or(|(stamp, _)| *stamp != img.at)
        {
            let picture = preview(img);
            let options = TextureOptions::LINEAR;
            if let Some((stamp, texture)) = &mut self.texture {
                texture.set(picture, options);
                *stamp = img.at;
            } else {
                self.texture = Some((
                    img.at,
                    ui.ctx()
                        .load_texture("live-selected-window", picture, options),
                ));
            }
        }
        let size = vec2(img.rgb.width() as f32, img.rgb.height() as f32);
        let scale = (ui.available_width() / size.x).min((h - 175.).max(172.) / size.y);
        let (outer, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), size.y * scale), Sense::hover());
        let area = Rect::from_center_size(outer.center(), size * scale);
        let Some((_, texture)) = &self.texture else {
            return;
        };
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 8., PANEL);
        painter.image(
            texture.id(),
            area,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
            egui::Color32::WHITE,
        );
        if let Some([x, y, r, b]) = hit {
            let region = Rect::from_min_max(
                area.min + vec2(x, y) * area.size(),
                area.min + vec2(r, b) * area.size(),
            );
            let visible = ui.clip_rect().contains_rect(region)
                && ui.clip_rect().contains_rect(outer.shrink(1.));
            let marked = region.expand(3.);
            painter.rect_stroke(marked, 3., Stroke::new(5_f32, BG), StrokeKind::Outside);
            painter.rect_stroke(marked, 3., Stroke::new(3_f32, MINT), StrokeKind::Outside);
            let center = region.center();
            let hint = Rect::from_center_size(
                Pos2::new(
                    center.x.clamp(
                        outer.left() + 24.,
                        (outer.right() - 24.).max(outer.left() + 24.),
                    ),
                    if region.top() > area.top() + 32. {
                        region.top() - 19.
                    } else {
                        region.bottom() + 19.
                    },
                ),
                vec2(42., 21.),
            );
            painter.rect_filled(hint, 5., MINT);
            painter.text(
                hint.center(),
                Align2::CENTER_CENTER,
                "F10",
                font(13., true),
                BG,
            );
            if let Some(proof) = self.evidence.as_mut() {
                if visible {
                    proof.shown.get_or_insert_with(Instant::now);
                } else {
                    proof.shown = None;
                }
            }
        }
        ui.label(text(
            format!(
                "{} × {}   ·   {} кадров   ·   {} запросов   ·   {} устарело",
                img.rgb.width(),
                img.rgb.height(),
                self.frames,
                self.queries,
                self.stale
            ),
            12.,
            MUTE,
        ));
    }
}

impl Watch {
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        target: Option<&Target>,
        ready: bool,
        worker: Option<&Worker>,
    ) {
        let Some(target) = target else {
            self.close(worker);
            return;
        };
        let (mut back, mut go, mut stop) = (false, false, false);
        let height = ui.available_height();
        ScrollArea::vertical().id_salt("watch-screen").show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                back=key(ui,"К действиям",false);
                ui.label(title("Поток окна",18.,INK));
                if self.active(){stop=key(ui,"Стоп   F9",true);}
            });
            if !self.note.is_empty(){ui.label(text(&self.note,14.,AMBER));}
            if let Some(s)=&mut self.session{
                s.paint(ui,height);
            } else {
                card(PANEL,12).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title(format!("Выбрано    ·    {}",target.app),16.,INK));
                    ui.label(text("Введи точную надпись на кнопке. Буду искать её на свежих кадрах выбранного окна.",14.,INK));
                    ui.add(TextEdit::singleline(&mut self.query).id(Id::new(SEARCH))
                        .char_limit(96).desired_width(f32::INFINITY).hint_text("Например, Каталог"));
                    ui.checkbox(&mut self.permit,"Разрешить кадры этого окна на один просмотр");
                    ui.label(text("Кадры обрабатываются локально. Изображение не сохраняется. F9 остановит поток.",13.,MUTE));
                    ui.add_enabled_ui(ready&&self.permit&&frame::valid_query(self.query.trim()),|ui|{
                        go=primary(ui,"Начать просмотр");
                    });
                    if !ready{ui.label(text("Жду готовности локального движка.",13.,AMBER));}
                    else if self.init.pending {ui.label(text("Готовлю модели. Кадры окна пока не нужны.",13.,MUTE));}
                });
                card(TURQ,10).show(ui,|ui|{
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Как подтвердить",15.,MINT));
                    ui.label(text("Поставь окна рядом. Проверь зелёную рамку и нажми F10. Широ заново сверит видимую цель, нажмёт один раз и остановится.",14.,INK));
                    ui.label(text("Для другой программы нажми F8 в её окне. Не открывай в потоке приватные данные.",13.,MUTE));
                });
            }
        });
        if back {
            self.close(worker);
        } else if stop {
            self.finish(worker, "Поток остановлен.");
        } else if go && self.permit && ready {
            self.begin(target.clone(), ui.ctx());
        }
    }
}
