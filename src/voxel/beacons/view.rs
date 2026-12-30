//! Only detections from the policy are drawn over the frame. Simulator
//! positions and projections are never exposed to the client or voice model.
use super::{Arena, NAMES};
use crate::voxel::{GOLD, LIGHT, MINT, MUTED, PANEL};
use egui::{pos2, vec2, Align2, Color32, FontId, Rect, RichText, Stroke, Ui};
use shiro_chase::{
    relay::{GOALS, ROUNDS},
    scene::{BACK, FWD, H, JUMP, LEFT, RIGHT, RUN, TAG, W},
    trial::{Rate, State},
};
use std::time::Duration;

fn tone(id: u8) -> Color32 {
    match id / 2 {
        0 => MINT,
        1 => GOLD,
        _ => Color32::from_rgb(255, 141, 148),
    }
}

impl Arena {
    fn image(&mut self, ui: &mut Ui, width: f32) {
        if self.dirty {
            let pixels = egui::ColorImage::from_rgb([W, H], &self.pixels);
            if let Some(t) = &mut self.texture {
                t.set(pixels, egui::TextureOptions::NEAREST);
            } else {
                self.texture = Some(ui.ctx().load_texture(
                    "beacon-vision",
                    pixels,
                    egui::TextureOptions::NEAREST,
                ));
            }
            self.dirty = false;
        }
        let (rect, _) = ui.allocate_exact_size(
            vec2(width, width * H as f32 / W as f32),
            egui::Sense::hover(),
        );
        let p = ui.painter_at(rect);
        if let Some(tex) = &self.texture {
            p.image(
                tex.id(),
                rect,
                Rect::from_min_max(pos2(0., 0.), pos2(1., 1.)),
                Color32::WHITE,
            );
        }
        let v = self.view;
        let scale = width / W as f32;
        let ink = Color32::from_rgb(12, 22, 39);
        let center = rect.center();
        let active = self.active_session() != 0;
        if active {
            if let Some(t) = v.track.filter(|t| t.id == v.goal && self.pending.is_none()) {
                let at = rect.min + vec2(t.x, t.y) * scale;
                let r = (t.r * scale + 6.).max(11.);
                for line in [
                    Stroke::new(4.0f32, ink),
                    Stroke::new(1.7f32, Color32::WHITE),
                ] {
                    p.circle_stroke(at, r, line);
                }
            }
        }
        for line in [Stroke::new(3.6f32, ink), Stroke::new(1.6f32, LIGHT)] {
            for e in [vec2(1., 0.), vec2(-1., 0.), vec2(0., 1.), vec2(0., -1.)] {
                p.line_segment([center + e * 3., center + e * 9.], line);
            }
        }
        let tag = |where_, align, text: String, color| {
            let galley = p.layout_no_wrap(
                text,
                FontId::proportional(if width >= 420. { 15. } else { 12. }),
                color,
            );
            let r = Align2::anchor_size(align, where_, galley.size() + vec2(20., 10.));
            p.rect_filled(r, 6., Color32::from_rgba_unmultiplied(11, 20, 37, 228));
            p.galley(r.min + vec2(10., 5.), galley, color);
        };
        let goal = self.pending.map_or(v.goal, |x| x.1);
        tag(
            rect.min + vec2(8., 8.),
            Align2::LEFT_TOP,
            NAMES[goal as usize].to_owned(),
            tone(goal),
        );
        if width > 270. {
            tag(
                rect.right_top() + vec2(-8., 8.),
                Align2::RIGHT_TOP,
                format!("{} / {GOALS}", v.hits),
                LIGHT,
            );
        }
        if width > 300. {
            let (text, tint) = if v.state == State::Done {
                ("Финиш".into(), MINT)
            } else if !active {
                (
                    if self.epoch == 0 {
                        "Готова"
                    } else {
                        "Остановлено"
                    }
                    .to_owned(),
                    LIGHT,
                )
            } else if self.pending.is_some() {
                ("Жду кадр".into(), GOLD)
            } else if let Some((_, id)) = v.last_hit.filter(|&(tick, _)| v.tick - tick < 11) {
                (format!("Есть! {}", NAMES[id as usize]), tone(id))
            } else if !v.fresh {
                ("Повтор кадра".into(), MUTED)
            } else if v.track.is_some() {
                ("Вижу цель".into(), MINT)
            } else {
                ("Ищу".into(), LIGHT)
            };
            tag(
                rect.left_bottom() + vec2(8., -8.),
                Align2::LEFT_BOTTOM,
                text,
                tint,
            );
        }
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let active = self.active_session() != 0;
            let button = if active {
                "Остановить"
            } else if self.epoch != 0 {
                "Повторить серию"
            } else {
                "Начать серию"
            };
            if ui
                .button(
                    RichText::new(button)
                        .strong()
                        .color(if active { GOLD } else { MINT }),
                )
                .clicked()
            {
                if active {
                    self.stop()
                } else {
                    self.start()
                }
            }
            ui.add_enabled_ui(!active, |ui| {
                if ui.button("Новые карты").clicked() {
                    self.cfg.seed = self.cfg.seed.wrapping_add(ROUNDS);
                    self.preview();
                }
            });
            ui.label(RichText::new(format!("Раунд {} / {ROUNDS}", self.view.round)).color(LIGHT));
            ui.label(RichText::new("F9  ·  Стоп").color(MUTED));
        });
        ui.add_enabled_ui(self.active_session()==0,|ui| {
            ui.horizontal_wrapped(|ui| {
                let cfg=&mut self.cfg;
                let old=*cfg;
                ui.label("Камера");
                for (r,name) in [
                    (Rate::Full,"20 Гц"),(Rate::Half,"10 Гц"),(Rate::Slow,"5 Гц"),(Rate::Mixed,"Неровный темп"),
                ] {
                    ui.selectable_value(&mut cfg.rate,r,name);
                }
                if cfg.rate==Rate::Slow {cfg.walk=false;}
                ui.checkbox(&mut cfg.varied,"Разные ракурсы");
                ui.add_enabled(cfg.rate!=Rate::Slow,egui::Checkbox::new(&mut cfg.walk,"Меньше бега"))
                    .on_hover_text("Сокращать удержание Shift. Участвовать в обучении можно в отдельном тренажёре.");
                if cfg.rate!=old.rate || cfg.varied!=old.varied || cfg.walk!=old.walk { self.preview(); }
            });
        });
    }

    fn telemetry(&self, ui: &mut Ui) {
        let v = self.view;
        egui::Frame::new().fill(PANEL).inner_margin(9).corner_radius(9).show(ui,|ui|{
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui|{
                for (name,bit) in [("W",FWD),("A",LEFT),("S",BACK),("D",RIGHT),("Shift",RUN),("Пробел",JUMP),("Касание",TAG)] {
                    let down=v.action.keys & bit != 0;
                    let key=RichText::new(format!(" {name} ")).strong().color(if down {PANEL}else{MUTED});
                    ui.label(key.background_color(if down {MINT}else{Color32::from_rgb(37,48,72)}));
                }
                ui.label(RichText::new(format!("Поворот {:+.1}°    Наклон {:+.1}°",v.action.yaw,v.action.pitch)).color(LIGHT));
            });
            ui.horizontal_wrapped(|ui|{
                ui.label(format!("Прыжки  {}",v.jumps));
                ui.label(format!("С поворотом  {}",v.mixed))
                    .on_hover_text("В одном решении есть W, пробел и поворот минимум 0,6°.");
                ui.label(format!("Ошибки  {}",v.mistakes)).on_hover_text("Касания чужих маяков");
                ui.label(RichText::new(format!("Решение  {:.2} мс",v.decision_us*0.001)).color(MUTED))
                    .on_hover_text("Последняя обработка свежей картинки. Без рендера, передачи звука и озвучки.");
            });
        });
    }

    pub(in crate::voxel) fn page(&mut self, ui: &mut Ui) -> Option<String> {
        self.update();
        let mut response = None;
        let h = ui.available_height();
        egui::ScrollArea::vertical().id_salt("beacon-session").auto_shrink([false,true]).show(ui,|ui|{
            self.controls(ui);
            ui.add_space(6.);
            let w=ui.available_width();
            let reserve=if w<560. {356.}else if w<850. {277.} else {232.};
            let width=w.min((h-reserve).max(164.)*16./9.).clamp(16.,1152.);
            ui.vertical_centered(|ui| self.image(ui,width));
            ui.add_space(6.);
            self.telemetry(ui);
            ui.add_space(6.);
            ui.add_enabled_ui(self.active_session()!=0,|ui| {
                ui.horizontal_wrapped(|ui|{
                    for (i,name) in NAMES.iter().enumerate(){
                        let id=i as u8;
                        let selected=self.pending.map_or(self.view.goal,|v|v.1)==id;
                        let text=RichText::new(*name).color(tone(id));
                        if ui.selectable_label(selected,text).clicked(){response=Some(self.order(id));}
                    }
                });
            });
            ui.label(RichText::new("На ходу скажи или напиши «теперь жёлтый плюс», «какая цель?» или «сколько осталось?»").color(LIGHT));
            let msg=if self.notice.is_empty() {"Включи микрофон для голосовых команд. Клавиши действуют только в этой игре."} else {&self.notice};
            ui.label(RichText::new(msg).color(MUTED));
        });
        if self.active_session() != 0 {
            ui.ctx().request_repaint_after(Duration::from_millis(23));
        }
        response
    }
}
