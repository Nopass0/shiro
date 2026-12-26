//! HUD is composited by egui only after RGB inference.
use super::super::{
    canvas, guide_box, keyboard_input, reticle, wrap, DT, GOLD, H, LIGHT, MINT, MUTED, PANEL, W,
};
use super::{Challenge, Kind};
use egui::{vec2, Align2, Color32, FontId, Rect, RichText, Ui};
use std::time::{Duration, Instant};

impl Challenge {
    fn update(&mut self, ui: &Ui) {
        if !self.running {
            return;
        }
        if !ui.input(|i| i.focused) {
            self.keys = [false; 8];
            self.select = false;
            self.impulse = None;
        } else if !self.auto && !ui.ctx().wants_keyboard_input() {
            keyboard_input(ui, &mut self.keys, &mut self.select);
        } else {
            self.keys = [false; 8];
        }
        let now = Instant::now();
        if let Some(start) = self.last.replace(now) {
            let dt = now.duration_since(start).as_secs_f32();
            if dt < 0.34 {
                self.fraction += dt;
            }
        }
        let count = (self.fraction / DT).floor() as usize;
        self.fraction = (self.fraction - DT * count as f32).max(0.);
        for _ in 0..count.min(3) {
            self.step();
        }
        if self.running {
            ui.ctx()
                .request_repaint_after(Duration::from_secs_f32((DT - self.fraction).max(0.001)));
        }
    }
    fn display(&mut self, ui: &mut Ui, width: f32) {
        let (rect, response, p) = canvas(
            ui,
            width,
            &self.frame,
            &mut self.dirty,
            &mut self.texture,
            "shiro-bridge",
        );
        let bg = Color32::from_rgba_unmultiplied(13, 24, 43, 222);
        let label = |at, text: String, color| {
            let text = p.layout_no_wrap(text, FontId::proportional(13.), color);
            p.rect_filled(
                Rect::from_min_size(at, vec2(text.size().x + 22., 28.)),
                8.,
                bg,
            );
            p.galley(at + vec2(11., (28. - text.size().y) / 2.), text, color);
        };
        let n = self.level.bundles.len();
        let left = rect.left_top() + vec2(10., 10.);
        label(
            left,
            format!(
                "В запасе   {}     ·     Мост   {} / {}",
                self.run.in_bag(),
                self.run.built,
                n
            ),
            LIGHT,
        );
        if width > 414. {
            let x = left + vec2(212., 0.);
            p.rect_filled(
                Rect::from_min_size(x, vec2(14. + 12. * n as f32, 28.)),
                7.,
                bg,
            );
            for i in 0..n {
                let fill = if i < self.run.built {
                    MINT
                } else if i < self.run.collected.count_ones() as usize {
                    GOLD
                } else {
                    Color32::from_rgb(80, 100, 127)
                };
                p.rect_filled(
                    Rect::from_min_size(x + vec2(8. + 12. * i as f32, 6.), vec2(8., 16.)),
                    2.,
                    fill,
                );
            }
            let t = self.run.elapsed as u32;
            label(
                rect.right_top() + vec2(-77., 10.),
                format!("{:02} : {:02}", t / 60, t % 60),
                LIGHT,
            );
        }
        if self.run.lit {
            let panel = Rect::from_center_size(rect.center(), vec2(297f32.min(width - 10.), 76.));
            p.rect_filled(panel, 12., bg);
            p.text(
                panel.center() - vec2(0., 13.),
                Align2::CENTER_CENTER,
                "Маяк зажжён",
                FontId::proportional(20.),
                MINT,
            );
            p.text(
                panel.center() + vec2(0., 14.),
                Align2::CENTER_CENTER,
                format!(
                    "{} секций   ·   Падения {}   ·   {:.1} с",
                    n, self.run.falls, self.run.elapsed
                ),
                FontId::proportional(14.),
                LIGHT,
            );
            return;
        }
        if self.running && self.auto && self.guide {
            if let Some(v) = self.pilot.target {
                guide_box(&p, rect, v.region, v.ready >= 0.68);
            }
        }
        reticle(&p, rect);
        let state = if !self.running {
            "На паузе".into()
        } else if self.run.falling {
            "Возвращение на причал".into()
        } else if !self.auto {
            "Пробел   ·   Действие".into()
        } else {
            let name = match self.pilot.goal {
                Kind::Bundle => "Собираю доски",
                Kind::Joint => "Строю мост",
                Kind::Beacon => "Иду к маяку",
            };
            self.pilot.target.map_or_else(
                || format!("{name}   ·   Осмотр"),
                |t| format!("{name}   ·   {:.1} м", t.range),
            )
        };
        label(rect.left_bottom() + vec2(10., -38.), state, MINT);
        if !self.auto && self.running && !self.run.falling {
            if response.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            if response.dragged() {
                let delta = response.drag_delta();
                let camera = &mut self.run.camera;
                camera.yaw = wrap(camera.yaw + delta.x * 1.6 / width);
                camera.pitch = (camera.pitch - delta.y * 1.6 / width).clamp(-1.05, 0.83);
                self.redraw();
                ui.ctx().request_repaint();
            } else if response.clicked() {
                self.select = true;
            }
        }
    }
    pub fn page(&mut self, ui: &mut Ui) -> Option<String> {
        self.update(ui);
        let height = ui.available_height();
        let mut output = None;
        egui::ScrollArea::vertical().id_salt("bridge-islands").auto_shrink([false,true]).show(ui,|ui|{
            ui.horizontal_wrapped(|ui|{
                ui.label(RichText::new("Мост к маяку").size(21.).strong().color(LIGHT));
                let caption=if self.running{"Пауза"}else if self.run.lit{"Ещё раз"}else if self.run.elapsed>0.{"Продолжить"}else{"Старт"};
                if ui.add(egui::Button::new(RichText::new(caption).strong().color(MINT)).fill(Color32::from_rgb(28,61,64))).clicked(){
                    output=Some(self.command(if self.running{"пауза"}else{"старт"},false));
                }
                if self.run.elapsed>0. && !self.run.lit && ui.button("Сначала").clicked(){output=Some(self.command("заново",false));}
                if ui.button("Другой мир").clicked(){output=Some(self.command("другой мир",false));}
                let label=if self.long{"Короткий мост"}else{"Длинный мост"};
                if ui.button(label).on_hover_text("Начать заново с другой длиной и шириной моста").clicked(){
                    self.long=!self.long;
                    self.reset(false);
                    output=Some(self.command("старт",false));
                }
            });
            ui.add_space(6.);
            let reserve=if ui.available_width()>620.{181.}else{236.};
            let fit=(height-reserve).max(163.)*W as f32/H as f32;
            let width=ui.available_width().min(fit).clamp(16.,1152.);
            ui.vertical_centered(|ui|self.display(ui,width));
            ui.add_space(6.);
            egui::Frame::new().fill(PANEL).corner_radius(11).inner_margin(10).show(ui,|ui|{
                ui.set_width(ui.available_width());
                ui.horizontal_wrapped(|ui|{
                    if ui.selectable_label(self.auto,"Играет Широ").clicked(){output=Some(self.command("играй сама",false));}
                    if ui.selectable_label(!self.auto,"Играю я").clicked(){output=Some(self.command("дай управление",false));}
                    ui.checkbox(&mut self.learn,"Учиться").on_hover_text("Уточнять момент действия по результату попытки. Только в памяти сеанса.");
                    ui.checkbox(&mut self.guide,"Подсветка");
                    if ui.button("Сбросить опыт").clicked(){output=Some(self.command("сбросить опыт",false));}
                });
                ui.horizontal_wrapped(|ui|{
                    ui.label(RichText::new(format!("Попытки   {}     Падения   {}",self.run.attempts,self.run.falls)).color(LIGHT));
                    ui.label(RichText::new(format!("Опыт   {}",self.pilot.examples)).color(MINT));
                    if self.auto && self.cost_ms>0.{
                        ui.label(RichText::new(format!("Решение   {:.2} мс",self.cost_ms)).color(MUTED)).on_hover_text("Время распознавания и выбора действия без отрисовки");
                        if let Some(t)=self.pilot.target.filter(|_|self.guide && self.running){
                            ui.label(RichText::new(format!("Цель   {:.0} %     Поворот   {:+.1}°",100.*t.probability,t.yaw.to_degrees())).color(GOLD));
                        }
                    }
                });
                if !self.auto{ui.label(RichText::new("WASD — шаг   ·   Стрелки или мышь — взгляд   ·   Пробел или щелчок — действие").size(13.).color(MUTED));}
                ui.label(RichText::new(&self.notice).size(13.).color(LIGHT));
            });
        });
        if output.is_some() {
            ui.ctx().request_repaint();
        }
        output
    }
}
