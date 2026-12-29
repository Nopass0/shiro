//! Локальный экземпляр виджетов сверки с масштабом 1:1. Контекст, текстуры
//! и очередь событий существуют только в рабочем потоке этого задания.
use super::*;
use egui::{
    vec2, CentralPanel, Event, Frame, Margin, Modifiers, PointerButton, RawInput, Rect,
    ViewportCommand, ViewportId,
};
use image::{
    codecs::png::{CompressionType, FilterType, PngEncoder},
    ExtendedColorType, ImageEncoder,
};
use std::sync::Arc;

pub(super) struct Canvas<'a> {
    task: &'a Task,
    pub(super) sheet: Sheet,
    pub(super) out: FullOutput,
    ctx: Context,
    raster: paint::Raster,
    captures: Vec<Event>,
}

impl<'a> Canvas<'a> {
    pub(super) fn new(task: &'a Task) -> Self {
        let ctx = Context::default();
        crate::theme::setup(&ctx);
        let mut sheet = Sheet::default();
        sheet.training_only = true;
        sheet.stop = task.cancel.clone();
        sheet.update(&task.root, &task.global, &ctx);
        sheet.accept_download(
            &ctx,
            Download {
                path: task.file.path.clone(),
                digest: task.file.digest.clone(),
            },
            true,
        );
        Self {
            task,
            ctx,
            sheet,
            out: FullOutput::default(),
            raster: paint::Raster::default(),
            captures: vec![],
        }
    }

    fn tick(&mut self, mut events: Vec<Event>) -> Result<(), String> {
        self.task.check()?;
        self.raster.finish(&self.out.textures_delta);
        events.append(&mut self.captures);
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W as f32, H as f32))),
            events,
            ..Default::default()
        };
        input
            .viewports
            .get_mut(&ViewportId::ROOT)
            .ok_or(BLOCKED)?
            .native_pixels_per_point = Some(1.);
        self.sheet
            .update(&self.task.root, &self.task.global, &self.ctx);
        self.out = self.ctx.run(input, |ctx| {
            CentralPanel::default()
                .frame(
                    Frame::new()
                        .fill(crate::theme::BG)
                        .inner_margin(Margin::symmetric(62, 24)),
                )
                .show(ctx, |ui| {
                    self.sheet.ui(ui, false);
                });
        });
        self.raster.update(&self.out.textures_delta);
        if self.out.pixels_per_point != 1. || !self.sheet.expanded {
            return Err(BLOCKED.into());
        }
        let mut image = None;
        for cmd in &self
            .out
            .viewport_output
            .get(&ViewportId::ROOT)
            .ok_or(BLOCKED)?
            .commands
        {
            if let ViewportCommand::Screenshot(marker) = cmd {
                let img =
                    image.get_or_insert_with(|| Arc::new(self.raster.paint(&self.ctx, &self.out)));
                self.captures.push(Event::Screenshot {
                    viewport_id: ViewportId::ROOT,
                    user_data: marker.clone(),
                    image: img.clone(),
                });
            }
        }
        self.task.check()
    }

    pub(super) fn settle(&mut self) -> Result<(), String> {
        let now = Instant::now();
        let mut ready = 0;
        while ready < 3 {
            self.tick(vec![])?;
            if now.elapsed() > Duration::from_secs(55) {
                return Err(UNAVAILABLE.into());
            }
            if self.sheet.active() || !self.captures.is_empty() {
                ready = 0;
                thread::sleep(Duration::from_millis(15));
            } else {
                ready += 1
            }
        }
        Ok(())
    }

    pub(super) fn frame(&self) -> Result<(ColorImage, Vec<u8>), String> {
        let image = self.raster.paint(&self.ctx, &self.out);
        let bytes: Vec<u8> = image
            .pixels
            .iter()
            .flat_map(|p| [p.r(), p.g(), p.b()])
            .collect();
        let mut png = vec![];
        PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Sub)
            .write_image(&bytes, W as u32, H as u32, ExtendedColorType::Rgb8)
            .map_err(|_| BLOCKED)?;
        Ok((image, png))
    }

    pub(super) fn click(&mut self, pos: Pos2) -> Result<(), String> {
        for pressed in [true, false] {
            self.tick(vec![
                Event::PointerMoved(pos),
                Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ])?;
        }
        Ok(())
    }
}
