// Рендеринг закрытой учебной панели в памяти. Поддерживает только обычные сетки egui.
// Рисует готовые треугольники egui. Не знает ни текста, ни назначения
// элементов. Единственный поддержанный режим — 1 физический пиксель на точку.
use egui::{
    epaint::{ImageData, Primitive, Vertex},
    Color32, ColorImage, Context, FullOutput, Rect, TextureId, TexturesDelta,
};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Raster(HashMap<TextureId, ColorImage>);

impl Raster {
    pub(super) fn update(&mut self, changes: &TexturesDelta) {
        for (id, delta) in &changes.set {
            let [w, h] = delta.image.size();
            let pixels = match &delta.image {
                ImageData::Color(image) => image.pixels.clone(),
                ImageData::Font(image) => image.srgba_pixels(None).collect(),
            };
            if let Some([x, y]) = delta.pos {
                let atlas = self.0.get_mut(id).unwrap();
                let stride = atlas.width();
                for j in 0..h {
                    let start = (y + j) * stride + x;
                    atlas.pixels[start..start + w].copy_from_slice(&pixels[j * w..(j + 1) * w]);
                }
            } else {
                self.0.insert(
                    *id,
                    ColorImage {
                        size: [w, h],
                        pixels,
                    },
                );
            }
        }
    }

    pub(super) fn finish(&mut self, changes: &TexturesDelta) {
        for id in &changes.free {
            self.0.remove(id);
        }
    }

    pub(super) fn paint(&self, ctx: &Context, out: &FullOutput) -> ColorImage {
        assert_eq!(out.pixels_per_point, 1.);
        let mut dst = ColorImage::new([super::W, super::H], Color32::BLACK);
        for job in ctx.tessellate(out.shapes.clone(), 1.) {
            let Primitive::Mesh(mesh) = job.primitive else {
                panic!("Неожиданный шейдер в тесте.")
            };
            let atlas = &self.0[&mesh.texture_id];
            for ids in mesh.indices.chunks_exact(3) {
                let triangle = [0, 1, 2].map(|n| mesh.vertices[ids[n] as usize]);
                draw(&mut dst, job.clip_rect, atlas, triangle);
            }
        }
        dst
    }
}

// Полуоткрытый интервал на строке исключает двойное наложение
// полупрозрачного глифа на общей диагонали двух треугольников.
fn draw(dst: &mut ColorImage, clip: Rect, atlas: &ColorImage, t: [Vertex; 3]) {
    let [a, b, c] = t;
    let edge = |x: f32| (x - 0.5).ceil().max(0.) as usize;
    let top = edge(clip.top().max(a.pos.y.min(b.pos.y).min(c.pos.y)));
    let bottom = edge(clip.bottom().min(a.pos.y.max(b.pos.y).max(c.pos.y))).min(super::H);
    let u = b.pos - a.pos;
    let v = c.pos - a.pos;
    let cross = u.x * v.y - u.y * v.x;
    if top >= bottom || cross.abs() < 1e-5 {
        return;
    }
    let width = atlas.width() as f32;
    let height = atlas.height() as f32;
    let solid = t
        .iter()
        .all(|p| p.uv == egui::Pos2::ZERO && p.color == a.color && p.color.a() == 255);
    let x0 = edge(clip.left());
    let x1 = edge(clip.right()).min(super::W);
    for y in top..bottom {
        let py = y as f32 + 0.5;
        let mut left = f32::INFINITY;
        let mut right = f32::NEG_INFINITY;
        for (p, q) in [(a.pos, b.pos), (b.pos, c.pos), (c.pos, a.pos)] {
            let (s, e) = if p.y < q.y { (p, q) } else { (q, p) };
            if s.y <= py && py < e.y {
                let x = s.x + (e.x - s.x) * (py - s.y) / (e.y - s.y);
                left = left.min(x);
                right = right.max(x);
            }
        }
        let start = x0.max(edge(left));
        let end = x1.min(edge(right));
        if start >= end {
            continue;
        }
        let line = &mut dst.pixels[y * super::W + start..y * super::W + end];
        if solid {
            line.fill(a.color);
            continue;
        }
        let dy = py - a.pos.y;
        for (j, old) in line.iter_mut().enumerate() {
            let dx = (start + j) as f32 + 0.5 - a.pos.x;
            let f = (dx * v.y - dy * v.x) / cross;
            let g = (dy * u.x - dx * u.y) / cross;
            let h = 1. - f - g;
            let tx = (h * a.uv.x + f * b.uv.x + g * c.uv.x) * width;
            let ty = (h * a.uv.y + f * b.uv.y + g * c.uv.y) * height;
            let ink = atlas[(
                (tx as usize).min(atlas.width() - 1),
                (ty as usize).min(atlas.height() - 1),
            )];
            let channel = |i: usize| {
                (h * a.color[i] as f32 + f * b.color[i] as f32 + g * c.color[i] as f32)
                    * ink[i] as f32
                    / 255.
            };
            let back = 1. - channel(3) / 255.;
            let blend = |i: usize| (channel(i) + old[i] as f32 * back + 0.5) as u8;
            *old = Color32::from_rgb(blend(0), blend(1), blend(2));
        }
    }
}
