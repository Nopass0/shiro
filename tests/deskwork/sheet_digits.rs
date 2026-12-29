//! Парные рендеры одних чисел. Эталон содержит только значения и порядок.
//! Сравниваем форматы, не передавая детектору координаты элементов.
use super::*;
use crate::theme::{self, card, text, title, AMBER, INK, LILAC, MINT, MUTE, PANEL};
use egui::{CentralPanel, Checkbox};

const NAMES: [&str; 8] = [
    "Заказы шт",
    "Продажи шт",
    "Пакеты шт",
    "Насосы шт",
    "Планы шт",
    "Остатки шт",
    "Печати шт",
    "Поставки шт",
];
fn quantity(n: i64, format: &str) -> String {
    if format == "plain" {
        return n.to_string();
    }
    let mut result = if n < 0 {
        "-".to_string()
    } else {
        String::new()
    };
    let digits = n.abs().to_string();
    for (i, c) in digits.chars().enumerate() {
        if i != 0 && (digits.len() - i) % 3 == 0 {
            result.push(' ');
        }
        result.push(c);
    }
    if format == "decimal" {
        result.push_str(",00");
    }
    result
}

#[test]
#[ignore = "Парные рендеры для bench.office_count_sheet"]
fn sheet_number_corpus() {
    let Some(scene) = std::env::var_os("SHIRO_DIGITS_FRAMES").map(PathBuf::from) else {
        return;
    };
    fs::create_dir(&scene).unwrap();
    let mut seed = std::env::var("SHIRO_DIGITS_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(814637);
    let ctx = egui::Context::default();
    theme::setup(&ctx);
    let mut atlas = paint::Raster::default();
    let mut out = egui::FullOutput::default();
    let mut truth = vec![];
    let initial = seed;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (j, scale) in [0.875_f32, 1., 1.125, 1.25, 1.5].into_iter().enumerate() {
        for page in 0..8 {
            let values: Vec<i64> = (0..NAMES.len())
                .map(|i| {
                    if page == 0 {
                        return [0, -1, -9, 5558, -8888, 6618, 700, -1050400][i];
                    }
                    let n = 1 + (i + page) % 8;
                    let order = 10_u64.pow(n as u32 - 1);
                    let value = (order + next() % (9 * order)) as i64;
                    if next() & 1 == 0 {
                        -value
                    } else {
                        value
                    }
                })
                .collect();
            for format in ["decimal", "grouped", "plain"] {
                atlas.finish(&out.textures_delta);
                let raw = RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W as f32, H as f32))),
                    ..Default::default()
                };
                out = ctx.run(raw, |ctx| {
                    CentralPanel::default().show(ctx, |ui| {
                        ui.spacing_mut().icon_width *= scale;
                        ui.spacing_mut().icon_width_inner *= scale;
                        for (i, name) in NAMES.iter().enumerate() {
                            card(PANEL, 9).show(ui, |ui| {
                                ui.set_min_width(ui.available_width());
                                ui.horizontal_wrapped(|ui| {
                                    ui.add(Checkbox::new(
                                        &mut false,
                                        text(*name, 15. * scale, INK),
                                    ));
                                    ui.add_space(7.);
                                    if (page + i) % 3 == 0 {
                                        ui.label(text("Расхождение", 13. * scale, AMBER));
                                    } else {
                                        ui.label(text("Совпало", 13. * scale, LILAC));
                                    }
                                    ui.label(title(quantity(values[i], format), 16. * scale, MINT));
                                    ui.label(text("Было 23,00    Разница 0,00", 13. * scale, MUTE));
                                });
                            });
                        }
                    });
                });
                atlas.update(&out.textures_delta);
                let image = atlas.paint(&ctx, &out);
                let rgb: Vec<_> = image
                    .pixels
                    .iter()
                    .flat_map(|p| [p.r(), p.g(), p.b()])
                    .collect();
                let filename = format!("{j}-{page}-{format}.png");
                let file = fs::File::create_new(scene.join(&filename)).unwrap();
                PngEncoder::new_with_quality(file, CompressionType::Fast, FilterType::Sub)
                    .write_image(&rgb, W as u32, H as u32, ExtendedColorType::Rgb8)
                    .unwrap();
                truth.push(json!({"name":filename,"mode":format,"scale":scale,"values":values}));
            }
        }
    }
    fs::write(
        scene.join("truth.json"),
        serde_json::to_vec_pretty(&json!({"seed":initial,"labels":NAMES,"images":truth})).unwrap(),
    )
    .unwrap();
}
