//! Нажатия в egui, кадры со штатных треугольников окна или своего окна Win32.
//! Обрабатываем свежий файл через настоящий процесс из поставки приложения.
use super::*;
use crate::{
    deskwork::sheet::tests::root,
    pages::layout_tests::{fixture, text_rect},
    Page,
};
use egui::{vec2, DroppedFile, Modifiers, PointerButton, Pos2, RawInput};
use std::{fs, sync::Arc};
#[path = "sheet_digits.rs"]
mod digits;
#[cfg(windows)]
#[path = "mail/window.rs"]
mod native;
#[path = "mail/paint.rs"]
mod paint;

const W: usize = 1120;
const H: usize = 870;

#[test]
#[ignore = "Рендер egui и два запуска локального Python с весами OCR."]
fn sheet_runtime_compares_negative_totals_from_egui() {
    let scene = std::env::var_os("SHIRO_NUMBER_FRAMES").map(PathBuf::from);
    if let Some(d) = &scene {
        fs::create_dir(d).unwrap();
    }
    #[cfg(windows)]
    let native = scene.as_ref().map(|_| native::Window::new());
    let run = |prefix, input, question, selected| {
        compare_form(
            prefix,
            input,
            question,
            selected,
            scene.as_deref(),
            #[cfg(windows)]
            native.as_ref(),
        )
    };
    run("",
        "Отдел;Заказы ₽;Налог ₽;Аванс ₽;Скидки ₽;Выручка ₽\nСевер;5;7,25;-1010,50;-11;1250\nЮг;7;-16,25;-224,06;2;125\nИтого;13;-9;-1200;-8;1375\n",
        "Итоги ₽ ровно -9, в письмо только расхождения", vec![2,4]);
    run("шт-",
        "Отдел;Заказы шт;Продажи шт;Пакеты шт;Планы шт;Остатки шт\nСевер;6000;-8000;7;0;1572\nЮг;618;-888;0;0;-10000\nИтого;6618;-8888;7;0;-8420\n",
        "Итоги шт наименьшие 2, в письмо только расхождения", vec![2,5]);
}

fn compare_form(
    prefix: &str,
    input: &str,
    question: &str,
    selected: Vec<usize>,
    scene: Option<&std::path::Path>,
    #[cfg(windows)] native: Option<&native::Window>,
) {
    #[cfg(windows)]
    let initial = native.map(|w| w.captures()).unwrap_or_default();
    let dir = Fixture::new();
    fs::write(dir.first(), input).unwrap();
    let (ctx, mut app) = fixture(Page::Deskwork);
    app.root = root();
    let mut out = egui::FullOutput::default();
    let mut raster = paint::Raster::default();
    let mut next = Vec::new();
    let mut count = 0;
    let mut click = None;
    let mut task = 0;
    let mut settled = 0;
    let start = Instant::now();
    for frame in 0..2400 {
        let mut events = std::mem::take(&mut next);
        let mut drops = vec![];
        if frame == 2 {
            drops.push(DroppedFile {
                path: Some(dir.first()),
                ..Default::default()
            });
        }
        if let Some((pos, pressed)) = click.take() {
            #[cfg(windows)]
            if let Some(window) = &native {
                window.button(pos, pressed);
            }
            events.push(Event::PointerMoved(pos));
            events.push(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            });
            if pressed {
                click = Some((pos, false));
            }
        }
        raster.finish(&out.textures_delta);
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(W as f32, H as f32))),
            events,
            dropped_files: drops,
            ..Default::default()
        };
        out = ctx.run(raw, |ctx| {
            eframe::App::update(&mut app, ctx, &mut eframe::Frame::_new_kittest())
        });
        raster.update(&out.textures_delta);
        let markers: Vec<_> = out.viewport_output[&ViewportId::ROOT]
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                ViewportCommand::Screenshot(marker) => Some(marker.clone()),
                _ => None,
            })
            .collect();
        let work = &app.work.sheet;
        if task == 4 && click.is_none() && !work.active() {
            settled += 1;
        }
        let finished = settled >= 3;
        if !markers.is_empty() || (finished && scene.is_some()) {
            let image = raster.paint(&ctx, &out);
            #[cfg(windows)]
            let image = match &native {
                Some(window) => window.capture(image),
                None => image,
            };
            let image = Arc::new(image);
            if let Some(dest) = &scene {
                let rgb: Vec<_> = image
                    .pixels
                    .iter()
                    .flat_map(|p| [p.r(), p.g(), p.b()])
                    .collect();
                let file =
                    fs::File::create_new(dest.join(format!("{prefix}кадр-{count}.png"))).unwrap();
                PngEncoder::new_with_quality(file, CompressionType::Fast, FilterType::Sub)
                    .write_image(&rgb, W as u32, H as u32, ExtendedColorType::Rgb8)
                    .unwrap();
            }
            for user_data in markers {
                count += 1;
                next.push(Event::Screenshot {
                    viewport_id: ViewportId::ROOT,
                    user_data,
                    image: image.clone(),
                });
            }
        }
        if finished {
            let plan = work.preview.as_ref().unwrap();
            assert_eq!(plan.selected, selected, "{}", work.status);
            assert!(plan.only_differences && plan.diff_count() == 1);
            assert!(count >= 2);
            assert!(!plan.source.output().exists());
            assert_eq!(fs::read_to_string(dir.first()).unwrap(), input);
            if let Some(dest) = &scene {
                #[cfg(windows)]
                let (transport, captures) = {
                    let win = native.as_ref().unwrap();
                    let [a, b] = win.captures();
                    let counts = [a - initial[0], b - initial[1]];
                    let method = match counts {
                        [0, 0] => panic!("Пропущен захват"),
                        [0, _] => "Win32 WM_PRINTCLIENT",
                        [_, 0] => "Win32 PrintWindow",
                        _ => win.transport(),
                    };
                    (method, counts)
                };
                #[cfg(not(windows))]
                let (transport, captures) = ("egui CPU", [0usize; 2]);
                let report = json!({
                    "transport":transport,"print_window":captures[0],"wm_printclient":captures[1],
                    "source":input,"question":question,
                    "selected":plan.selected,"differences":plan.diff_count(),"render":"egui mesh CPU",
                    "captures":count,"elapsed_ms":start.elapsed().as_millis() as u64,
                });
                fs::write(
                    dest.join(format!("{prefix}checked.json")),
                    serde_json::to_vec_pretty(&report).unwrap(),
                )
                .unwrap();
            }
            return;
        }
        if task < 4 && click.is_none() && frame > 2 && work.preview.is_some() && !work.active() {
            let press = |name| {
                let pos = text_rect(&out, name).center();
                Some((Pos2::new(pos.x.round(), pos.y.round()), true))
            };
            match task {
                0 => {} // дождаться закрепления области ввода
                1 => click = press("Сверь заказы и сумму без объёма"),
                2 => next.push(Event::Text(question.into())),
                3 => click = press("Выбрать по окну"),
                _ => panic!("Не удалось выбрать. {}", work.status),
            }
            task += 1;
        } else if work.active() {
            thread::sleep(Duration::from_millis(16));
        }
        assert!(start.elapsed() < Duration::from_secs(58), "{}", work.status);
    }
    panic!("Не опубликован результат. {}", app.work.sheet.status);
}
