use super::super::super::tests::{mock, root, Fixture};
use super::super::tests::sample_window;
use super::*;
use egui::{vec2, Color32, RawInput};
use std::sync::Arc;

fn viewport() -> Rect {
    Rect::from_min_size(pos2(1., 0.), vec2(332., 151.))
}
fn shifted(second: bool) -> Rows {
    let y = if second { -37. } else { 35. };
    let boxes = [(1, 104., y, 176.), (2, 31., y + 148., 210.)]
        .into_iter()
        .map(|(id, x, y, width)| {
            (
                id,
                Rect::from_min_size(pos2(x - 11., y - 12.), vec2(width, 24.)),
                Rect::from_center_size(pos2(x, y), vec2(22., 22.)),
            )
        })
        .collect();
    Rows {
        boxes,
        clipped: true,
    }
}
fn capture(second: bool) -> (Rows, Proof, Vec<u8>) {
    let start = usize::from(second);
    let rows = shifted(second).page(start, viewport()).unwrap();
    let image = sample_window(["Сумма", "Возвраты"]);
    let (proof, bytes) = Proof::crop(&image, rows.bounds().unwrap(), 1.).unwrap();
    (rows, proof, bytes)
}

#[test]
fn sheet_pages_admit_only_intact_rows_and_vertical_motion() {
    let a = shifted(false);
    let b = shifted(true);
    assert!(a.same_layout(&b, 1.5));
    assert!(a.page(1, viewport()).is_err());
    assert!(b.page(0, viewport()).is_err());
    assert!(b.page(2, viewport()).is_err());
    let mut moved = b.clone();
    moved.boxes[0].2 = moved.boxes[0].2.translate(vec2(1., 0.));
    assert!(!a.same_layout(&moved, 2.));
    moved.boxes.reverse();
    assert!(!b.same_layout(&moved, 1.));
    let mut clip = viewport();
    clip.max.y = 48.;
    assert!(a.page(0, clip).is_err());
    assert_eq!(a.page(0, viewport()).unwrap().boxes.len(), 1);
    assert_eq!(b.page(1, viewport()).unwrap().boxes.len(), 1);
}

#[test]
fn sheet_page_mapping_rejects_skips_scale_changes_and_pixels_over_budget() {
    let mut album = Album::default();
    let (rows, proof, rgb) = capture(false);
    assert!(album.append(1, rows, proof, rgb).is_err());
    let (rows, proof, rgb) = capture(false);
    let width = proof.width as usize;
    let height = proof.height as usize;
    let expected = rgb.clone();
    album.append(0, rows, proof, rgb).unwrap();
    let (rows, mut proof, rgb) = capture(true);
    proof.scale = 1.25;
    assert!(album.append(1, rows, proof, rgb).is_err());
    let (rows, mut proof, rgb) = capture(true);
    proof.width = 4096;
    proof.height = 4096;
    assert!(album.append(1, rows, proof, rgb).is_err());
    let (rows, proof, rgb) = capture(true);
    let last = rgb.clone();
    album.append(1, rows, proof, rgb).unwrap();
    let (geometry, proof, joined) = album.join().unwrap();
    assert!(album.rgb.is_empty() && album.join().is_err());
    assert_eq!(geometry.boxes.len(), 2);
    let stride = proof.width as usize * 3;
    for (target, source) in joined
        .chunks_exact(stride)
        .zip(expected.chunks_exact(width * 3))
    {
        assert_eq!(&target[..source.len()], source);
    }
    assert_eq!(&joined[height * stride..], &last);
    assert_eq!(geometry.boxes[0].2.center(), pos2(18., 19.));
    assert_eq!(geometry.boxes[1].2.center(), pos2(18., 19. + height as f32));
}

#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    Pixel,
    File,
    Cancel,
}

fn exercise(fault: Fault) {
    let dir = Fixture::new();
    let ctx = Context::default();
    let mut plan = mock(&dir);
    let local = Halt::default();
    let global = Halt::default();
    let mut job = Sweep::new(
        session::Reader::new(&root()),
        "Сверь сумму и возвраты".to_owned(),
        true,
        &plan,
    );
    let original = sample_window(["Сумма", "Возвраты"]);
    let mut page = 0;
    let mut sequence = vec![];
    let started = Instant::now();
    for _ in 0..2400 {
        assert!(started.elapsed() < Duration::from_secs(34));
        if matches!(job.stage, Stage::Go) {
            page = job.start();
        }
        let mut input = RawInput {
            screen_rect: Some(viewport()),
            ..Default::default()
        };
        if let Stage::Read(marker, _) = &job.stage {
            let mut image = original.clone();
            if job.verifying == Some(0) {
                match fault {
                    Fault::Pixel => image[(120, 32)] = Color32::RED,
                    Fault::File => std::fs::write(dir.first(), b"changed content").unwrap(),
                    Fault::Cancel => global.interrupt(),
                    Fault::None => (),
                }
            }
            sequence.push(page);
            input.events.push(Event::Screenshot {
                viewport_id: ViewportId::ROOT,
                user_data: marker.clone(),
                image: Arc::new(image),
            });
        }
        let mut result = None;
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.set_clip_rect(viewport());
                if result.is_none() {
                    result = Some(job.advance(
                        ui,
                        shifted(page == 1),
                        &mut plan,
                        &local,
                        &global,
                        &Default::default(),
                    ));
                }
            });
        });
        match result.unwrap() {
            Ok(false) => {
                assert!(plan.selected.is_empty() && !plan.only_differences);
                if matches!(job.stage, Stage::Predict(..) | Stage::Final(_)) {
                    thread::sleep(Duration::from_millis(8));
                }
            }
            end => {
                assert_eq!(sequence, vec![0, 1, 1, 0]);
                if fault == Fault::None {
                    assert_eq!(end, Ok(true));
                    assert_eq!(plan.selected, vec![1, 2]);
                    assert!(plan.only_differences);
                } else {
                    assert!(end.is_err());
                    assert!(plan.selected.is_empty() && !plan.only_differences);
                }
                assert!(!plan.source.output().exists());
                return;
            }
        }
    }
    panic!("Не завершена обработка снимков.");
}

#[test]
#[ignore = "Нужно встроенное окружение или локальные зависимости OCR."]
fn sheet_runtime_scroll_reviews_pages_and_rejects_changes_before_selection() {
    for mode in [Fault::None, Fault::Pixel, Fault::File, Fault::Cancel] {
        exercise(mode);
    }
}
