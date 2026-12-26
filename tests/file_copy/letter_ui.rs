use super::super::tests::Sample;
use super::*;
use crate::{
    pages::layout_tests::{click, draw, fixture, text_rect},
    Page,
};
use egui::vec2;

#[test]
fn compact_editor_requires_review_and_explicit_consent_for_exactly_one_file() {
    for size in [vec2(892., 832.), vec2(1100., 780.)] {
        let temp = Sample::new();
        let (ctx, mut app) = fixture(Page::Desk);
        let press = |app: &mut crate::App, label: &str| {
            let _ = draw(&ctx, app, size, vec![]);
            let out = draw(&ctx, app, size, vec![]);
            click(&ctx, app, size, text_rect(&out, label).center());
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while app.letters.job.is_some() {
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
                app.letters.poll(&ctx);
            }
        };
        press(&mut app, "Документ и письмо");
        assert!(app.letters.open);
        app.letters.files = vec![temp.path()];
        press(&mut app, "Запись 07.txt");
        press(&mut app, "Создать рабочую копию");
        let case = app.letters.case.clone().unwrap();
        assert!(case.working && !app.letters.can_save());
        app.letters.start(&ctx, Action::Save);
        assert!(app.letters.job.is_none() && !case.message().exists());
        press(&mut app, "Перечитать и проверить");
        assert!(app.letters.review.is_some() && !app.letters.can_save());
        press(&mut app, "Сохранить черновик");
        assert!(!case.message().exists());
        let confirm = "Подтверждаю единственное вложение — Запись 07.txt";
        press(&mut app, confirm);
        assert!(app.letters.can_save());
        press(&mut app, "К действиям");
        assert!(!app.letters.open && !app.letters.can_save());
        press(&mut app, "Документ и письмо");
        assert!(app.letters.case.is_some() && app.letters.review.is_none());
        press(&mut app, "Перечитать и проверить");
        press(&mut app, confirm);
        assert!(app.letters.can_save());
        fs::write(case.copy(), b"updated").unwrap();
        press(&mut app, "Сохранить черновик");
        assert!(!case.message().exists() && !app.letters.can_save());
        assert!(app.letters.review.is_none());
        press(&mut app, "Перечитать и проверить");
        press(&mut app, confirm);
        press(&mut app, "Сохранить черновик");
        assert!(case.message().exists() && !app.letters.can_save());
        let out = draw(&ctx, &mut app, size, vec![]);
        text_rect(&out, "Черновик и вложение проверены");
        app.stop();
        assert!(!app.letters.open && app.letters.files.is_empty() && app.letters.case.is_none());
    }
}
