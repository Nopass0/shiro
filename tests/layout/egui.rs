use super::*;

pub(crate) fn fixture(page: Page) -> (Context, App) {
    let ctx = Context::default();
    theme::setup(&ctx);
    let state = State {
        ready: true,
        pix: true,
        practice_fast: true,
        practice_speak: true,
        drawings: true,
        zoom: 1.7,
        mood: json!({"energy":0.38, "focus":0.25, "mood":"сосредоточенно"}),
        ..Default::default()
    };
    let app = App {
        root: PathBuf::new(),
        camera: Default::default(),
        work: Default::default(),
        copies: Default::default(),
        letters: Default::default(),
        feed: Default::default(),
        contacts: Default::default(),
        chess: Default::default(),
        reflex: Default::default(),
        arc: Default::default(),
        voxel: Default::default(),
        page,
        state,
        worker: None,
        engine: None,
        sound: audio::Sound::new(),
        devices: Default::default(),
        desktop: desktop::Lane::new(|| {}),
        motor: motor::Motor::new(None),
        clock: Instant::now(),
        sample: "Давай я сначала расскажу, как это работает, а потом мы вместе всё проверим."
            .into(),
        voice_mode: "auto".into(),
        tone: 0.,
        speed: 1.,
        history: VecDeque::new(),
        shortcuts: mpsc::channel().1,
        closing: Arc::default(),
        last_meter: Instant::now(),
    };
    (ctx, app)
}

fn attach_board(app: &mut App) {
    let win = Target {
        handle: 1,
        pid: 1,
        app: "shiroblocks.exe".into(),
        class: "ShiroBlockLab".into(),
        title: "Учебное окно".into(),
        rect: [0, 0, 880, 770],
    };
    app.state.target = Some(win.clone());
    app.state.shot = Some(Snapshot {
        field_checked: false,
        editor: None,
        win,
        nodes: vec![],
        via: "RGB".into(),
        focus: String::new(),
        protected: false,
        pixels: Some("fixture".into()),
    });
    app.state.current = "Разложи карточки".into();
    app.state.result = json!({
        "status":"confirm","route":"board",
        "text":"Сортировка карточек. Разреши серию из 9 переносов в ShiroBlocks. Каждый ход проверю по новому снимку.",
        "action":{"op":33,"label":"Перенос","point":[0.147,0.875],"end":[0.735,0.421],"proof":"board"},
        "board":{"total":9,"placed":0,"ms":235,"score":0.98,"kind":"cards"}
    });
}

pub(crate) fn draw(ctx: &Context, app: &mut App, size: Vec2, events: Vec<Event>) -> FullOutput {
    draw_at_dpi(ctx, app, size, events, 1.)
}

fn draw_at_dpi(
    ctx: &Context,
    app: &mut App,
    size: Vec2,
    events: Vec<Event>,
    dpi: f32,
) -> FullOutput {
    let mut input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events,
        ..Default::default()
    };
    input
        .viewports
        .get_mut(&ViewportId::ROOT)
        .unwrap()
        .native_pixels_per_point = Some(dpi);
    ctx.run(input, |ctx| {
        eframe::App::update(app, ctx, &mut eframe::Frame::_new_kittest());
    })
}

// Inspect actual paint bounds. A widget can fit the viewport but be covered
// by its own scroll area, or remain in the layout without being painted.
pub(crate) fn text_rect(out: &FullOutput, label: &str) -> Rect {
    let (r, clip) = out
        .shapes
        .iter()
        .rev()
        .find_map(|s| match &s.shape {
            Shape::Text(t) if t.galley.text() == label => {
                Some((t.galley.rect.translate(t.pos.to_vec2()), s.clip_rect))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing {label}"));
    assert!(
        clip.expand(0.5).contains_rect(r),
        "{label} {r:?} clipped by {clip:?}"
    );
    r
}

pub(crate) fn surface(out: &FullOutput, label: &str, fill: Color32) -> Rect {
    let word = text_rect(out, label);
    let (r, clip) = out
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            Shape::Rect(bg) if bg.fill == fill && bg.rect.contains_rect(word) => {
                Some((bg.rect, s.clip_rect))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing surface for {label}"));
    assert!(clip.contains_rect(r), "{label} {r:?} clipped by {clip:?}");
    r
}

fn assert_board(out: &FullOutput, size: Vec2) -> Rect {
    let card = surface(out, "Разрешить серию в упражнении?", PLUM);
    let input = surface(out, "Отправить", PANEL);
    assert!(card.bottom() + 5. <= input.top(), "{card:?} {input:?}");
    assert!(input.bottom() <= size.y - 20.);
    for (label, fill) in [
        ("Подтвердить    F10", MINT),
        ("Показать перенос", ROW),
        ("Отменить    F9", ROW),
    ] {
        let button = surface(out, label, fill);
        assert!(card.shrink(7.).contains_rect(button));
        assert!(button.height() >= 30.);
    }
    card
}

const SIZES: [Vec2; 2] = [vec2(892., 832.), vec2(1100., 780.)];

#[test]
fn approval_stays_above_input_across_scales() {
    for size in SIZES {
        let (ctx, mut app) = fixture(Page::Desk);
        attach_board(&mut app);
        for scale in [1., 1.25, 1.5, 2.] {
            let out = draw_at_dpi(&ctx, &mut app, size, vec![], scale);
            assert_eq!(out.pixels_per_point, scale);
            assert_board(&out, size);
            for label in [
                "На месте    0 из 9",
                "План готов",
                "Стрелки",
                "Каждый ход",
                "Лупа",
                "1.7×",
                "Разрешить снимки только выбранного окна",
            ] {
                text_rect(&out, label);
            }
            text_rect(&out, string(&app.state.result["text"]));
            assert!(!app.state.pending && app.state.series.is_none());
        }
    }
}

#[test]
fn scrolling_long_content_does_not_move_confirmation() {
    let (ctx, mut app) = fixture(Page::Desk);
    attach_board(&mut app);
    app.state.warning = "Проверь выбранное окно. ".repeat(10);
    app.state.result["text"] = Value::String("Длинное описание. ".repeat(90));
    app.state.result["info"] = Value::String("Длинные сведения о шаге. ".repeat(40));
    app.state.result["steps"] = json!(vec!["Описание шага. ".repeat(20); 12]);
    let size = vec2(886., 644.);
    let out = draw(&ctx, &mut app, size, vec![]);
    let card = assert_board(&out, size);
    let initial = text_rect(&out, "Окно Windows");
    let events = vec![
        Event::PointerMoved(initial.center()),
        Event::MouseWheel {
            unit: MouseWheelUnit::Point,
            delta: vec2(0., -260.),
            modifiers: Modifiers::NONE,
        },
    ];
    let _ = draw(&ctx, &mut app, size, events);
    let out = draw(&ctx, &mut app, size, vec![]);
    assert_eq!(card, assert_board(&out, size));
    assert!(!out.shapes.iter().any(|s| matches!(&s.shape,Shape::Text(t) if t.galley.text()=="Окно Windows" && initial.contains(t.pos))));
}

pub(crate) fn click(ctx: &Context, app: &mut App, size: Vec2, pos: Pos2) {
    let button = |pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let _ = draw(ctx, app, size, vec![Event::PointerMoved(pos), button(true)]);
    let _ = draw(ctx, app, size, vec![button(false)]);
}

#[test]
fn drawing_options_never_authorize_a_transfer() {
    let (ctx, mut app) = fixture(Page::Desk);
    attach_board(&mut app);
    app.state.drawings = false;
    let size = SIZES[0];
    let out = draw(&ctx, &mut app, size, vec![]);
    let arrows = text_rect(&out, "Стрелки").center();
    let guided = text_rect(&out, "Каждый ход").center();
    let lens = text_rect(&out, "Лупа").right_center() + vec2(84., 0.);
    click(&ctx, &mut app, size, guided);
    assert!(!app.state.guided);
    click(&ctx, &mut app, size, arrows);
    click(&ctx, &mut app, size, guided);
    click(&ctx, &mut app, size, lens);
    assert!(app.state.drawings && app.state.guided);
    assert!(app.state.zoom > 1.7);
    assert!(!app.state.pending && app.state.series.is_none());
    assert_eq!(app.state.result["status"], "confirm");
    let out = draw(&ctx, &mut app, size, vec![]);
    click(
        &ctx,
        &mut app,
        size,
        text_rect(&out, "Отменить    F9").center(),
    );
    assert!(app.state.result.is_null() && !app.state.pending);
}

#[test]
fn sidebar_has_icons_and_space_above_status() {
    for size in [SIZES[0], SIZES[1], vec2(886., 644.)] {
        let (ctx, mut app) = fixture(Page::Desk);
        let out = draw(&ctx, &mut app, size, vec![]);
        let islands = text_rect(&out, "Острова");
        let status = text_rect(&out, "Нет связи");
        assert!(
            islands.bottom() + 7. <= status.top(),
            "{size:?} {islands:?} {status:?}"
        );
        for name in ["Острова", "ARC-AGI", "Камера", "Задачи"] {
            let row = text_rect(&out, name);
            let icon = Rect::from_center_size(row.left_center() - vec2(22., 0.), Vec2::splat(24.));
            let n = out
                .shapes
                .iter()
                .filter(|s| {
                    let r = s.shape.visual_bounding_rect();
                    r.is_positive() && icon.contains_rect(r)
                })
                .count();
            assert!(n >= 3, "missing {name} icon");
        }
    }
}

#[test]
fn studio_palette_and_settings_fit_even_with_long_sample() {
    // Trigger the local voice controls with an empty sentinel. No speech worker is started.
    let root = std::env::temp_dir().join(format!("shiro-layout-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir(root.join("runtime")).unwrap();
    std::fs::File::create_new(root.join("runtime/python.exe")).unwrap();
    let dir = root.join("base/mel");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::File::create_new(dir.join("flow.onnx")).unwrap();
    std::fs::File::create_new(root.join("base/voice_dialogue.npz")).unwrap();
    for gestures in [false, true] {
        let caption = if gestures {
            std::fs::File::create_new(root.join("base/voice_gestures.npz")).unwrap();
            "• Синтез   /   Остальные из студии"
        } else {
            "Студийные записи"
        };
        for size in SIZES {
            let (ctx, mut app) = fixture(Page::Voice);
            app.root = root.clone();
            for (mode, last) in ["С улыбкой", "Досада", "Ух!", "Тише...", "Остановилась"]
                .into_iter()
                .enumerate()
            {
                app.state.mode = mode;
                if mode > 0 {
                    app.sample = "Я".repeat(650);
                }
                let out = draw(&ctx, &mut app, size, vec![]);
                for label in [
                    "Озвучить",
                    "С досадой",
                    "Вдохи",
                    caption,
                    last,
                    "Отменить",
                    "Сбросить",
                ] {
                    let r = text_rect(&out, label);
                    assert!(
                        r.right() <= size.x - 19.5 && r.bottom() <= size.y - 24.,
                        "{label} {r:?} {size:?}"
                    );
                }
                if gestures && mode == 3 {
                    let mark = text_rect(&out, "У-у-у");
                    assert!(mark.bottom() <= size.y - 24.);
                }
                assert!(text_rect(&out, "Сбросить").top() > text_rect(&out, last).bottom());
            }
        }
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn needle_keeps_its_separate_keyboard_grant() {
    let (ctx, mut app) = fixture(Page::Desk);
    let win = Target {
        handle: 1,
        pid: 1,
        title: "Учебный поиск".into(),
        app: "ShiroNeedle.exe".into(),
        class: "ShiroNeedleLab".into(),
        rect: [0, 0, 866, 832],
    };
    let shot = Snapshot {
        field_checked: false,
        editor: None,
        win: win.clone(),
        via: "RGB".into(),
        focus: "none".into(),
        nodes: vec![],
        protected: false,
        pixels: Some("fixture".into()),
    };
    let result = json!({
        "route":"needle","source":"needle","status":"confirm",
        "text":"Проверю выбранное окно и нажму только на совпадение.",
        "action":{"op":desktop::NEEDLE_CLICK,"proof":"needle",
            "source_box":[75./866.,389./832.,127./866.,411./832.],
            "target_box":[26./866.,54./832.,800./866.,122./832.],
            "point":[101./866.,400./832.]},
        "needle":{"kind":"word","page":1,"pages":3,"score":0.98,
            "step":"click","found":false,"reason":""}
    });
    app.state.search = needle::Search::review(None, &result, &win, &shot).unwrap();
    app.state.target = Some(win);
    app.state.shot = Some(shot);
    app.state.result = result;
    let size = SIZES[0];
    let out = draw(&ctx, &mut app, size, vec![]);
    let card = surface(&out, "Разрешить поиск в ShiroNeedle?", PLUM);
    let grant = surface(&out, "F10   Начать поиск", TURQ);
    assert!(card.contains_rect(grant));
    assert!(card.contains_rect(text_rect(&out, "Показать совпадение")));
    assert!(card.bottom() + 5. <= surface(&out, "Отправить", PANEL).top());
    click(&ctx, &mut app, size, grant.center());
    assert!(!app.state.search.as_ref().unwrap().active());
}
