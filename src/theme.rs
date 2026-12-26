//! Small paint primitives shared by the pages. Colours are in sRGB.
use egui::{self, *};
pub const BG: Color32 = rgb(15, 20, 33);
pub const BAR: Color32 = rgb(19, 25, 41);
pub const PANEL: Color32 = rgb(25, 33, 52);
pub const ROW: Color32 = rgb(35, 45, 66);
pub const EDGE: Color32 = rgb(46, 58, 80);
pub const INK: Color32 = rgb(237, 243, 252);
pub const MUTE: Color32 = rgb(165, 180, 205);
pub const FAINT: Color32 = rgb(133, 151, 179);
pub const MINT: Color32 = rgb(101, 223, 194);
pub const TURQ: Color32 = rgb(28, 61, 64);
pub const LILAC: Color32 = rgb(180, 160, 255);
pub const PLUM: Color32 = rgb(55, 47, 82);
pub const AMBER: Color32 = rgb(255, 202, 136);
pub const CORAL: Color32 = rgb(255, 144, 141);
pub const fn rgb(r: u8, g: u8, b: u8) -> Color32 {
    Color32::from_rgb(r, g, b)
}
pub fn mix(a: Color32, b: Color32, p: f32) -> Color32 {
    let c = |u: u8, v: u8| (u as f32 + (v as f32 - u as f32) * p.clamp(0., 1.)) as u8;
    rgb(c(a.r(), b.r()), c(a.g(), b.g()), c(a.b(), b.b()))
}
pub fn font(sz: f32, heavy: bool) -> FontId {
    if heavy {
        FontId::new(sz, FontFamily::Name("title".into()))
    } else {
        FontId::proportional(sz)
    }
}
pub fn text(t: impl Into<String>, sz: f32, c: Color32) -> RichText {
    RichText::new(t).font(font(sz, false)).color(c)
}
pub fn title(t: impl Into<String>, sz: f32, c: Color32) -> RichText {
    RichText::new(t).font(font(sz, true)).color(c)
}
pub fn setup(c: &Context) {
    let mut d = FontDefinitions::default();
    for (id, data) in [
        (
            "regular",
            include_bytes!("../assets/fonts/NotoSans-Regular.ttf").as_slice(),
        ),
        (
            "title",
            include_bytes!("../assets/fonts/NotoSans-Bold.ttf").as_slice(),
        ),
    ] {
        d.font_data
            .insert(id.into(), FontData::from_static(data).into());
    }
    d.families
        .get_mut(&FontFamily::Proportional)
        .unwrap()
        .insert(0, "regular".into());
    let mut names = d.families[&FontFamily::Proportional].clone();
    names.insert(0, "title".into());
    d.families.insert(FontFamily::Name("title".into()), names);
    c.set_fonts(d);
    let mut s = Style::default();
    s.visuals = Visuals::dark();
    s.visuals.override_text_color = Some(INK);
    s.visuals.panel_fill = BG;
    s.visuals.window_fill = BAR;
    s.visuals.extreme_bg_color = BAR;
    s.visuals.faint_bg_color = PANEL;
    s.visuals.selection.bg_fill = rgb(47, 86, 101);
    s.visuals.selection.stroke = Stroke::new(1.5_f32, MINT);
    s.visuals.widgets.inactive.bg_fill = ROW;
    s.visuals.widgets.inactive.weak_bg_fill = ROW;
    s.visuals.widgets.inactive.fg_stroke = Stroke::new(1_f32, MUTE);
    s.visuals.widgets.inactive.bg_stroke = Stroke::new(1_f32, EDGE);
    s.visuals.widgets.hovered.weak_bg_fill = rgb(48, 63, 88);
    s.visuals.widgets.hovered.bg_stroke = Stroke::new(1_f32, MINT);
    s.visuals.widgets.hovered.fg_stroke = Stroke::new(1_f32, INK);
    s.visuals.widgets.active.weak_bg_fill = TURQ;
    s.visuals.widgets.active.bg_stroke = Stroke::new(1_f32, MINT);
    s.visuals.widgets.open.weak_bg_fill = TURQ;
    s.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, EDGE);
    s.visuals.widgets.noninteractive.fg_stroke = Stroke::new(1_f32, MUTE);
    s.visuals.widgets.noninteractive.corner_radius = CornerRadius::same(8);
    s.spacing.button_padding = vec2(12., 7.);
    s.spacing.item_spacing = vec2(8., 7.);
    s.spacing.interact_size = vec2(30., 28.);
    s.text_styles.insert(TextStyle::Body, font(14., false));
    s.text_styles.insert(TextStyle::Button, font(14., false));
    c.set_theme(egui::ThemePreference::Dark);
    c.set_style_of(egui::Theme::Dark, s.clone());
    c.set_style_of(egui::Theme::Light, s);
}
pub fn card(fill: Color32, n: i8) -> Frame {
    Frame::new().fill(fill).corner_radius(16).inner_margin(n)
}
pub fn key(ui: &mut Ui, label: &str, on: bool) -> bool {
    ui.add(
        Button::new(title(label, 13., if on { MINT } else { MUTE }))
            .fill(if on { TURQ } else { ROW })
            .corner_radius(9)
            .stroke(Stroke::NONE),
    )
    .on_hover_cursor(CursorIcon::PointingHand)
    .clicked()
}
pub fn primary(ui: &mut Ui, label: &str) -> bool {
    ui.add(
        Button::new(title(label, 14., BG))
            .fill(MINT)
            .corner_radius(9)
            .stroke(Stroke::NONE),
    )
    .on_hover_cursor(CursorIcon::PointingHand)
    .clicked()
}
pub fn badge(ui: &mut Ui, s: &str, fg: Color32, bg: Color32) {
    Frame::new()
        .fill(bg)
        .corner_radius(14)
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.label(title(s, 11., fg));
        });
}
pub fn meter(ui: &mut Ui, value: f32, color: Color32, w: f32) {
    let (r, _) = ui.allocate_exact_size(vec2(w, 5.), Sense::hover());
    ui.painter().rect_filled(r, 3., EDGE);
    if value > 0. {
        ui.painter().rect_filled(
            Rect::from_min_size(r.min, vec2(w * value.clamp(0., 1.), 5.)),
            3.,
            color,
        );
    }
}
pub fn switch(ui: &mut Ui, label: &str, value: &mut bool) -> bool {
    let (r, response) = ui.allocate_exact_size(vec2(ui.available_width(), 31.), Sense::click());
    let response = response.on_hover_cursor(CursorIcon::PointingHand);
    let clicked = response.clicked();
    if clicked {
        *value = !*value;
    }
    let p = ui.painter();
    p.text(
        r.left_center(),
        Align2::LEFT_CENTER,
        label,
        font(13., false),
        if response.hovered() { INK } else { MUTE },
    );
    let rc = Rect::from_center_size(r.right_center() - vec2(17., 0.), vec2(34., 19.));
    p.rect_filled(rc, 10., if *value { MINT } else { EDGE });
    p.circle_filled(
        rc.center() + vec2(if *value { 7.5 } else { -7.5 }, 0.),
        6.6,
        if *value { TURQ } else { INK },
    );
    clicked
}

pub fn icon(p: &Painter, center: Pos2, k: usize, c: Color32) {
    let q = |x: f32, y: f32| center + vec2(x, y);
    let s = Stroke::new(1.65_f32, c);
    let line = |a, b, d, e| {
        p.line_segment([q(a, b), q(d, e)], s);
    };
    let boxy = |ax, ay, bx, by, r| {
        p.rect_stroke(
            Rect::from_two_pos(q(ax, ay), q(bx, by)),
            r,
            s,
            StrokeKind::Middle,
        );
    };
    match k {
        0 => {
            boxy(-9., -8., 9., 5., 5.);
            line(-5., 5., -5., 8.);
            line(-5., 8., 0., 5.);
            for i in [-4., 0., 4.] {
                p.circle_filled(q(i, -1.5), 1., c);
            }
        }
        1 => {
            for (i, h) in [3., 6., 9., 4., 7.].into_iter().enumerate() {
                let x = i as f32 * 4. - 8.;
                line(x, -h, x, h);
            }
        }
        2 => {
            boxy(-9., -8., 9., 5., 3.);
            line(0., 5., 0., 9.);
            line(-5., 9., 5., 9.);
            line(-6., -4., -2., -4.);
        }
        3 => {
            boxy(-7., -9., 7., 9., 3.);
            line(-3., -9., -3., 9.);
            line(0., -4., 4., -4.);
            line(0., 0., 3., 0.);
        }
        4 => {
            for i in 0..3 {
                for j in 0..3 {
                    if (i + j) % 2 == 0 {
                        p.rect_filled(
                            Rect::from_min_size(
                                q(i as f32 * 6. - 9., j as f32 * 6. - 9.),
                                vec2(5., 5.),
                            ),
                            1.,
                            c,
                        );
                    }
                }
            }
        }
        5 => {
            p.circle_stroke(center, 8., s);
            p.circle_filled(center, 2., c);
            line(-10., 0., -6., 0.);
            line(6., 0., 10., 0.);
            line(0., -10., 0., -6.);
            line(0., 6., 0., 10.);
        }
        _ => {}
    }
}
pub fn play_icon(p: &Painter, m: Pos2, color: Color32) {
    p.add(Shape::convex_polygon(
        vec![m + vec2(-3., -5.), m + vec2(5., 0.), m + vec2(-3., 5.)],
        color,
        Stroke::NONE,
    ));
}
pub fn orb(ui: &mut Ui, center: Pos2, r: f32, level: f32, t: f32) {
    let p = ui.painter();
    let f = level.min(1.);
    for j in (1..=10).rev() {
        let r1 = r * (1. + j as f32 * 0.045);
        p.circle_filled(center, r1, Color32::from_rgba_unmultiplied(70, 104, 162, 2));
    }
    // Curved meridians of a rotating, deformable acoustic surface.
    let a = t * 0.45;
    for j in 0..52 {
        let v = j as f32 / 51.;
        let mut path = Vec::with_capacity(51);
        let hue = (v * 3.4 + a * 0.4).sin().powi(2);
        for i in 0..=50 {
            let x = (i as f32 / 50. - 0.5) * 2.;
            let y = (v - 0.5) * 2.;
            let w = (1. - x * x).max(0.).sqrt();
            let z = 0.42 + (0.53 + 0.095 * (x * 4. + a * 2.).cos()) * (x * 2.15 + a).sin().powi(2);
            let h =
                w * (y * z + (1. - y * y) * (0.37 + f * 0.23) * (x * 4.2 - a * 3. + v * 2.6).sin());
            let u = x * (1. + 0.06 * (y * 3. - a).sin()) + y * 0.10 * w;
            path.push(center + r * vec2(0.93 * u + 0.36 * h, 0.93 * h - 0.36 * u));
        }
        let col = mix(MINT, LILAC, hue).gamma_multiply(0.45 + 0.4 * v);
        p.add(Shape::line(path, Stroke::new(0.95 + 0.52 * v, col)));
    }
}
pub fn logo(ui: &mut Ui) {
    let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 52.), Sense::hover());
    let p = ui.painter();
    let m = r.left_center() + vec2(18., 0.);
    for (i, h) in [5., 10., 14., 8., 5.].into_iter().enumerate() {
        let x = i as f32 * 5. - 10.;
        let y = (i as f32 * 1.37).sin() * 4.;
        p.rect_filled(
            Rect::from_center_size(m + vec2(x, y), vec2(3.4, 2. * h)),
            2.,
            mix(MINT, LILAC, i as f32 / 4.),
        );
    }
    p.text(
        m + vec2(29., -1.),
        Align2::LEFT_CENTER,
        "Shiro",
        font(26., true),
        INK,
    );
}
