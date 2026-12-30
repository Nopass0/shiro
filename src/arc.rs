//! Local ARC puzzles. A reference belongs to the viewer and cannot enter a solve request.
use crate::theme::{
    badge, card, font, key, primary, rgb, text, title, AMBER, BAR, BG, EDGE, FAINT, INK, LILAC,
    MINT, MUTE, PANEL, PLUM, TURQ,
};
use egui::{
    self, vec2, Align, Align2, Button, Color32, ComboBox, Layout, Rect, Sense, Stroke, Ui, Vec2,
};
use serde_json::{json, Value};
use std::{fs::File, io::Read};

const EXAMPLES: [&str; 12] = [
    "6150a2bd", "0d3d703e", "67e8384a", "1e0a9b12", "0520fde7", "d364b489", "007bbfb7", "05269061",
    "6e82a1ae", "f25ffba3", "22168020", "2013d3e2",
];
// The answers in this exercise set stay in the viewer. Worker requests
// are built explicitly from the demonstrations and a single query grid.
const PRACTICE: [(&str, &str); 4] = [
    ("Змейка", include_str!("../data/rules/trail.json")),
    ("Магнит", include_str!("../data/rules/magnet.json")),
    ("Полосы", include_str!("../data/rules/patches.json")),
    ("Орнамент", include_str!("../data/rules/bands.json")),
];
const COLORS: [Color32; 10] = [
    rgb(5, 8, 15),
    rgb(0, 116, 217),
    rgb(255, 65, 54),
    rgb(46, 204, 64),
    rgb(255, 220, 0),
    rgb(170, 170, 170),
    rgb(240, 18, 190),
    rgb(255, 133, 27),
    rgb(127, 219, 255),
    rgb(135, 12, 37),
];
const MAX_TEXT: usize = 192 * 1024;
const MAX_PAIRS: usize = 20;
const SHAPE: &str = "Нужна прямоугольная сетка от 1 × 1 до 30 × 30 с целыми цветами от 0 до 9.";
const FORMAT: &str = "Проверь структуру JSON. Нужны train и test или train и input.";
const MISSING: &str = "Не удалось открыть задачу из папки data/arc. Можно ввести свою.";
type Grid = Vec<Vec<u8>>;

fn grid(value: Option<&Value>) -> Result<Grid, &'static str> {
    let rows = value.and_then(Value::as_array).ok_or(SHAPE)?;
    let width = rows.first().and_then(Value::as_array).map_or(0, Vec::len);
    if !(1..=30).contains(&width) || rows.len() > 30 {
        return Err(SHAPE);
    }
    rows.iter()
        .map(|row| {
            let row = row.as_array().filter(|a| a.len() == width).ok_or(SHAPE)?;
            row.iter()
                .map(|v| v.as_u64().filter(|n| *n < 10).map(|n| n as u8).ok_or(SHAPE))
                .collect()
        })
        .collect()
}

fn blank() -> Grid {
    vec![vec![0; 5]; 5]
}

#[derive(Clone)]
struct Pair {
    input: Grid,
    output: Grid,
}
impl Default for Pair {
    fn default() -> Self {
        Self {
            input: blank(),
            output: blank(),
        }
    }
}
#[derive(Clone)]
struct Question {
    input: Grid,
    answer: Option<Grid>,
}
#[derive(Clone)]
struct Puzzle {
    pairs: Vec<Pair>,
    questions: Vec<Question>,
}
impl Default for Puzzle {
    fn default() -> Self {
        Self {
            pairs: vec![Pair::default()],
            questions: vec![Question {
                input: blank(),
                answer: None,
            }],
        }
    }
}
impl Puzzle {
    fn load(index: usize) -> Result<Self, &'static str> {
        if let Some(n) = index.checked_sub(EXAMPLES.len()) {
            let (_, raw) = PRACTICE.get(n).ok_or(MISSING)?;
            return Self::parse(raw);
        }
        let name = EXAMPLES.get(index).ok_or(MISSING)?;
        let file = crate::bridge::root()
            .join("data/arc")
            .join(format!("{name}.json"));
        let mut raw = String::new();
        File::open(file)
            .map_err(|_| MISSING)?
            .take(MAX_TEXT as u64 + 1)
            .read_to_string(&mut raw)
            .map_err(|_| MISSING)?;
        Self::parse(&raw)
    }
    fn parse(raw: &str) -> Result<Self, &'static str> {
        if raw.len() > MAX_TEXT {
            return Err("Задача слишком велика. Допустимо до 192 КБ.");
        }
        let data: Value = serde_json::from_str(raw).map_err(|_| FORMAT)?;
        if !data.as_object().is_some_and(|o| o.len() == 2) {
            return Err(FORMAT);
        }
        let examples = data.get("train").and_then(Value::as_array).ok_or(FORMAT)?;
        if !(1..=MAX_PAIRS).contains(&examples.len()) {
            return Err("В train должно быть от 1 до 20 примеров.");
        }
        let mut pairs = Vec::new();
        for pair in examples {
            if !pair.as_object().is_some_and(|p| p.len() == 2) {
                return Err(FORMAT);
            }
            pairs.push(Pair {
                input: grid(pair.get("input"))?,
                output: grid(pair.get("output"))?,
            });
        }
        let mut questions = Vec::new();
        if let Some(tests) = data.get("test").and_then(Value::as_array) {
            if !(1..=MAX_PAIRS).contains(&tests.len()) {
                return Err("В test нужно от 1 до 20 входных сеток.");
            }
            for test in tests {
                let obj = test.as_object().ok_or(FORMAT)?;
                if obj.keys().any(|k| k != "input" && k != "output") {
                    return Err(FORMAT);
                }
                let answer = test.get("output").map(|v| grid(Some(v))).transpose()?;
                questions.push(Question {
                    input: grid(test.get("input"))?,
                    answer,
                });
            }
        } else if let Some(input) = data.get("input") {
            questions.push(Question {
                input: grid(Some(input))?,
                answer: None,
            });
        } else {
            return Err(FORMAT);
        }
        Ok(Self { pairs, questions })
    }
    fn request(&self, question: usize, ticket: u64) -> Value {
        // Construct a fresh, narrow request. The original pasted text, demo ID,
        // other questions and optional answer never leave this page.
        let train = self
            .pairs
            .iter()
            .map(|p| json!({"input":p.input,"output":p.output}))
            .collect::<Vec<_>>();
        json!({"op":"solve","ticket":ticket,"train":train,"input":self.questions[question].input})
    }
}

struct Guess {
    output: Grid,
    rule: String,
    confidence: f32,
}
struct Report {
    choices: Vec<Guess>,
    ms: f64,
    checked: u64,
    complete: bool,
    ranker: bool,
}
impl Report {
    fn parse(value: &Value, total: usize) -> Option<Self> {
        if !value.get("ok")?.as_bool()? {
            return None;
        }
        let rows = value.get("hypotheses")?.as_array()?;
        if rows.len() > 3
            || value.get("status")?.as_str()? != if rows.is_empty() { "unknown" } else { "solved" }
        {
            return None;
        }
        let mut choices = Vec::new();
        for row in rows {
            let output = grid(row.get("output")).ok()?;
            let rule = row.get("rule")?.as_str()?;
            let confidence = row.get("confidence")?.as_f64()?;
            if !(0.0..=1.0).contains(&confidence)
                || rule.is_empty()
                || rule.len() > 1024
                || rule.chars().any(char::is_control)
                || row.get("matched")?.as_u64()? != total as u64
                || row.get("total")?.as_u64()? != total as u64
                || choices.iter().any(|g: &Guess| g.output == output)
            {
                return None;
            }
            choices.push(Guess {
                output,
                rule: rule.to_owned(),
                confidence: confidence as f32,
            });
        }
        Some(Self {
            choices,
            ms: value.get("elapsed_ms")?.as_f64()?.max(0.),
            checked: value.get("checked")?.as_u64()?,
            complete: value.get("complete")?.as_bool()?,
            ranker: value.get("ranker")?.as_bool()?,
        })
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Mode {
    #[default]
    View,
    Paint,
    Paste,
}
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Target {
    #[default]
    Input,
    Output,
    Question,
}
#[derive(Default)]
struct Draft {
    puzzle: Puzzle,
    pair: usize,
    target: Target,
    color: u8,
    last: Option<(usize, usize)>,
    undo: Option<Grid>,
}
impl Draft {
    fn active(&mut self) -> &mut Grid {
        match self.target {
            Target::Input => &mut self.puzzle.pairs[self.pair].input,
            Target::Output => &mut self.puzzle.pairs[self.pair].output,
            Target::Question => &mut self.puzzle.questions[0].input,
        }
    }
    fn resize(&mut self, h: usize, w: usize) {
        let a = self.active();
        a.resize_with(h.clamp(1, 30), Vec::new);
        for row in a {
            row.resize(w.clamp(1, 30), 0);
        }
    }
}

pub struct ArcPage {
    puzzle: Puzzle,
    demo: Option<usize>,
    question: usize,
    mode: Mode,
    draft: Draft,
    raw: String,
    clear_text: bool,
    next_ticket: u64,
    compared: bool,
    completed: Option<bool>,
    pending: Option<u64>,
    result: Option<Report>,
    selected: usize,
    revealed: bool,
    warning: Option<&'static str>,
    zoom: Option<Grid>,
    top: bool,
}
impl Default for ArcPage {
    fn default() -> Self {
        let initial = Puzzle::load(0);
        let demo = initial.as_ref().ok().map(|_| 0);
        let warning = initial.as_ref().err().copied();
        Self {
            puzzle: initial.unwrap_or_default(),
            demo,
            question: 0,
            mode: Mode::View,
            draft: Draft {
                color: 1,
                ..Default::default()
            },
            raw: String::new(),
            clear_text: false,
            next_ticket: 0,
            compared: false,
            completed: None,
            pending: None,
            result: None,
            selected: 0,
            revealed: false,
            warning,
            zoom: None,
            top: false,
        }
    }
}
impl ArcPage {
    pub fn take_result(&mut self) -> Option<bool> {
        self.completed.take()
    }

    fn reveal(&mut self) {
        self.revealed = !self.revealed;
        self.zoom = None;
        // Only an explicit first reveal with a selected guess is a check.
        if self.revealed && !self.compared {
            let answer = self.puzzle.questions[self.question].answer.as_ref();
            let guess = self
                .result
                .as_ref()
                .and_then(|r| r.choices.get(self.selected));
            if let (Some(expected), Some(choice)) = (answer, guess) {
                self.compared = true;
                self.completed = Some(*expected == choice.output);
            }
        }
    }

    fn fresh(&mut self) {
        self.compared = false;
        self.pending = None;
        self.revealed = false;
        self.selected = 0;
        self.result = None;
        self.warning = None;
        self.zoom = None;
        self.top = true;
    }
    fn install(&mut self, p: Puzzle, demo: Option<usize>) {
        self.fresh();
        self.puzzle = p;
        self.demo = demo;
        self.question = 0;
        self.mode = Mode::View;
        self.erase_paste();
    }
    fn erase_paste(&mut self) {
        self.raw.clear();
        self.clear_text = true;
    }
    fn solve(&mut self) -> Value {
        self.fresh();
        self.next_ticket = self.next_ticket.wrapping_add(1).max(1);
        self.pending = Some(self.next_ticket);
        self.puzzle.request(self.question, self.next_ticket)
    }
    pub fn failed(&mut self) {
        if self.pending.take().is_some() {
            self.warning = Some("Нет ответа от движка. Попробуй ещё раз.");
        }
    }
    pub fn stop(&mut self) {
        if self.pending.take().is_some() {
            self.warning = Some("Поиск остановлен.")
        }
    }
    pub fn leave(&mut self) {
        self.stop();
        self.zoom = None;
        if self.mode == Mode::Paste {
            self.erase_paste();
            self.mode = Mode::View;
            self.warning = None;
        }
    }
    pub fn receive(&mut self, v: &Value) {
        let Some(ticket) = self.pending else { return };
        let Some(received) = v.get("ticket").and_then(Value::as_u64) else {
            self.failed();
            return;
        };
        if received != ticket {
            return;
        }
        if v.get("status").and_then(Value::as_str) == Some("cancelled") {
            self.stop();
            return;
        }
        match Report::parse(v, self.puzzle.pairs.len()) {
            Some(result) => {
                self.pending = None;
                self.result = Some(result);
                self.selected = 0;
            }
            None => self.failed(),
        }
    }
}

/// The drawn area has the true aspect ratio even for very narrow grids.
fn board(ui: &mut Ui, cells: &Grid, size: Vec2, draw: bool) -> (egui::Response, Rect) {
    let sense = if draw {
        Sense::click_and_drag()
    } else {
        Sense::click()
    };
    let (space, response) = ui.allocate_exact_size(size, sense);
    let (h, w) = (cells.len(), cells[0].len());
    let cell = (size.x / w as f32).min(size.y / h as f32).floor().max(1.);
    let rect = Rect::from_center_size(space.center(), vec2(cell * w as f32, cell * h as f32));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect.expand(1.), 2., EDGE);
        let inset = if cell >= 6. { 0.5 } else { 0. };
        for (r, row) in cells.iter().enumerate() {
            for (c, &color) in row.iter().enumerate() {
                let at = rect.min + vec2(c as f32 * cell, r as f32 * cell);
                p.rect_filled(
                    Rect::from_min_size(at, Vec2::splat(cell)).shrink(inset),
                    0.,
                    COLORS[color as usize],
                );
            }
        }
    }
    (response, rect)
}
fn locate(rect: Rect, p: egui::Pos2, h: usize, w: usize) -> Option<(usize, usize)> {
    if !rect.contains(p) {
        return None;
    }
    let row = ((p.y - rect.min.y) * h as f32 / rect.height()) as usize;
    let col = ((p.x - rect.min.x) * w as f32 / rect.width()) as usize;
    (row < h && col < w).then_some((row, col))
}
fn preview(ui: &mut Ui, cells: &Grid, size: Vec2, zoom: &mut Option<Grid>) {
    let (response, rect) = board(ui, cells, size, false);
    let response = response.on_hover_cursor(egui::CursorIcon::ZoomIn);
    if response.clicked() {
        *zoom = Some(cells.clone());
    }
    if let Some((r, c)) = response
        .hover_pos()
        .and_then(|p| locate(rect, p, cells.len(), cells[0].len()))
    {
        response.on_hover_text(format!(
            "Строка {} · столбец {} · цвет {}\nНажми, чтобы увеличить",
            r + 1,
            c + 1,
            cells[r][c]
        ));
    }
}
fn placeholder(ui: &mut Ui, size: Vec2, label: &str) {
    let (area, _) = ui.allocate_exact_size(size, Sense::hover());
    let bounds = Rect::from_center_size(area.center(), Vec2::splat(size.min_elem()));
    ui.painter().rect_filled(bounds, 9., BAR);
    ui.painter().text(
        area.center(),
        Align2::CENTER_CENTER,
        label,
        font((size.y * 0.21).min(38.), true),
        FAINT,
    );
}
fn arrow(ui: &mut Ui, height: f32) {
    let (r, _) = ui.allocate_exact_size(vec2(22., height), Sense::hover());
    let c = r.center();
    let stroke = Stroke::new(1.6_f32, MUTE);
    ui.painter()
        .line_segment([c - vec2(7., 0.), c + vec2(7., 0.)], stroke);
    for dy in [-4., 4.] {
        ui.painter()
            .line_segment([c + vec2(3., dy), c + vec2(7., 0.)], stroke);
    }
}

impl Draft {
    fn change(&mut self, pair: usize, target: Target) {
        self.pair = pair;
        self.target = target;
        self.last = None;
        self.undo = None;
    }
    fn backup(&mut self) {
        self.undo = Some(self.active().clone());
    }
    fn stroke(&mut self, to: (usize, usize), color: u8) {
        if self.last.is_none() {
            self.backup();
        }
        let from = self.last.unwrap_or(to);
        self.last = Some(to);
        let steps = from.0.abs_diff(to.0).max(from.1.abs_diff(to.1)).max(1);
        let cells = self.active();
        for i in 0..=steps {
            let between = |a: usize, b: usize| ((steps - i) * a + i * b + steps / 2) / steps;
            cells[between(from.0, to.0)][between(from.1, to.1)] = color;
        }
    }
    fn paint(&mut self, ui: &mut Ui, extent: f32) {
        let cells = self.active();
        let (h, w) = (cells.len(), cells[0].len());
        let (response, rect) = board(ui, cells, Vec2::splat(extent), true);
        let response = response.on_hover_cursor(egui::CursorIcon::Crosshair);
        let hit = response
            .interact_pointer_pos()
            .and_then(|p| locate(rect, p, h, w));
        if let Some(to) = hit.filter(|_| {
            response.is_pointer_button_down_on()
                || response.dragged()
                || response.clicked()
                || response.secondary_clicked()
        }) {
            let erase = ui.input(|i| i.pointer.secondary_down()) || response.secondary_clicked();
            self.stroke(to, if erase { 0 } else { self.color });
            ui.ctx().request_repaint();
        } else {
            self.last = None;
        }
    }
    fn tools(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            let mut selected = self.pair;
            ComboBox::from_id_salt("arc-edit-demo")
                .selected_text(format!(
                    "Пример {} из {}",
                    selected + 1,
                    self.puzzle.pairs.len()
                ))
                .show_ui(ui, |ui| {
                    for i in 0..self.puzzle.pairs.len() {
                        ui.selectable_value(&mut selected, i, format!("Пример {}", i + 1));
                    }
                });
            if selected != self.pair {
                self.change(selected, Target::Input);
            }
            if ui
                .add_enabled(self.puzzle.pairs.len() < MAX_PAIRS, Button::new("+ Пример"))
                .clicked()
            {
                self.puzzle.pairs.push(Pair::default());
                self.change(self.puzzle.pairs.len() - 1, Target::Input);
            }
            if ui
                .add_enabled(self.puzzle.pairs.len() > 1, Button::new("Убрать пример"))
                .clicked()
            {
                self.puzzle.pairs.remove(self.pair);
                self.change(self.pair.min(self.puzzle.pairs.len() - 1), Target::Input);
            }
            if key(ui, "Копировать вход в выход", false) {
                let input = self.puzzle.pairs[self.pair].input.clone();
                self.change(self.pair, Target::Output);
                self.backup();
                *self.active() = input;
            }
        });
        ui.horizontal_wrapped(|ui| {
            for (target, label) in [
                (Target::Input, "Вход"),
                (Target::Output, "Выход"),
                (Target::Question, "Задание"),
            ] {
                if key(ui, label, self.target == target) {
                    self.change(self.pair, target);
                }
            }
            let cells = self.active();
            let (mut h, mut w) = (cells.len(), cells[0].len());
            ui.label(text("Строк", 12., MUTE));
            let y = ui.add(egui::DragValue::new(&mut h).range(1..=30)).changed();
            ui.label(text("Столбцов", 12., MUTE));
            let x = ui.add(egui::DragValue::new(&mut w).range(1..=30)).changed();
            if x || y {
                self.backup();
                self.resize(h, w);
            }
        });
        let side = ((ui.available_width() - 291.) / 10.).clamp(22., 33.);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing.x = 4.;
            for (i, &color) in COLORS.iter().enumerate() {
                let ink = if matches!(i, 0 | 1 | 9) { INK } else { BG };
                let edge = if self.color as usize == i {
                    Stroke::new(2.5_f32, INK)
                } else {
                    Stroke::NONE
                };
                if ui
                    .add_sized(
                        [side, side],
                        Button::new(title(i.to_string(), 13., ink))
                            .fill(color)
                            .stroke(edge)
                            .corner_radius(6),
                    )
                    .clicked()
                {
                    self.color = i as u8;
                }
            }
            if key(ui, "Очистить", false) {
                self.backup();
                for row in self.active() {
                    row.fill(0);
                }
            }
            if ui
                .add_enabled(self.undo.is_some(), Button::new("Отменить штрих"))
                .clicked()
            {
                if let Some(previous) = self.undo.take() {
                    *self.active() = previous;
                }
            }
        });
    }
    fn ui(&mut self, ui: &mut Ui, height: f32) {
        self.tools(ui);
        ui.add_space(4.);
        let width = ui.available_width();
        if width >= 500. {
            let side = (width * 0.49).min(height - 206.).clamp(197., 340.);
            ui.horizontal_top(|ui| {
                self.paint(ui, side);
                ui.add_space(10.);
                ui.vertical(|ui| {
                    let limit = ((ui.available_width() - 28.) * 0.5).min(side * 0.35);
                    ui.label(title(format!("Пример {}", self.pair + 1), 14., INK));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.;
                        let pair = &self.puzzle.pairs[self.pair];
                        let _ = board(ui, &pair.input, Vec2::splat(limit), false);
                        arrow(ui, limit);
                        let _ = board(ui, &pair.output, Vec2::splat(limit), false);
                    });
                    ui.label(title("Задание", 14., INK));
                    let _ = board(
                        ui,
                        &self.puzzle.questions[0].input,
                        Vec2::splat(limit),
                        false,
                    );
                    ui.label(text("Левая кнопка рисует, правая стирает.", 12., MUTE));
                });
            });
        } else {
            self.paint(ui, width.min(335.));
            ui.label(text("Левая кнопка рисует, правая стирает.", 12., MUTE));
        }
    }
}

impl ArcPage {
    fn toolbar(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        let mut event = None;
        let pending = self.pending.is_some();
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(!pending, |ui| {
                let mut selection = self.demo;
                let label = selection.map_or("Своя задача".to_owned(), |i| {
                    if let Some(n) = i.checked_sub(EXAMPLES.len()) {
                        PRACTICE[n].0.to_owned()
                    } else {
                        format!("Задача {:02} из {}", i + 1, EXAMPLES.len())
                    }
                });
                ComboBox::from_id_salt("arc-puzzle")
                    .width(146.)
                    .selected_text(title(label, 13., INK))
                    .show_ui(ui, |ui| {
                        ui.label(text("УПРАЖНЕНИЯ", 11., FAINT));
                        for (n, (name, _)) in PRACTICE.iter().enumerate() {
                            ui.selectable_value(&mut selection, Some(EXAMPLES.len() + n), *name);
                        }
                        ui.separator();
                        ui.label(text("ARC-AGI-1", 11., FAINT));
                        for (i, id) in EXAMPLES.iter().enumerate() {
                            ui.selectable_value(
                                &mut selection,
                                Some(i),
                                format!("{:02}    ·    {id}", i + 1),
                            );
                        }
                    });
                if let Some(index) = selection.filter(|_| selection != self.demo) {
                    match Puzzle::load(index) {
                        Ok(p) => self.install(p, Some(index)),
                        Err(error) => self.warning = Some(error),
                    }
                }
            });
            if ui
                .add_enabled(
                    !pending,
                    Button::new(title("Нарисовать", 13., MUTE))
                        .fill(crate::theme::ROW)
                        .stroke(Stroke::NONE)
                        .corner_radius(9),
                )
                .clicked()
            {
                self.warning = None;
                self.mode = Mode::Paint;
                self.zoom = None;
                self.top = true;
            }
            if ui
                .add_enabled(
                    !pending,
                    Button::new(title("Вставить JSON", 13., MUTE))
                        .fill(crate::theme::ROW)
                        .stroke(Stroke::NONE)
                        .corner_radius(9),
                )
                .clicked()
            {
                self.warning = None;
                self.mode = Mode::Paste;
                self.zoom = None;
                self.top = true;
            }
            if pending {
                ui.spinner();
                if key(ui, "Отменить", false) {
                    self.stop();
                    event = Some(json!({"op":"cancel"}));
                }
            } else if !ready {
                ui.label(text("Запуск движка…", 13., MUTE));
            } else if primary(ui, "Решить") {
                event = Some(self.solve());
            }
        });
        event
    }

    fn examples(&mut self, ui: &mut Ui, height: f32) {
        card(PANEL, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.label(title("Примеры", 15., INK));
                ui.label(text("Слева вход, справа результат", 12., MUTE));
            });
            let n = self.puzzle.pairs.len() as f32;
            let width = ui.available_width();
            let gap = if n >= 4. { 8. } else { 14. };
            let span = ((width - gap * (n - 1.)) / n).clamp(110., 284.);
            let pad = ((width - span * n - gap * (n - 1.)) * 0.5).max(0.);
            let cell = vec2((span - 22.) * 0.5, height);
            let id = ui.id().with(("examples", self.demo, self.next_ticket));
            egui::ScrollArea::horizontal()
                .id_salt(id)
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.;
                        ui.add_space(pad);
                        for (i, p) in self.puzzle.pairs.iter().enumerate() {
                            if i > 0 {
                                let (r, _) =
                                    ui.allocate_exact_size(vec2(gap, height), Sense::hover());
                                let c = r.center();
                                let edge = vec2(0., height * 0.37);
                                ui.painter()
                                    .line_segment([c - edge, c + edge], Stroke::new(1_f32, EDGE));
                            }
                            preview(ui, &p.input, cell, &mut self.zoom);
                            arrow(ui, height);
                            preview(ui, &p.output, cell, &mut self.zoom);
                        }
                    });
                });
        });
    }
    fn choices(&mut self, ui: &mut Ui) {
        ui.horizontal_wrapped(|ui| {
            if self.puzzle.questions.len() == 1 {
                ui.label(title("Задание", 15., INK));
            } else {
                let mut index = self.question;
                ui.add_enabled_ui(self.pending.is_none(), |ui| {
                    ComboBox::from_id_salt("arc-question")
                        .selected_text(format!("Задание {}", index + 1))
                        .show_ui(ui, |ui| {
                            for i in 0..self.puzzle.questions.len() {
                                ui.selectable_value(&mut index, i, format!("Задание {}", i + 1));
                            }
                        });
                });
                if index != self.question {
                    self.question = index;
                    self.fresh();
                }
            }
            if let Some(result) = &self.result {
                if result.choices.len() > 1 {
                    ui.label(text("Вариант", 12., MUTE));
                    for i in 0..result.choices.len() {
                        if key(ui, &(i + 1).to_string(), i == self.selected) {
                            self.selected = i;
                        }
                    }
                }
            }
            if self.puzzle.questions[self.question].answer.is_none() {
                ui.label(text("Без эталона", 12., MUTE));
            } else if self.pending.is_none()
                && key(
                    ui,
                    if self.revealed {
                        "Скрыть ответ"
                    } else {
                        "Показать ответ"
                    },
                    self.revealed,
                )
            {
                self.reveal();
            }
        });
    }
    fn challenge(&mut self, ui: &mut Ui, height: f32) {
        card(PANEL, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            self.choices(ui);
            let q = &self.puzzle.questions[self.question];
            let guess = self
                .result
                .as_ref()
                .and_then(|r| r.choices.get(self.selected));
            let answer = q.answer.as_ref().filter(|_| self.revealed);
            let labels = [
                ("Вход", MUTE, Some(&q.input)),
                ("Широ", MINT, guess.map(|g| &g.output)),
                ("Эталон", LILAC, answer),
            ];
            let count = if q.answer.is_some() { 3 } else { 2 };
            let width = (ui.available_width() / count as f32).floor();
            let side = height.min(width - 6.).max(50.);
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = 0.;
                for (caption, ink, content) in labels.into_iter().take(count) {
                    ui.allocate_ui_with_layout(
                        vec2(width, side + 22.),
                        Layout::top_down(Align::Center),
                        |ui| {
                            ui.spacing_mut().item_spacing.y = 5.;
                            ui.label(title(caption, 13., ink));
                            if let Some(grid) = content {
                                preview(ui, grid, Vec2::splat(side), &mut self.zoom);
                            } else {
                                let mark = if caption == "Широ" && self.pending.is_some() {
                                    "…"
                                } else {
                                    "?"
                                };
                                placeholder(ui, Vec2::splat(side), mark);
                            }
                        },
                    );
                }
            });
            ui.add_space(3.);
            if let Some(g) = guess {
                ui.horizontal_wrapped(|ui| {
                    if let Some(expected) = answer {
                        if *expected == g.output {
                            badge(ui, "Совпало", MINT, TURQ);
                        } else {
                            badge(ui, "Есть отличия", AMBER, PLUM);
                        }
                    }
                    ui.label(title(&g.rule, 14., INK));
                });
            } else if self.result.is_some() {
                ui.label(text(
                    "Широ не нашла правила, которое объясняет все примеры.",
                    14.,
                    AMBER,
                ));
            } else if self.pending.is_some() {
                ui.label(text("Широ проверяет правила на всех примерах…", 14., MUTE));
            } else {
                ui.label(text(
                    "Нажми «Решить», чтобы Широ предложила свой вариант.",
                    14.,
                    MUTE,
                ));
            }
            if let Some(report) = &self.result {
                ui.horizontal_wrapped(|ui| {
                    if let Some(g) = guess {
                        let n = self.puzzle.pairs.len();
                        ui.label(text(
                            format!("Примеры {n}/{n}   ·   Оценка {:.0}%", g.confidence * 100.),
                            12.,
                            MINT,
                        ))
                        .on_hover_text(
                            "Оценка сравнивает догадки Широ. Она не гарантирует точный ответ.",
                        );
                    }
                    ui.label(text(
                        format!(
                            "Проверено правил {}   ·   {:.1} мс",
                            report.checked, report.ms
                        ),
                        12.,
                        MUTE,
                    ))
                    .on_hover_text(if report.ranker {
                        "Варианты упорядочены с помощью нейросети."
                    } else {
                        "Варианты упорядочены без нейросети."
                    });
                    if !report.complete {
                        ui.label(text("Время поиска истекло", 12., AMBER));
                    }
                });
            }
        });
    }
    fn editor(&mut self, ui: &mut Ui, height: f32) {
        ui.horizontal_wrapped(|ui| {
            ui.label(title("Своя задача", 16., INK));
            if primary(ui, "К проверке") {
                self.install(self.draft.puzzle.clone(), None);
            }
            if key(ui, "Закрыть", false) {
                self.mode = Mode::View;
                self.top = true;
            }
        });
        if self.mode != Mode::Paint {
            return;
        }
        card(PANEL, 12).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(text(
                "Задай вход и выход примера, затем нарисуй задание для Широ.",
                13.,
                MUTE,
            ));
            self.draft.ui(ui, height);
        });
    }
    fn importer(&mut self, ui: &mut Ui, id: egui::Id) {
        card(PANEL,14).show(ui,|ui|{
            ui.set_min_width(ui.available_width());
            ui.label(title("Вставить задачу",16.,INK));
            ui.label(text("Вставь JSON с train и test. Ответ в test необязателен. Широ получит только примеры и выбранный вход.",13.,MUTE));
            egui::ScrollArea::vertical().id_salt("arc-body").max_height(245.).show(ui,|ui|{
                ui.add(egui::TextEdit::multiline(&mut self.raw)
                    .id(id).char_limit(MAX_TEXT+1).desired_width(f32::INFINITY).desired_rows(8)
                    .font(egui::TextStyle::Monospace)
                    .hint_text(r#"{"train":[{"input":[[1]],"output":[[2]]}],"test":[{"input":[[1,1]]}]}"#));
            });
            ui.horizontal_wrapped(|ui|{
                if primary(ui,"Открыть"){
                    match Puzzle::parse(&self.raw){
                        Ok(p)=>self.install(p,None),
                        Err(message)=>self.warning=Some(message),
                    }
                }
                if key(ui,"Отмена",false){
                    self.erase_paste();
                    self.mode=Mode::View;
                    self.warning=None;
                    self.top=true;
                }
            });
        });
    }
    pub fn ui(&mut self, ui: &mut Ui, ready: bool) -> Option<Value> {
        let edit_id = egui::Id::new("arc-json");
        if std::mem::take(&mut self.clear_text) {
            ui.ctx()
                .data_mut(|d| d.remove::<egui::text_edit::TextEditState>(edit_id));
        }
        if !ready {
            self.failed();
        }
        let width = ui.available_width();
        let height = ui.available_height();
        let mut event = None;
        let mut scroll = egui::ScrollArea::vertical()
            .id_salt("arc-main")
            .auto_shrink([false, false]);
        if std::mem::take(&mut self.top) {
            scroll = scroll.vertical_scroll_offset(0.);
        }
        scroll.show(ui, |ui| {
            match self.mode {
                Mode::View => {
                    event = self.toolbar(ui, ready);
                    let panels = (height - 282.).clamp(158., 330.);
                    let examples = (panels * 0.4).clamp(68., 125.);
                    self.examples(ui, examples);
                    self.challenge(ui, (panels - examples).max(90.));
                    if let Some(index) = self.demo {
                        ui.label(text(
                            if let Some(n) = index.checked_sub(EXAMPLES.len()) {
                                format!(
                                    "Упражнение «{}»   ·   Ши́ро   ·   Два задания по трём примерам",
                                    PRACTICE[n].0
                                )
                            } else {
                                format!(
                                    "ARC-AGI-1   ·   учебная задача {}   ·   Франсуа Шолле",
                                    EXAMPLES[index]
                                )
                            },
                            11.,
                            FAINT,
                        ));
                    }
                }
                Mode::Paint => self.editor(ui, height),
                Mode::Paste => self.importer(ui, edit_id),
            }
            if let Some(message) = self.warning {
                ui.label(text(message, 13., AMBER));
            }
        });
        if let Some(grid) = &self.zoom {
            let mut open = true;
            let size = (width.min(height) - 74.).clamp(148., 580.);
            egui::Window::new(format!("Сетка {} × {}", grid.len(), grid[0].len()))
                .id(egui::Id::new("arc-zoom"))
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(Align2::CENTER_CENTER, Vec2::ZERO)
                .show(ui.ctx(), |ui| {
                    let (hit, rect) = board(ui, grid, Vec2::splat(size), false);
                    if let Some((r, c)) = hit
                        .hover_pos()
                        .and_then(|p| locate(rect, p, grid.len(), grid[0].len()))
                    {
                        ui.label(text(
                            format!("Строка {} · столбец {} · цвет {}", r + 1, c + 1, grid[r][c]),
                            13.,
                            MUTE,
                        ));
                    } else {
                        ui.label(text("Наведи на клетку, чтобы узнать её цвет.", 13., MUTE));
                    }
                });
            if !open || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.zoom = None;
            }
        }
        event
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &str = r#"{"train":[{"input":[[1]],"output":[[2]]}],"test":[{"input":[[3]],"output":[[8]]},{"input":[[4]]}]}"#;
    fn page() -> ArcPage {
        let mut p = ArcPage::default();
        p.install(Puzzle::parse(INPUT).unwrap(), None);
        p
    }
    fn result(ticket: u64) -> Value {
        json!({"ticket":ticket,"ok":true,"status":"solved","elapsed_ms":11.2,
            "complete":true,"checked":94,"ranker":true,"hypotheses":[{
               "rule":"Заменить цвета","output":[[8]],"matched":1,"total":1,"confidence":0.67}]})
    }

    #[test]
    fn initiative_only_on_first_explicit_comparison() {
        let mut puzzle = page();
        puzzle.solve();
        puzzle.receive(&result(1));
        assert_eq!(puzzle.take_result(), None);
        puzzle.reveal();
        assert_eq!(puzzle.take_result(), Some(true));
        puzzle.reveal();
        puzzle.reveal();
        assert_eq!(puzzle.take_result(), None);
        puzzle.solve();
        let mut miss = result(2);
        miss["hypotheses"][0]["output"] = json!([[7]]);
        puzzle.receive(&miss);
        puzzle.reveal();
        assert_eq!(puzzle.take_result(), Some(false));
        puzzle.question = 1;
        puzzle.solve();
        puzzle.receive(&result(3));
        puzzle.reveal();
        assert_eq!(puzzle.take_result(), None);
    }

    #[test]
    fn selected_question_is_the_only_unlabeled_grid_sent() {
        let mut p = page();
        p.revealed = true;
        assert_eq!(
            p.solve(),
            json!({"op":"solve","ticket":1,"train":[{"input":[[1]],"output":[[2]]}],"input":[[3]]})
        );
        assert!(!p.revealed);
        assert_eq!(
            p.puzzle.questions[0].answer.as_ref().unwrap(),
            &vec![vec![8]]
        );
        p.stop();
        p.question = 1;
        assert_eq!(
            p.solve(),
            json!({"op":"solve","ticket":2,"train":[{"input":[[1]],"output":[[2]]}],"input":[[4]]})
        );
        assert!(p.puzzle.questions[1].answer.is_none());
    }
    #[test]
    fn handles_compact_json_without_reference() {
        let puzzle =
            Puzzle::parse(r#"{"train":[{"input":[[0]],"output":[[1]]}],"input":[[1,2,3]]}"#)
                .unwrap();
        assert_eq!(puzzle.questions.len(), 1);
        assert_eq!(puzzle.questions[0].input, vec![vec![1, 2, 3]]);
        assert!(puzzle.questions[0].answer.is_none());
        assert!(Puzzle::load(EXAMPLES.len() + PRACTICE.len()).is_err());
    }
    #[test]
    fn each_exercise_keeps_its_two_answers_private() {
        for n in 0..PRACTICE.len() {
            let t = Puzzle::load(EXAMPLES.len() + n).unwrap();
            assert_eq!(t.questions.len(), 2);
            assert_eq!(t.pairs.len(), 3);
            for (i, q) in t.questions.iter().enumerate() {
                let r = t.request(i, 17);
                assert_eq!(r.as_object().unwrap().len(), 4);
                assert_eq!(r["input"], json!(&q.input));
                assert!(q.answer.is_some());
                assert!(r.get("output").is_none());
                assert!(r.get("test").is_none());
                assert!(r.get("name").is_none());
            }
        }
    }

    #[test]
    fn rejects_out_of_bounds_and_ambiguous_json() {
        for grid in [
            json!([]),
            json!([[]]),
            json!([true]),
            json!([[true]]),
            json!([[1, 2], [0]]),
            json!([[1.5]]),
            json!([[-1]]),
            json!([[10]]),
            json!([vec![0; 31]]),
            json!(vec![vec![0]; 31]),
        ] {
            let bad = json!({"train":[{"input":[[1]],"output":[[1]]}],"test":[{"input":grid}]});
            assert!(Puzzle::parse(&bad.to_string()).is_err());
        }
        let extra = json!({"train":[{"input":[[1]],"output":[[1]]}],"test":[{"input":[[2]]}],"input":[[3]]});
        assert!(Puzzle::parse(&extra.to_string()).is_err());
        assert!(Puzzle::parse(&" ".repeat(MAX_TEXT + 1)).is_err());
        assert!(Puzzle::parse(r#"{"train":[],"test":[]}"#).is_err());
        assert!(Puzzle::parse(
            &json!({"train":vec![json!({"input":[[0]],"output":[[0]]});21],"input":[[0]]})
                .to_string()
        )
        .is_err());
        let large = json!(vec![vec![9; 30]; 30]);
        assert!(grid(Some(&large)).is_ok());
    }
    #[test]
    fn ignores_old_tickets_after_a_cancel_or_navigation() {
        let mut p = page();
        let _ = p.solve();
        p.stop();
        p.receive(&result(1));
        assert!(p.result.is_none());
        let _ = p.solve();
        p.receive(&result(1));
        assert_eq!(p.pending, Some(2));
        p.receive(&result(2));
        assert_eq!(p.result.as_ref().unwrap().choices[0].output, vec![vec![8]]);
        assert!(!p.revealed);
        let _ = p.solve();
        p.leave();
        p.receive(&result(3));
        assert!(p.result.is_none() && p.pending.is_none());
    }
    #[test]
    fn failure_and_unknown_do_not_display_a_guess() {
        let mut p = page();
        let _ = p.solve();
        p.failed();
        assert!(p.pending.is_none() && p.warning.is_some());
        let _ = p.solve();
        p.receive(
            &json!({"ticket":2,"ok":true,"status":"unknown","hypotheses":[],
            "checked":38,"elapsed_ms":2.5,"complete":false,"ranker":false}),
        );
        let r = p.result.as_ref().unwrap();
        assert!(r.choices.is_empty() && !r.complete && !r.ranker);
        let _ = p.solve();
        p.receive(&json!({"ticket":3,"ok":false,"status":"error"}));
        assert!(p.result.is_none() && p.pending.is_none());
    }
    #[test]
    fn report_requires_all_demonstrations_and_valid_colors() {
        assert!(Report::parse(&result(1), 2).is_none());
        for changed in [
            json!({"matched":0}),
            json!({"rule":""}),
            json!({"confidence":1.1}),
            json!({"output":[[31]]}),
        ] {
            let mut v = result(1);
            let first = v
                .get_mut("hypotheses")
                .unwrap()
                .get_mut(0)
                .unwrap()
                .as_object_mut()
                .unwrap();
            first.extend(changed.as_object().unwrap().clone());
            assert!(Report::parse(&v, 1).is_none());
        }
    }
    #[test]
    fn drafts_keep_examples_separate_and_fill_skipped_pointer_positions() {
        let mut d = Draft::default();
        d.stroke((0, 0), 7);
        d.stroke((4, 4), 7);
        assert!((0..5).all(|i| d.active()[i][i] == 7));
        assert_eq!(d.undo.as_ref(), Some(&blank()));
        d.resize(2, 100);
        assert_eq!((d.active().len(), d.active()[0].len()), (2, 30));
        assert_eq!(d.active()[1][1], 7);
        d.change(0, Target::Question);
        assert_eq!(d.active(), &blank());
        d.stroke((1, 2), 4);
        assert!(d.puzzle.questions[0].answer.is_none());
        d.change(0, Target::Output);
        assert_eq!(d.active(), &blank());
        assert!(d.undo.is_none() && d.last.is_none());
    }
    #[test]
    fn leaving_import_clears_raw_json() {
        let mut p = page();
        p.raw = INPUT.into();
        p.mode = Mode::Paste;
        p.leave();
        assert!(p.raw.is_empty() && p.clear_text && p.mode == Mode::View);
    }
    #[test]
    fn edge_pixels_do_not_index_past_the_last_square() {
        let area = Rect::from_min_size(egui::pos2(20., 25.), vec2(90., 60.));
        assert_eq!(locate(area, area.min, 2, 3), Some((0, 0)));
        assert_eq!(
            locate(area, area.max - Vec2::splat(0.1), 2, 3),
            Some((1, 2))
        );
        assert!(locate(area, area.max, 2, 3).is_none());
    }
}
#[cfg(test)]
#[path = "../tests/layout/arc.rs"]
mod lab;
