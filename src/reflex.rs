//! A self-contained reaction course. The controller receives only the RGB
//! observation drawn for the local player. No screen capture or OS input.
use egui::{pos2, vec2, Color32 as Rgb, ColorImage, Pos2, Rect, RichText, Ui};
use std::time::{Duration, Instant};

const W: usize = 320;
const H: usize = 180;
const HORIZON: i32 = 56;
const FINISH: i32 = 138;
const FPS: u32 = 30;
const GATES: usize = 20;
const DEMOS: usize = 192;
const LANES: [&str; 3] = ["Слева", "По центру", "Справа"];
const MINT: Rgb = rgb(101, 223, 194);
const LILAC: Rgb = rgb(180, 160, 255);
const ALERT: Rgb = rgb(255, 127, 103);
const MUTED: Rgb = rgb(166, 183, 211);
const PANEL: Rgb = rgb(27, 36, 56);

const fn rgb(r: u8, g: u8, b: u8) -> Rgb {
    Rgb::from_rgb(r, g, b)
}

#[derive(Clone, Copy)]
struct Sequence(u32);

impl Sequence {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
    fn pick(&mut self, n: u32) -> usize {
        ((self.next() as u64 * n as u64) >> 32) as usize
    }

    // Returning the raw state as a new sequence's seed would make adjacent
    // courses reuse shifted stretches of the same random stream.
    fn course_seed(&mut self) -> u32 {
        self.next().rotate_left(11) ^ 0x7caa_04cb
    }
}

#[derive(Clone, Copy)]
struct Layout {
    target: usize,
    walls: [bool; 3],
    beacons: [bool; 3],
}

impl Layout {
    fn generate(rng: &mut Sequence, target: usize) -> Self {
        let other = (target + 1 + rng.pick(2)) % 3;
        let last = 3 - target - other;
        let mut walls = [false; 3];
        walls[other] = true;
        walls[last] = rng.pick(3) == 0;
        let mut beacons = [false; 3];
        beacons[target] = true;
        // A second beacon can sit behind a wall. A free but empty lane
        // avoids a collision but does not count as collecting a beacon.
        beacons[other] = rng.pick(2) == 1;
        Self {
            target,
            walls,
            beacons,
        }
    }
}

#[derive(Clone, Copy)]
struct Gate {
    before: Layout,
    after: Layout,
    change: u32,
}

impl Gate {
    fn generate(rng: &mut Sequence, interval: u32) -> Self {
        let target = rng.pick(3);
        let before = Layout::generate(rng, target);
        let new_target = (target + 1 + rng.pick(2)) % 3;
        let after = Layout::generate(rng, new_target);
        let change = if rng.pick(5) < 2 {
            interval * 2 / 3 + rng.pick(3) as u32
        } else {
            0
        };
        Self {
            before,
            after,
            change,
        }
    }
    fn layout(self, ticks_left: u32) -> Layout {
        if self.change > 0 && ticks_left <= self.change {
            self.after
        } else {
            self.before
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    Beacon,
    Miss,
    Wall,
}

struct Course {
    gates: [Gate; GATES],
    interval: u32,
    index: usize,
    remaining: u32,
    pos: f32,
    speed: f32,
    hits: usize,
    crashes: usize,
    streak: usize,
    longest: usize,
    last: Option<Outcome>,
}

impl Course {
    fn new(seed: u32, interval: u32) -> Self {
        let mut rng = Sequence(seed);
        Self {
            gates: std::array::from_fn(|_| Gate::generate(&mut rng, interval)),
            interval,
            index: 0,
            remaining: interval,
            pos: 0.,
            speed: 0.,
            hits: 0,
            crashes: 0,
            streak: 0,
            longest: 0,
            last: None,
        }
    }

    fn done(&self) -> bool {
        self.index == GATES
    }

    fn tick(&self) -> u32 {
        (self.index as u32 + 1) * self.interval - self.remaining
    }

    fn layout(&self) -> Layout {
        self.gates[self.index].layout(self.remaining)
    }

    // A lane request steers a physical glider, never teleports it. Braking
    // distance and bounded acceleration matter when a gate switches late.
    fn advance(&mut self, lane: usize) -> Option<Outcome> {
        if self.done() {
            return None;
        }
        const A: f32 = 43.;
        let dt = 1.0 / FPS as f32;
        let goal = lane as f32 - 1.;
        let d = goal - self.pos;
        let desired = d.signum() * (2. * A * d.abs()).sqrt().min(5.1);
        self.speed += (desired - self.speed).clamp(-A * dt, A * dt);
        self.pos = (self.pos + self.speed * dt).clamp(-1., 1.);
        if (goal - self.pos) * d <= 0. {
            self.pos = goal;
            self.speed = 0.;
        }
        self.remaining -= 1;
        if self.remaining != 0 {
            return None;
        }
        let gate = self.layout();
        let nearest = self.pos.round() as i32 + 1;
        let result = if (self.pos + 1. - gate.target as f32).abs() <= 0.36 {
            self.hits += 1;
            self.streak += 1;
            self.longest = self.longest.max(self.streak);
            Outcome::Beacon
        } else {
            self.streak = 0;
            if gate.walls[nearest as usize] || (self.pos - self.pos.round()).abs() > 0.4 {
                self.crashes += 1;
                Outcome::Wall
            } else {
                Outcome::Miss
            }
        };
        self.last = Some(result);
        self.index += 1;
        self.remaining = self.interval;
        Some(result)
    }
}

// A tiny CPU rasterizer for the same 320 × 180 image used by egui and the
// controller. The backdrop is immutable. All vertices and palettes are local.
struct Frame(ColorImage);

impl Frame {
    fn blank() -> Self {
        Self(ColorImage::new([W, H], Rgb::BLACK))
    }

    fn span(&mut self, y: i32, left: i32, right: i32, color: Rgb) {
        if !(0..H as i32).contains(&y) {
            return;
        }
        let l = left.clamp(0, W as i32) as usize;
        let r = (right + 1).clamp(0, W as i32) as usize;
        let row = y as usize * W;
        if l < r {
            self.0.pixels[row + l..row + r].fill(color);
        }
    }

    fn rect(&mut self, l: i32, t: i32, r: i32, b: i32, color: Rgb) {
        for y in t..=b {
            self.span(y, l, r, color);
        }
    }

    fn line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb) {
        let n = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
        for i in 0..=n {
            let x = x0 + (x1 - x0) * i / n;
            let y = y0 + (y1 - y0) * i / n;
            self.span(y, x, x, color);
        }
    }

    fn tri(&mut self, a: (i32, i32), b: (i32, i32), c: (i32, i32), color: Rgb) {
        let mut points = [a, b, c];
        points.sort_unstable_by_key(|p| p.1);
        let [top, mid, bottom] = points;
        for y in top.1..=bottom.1 {
            let x_at = |(x0, y0): (i32, i32), (x1, y1): (i32, i32)| {
                x0 + (x1 - x0) * (y - y0) / (y1 - y0).max(1)
            };
            let x = x_at(top, bottom);
            let u = if y < mid.1 {
                x_at(top, mid)
            } else {
                x_at(mid, bottom)
            };
            self.span(y, x.min(u), x.max(u), color);
        }
    }

    fn disc(&mut self, x: i32, y: i32, r: i32, color: Rgb) {
        for dy in -r..=r {
            let dx = ((r * r - dy * dy) as f32).sqrt() as i32;
            self.span(y + dy, x - dx, x + dx, color);
        }
    }

    fn landscape() -> Self {
        let mut f = Self::blank();
        let mut rng = Sequence(0x52_45_46);
        for y in 0..H as i32 {
            let d = y.min(HORIZON) as u8;
            let color = if y <= HORIZON {
                rgb(26 + d * 2, 27 + d, 68 + d * 2)
            } else {
                rgb(22, 30, 62)
            };
            f.span(y, 0, W as i32, color);
        }
        for _ in 0..143 {
            let x = rng.pick(W as u32) as i32;
            let y = rng.pick(52) as i32;
            f.span(
                y,
                x,
                x,
                if x % 3 == 0 {
                    rgb(199, 211, 250)
                } else {
                    rgb(116, 119, 186)
                },
            );
        }
        // A small banded moon with a tilted orbit.
        f.line(189, 43, 289, 13, rgb(142, 119, 187));
        for dy in -17..=17 {
            let dx = ((17 * 17 - dy * dy) as f32).sqrt() as i32;
            let color = if dy > 8 {
                rgb(179, 119, 189)
            } else if (-7..=1).contains(&dy) {
                rgb(236, 164, 193)
            } else {
                rgb(242, 191, 209)
            };
            f.span(29 + dy, 239 - dx, 239 + dx, color);
        }
        f.line(207, 41, 271, 22, rgb(255, 213, 203));
        f.line(214, 41, 266, 26, rgb(216, 161, 207));
        for (base, height, shade, light) in [
            (67, 34, rgb(68, 63, 126), rgb(124, 101, 164)),
            (75, 27, rgb(47, 51, 100), rgb(85, 79, 145)),
            (82, 21, rgb(31, 39, 78), rgb(63, 66, 119)),
        ] {
            let mut x = -28;
            while x < W as i32 + 35 {
                let y = base - 8 - rng.pick(height) as i32;
                let w = 10 + rng.pick(33) as i32;
                f.tri((x - w, base), (x, y), (x + w, base), shade);
                f.tri((x - w / 4, base), (x, y), (x + w, base), light);
                x += 10 + rng.pick(30) as i32;
            }
        }
        // Outcrops against the water line.
        for _ in 0..170 {
            let x = rng.pick(W as u32) as i32;
            let y = 83 + rng.pick(95) as i32;
            f.span(y, x, x + rng.pick(20) as i32, rgb(44, 55, 102));
        }
        for (x, y, w) in [
            (16, 36, 14),
            (43, 55, 9),
            (62, 61, 13),
            (289, 45, 16),
            (311, 27, 13),
            (264, 60, 7),
        ] {
            f.rect(x - w, y + 5, x + w, 105, rgb(29, 33, 68));
            f.tri(
                (x - w, y + 5),
                (x + w, y - 5),
                (x + w, y + 5),
                rgb(65, 61, 111),
            );
            f.rect(x + w - 4, y + 5, x + w, 105, rgb(48, 48, 93));
            for i in 0..6 {
                f.span(y + 12 + 5 * i, x - w + 2, x - 3, rgb(93, 106, 173));
            }
            f.line(x - w + 1, y + 6, x - w + 1, y + 20, rgb(147, 122, 219));
        }
        for y in HORIZON..H as i32 {
            let d = y - HORIZON;
            let center = W as i32 / 2;
            let edge = d * 8 / 5;
            let base = (d / 6) as u8;
            f.span(
                y,
                center - edge,
                center + edge,
                rgb(45 - base, 51 - base, 91 - base),
            );
            for sign in [-1, 1] {
                let e = center + sign * edge;
                let stripe = center + sign * d / 2;
                f.span(y, stripe - 1, stripe + 1, rgb(65, 77, 122));
                f.span(y, e - 3, e + 3, rgb(33, 30, 78));
                f.span(y, e - 1, e + 1, rgb(131, 111, 210));
            }
        }
        f
    }

    // Perspective size in pixels at a distance measured in simulation ticks.
    fn scale(ticks: u32) -> i32 {
        ((FINISH - HORIZON) * 20) / (20 + ticks as i32)
    }

    fn draw_gate(&mut self, layout: Layout, ticks: u32, phase: i32) {
        let size = Self::scale(ticks);
        let base = HORIZON + size;
        let center = W as i32 / 2;
        let extent = 3 * size / 2;
        for x in [center - extent, center + extent] {
            self.rect(
                x - size / 23,
                base - size,
                x + size / 23,
                base,
                rgb(31, 29, 68),
            );
            self.rect(
                x - 1,
                base - size,
                x + 1,
                base - size * 2 / 3,
                rgb(171, 156, 249),
            );
        }
        for lane in 0..3 {
            let x = center + (lane as i32 - 1) * size;
            let w = size * 39 / 100;
            let y = base - size * 56 / 100;
            if layout.beacons[lane] {
                let r = (size * 26 / 100).max(3);
                self.disc(x, y, r + 1, rgb(23, 70, 91));
                self.disc(x, y, r, rgb(67, 216, 183));
                self.disc(x, y, (r - 2).max(1), rgb(28, 96, 109));
                let d = (r * 2 / 3).max(2);
                let offset = ((phase / 5) % 4 - 2) * size / 55;
                let y = y + offset;
                self.tri(
                    (x, y - d),
                    (x - d * 2 / 3, y),
                    (x, y + d),
                    rgb(112, 252, 201),
                );
                self.tri(
                    (x, y - d),
                    (x + d * 2 / 3, y),
                    (x, y + d),
                    rgb(63, 211, 173),
                );
                self.line(x - d * 2 / 3, y, x, y - d, rgb(198, 255, 227));
            }
            if layout.walls[lane] {
                let top = base - size * 36 / 100;
                self.rect(x - w - 1, top - 1, x + w + 1, base - 1, rgb(78, 40, 73));
                self.rect(x - w, top, x + w, base - 2, rgb(204, 69, 82));
                self.span(top, x - w, x + w, rgb(254, 153, 119));
                for stripe in -1..=1 {
                    let u = x + stripe * w * 2 / 3;
                    for k in 0..(size / 15).max(1) {
                        self.line(
                            u - size / 11 + k,
                            base - 3,
                            u + size / 16 + k,
                            top + 2,
                            rgb(255, 145, 105),
                        );
                    }
                }
            } else {
                self.rect(
                    x - w,
                    base - size / 12 - 1,
                    x + w,
                    base - 2,
                    rgb(78, 103, 156),
                );
                self.span(base - size / 12 - 1, x - w, x + w, rgb(146, 173, 225));
            }
        }
        // The same white sill runs across every gate, including empty lanes.
        self.span(base, center - extent, center + extent, rgb(218, 226, 242));
    }

    fn glider(&mut self, course: &Course) {
        let x = W as i32 / 2 + (course.pos * (FINISH - HORIZON) as f32).round() as i32;
        let lean = (course.speed * 0.8).round() as i32;
        let glow = if course.last == Some(Outcome::Wall) && course.remaining + 9 > course.interval {
            ALERT
        } else {
            MINT
        };
        for sign in [-1, 1] {
            let tip = x + sign * 22;
            let nozzle = x + sign * 8;
            self.tri(
                (nozzle - 3, 160),
                (nozzle + 3, 160),
                (nozzle - lean, 179),
                rgb(41, 119, 138),
            );
            let pulse = course.tick() as i32 % 4;
            self.tri(
                (nozzle - 2, 161),
                (nozzle + 2, 161),
                (nozzle - lean, 171 + pulse),
                glow,
            );
            self.tri(
                (x, 146),
                (tip, 160 + sign * lean),
                (x, 165),
                rgb(18, 24, 56),
            );
            self.tri(
                (x, 144),
                (tip, 157 + sign * lean),
                (nozzle, 160),
                rgb(148, 138, 224),
            );
            self.line(x, 144, tip, 157 + sign * lean, rgb(211, 211, 247));
            self.line(nozzle - 2, 161, nozzle + 2, 161, glow);
        }
        self.tri(
            (x + lean, 139),
            (x - 8, 161),
            (x + 8, 161),
            rgb(219, 225, 248),
        );
        self.tri((x + lean, 139), (x, 161), (x + 8, 161), rgb(146, 175, 223));
        self.tri((x + lean, 144), (x - 4, 154), (x + 4, 154), rgb(21, 48, 81));
        self.span(158, x - 3, x + 3, rgb(33, 82, 119));
    }

    fn render(&mut self, backdrop: &Frame, course: &Course) {
        self.0.pixels.copy_from_slice(&backdrop.0.pixels);
        let step = course.tick() as i32;
        for band in 0..9 {
            let distance = band * 8 + 7 - step.rem_euclid(8);
            let d = (FINISH - HORIZON) * 20 / (14 + distance);
            let y = HORIZON + d;
            let c = W as i32 / 2;
            self.span(y, c - 3 * d / 2, c + 3 * d / 2, rgb(58, 72, 117));
            for side in [-1, 1] {
                let x = c + side * d * 8 / 5;
                let k = (d / 13).max(1);
                self.line(x, y, x + side * k * 8 / 5, y + k, rgb(189, 178, 254));
                if band % 2 == 0 && d > 23 {
                    let post = x + side * (2 + k / 2);
                    self.rect(
                        post - k / 2,
                        y - 3 * k,
                        post + k / 2,
                        y + 1,
                        rgb(28, 35, 83),
                    );
                    self.rect(
                        post - k / 2,
                        y - 3 * k,
                        post + k / 2,
                        y - 2 * k,
                        rgb(155, 137, 245),
                    );
                    self.line(post, y - 3 * k, post, y - 2 * k, rgb(191, 205, 250));
                    let dash = c + side * d / 2;
                    self.line(dash, y, dash + side * k / 2, y + k, rgb(115, 143, 201));
                }
            }
        }
        for index in (course.index..(course.index + 3).min(GATES)).rev() {
            let ticks = course.remaining + (index - course.index) as u32 * course.interval;
            self.draw_gate(course.gates[index].layout(ticks), ticks, step);
        }
        self.glider(course);
    }
}

// Two image patches per lane (the obstacle and the space above it), three
// raw colour means per patch, plus bias. No world position, lane id, teacher
// label, course seed or clock crosses this function's input boundary.
const N: usize = 3 * 2 * 3 + 1;
type Observation = [f32; N];

fn observe(image: &ColorImage) -> Option<Observation> {
    if image.size != [W, H] {
        return None;
    }
    let mut input = [0.; N];
    let c = W / 2;
    let base = (HORIZON as usize + 10..=FINISH as usize).rev().find(|&y| {
        image.pixels[y * W + c - 5..y * W + c + 6]
            .iter()
            .all(|p| p.r() > 207 && p.g() > 214 && p.b() > 230)
    })?;
    let size = base - HORIZON as usize;
    for lane in 0..3 {
        let x = c + size * lane - size;
        let radius = size * 29 / 100;
        for (band, (near, far)) in [(8, 30), (36, 76)].into_iter().enumerate() {
            let bottom = base - (size * near / 100).max(1);
            let top = base - size * far / 100;
            let mut total = [0u32; 3];
            for y in top..=bottom {
                for p in &image.pixels[y * W + x - radius..=y * W + x + radius] {
                    total[0] += p.r() as u32;
                    total[1] += p.g() as u32;
                    total[2] += p.b() as u32;
                }
            }
            let count = (bottom - top + 1) * (2 * radius + 1);
            for channel in 0..3 {
                input[lane * 6 + band * 3 + channel] =
                    total[channel] as f32 / (count as f32 * 128.) - 0.8;
            }
        }
    }
    input[N - 1] = 1.;
    Some(input)
}

#[derive(Clone, Default)]
struct Policy {
    weights: [[f32; N]; 3],
    examples: usize,
}

impl Policy {
    fn logits(&self, x: &Observation) -> [f32; 3] {
        self.weights
            .map(|w| w.iter().zip(x).map(|(a, b)| a * b).sum())
    }

    fn choose(&self, x: &Observation) -> usize {
        let scores = self.logits(x);
        let mut best = 1;
        for lane in [0, 2] {
            if scores[lane] > scores[best] {
                best = lane;
            }
        }
        best
    }

    // Small online multinomial logistic regression. Subtract the maximum to
    // keep softmax stable, including after many consecutive sessions.
    fn learn(&mut self, x: &Observation, teacher: usize) {
        let scores = self.logits(x);
        let top = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let exp = scores.map(|s| (s - top).exp());
        let sum: f32 = exp.iter().sum();
        let lr = 0.16 / (1. + self.examples as f32 / 800.).sqrt();
        for (lane, row) in self.weights.iter_mut().enumerate() {
            let gradient = f32::from(lane == teacher) - exp[lane] / sum;
            for (weight, &feature) in row.iter_mut().zip(x) {
                *weight += lr * gradient * feature;
            }
        }
        self.examples += 1;
    }
}

pub struct Reflex {
    completed: Option<bool>,
    manual_only: bool,
    seed: u32,
    course: Course,
    auto: bool,
    running: bool,
    learning: bool,
    lane: usize,
    policy: Policy,
    // Examples are kept until a gate is crossed. The model cannot use
    // immediate ground truth to choose or correct the current action.
    review: Vec<(Observation, usize)>,
    demos_left: usize,
    demo_rng: Sequence,
    backdrop: Frame,
    demos: Frame,
    frame: Frame,
    texture: Option<egui::TextureHandle>,
    dirty: bool,
    last_time: Option<Instant>,
    fraction: f64,
    decision_us: f32,
    notice: String,
}

impl Default for Reflex {
    fn default() -> Self {
        let seed = 0x53_48_49;
        let course = Course::new(seed, 43);
        let backdrop = Frame::landscape();
        let mut frame = Frame::blank();
        frame.render(&backdrop, &course);
        Self {
            completed: None,
            manual_only: true,
            seed,
            course,
            auto: true,
            running: false,
            learning: true,
            lane: 1,
            policy: Policy::default(),
            review: Vec::new(),
            demos_left: 0,
            demo_rng: Sequence(79_171),
            backdrop,
            demos: Frame::blank(),
            frame,
            texture: None,
            dirty: true,
            last_time: None,
            fraction: 0.,
            decision_us: 0.,
            notice: "Собирайте зелёные маяки и обходите красные барьеры.".into(),
        }
    }
}

impl Reflex {
    pub fn take_result(&mut self) -> Option<bool> {
        self.completed.take()
    }

    fn demo(&mut self) {
        let interval = 28 + self.demo_rng.pick(24) as u32;
        let mut scene = Course::new(self.demo_rng.course_seed(), interval);
        scene.index = self.demo_rng.pick(GATES as u32);
        scene.remaining = 1 + self.demo_rng.pick(interval) as u32;
        scene.pos = self.demo_rng.pick(201) as f32 / 100. - 1.;
        self.demos.render(&self.backdrop, &scene);
        if let Some(x) = observe(&self.demos.0) {
            self.policy.learn(&x, scene.layout().target);
        }
    }

    fn step(&mut self) {
        if self.course.done() {
            return;
        }
        let start = Instant::now();
        let x = observe(&self.frame.0);
        if self.auto {
            if let Some(features) = x {
                self.lane = self.policy.choose(&features);
            }
        }
        let elapsed = start.elapsed().as_secs_f32() * 1e6;
        self.decision_us = if self.decision_us == 0. {
            elapsed
        } else {
            self.decision_us * 0.92 + elapsed * 0.08
        };
        if self.learning && (self.course.remaining % 6 == 0 || self.course.remaining == 1) {
            if let Some(features) = x {
                self.review.push((features, self.course.layout().target));
            }
        }
        self.manual_only &= !self.auto;
        let passed = self.course.advance(self.lane).is_some();
        // Use only complete manual trials. Half the beacons is a draw.
        if passed && self.manual_only && self.course.done() && 2 * self.course.hits != GATES {
            self.completed = Some(2 * self.course.hits > GATES);
        }
        if passed && self.learning {
            for (features, teacher) in self.review.drain(..) {
                self.policy.learn(&features, teacher);
            }
        }
        self.frame.render(&self.backdrop, &self.course);
        self.dirty = true;
    }

    fn restart(&mut self, seed: u32, interval: u32) {
        self.manual_only = true;
        self.seed = seed;
        self.course = Course::new(seed, interval);
        self.frame.render(&self.backdrop, &self.course);
        self.dirty = true;
        self.lane = 1;
        self.last_time = None;
        self.fraction = 0.;
        self.review.clear();
        self.decision_us = 0.;
    }

    fn begin(&mut self) -> String {
        if self.course.done() {
            self.restart(self.seed, self.course.interval);
        }
        if self.auto && self.learning && self.policy.examples == 0 && self.demos_left == 0 {
            self.demos_left = DEMOS;
        }
        self.running = true;
        self.last_time = None;
        if self.auto {
            "Веду аппарат по изображению трассы."
        } else {
            "Управляете вы. Выберите полосу стрелками или нажатием."
        }
        .into()
    }

    pub fn stop(&mut self) {
        self.running = false;
        self.last_time = None;
        self.demos_left = 0;
        self.review.clear();
        self.notice = "Пауза. Движение и обучение остановлены.".into();
    }

    fn select_lane(&mut self, lane: usize) -> String {
        self.auto = false;
        self.demos_left = 0;
        if !self.running {
            self.begin();
        }
        self.lane = lane;
        format!("Ручное управление. {}.", LANES[lane])
    }

    fn change_learning(&mut self, enabled: bool) -> String {
        self.learning = enabled;
        self.review.clear();
        if enabled {
            self.demos_left = DEMOS;
            "Изучу примеры и разберу пройденные ворота.".into()
        } else {
            self.demos_left = 0;
            "Обучение приостановлено. Полученный опыт сохранён до выхода.".into()
        }
    }

    fn score(&self) -> String {
        format!(
            "Маяков {} из {}. Столкновений {}. Лучшая серия {}.",
            self.course.hits, self.course.index, self.course.crashes, self.course.longest
        )
    }

    pub fn command(&mut self, text: &str) -> String {
        let t = text
            .trim()
            .trim_matches(['.', '!', '?', ','])
            .to_lowercase()
            .replace('ё', "е");
        let t = t
            .strip_prefix("широ")
            .or_else(|| t.strip_prefix("shiro"))
            .filter(|s| s.starts_with([' ', ',']))
            .map(|s| s.trim_start_matches([' ', ',']))
            .unwrap_or(&t);
        let t = t
            .strip_prefix("тренажер ")
            .or_else(|| t.strip_prefix("реакции "))
            .unwrap_or(t);
        let answer = match t {
            "начни тренировку"
            | "начни тренировку реакции"
            | "начни тренировку реакций"
            | "начни тренировку на реакцию"
            | "начать тренировку"
            | "старт"
            | "поехали"
            | "начни"
            | "начать"
            | "запусти тренировку"
            | "запусти тренажер"
            | "запусти тренажер реакции"
            | "запусти тренажер реакций"
            | "продолжай"
            | "продолжить" => self.begin(),
            "стоп" | "останови" | "остановись" | "пауза" | "останови тренировку" =>
            {
                self.stop();
                self.notice.clone()
            }
            "заново" | "сначала" | "повтори" | "начни заново" | "повторить" =>
            {
                self.restart(self.seed, self.course.interval);
                self.begin()
            }
            "новая трасса" | "другая трасса" | "новую трассу" => {
                self.restart(Sequence(self.seed).course_seed(), self.course.interval);
                self.begin()
            }
            "быстрее" | "медленнее" => {
                self.restart(self.seed, if t == "быстрее" { 30 } else { 43 });
                self.begin()
            }
            "авто" | "автопилот" | "веди" | "играй сама" | "управляй" =>
            {
                self.auto = true;
                self.begin()
            }
            "сам" | "вручную" | "я сам" | "я сама" | "ручное управление" | "ручной режим" =>
            {
                self.auto = false;
                self.demos_left = 0;
                self.begin()
            }
            "лево" | "влево" | "налево" | "слева" => self.select_lane(0),
            "прямо" | "центр" | "по центру" | "в центр" => {
                self.select_lane(1)
            }
            "право" | "вправо" | "направо" | "справа" => {
                self.select_lane(2)
            }
            "обучи" | "учись" | "обучайся" | "обучить" | "начни обучение" => {
                self.change_learning(true)
            }
            "без обучения" | "не учись" | "останови обучение" => {
                self.change_learning(false)
            }
            "сбросить опыт" | "сбрось опыт" => {
                self.stop();
                self.policy = Policy::default();
                self.learning = false;
                self.demo_rng = Sequence(79_171);
                self.restart(self.seed, self.course.interval);
                "Опыт сброшен. Без обучения аппарат по умолчанию идёт по центру.".into()
            }
            "счет" | "результат" | "как успехи" => self.score(),
            _ => {
                "Трасса маяков. Скажите «старт», «влево», «прямо», «вправо» или «автопилот».".into()
            }
        };
        self.notice.clone_from(&answer);
        answer
    }

    fn update(&mut self, ui: &Ui) -> Option<String> {
        if self.demos_left > 0 {
            let start = Instant::now();
            // Keep training bounded per GUI pass, even on older laptops.
            for _ in 0..self.demos_left.min(24) {
                self.demo();
                self.demos_left -= 1;
                if start.elapsed() > Duration::from_millis(2) {
                    break;
                }
            }
            self.last_time = None;
            ui.ctx().request_repaint();
            if self.demos_left == 0 && !self.running {
                return Some(format!(
                    "Обучение завершено. Разобрано примеров за сеанс — {}.",
                    self.policy.examples
                ));
            }
            return None;
        }
        if !self.running {
            return None;
        }
        let now = Instant::now();
        if let Some(prev) = self.last_time.replace(now) {
            let delta = now.duration_since(prev);
            if delta <= Duration::from_millis(350) {
                self.fraction += delta.as_secs_f64() * FPS as f64;
            }
        }
        let steps = self.fraction.floor() as u32;
        self.fraction -= steps as f64;
        for _ in 0..steps.min(3) {
            self.step();
            if self.course.done() {
                self.running = false;
                return Some(format!("Финиш! {}", self.score()));
            }
        }
        let wait = Duration::from_secs_f64((1. - self.fraction) / FPS as f64);
        ui.ctx().request_repaint_after(wait);
        None
    }
}

impl Reflex {
    fn key_input(&mut self, ui: &Ui) -> Option<String> {
        if ui.ctx().wants_keyboard_input() {
            return None;
        }
        use egui::Key;
        // Use physical A/S/D for non-Latin layouts. Auto-repeat must not
        // alternately pause and resume a race when space is held down.
        let key = ui.input_mut(|i| {
            let (logical, action) = i.events.iter().find_map(|event| {
                let egui::Event::Key {
                    key,
                    physical_key,
                    pressed: true,
                    repeat: false,
                    modifiers,
                } = event
                else {
                    return None;
                };
                let action = physical_key.unwrap_or(*key);
                (modifiers.is_none()
                    && matches!(
                        action,
                        Key::Space
                            | Key::A
                            | Key::S
                            | Key::D
                            | Key::ArrowLeft
                            | Key::ArrowDown
                            | Key::ArrowUp
                            | Key::ArrowRight
                    ))
                .then_some((*key, action))
            })?;
            i.consume_key(egui::Modifiers::NONE, logical);
            Some(action)
        })?;
        if key == Key::Space {
            return Some(self.command(if self.running {
                "пауза"
            } else {
                "старт"
            }));
        }
        self.notice = self.select_lane(match key {
            Key::ArrowLeft | Key::A => 0,
            Key::ArrowRight | Key::D => 2,
            _ => 1,
        });
        None
    }

    fn display(&mut self, ui: &mut Ui, width: f32) {
        if self.dirty {
            if let Some(texture) = &mut self.texture {
                texture.set(self.frame.0.clone(), egui::TextureOptions::NEAREST);
            } else {
                self.texture = Some(ui.ctx().load_texture(
                    "shiro-reflex-view",
                    self.frame.0.clone(),
                    egui::TextureOptions::NEAREST,
                ));
            }
            self.dirty = false;
        }
        let size = vec2(width, width * H as f32 / W as f32);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
        let p = ui.painter_at(rect);
        if let Some(texture) = &self.texture {
            p.image(
                texture.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                Rgb::WHITE,
            );
        }
        if response.clicked() && !self.course.done() {
            if let Some(point) = response.interact_pointer_pos() {
                let index = ((point.x - rect.left()) / (width / 3.)) as usize;
                self.notice = self.select_lane(index.min(2));
            }
        }
        if response.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        let small = width < 484.;
        let scale = (width / 670.).clamp(0.78, 1.12);
        let text_style = egui::FontId::proportional(13. * scale);
        let pill = |center: Pos2, w: f32, text: &str, color: Rgb| {
            p.rect_filled(
                Rect::from_center_size(center, vec2(w, 25.) * scale),
                7,
                Rgb::from_black_alpha(167),
            );
            p.text(
                center,
                egui::Align2::CENTER_CENTER,
                text,
                text_style.clone(),
                color,
            );
        };
        let y = rect.top() + 22. * scale;
        let c = &self.course;
        pill(
            pos2(rect.left() + 67. * scale, y),
            114.,
            &format!("Маяки  {} / {GATES}", c.hits),
            MINT,
        );
        if !small {
            pill(
                pos2(rect.left() + 201. * scale, y),
                138.,
                &format!("Столкновения  {}", c.crashes),
                ALERT,
            );
        }
        let label = if !self.running && c.done() {
            "Финиш"
        } else if self.demos_left > 0 {
            "Обучение"
        } else if !self.running && c.tick() == 0 {
            "Готово"
        } else if !self.running {
            "Пауза"
        } else if self.auto {
            "Широ"
        } else {
            "Вручную"
        };
        pill(pos2(rect.right() - 53. * scale, y), 86., label, LILAC);
        if let Some(last) = c
            .last
            .filter(|_| c.remaining + 12 > c.interval && !c.done())
        {
            let (text, color) = match last {
                Outcome::Beacon => (format!("Серия  {}", c.streak), MINT),
                Outcome::Miss => ("Мимо".into(), Rgb::WHITE),
                Outcome::Wall => ("Барьер".into(), ALERT),
            };
            pill(
                pos2(rect.center().x, rect.top() + 57. * scale),
                102.,
                &text,
                color,
            );
        }
        let fraction = c.tick() as f32 / (GATES as f32 * c.interval as f32);
        let bar = Rect::from_min_size(rect.left_bottom() - vec2(0., 4.), vec2(rect.width(), 4.));
        p.rect_filled(bar, 0, PANEL);
        p.rect_filled(
            Rect::from_min_size(bar.min, vec2(bar.width() * fraction, 4.)),
            0,
            MINT,
        );
        if c.done() {
            let box_size = vec2((width * 0.86).min(400.), 91.);
            p.rect_filled(
                Rect::from_center_size(rect.center(), box_size),
                12,
                Rgb::from_black_alpha(215),
            );
            let title = format!("Финиш   {} / {GATES}", c.hits);
            p.text(
                rect.center() - vec2(0., 14.),
                egui::Align2::CENTER_CENTER,
                title,
                egui::FontId::proportional(22. * scale),
                MINT,
            );
            let stats = format!("Барьеры {}   ·   Лучшая серия {}", c.crashes, c.longest);
            p.text(
                rect.center() + vec2(0., 16.),
                egui::Align2::CENTER_CENTER,
                stats,
                text_style,
                MUTED,
            );
        }
    }

    fn panel_ui(&mut self, ui: &mut Ui, output: &mut Option<String>) {
        let width = ui.available_width();
        egui::Frame::new().fill(PANEL).corner_radius(10).inner_margin(10).show(ui, |ui| {
            ui.set_width((width-20.).max(1.));
            ui.spacing_mut().button_padding = vec2(7.,4.);
            ui.spacing_mut().item_spacing = vec2(6.,4.);
            ui.spacing_mut().interact_size.y = 24.;
            ui.horizontal_wrapped(|ui| {
                if ui.selectable_label(self.auto, "Широ").clicked() && !self.auto {
                    self.auto = true;
                    if self.running { *output = Some(self.begin()); }
                    else { self.notice = "Широ поведёт аппарат после старта.".into(); }
                }
                if ui.selectable_label(!self.auto, "Вручную").clicked() && self.auto {
                    self.auto = false;
                    self.demos_left = 0;
                    self.notice = "Стрелки или A, S, D выбирают полосу. Пробел — пауза.".into();
                }
                ui.add_space(3.);
                for (lane, title) in ["A · Слева", "S · Центр", "D · Справа"].into_iter().enumerate() {
                    let color = if self.lane == lane { MINT } else { ui.visuals().text_color() };
                    if ui.button(RichText::new(title).color(color))
                        .on_hover_text("Выбрать полосу и перейти к ручному управлению").clicked() {
                        self.notice = self.select_lane(lane);
                    }
                }
                ui.add_space(3.);
                let mut learning = self.learning;
                if ui.checkbox(&mut learning, "Учиться")
                    .on_hover_text("Новая серия примеров и разбор кадров после каждых ворот").changed() {
                    *output = Some(self.change_learning(learning));
                }
                if ui.button("Сбросить опыт").on_hover_text("Начать с нулевыми весами без обучения").clicked() {
                    *output = Some(self.command("сбросить опыт"));
                }
            });
            ui.add_space(3.);
            ui.horizontal_wrapped(|ui| {
                let model = if self.auto { "Выбор Широ" } else { "Полоса" };
                ui.label(RichText::new(format!("{model} · {}", LANES[self.lane])).color(MINT));
                ui.label(RichText::new(format!("Опыт · {} кадров", self.policy.examples)).color(LILAC));
                if self.auto && self.decision_us > 0. {
                    ui.label(RichText::new(format!("Решение ≈ {:.1} мкс",self.decision_us)).color(MUTED))
                        .on_hover_text("Скользящее среднее для чтения пикселей и выбора полосы. Без отрисовки.");
                }
                ui.add(egui::Label::new(RichText::new(format!("Ворота · {}/{GATES}", self.course.index)).color(MUTED)).extend());
            });
            if self.demos_left > 0 {
                let done = DEMOS-self.demos_left;
                ui.add(egui::ProgressBar::new(done as f32 / DEMOS as f32).text(format!("Примеры  {done} / {DEMOS}")));
            } else {
                ui.label(RichText::new(&self.notice).size(13.));
            }
        });
    }

    pub fn ui(&mut self, ui: &mut Ui) -> Option<String> {
        let mut output = self.key_input(ui).or_else(|| self.update(ui));
        let height = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt("shiro-reflex")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Трасса маяков").strong().size(20.));
                    ui.add_space(6.);
                    let title = if self.running {
                        "Пауза"
                    } else if self.course.done() {
                        "Ещё раз"
                    } else if self.course.tick() > 0 {
                        "Продолжить"
                    } else {
                        "Старт"
                    };
                    if ui
                        .button(RichText::new(title).strong().color(MINT))
                        .clicked()
                    {
                        output = Some(self.command(if self.running {
                            "пауза"
                        } else {
                            "старт"
                        }));
                    }
                    if ui
                        .button("Заново")
                        .on_hover_text("Пройти ту же трассу с начала")
                        .clicked()
                    {
                        output = Some(self.command("заново"));
                    }
                    if ui.button("Новая трасса").clicked() {
                        output = Some(self.command("новая трасса"));
                    }
                    let mut fast = self.course.interval == 30;
                    if ui
                        .checkbox(&mut fast, "Быстро")
                        .on_hover_text("Начать трассу заново с другим темпом")
                        .changed()
                    {
                        self.restart(self.seed, if fast { 30 } else { 43 });
                        self.notice = "Темп изменён. Трасса начата заново.".into();
                    }
                });
                ui.add_space(6.);
                let reserved = if ui.available_width() >= 620. {
                    168.
                } else {
                    206.
                };
                let width = ui
                    .available_width()
                    .min(((height - reserved).max(175.) * W as f32 / H as f32).min(1040.));
                ui.vertical_centered(|ui| self.display(ui, width));
                ui.add_space(4.);
                self.panel_ui(ui, &mut output);
            });
        if let Some(message) = &output {
            self.notice.clone_from(message);
        }
        if output.is_some() || ((self.running || self.demos_left > 0) && self.last_time.is_none()) {
            ui.ctx().request_repaint();
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trained() -> Reflex {
        let mut game = Reflex::default();
        for _ in 0..DEMOS {
            game.demo();
        }
        game.learning = false;
        game
    }

    #[test]
    fn decision_follows_pixels_even_when_course_disagrees() {
        let mut game = trained();
        let mut other = Course::new(9001, 43);
        let real = game.course.layout().target;
        let visible = (real + 1) % 3;
        other.gates[0].before = Layout::generate(&mut Sequence(121), visible);
        game.frame.render(&game.backdrop, &other);
        game.step();
        assert_eq!(game.lane, visible);
        assert_ne!(game.lane, real);
        // A lost frame must never fall back to hidden course coordinates.
        game.frame = Frame::blank();
        assert!(observe(&game.frame.0).is_none());
        game.step();
        assert_eq!(game.lane, visible);
        assert_eq!(game.policy.examples, DEMOS);
    }

    #[test]
    fn learning_waits_until_passage_and_stop_freezes_it() {
        let mut game = Reflex::default();
        for _ in 1..game.course.interval {
            game.step();
        }
        assert_eq!(game.policy.examples, 0);
        assert!(!game.review.is_empty());
        game.step();
        assert!(game.policy.examples > 0 && game.review.is_empty());
        game.command("учись");
        assert_eq!(game.demos_left, DEMOS);
        game.stop();
        let tick = game.course.tick();
        let examples = game.policy.examples;
        let ctx = egui::Context::default();
        let _ = ctx.run(Default::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                game.ui(ui);
                assert!(!game.running && game.demos_left == 0);
            });
        });
        assert_eq!(game.policy.examples, examples);
        assert_eq!(game.course.tick(), tick);
    }

    #[test]
    fn initiative_only_for_complete_manual_races() {
        for (hits, automated, expected) in [
            (13, false, Some(true)),
            (6, false, Some(false)),
            (10, false, None),
            (18, true, None),
        ] {
            let mut race = Reflex::default();
            race.learning = false;
            if automated {
                // Even one assisted frame before manual takeover excludes the trial.
                race.step();
            }
            race.auto = false;
            // Exercise actual gate validation with a known crossing position.
            for i in 0..GATES {
                assert_eq!(race.take_result(), None);
                race.course.remaining = 1;
                race.lane = (race.course.layout().target + usize::from(i >= hits)) % 3;
                race.course.pos = race.lane as f32 - 1.;
                race.course.speed = 0.;
                race.step();
            }
            assert_eq!(race.take_result(), expected);
            assert_eq!(race.take_result(), None);
        }
    }

    #[test]
    fn glider_cannot_teleport_or_tunnel() {
        let mut course = Course::new(17, 30);
        course.pos = -1.;
        for _ in 0..20 {
            let p = course.pos;
            course.advance(2);
            assert!((p - course.pos).abs() <= 5.1 / FPS as f32 + 0.001);
        }
        assert_eq!(course.pos, 1.);
        course.gates[0].change = 0;
        course.gates[0].before = Layout {
            target: 0,
            walls: [false, false, true],
            beacons: [true, false, true],
        };
        course.remaining = 1;
        assert_eq!(course.advance(0), Some(Outcome::Wall));
        assert_eq!(course.crashes, 1);
        for _ in 0..GATES * 40 {
            course.advance(1);
        }
        assert!(course.done());
        let tick = course.tick();
        assert_eq!(course.advance(2), None);
        assert_eq!(course.tick(), tick);
    }

    #[test]
    fn key_event_takes_over_and_pauses() {
        let mut game = Reflex::default();
        let ctx = egui::Context::default();
        for (logical, physical, repeat) in [
            (egui::Key::Q, egui::Key::A, false),
            (egui::Key::Space, egui::Key::Space, false),
            (egui::Key::Space, egui::Key::Space, true),
        ] {
            let input = egui::RawInput {
                events: vec![egui::Event::Key {
                    key: logical,
                    physical_key: Some(physical),
                    pressed: true,
                    repeat,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    game.ui(ui);
                });
            });
            assert_eq!(game.lane, 0);
            assert!(!game.auto);
            assert_eq!(game.running, logical != egui::Key::Space);
        }
    }

    #[test]
    fn controls_and_headless_egui() {
        let mut g = Reflex::default();
        g.command("Широ, начни тренировку реакции");
        assert!(g.running && g.learning && g.auto);
        g.command("влево");
        assert!(!g.auto && g.lane == 0 && g.running);
        g.command("прямо");
        assert_eq!(g.lane, 1);
        g.command("вправо");
        assert_eq!(g.lane, 2);
        g.command("автопилот");
        g.command("сбросить опыт");
        assert!(!g.running && g.auto && !g.learning);
        assert_eq!(g.policy.examples, 0);
        let ctx = egui::Context::default();
        for (w, h) in [(760., 580.), (360., 520.), (1100., 900.)] {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))),
                ..Default::default()
            };
            let out = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    g.ui(ui);
                });
            });
            assert!(out.shapes.len() > 12 && g.texture.is_some());
        }
    }

    #[derive(Default)]
    struct ResultSet {
        frames: usize,
        correct: usize,
        beacons: usize,
        crashes: usize,
        changes: usize,
        immediate: usize,
        frame_ns: Vec<u64>,
        decide_ns: Vec<u64>,
    }

    fn run_courses(game: &mut Reflex, n: usize, report: bool, dropout: bool) -> ResultSet {
        let mut result = ResultSet::default();
        let mut course_ids = Sequence(0xc32d_7e91);
        for k in 0..n {
            let interval = if k % 2 == 0 { 43 } else { 30 };
            game.restart(course_ids.course_seed(), interval);
            while !game.course.done() {
                let expected = game.course.layout().target;
                let changed = game.course.gates[game.course.index].change == game.course.remaining;
                if dropout && result.frames % 11 == 1 {
                    game.frame.0.pixels.fill(Rgb::BLACK);
                }
                let start = Instant::now();
                game.step();
                if report {
                    result.frame_ns.push(start.elapsed().as_nanos() as u64);
                }
                result.frames += 1;
                result.correct += usize::from(game.lane == expected);
                if changed {
                    result.changes += 1;
                    result.immediate += usize::from(game.lane == expected);
                }
                if report && result.frames % 7 == 0 && !game.course.done() {
                    let now = Instant::now();
                    let x = observe(std::hint::black_box(&game.frame.0)).unwrap();
                    std::hint::black_box(game.policy.choose(&x));
                    result.decide_ns.push(now.elapsed().as_nanos() as u64);
                }
            }
            result.beacons += game.course.hits;
            result.crashes += game.course.crashes;
        }
        result
    }

    #[test]
    fn held_out_controls_improve_and_keep_up() {
        let mut g = Reflex {
            learning: false,
            ..Default::default()
        };
        let cold = run_courses(&mut g, 2, false, false);
        let mut g = trained();
        let mut ready = run_courses(&mut g, 2, true, false);
        assert!(ready.beacons > cold.beacons + 10);
        assert!(ready.beacons >= 37 && ready.crashes < 3);
        assert!(ready.correct * 100 / ready.frames >= 95);
        assert!(ready.changes > 0 && ready.immediate * 10 >= ready.changes * 9);
        assert_eq!(g.policy.examples, DEMOS); // frozen throughout evaluation
        ready.frame_ns.sort_unstable();
        let p95 = ready.frame_ns[ready.frame_ns.len() * 95 / 100];
        assert!(
            p95 < 1_000_000_000 / FPS as u64,
            "p95 simulation step {p95} ns"
        );
    }

    impl ResultSet {
        fn json(&self) -> String {
            format!(
                concat!(
                    "{{\"frames\":{},\"correct_decisions\":{},\"beacons\":{},\"crashes\":{},",
                    "\"switches\":{},\"first_tick_correct_after_switch\":{}}}"
                ),
                self.frames, self.correct, self.beacons, self.crashes, self.changes, self.immediate
            )
        }
    }

    fn distribution(samples: &mut [u64]) -> String {
        samples.sort_unstable();
        let n = samples.len();
        format!(
            "{{\"samples\":{},\"p50_ns\":{},\"p95_ns\":{},\"p99_ns\":{},\"max_ns\":{}}}",
            n,
            samples[n / 2],
            samples[n * 95 / 100],
            samples[n * 99 / 100],
            samples[n - 1]
        )
    }

    #[test]
    #[ignore = "reproducible CPU benchmark, use --release --ignored --nocapture"]
    fn games_reflex_report() {
        const RUNS: usize = 32;
        let mut g = Reflex {
            learning: false,
            ..Default::default()
        };
        let cold = run_courses(&mut g, RUNS, false, false);
        let train_wall = Instant::now();
        let mut fit = trained();
        let initial_fit = train_wall.elapsed().as_micros();
        let mut trained = run_courses(&mut fit, RUNS, true, false);
        let missing = run_courses(&mut fit, RUNS, false, true);
        let mut online = Reflex::default();
        let continual = run_courses(&mut online, RUNS, false, false);
        assert_eq!(fit.policy.examples, DEMOS);
        assert!(trained.beacons * 100 >= RUNS * GATES * 95);
        assert!(continual.beacons > cold.beacons);
        println!(
            concat!("GAMES_REFLEX {{\"platform\":\"{}-{}\",\"threads\":1,",
            "\"scope\":\"synthetic_fixed_camera_cpu_no_display_or_upload\",",
            "\"camera\":[{},{}],\"hz\":{},\"course_seed\":{},\"demo_seed\":79171,",
            "\"runs_per_condition\":{},\"gates_per_run\":{},\"intervals_ticks\":[43,30],",
            "\"parameters\":{},\"demos\":{},\"init_and_demo_us\":{},",
            "\"cold_center\":{},\"trained_frozen\":{},\"trained_drop_every_eleventh_frame\":{},",
            "\"online_from_zero\":{},\"online_final_examples\":{},",
            "\"rgb_to_lane\":{},\"simulation_step_including_raster\":{}}}"),
            std::env::consts::OS,
            std::env::consts::ARCH,
            W,
            H,
            FPS,
            0xc32d_7e91_u32,
            RUNS,
            GATES,
            3 * N,
            DEMOS,
            initial_fit,
            cold.json(),
            trained.json(),
            missing.json(),
            continual.json(),
            online.policy.examples,
            distribution(&mut trained.decide_ns),
            distribution(&mut trained.frame_ns)
        );
    }
}
