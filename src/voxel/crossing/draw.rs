//! The port uses the flight renderer, sky, vegetation and lantern geometry.
use super::super::{
    render::{Frame, View, F},
    scene::{Brick, Island, Rgb, Rng, V},
};
use super::world::{Level, Runner, CLIFF, DECK};

const IRON: Rgb = [50, 61, 96];
const JADE: Rgb = [64, 235, 194];
const PINE: Rgb = [157, 101, 73];
const ORCHID: Rgb = [231, 91, 195];
const LIT: Rgb = [253, 156, 38];
const LAPIS: Rgb = [53, 99, 132];
const CREAM: Rgb = [223, 204, 168];

fn push(island: &mut Island, p: V, size: V, rgb: Rgb, lit: bool) {
    island.blocks.push(Brick::new(p, size, rgb, lit));
}

fn shade(c: Rgb, d: i16) -> Rgb {
    c.map(|v| (i16::from(v) + d).clamp(0, 255) as u8)
}

fn platform(cx: f32, begin: f32, rx: i32, length: i32, long: bool, rng: &mut Rng) -> Island {
    let mut level = Island::new(V::new(cx, DECK - 1.8, begin + length as f32 * 0.5), 13.);
    let grass = if long {
        [142, 151, 185]
    } else {
        [94, 169, 155]
    };
    for i in -rx..=rx {
        for j in 0..length {
            let x = cx + i as f32;
            let z = begin + j as f32 + 0.5;
            let border = i.abs() == rx || j == 0 || j == length - 1;
            let depth = 2.6 + rng.range(0., 1.8);
            push(
                &mut level,
                V::new(x, DECK - 0.14 - depth * 0.5, z),
                V::new(1., depth, 1.),
                shade([84, 88, 132], rng.pick(28) as i16 - 12),
                false,
            );
            let tone = if border { [164, 154, 157] } else { grass };
            push(
                &mut level,
                V::new(x, DECK - 0.10, z),
                V::new(1., 0.2, 1.),
                shade(tone, rng.pick(21) as i16 - 10),
                false,
            );
            if border && rng.pick(7) == 0 {
                push(
                    &mut level,
                    V::new(x, DECK - 0.42, z),
                    V::new(1.06, 0.09, 1.06),
                    [92, 196, 201],
                    true,
                );
            }
            if !border && rng.pick(3) == 0 {
                push(
                    &mut level,
                    V::new(x + 0.2, DECK, z - 0.27),
                    V::new(0.19, 0.007, 0.071),
                    shade(tone, 15),
                    false,
                );
            }
        }
    }
    for s in [-1., 1.] {
        let x = cx + s * (rx as f32 + 0.58);
        for k in [0.55, length as f32 - 0.6] {
            let p = V::new(x, DECK, begin + k);
            push(
                &mut level,
                p - V::new(0., 0.45, 0.),
                V::new(1.25, 0.9, 1.34),
                LAPIS,
                false,
            );
            level.tree(p, rng.range(0.73, 1.52), rng);
        }
        // Amber bollards along the shore are deliberately not collectable.
        for j in 1..length / 2 {
            let base = V::new(x, DECK - 0.13, begin + 2. * j as f32);
            let height = rng.range(0.41, 0.93);
            push(
                &mut level,
                base + V::new(0., height * 0.5, 0.),
                V::new(0.37, height, 0.37),
                IRON,
                false,
            );
            push(
                &mut level,
                base + V::new(0., height + 0.13, 0.),
                V::new(0.24, 0.28, 0.24),
                LIT,
                true,
            );
        }
    }
    level
}

impl Level {
    pub(super) fn populate(&mut self, rng: &mut Rng, long: bool) {
        let mut near = platform(0., -6.5, 6, 12, long, rng);
        let mut far = platform(self.lane, self.end(), 4, 7, long, rng);
        let end = self.end();
        let b = self.beacon;
        for (area, z) in [(&mut near, CLIFF - 0.32), (&mut far, end + 0.32)] {
            let joint = V::new(self.lane, DECK, z);
            push(
                area,
                joint,
                V::new(self.half_width * 2., 0.032, 0.62),
                IRON,
                false,
            );
            for i in [-1., 1.] {
                let foot = joint + V::new(i * (self.half_width + 0.12), 0., 0.);
                push(
                    area,
                    foot + V::new(0., 0.39, 0.),
                    V::new(0.32, 0.88, 0.39),
                    LAPIS,
                    false,
                );
                push(
                    area,
                    foot + V::new(0., 0.89, 0.),
                    V::new(0.41, 0.16, 0.45),
                    JADE,
                    true,
                );
                push(
                    area,
                    foot + V::new(0., 0.19, 0.),
                    V::new(0.47, 0.24, 0.48),
                    CREAM,
                    false,
                );
            }
        }
        // A wind gate frames the beacon. Its pink pennants are visible between
        // the branches of the trees even when the landing is far away.
        for s in [-1., 1.] {
            let p = V::new(b.x + s * 2.08, DECK, end + 4.8);
            push(
                &mut far,
                p + V::new(0., 2.13, 0.),
                V::new(0.37, 4.27, 0.46),
                IRON,
                false,
            );
            for (i, tone) in [[182, 70, 130], [228, 124, 162], [194, 82, 152]]
                .into_iter()
                .enumerate()
            {
                push(
                    &mut far,
                    p + V::new((0.46 + 0.05 * i as f32) * s, 3.66 - i as f32 * 0.64, 0.),
                    V::new(0.72, 0.68, 0.13),
                    tone,
                    false,
                );
            }
            for y in [0.38, 2.04, 4.] {
                push(
                    &mut far,
                    p + V::new(0., y, 0.),
                    V::new(0.49, 0.22, 0.54),
                    CREAM,
                    false,
                );
            }
        }
        for (y, w, tone) in [
            (4.12, 5.5, IRON),
            (4.32, 6.4, CREAM),
            (4.52, 4.08, LAPIS),
            (4.72, 2.65, LAPIS),
        ] {
            push(
                &mut far,
                V::new(b.x, DECK + y, end + 4.8),
                V::new(w, 0.2, 0.68),
                tone,
                false,
            );
        }
        push(
            &mut far,
            V::new(b.x, DECK + 0.45, b.z),
            V::new(0.98, 1.25, 0.98),
            LAPIS,
            false,
        );
        push(
            &mut far,
            V::new(b.x, DECK + 0.09, b.z),
            V::new(2.01, 0.18, 2.01),
            CREAM,
            false,
        );
        // A pier and a crane at the rear of the supply island.
        for s in [-1., 1.] {
            let base = V::new(s * 3.04, DECK, -6.51);
            push(
                &mut near,
                base + V::new(0., 1.52, 0.),
                V::new(0.41, 3.11, 0.32),
                IRON,
                false,
            );
            push(
                &mut near,
                base + V::new(-0.46 * s, 2.9, 0.),
                V::new(2.01, 0.29, 0.53),
                PINE,
                false,
            );
            push(
                &mut near,
                base + V::new(-1.21 * s, 2.11, 0.),
                V::new(0.06, 1.62, 0.09),
                CREAM,
                false,
            );
            push(
                &mut near,
                base + V::new(-1.21 * s, 1.46, 0.),
                V::new(0.62, 0.29, 0.38),
                LIT,
                true,
            );
        }
        self.terrain.push(near);
        self.terrain.push(far);
        for i in 0..11 {
            let a = (i as f32 + rng.range(-0.22, 0.22)) * std::f32::consts::TAU / 11.;
            let r = rng.range(26., 44.);
            self.terrain.push(Island::outpost(
                V::new(r * a.sin(), 0., r * a.cos() + 6.),
                rng,
            ));
        }
    }
}

fn cargo(frame: &mut Frame, view: View, point: V, kind: bool, time: f32) {
    let mut put = |x, y, z, w, h, d, tone, light| {
        frame.brick(
            view,
            Brick::new(point + V::new(x, y, z), V::new(w, h, d), tone, light),
        );
    };
    if kind {
        // Three strapped timber lengths with a mint top and corner wrappings.
        for i in 0..3 {
            let y = i as f32 * 0.24 - 1.14;
            put(0., y, 0., 1.04, 0.234, 0.86, shade(PINE, i * 14), false);
            for s in [-1., 1.] {
                put(0.32 * s, y, 0., 0.106, 0.244, 0.89, JADE, true);
            }
        }
        put(0., -0.39, 0., 0.87, 0.19, 0.87, LAPIS, false);
        put(0., -0.29, 0., 0.76, 0.092, 0.76, JADE, true);
        put(0., 0.29, 0., 0.72, 0.078, 0.72, JADE, true);
        put(0., 0.37, 0., 0.42, 0.081, 0.42, IRON, false);
    } else {
        // Open purple mortise on the exposed end of the most recent section.
        put(0., -0.76, 0., 1.03, 0.18, 0.71, IRON, false);
        put(0., -0.46, 0., 0.34, 0.49, 0.33, LAPIS, false);
        put(0., -0.31, 0., 0.82, 0.137, 0.82, ORCHID, true);
        for side in [-1., 1.] {
            put(side * 0.406, -0.09, 0., 0.103, 0.45, 0.53, ORCHID, true);
            put(0., -0.13, side * 0.4, 0.46, 0.33, 0.109, ORCHID, true);
        }
        put(0., 0.31, 0., 0.41, 0.08, 0.41, ORCHID, true);
    }
    put(0., 0., 0., 0.47, 0.47, 0.47, LIT, true);
    if let Some(p) = view.project(point) {
        frame.glow(p, (0.69 + 0.08 * (4. * time).sin()) * F * p.z, [47, 21, 7]);
    }
}

pub(super) fn render(frame: &mut Frame, level: &Level, state: &Runner) {
    let view = View::new(state.camera);
    frame.background(state.camera, state.elapsed, level.seed);
    frame.islands(view, &level.terrain);
    for (i, p) in level.bundles.iter().enumerate() {
        if !state.has(i) {
            cargo(frame, view, *p, true, state.elapsed + i as f32);
        }
    }
    for i in 0..state.built {
        let start = CLIFF + level.span * i as f32;
        let center = V::new(level.lane, DECK - 0.23, start + level.span * 0.5);
        let w = level.half_width;
        for s in [-1., 1.] {
            frame.brick(
                view,
                Brick::new(
                    center + V::new((w - 0.23) * s, 0., 0.),
                    V::new(0.21, 0.29, level.span),
                    IRON,
                    false,
                ),
            );
        }
        for j in 0..5 {
            let z = start + (j as f32 + 0.5) * level.span * 0.2;
            let p = V::new(level.lane, DECK - 0.084, z);
            let tone = if j % 2 == 0 {
                [159, 109, 81]
            } else {
                [171, 118, 91]
            };
            frame.brick(
                view,
                Brick::new(p, V::new(w * 2., 0.166, level.span * 0.191), tone, false),
            );
        }
        for s in [-1., 1.] {
            let foot = center + V::new((w - 0.06) * s, 0.26, 0.);
            frame.brick(
                view,
                Brick::new(foot, V::new(0.12, 0.14, level.span), LAPIS, false),
            );
            frame.brick(
                view,
                Brick::new(
                    foot + V::new(0., 0.098, 0.),
                    V::new(0.083, 0.048, level.span * 0.82),
                    JADE,
                    true,
                ),
            );
        }
    }
    if let Some(p) = level.joint(state.built) {
        cargo(frame, view, p, false, state.elapsed);
    }
    frame.lantern(view, level.beacon, !state.lit, state.lit, state.elapsed);
    if let Some((p, when)) = state.pulse {
        let d = state.elapsed - when;
        if d < 0.52 {
            for i in 0..16 {
                let a = i as f32 * 2.4;
                let at = p + V::new(
                    a.sin() * d * 1.51,
                    d * (1.5 + 0.13 * i as f32 - 4.7 * d),
                    a.cos() * d * 1.51,
                );
                frame.brick(
                    view,
                    Brick::new(
                        at,
                        V::new(0.08, 0.09, 0.07) * (1. - d * 1.84),
                        if i % 3 == 0 { CREAM } else { JADE },
                        true,
                    ),
                );
            }
        }
    }
    frame.reflections(state.camera, state.elapsed);
}
