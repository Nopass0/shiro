//! Discrete material interactions with continuous ground and fall dynamics.
use super::super::scene::{wrap, Camera, Input, Island, Rng, V};
use super::{Kind, Response};

pub(super) const DECK: f32 = 4.2;
pub(super) const EYE: f32 = DECK + 1.58;
pub(super) const CLIFF: f32 = 5.5;
pub(super) const AIM: f32 = 0.112;

pub(super) struct Level {
    pub seed: u32,
    pub lane: f32,
    pub span: f32,
    pub half_width: f32,
    pub beacon: V,
    pub bundles: Vec<V>,
    pub terrain: Vec<Island>,
}

impl Level {
    pub fn new(seed: u32, long: bool) -> Self {
        let mut rng = Rng(seed ^ 0x91ce_3842);
        let count = if long {
            6 + rng.pick(3)
        } else {
            3 + rng.pick(3)
        };
        let lane = if long {
            rng.range(-3.1, 3.1)
        } else {
            rng.range(-1.7, 1.7)
        };
        let span = if long {
            rng.range(1.45, 2.35)
        } else {
            rng.range(1.62, 1.95)
        };
        let half_width = if long {
            rng.range(1.19, 1.48)
        } else {
            rng.range(1.54, 1.76)
        };
        let end = CLIFF + span * count as f32;
        let beacon = V::new(lane + rng.range(-0.62, 0.62), DECK + 1.99, end + 3.65);
        let phase = rng.range(-3.14, 3.14);
        let mut bundles = Vec::with_capacity(count as usize);
        for i in 0..count {
            let angle =
                phase + (i as f32 + rng.range(-0.09, 0.09)) * std::f32::consts::TAU / count as f32;
            let r = if long {
                rng.range(3.09, 4.49)
            } else {
                rng.range(2.7, 4.1)
            };
            bundles.push(V::new(
                angle.sin() * r,
                DECK + 1.29,
                -0.42 + angle.cos() * r,
            ));
        }
        let mut level = Self {
            seed,
            lane,
            span,
            half_width,
            beacon,
            bundles,
            terrain: vec![],
        };
        level.populate(&mut rng, long);
        level
    }
    pub fn end(&self) -> f32 {
        CLIFF + self.span * self.bundles.len() as f32
    }
    pub fn joint(&self, built: usize) -> Option<V> {
        (built < self.bundles.len()).then_some(V::new(
            self.lane,
            DECK + 0.85,
            CLIFF + self.span * built as f32 - 0.16,
        ))
    }
    pub fn supported(&self, p: V, built: usize) -> bool {
        (p.x.abs() <= 6.5 && (-6.5..=CLIFF).contains(&p.z))
            || ((p.x - self.lane).abs() <= self.half_width
                && (CLIFF..=CLIFF + self.span * built as f32).contains(&p.z))
            || ((p.x - self.lane).abs() <= 4.5 && (self.end()..=self.end() + 7.).contains(&p.z))
    }
}

pub(super) struct Runner {
    pub camera: Camera,
    pub elapsed: f32,
    pub speed: V,
    pub collected: u16,
    pub built: usize,
    pub lit: bool,
    pub falls: u32,
    pub attempts: u32,
    pub misses: u32,
    pub errors: u32,
    pub cooldown: f32,
    pub falling: bool,
    pub pulse: Option<(V, f32)>,
}

impl Runner {
    pub fn new(level: &Level) -> Self {
        let mut rng = Rng(level.seed ^ 0xb53c_99f3);
        let camera = Camera {
            eye: V::new(rng.range(-0.6, 0.6), EYE, -0.42 + rng.range(-0.53, 0.53)),
            yaw: rng.range(-3.14, 3.14),
            pitch: rng.range(-0.28, 0.19),
        };
        Self {
            camera,
            elapsed: 0.,
            speed: V::default(),
            collected: 0,
            built: 0,
            lit: false,
            falls: 0,
            attempts: 0,
            misses: 0,
            errors: 0,
            cooldown: 0.,
            falling: false,
            pulse: None,
        }
    }
    pub fn has(&self, i: usize) -> bool {
        self.collected & (1 << i) != 0
    }
    pub fn in_bag(&self) -> usize {
        self.collected.count_ones() as usize - self.built
    }
    pub fn points(&self) -> u32 {
        self.collected.count_ones() + self.built as u32 + u32::from(self.lit)
    }
    pub fn targets(&self, level: &Level, mut f: impl FnMut(Kind, usize, V)) {
        for (i, &p) in level.bundles.iter().enumerate() {
            if !self.has(i) {
                f(Kind::Bundle, i, p);
            }
        }
        if let Some(p) = level.joint(self.built) {
            f(Kind::Joint, 0, p);
        }
        if !self.lit {
            f(Kind::Beacon, 0, level.beacon);
        }
    }
    fn use_tool(&mut self, level: &Level) -> Response {
        self.attempts += 1;
        self.cooldown = 0.28;
        let eye = self.camera.eye;
        let ray = self.camera.axes()[2];
        let mut best = None;
        let mut distance = f32::MAX;
        self.targets(level, |kind, i, p| {
            let d = p - eye;
            let reach = if kind == Kind::Beacon { 3.12 } else { 2.16 };
            if d.xz() <= reach && ray.dot(d) >= AIM.cos() * d.distance() && d.distance() < distance
            {
                distance = d.distance();
                best = Some((kind, i, p));
            }
        });
        let outcome = match best {
            Some((Kind::Bundle, i, _)) => {
                self.collected |= 1 << i;
                Response::Collected
            }
            Some((Kind::Joint, _, _)) if self.in_bag() > 0 => {
                self.built += 1;
                Response::Extended
            }
            Some((Kind::Beacon, _, _))
                if self.built == level.bundles.len() && eye.z >= level.end() =>
            {
                self.lit = true;
                Response::Lit
            }
            _ => {
                self.errors += 1;
                self.misses += 1;
                return Response::Miss;
            }
        };
        self.pulse = best.map(|(_, _, p)| (p, self.elapsed));
        self.speed = self.speed * 0.27;
        self.errors = 0;
        outcome
    }

    pub fn advance(&mut self, level: &Level, input: Input, dt: f32) -> Response {
        if self.lit {
            return Response::None;
        }
        let dt = dt.clamp(0., 0.068);
        self.elapsed += dt;
        self.cooldown = (self.cooldown - dt).max(0.);
        if self.falling {
            self.speed.y -= 12.4 * dt;
            self.camera.eye = self.camera.eye + self.speed * dt;
            self.camera.pitch = (self.camera.pitch - 0.69 * dt).max(-1.05);
            if self.camera.eye.y < 0.35 {
                self.camera = Camera {
                    eye: V::new(level.lane, EYE, CLIFF - 2.45),
                    yaw: 0.,
                    pitch: -0.13,
                };
                self.speed = V::default();
                self.falling = false;
                self.cooldown = 0.4;
                return Response::Returned;
            }
            return Response::None;
        }
        if input.select && self.cooldown == 0. {
            return self.use_tool(level);
        }
        self.camera.yaw = wrap(self.camera.yaw + input.turn.clamp(-3.4, 3.4) * dt);
        self.camera.pitch =
            (self.camera.pitch + input.tilt.clamp(-2.7, 2.7) * dt).clamp(-1.05, 0.83);
        let (s, c) = self.camera.yaw.sin_cos();
        let step = V::new(
            input.ahead * s + input.slide * c,
            0.,
            input.ahead * c - input.slide * s,
        );
        let target = step * (4.0 / step.xz().max(1.));
        self.speed = self.speed + (target - self.speed) * (1. - (-14. * dt).exp());
        let mut p = self.camera.eye + self.speed * dt;
        for (i, crate_pos) in level.bundles.iter().enumerate() {
            let d = p - *crate_pos;
            if !self.has(i) && d.xz() < 0.69 {
                let factor = 0.69 / d.xz().max(0.001);
                p.x = crate_pos.x + d.x * factor;
                p.z = crate_pos.z + d.z * factor;
                self.speed = self.speed * 0.46;
            }
        }
        let d = p - level.beacon;
        if d.xz() < 1.03 {
            let factor = 1.03 / d.xz().max(0.001);
            p.x = level.beacon.x + d.x * factor;
            p.z = level.beacon.z + d.z * factor;
            self.speed = self.speed * 0.25;
        }
        p.y = EYE + 0.008 * self.speed.xz() * (self.elapsed * 13.2).sin();
        self.camera.eye = p;
        if !level.supported(p, self.built) {
            self.falls += 1;
            self.errors += 1;
            self.falling = true;
            self.speed = self.speed * 0.52;
            return Response::Fall;
        }
        Response::None
    }
}
