//! Offline only. Labels come from projected objects, never from the game API.
use super::super::{
    render::{Frame, View, F, H, W},
    scene::{Rng, V},
    vision::{horizon_features, Region, Sensor},
};
use super::{
    draw,
    world::{Level, Runner, CLIFF, EYE},
    Kind,
};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
};

fn look(r: &mut Runner, point: V, dx: f32, dy: f32) {
    let (yaw, pitch) = r.camera.face(point);
    r.camera.yaw += yaw + dx;
    r.camera.pitch = (r.camera.pitch + pitch + dy).clamp(-1.05, 0.83);
}

fn pose(level: &Level, rng: &mut Rng, i: usize) -> Runner {
    let mut r = Runner::new(level);
    let kind = match i % 3 {
        0 => Kind::Bundle,
        1 => Kind::Joint,
        _ => Kind::Beacon,
    };
    let n = level.bundles.len();
    let point = match kind {
        Kind::Bundle => {
            let id = rng.pick(n as u32) as usize;
            r.collected = rng.bits() as u16 & ((1 << n) - 1) & !(1 << id);
            level.bundles[id]
        }
        Kind::Joint => {
            r.collected = (1 << n) - 1;
            if rng.pick(3) == 0 {
                r.collected = 0;
            } else {
                r.built = rng.pick(n as u32) as usize;
            }
            level.joint(r.built).unwrap()
        }
        Kind::Beacon => {
            r.collected = (1 << n) - 1;
            r.built = n;
            level.beacon
        }
    };
    r.elapsed = rng.range(0., 80.);
    let mode = (i / 3) % 16;
    let (near, far, dx, dy) = match mode {
        0..=2 => (1.08, 2.04, 0.071, 0.072),
        3..=5 => (1.32, 3.15, 0.187, 0.154),
        6..=9 => (1.86, 5.01, 0.39, 0.24),
        10..=12 => (2.01, 10.7, 0.55, 0.39),
        13 => (0.75, 1.65, 0.27, 0.32),
        14 => (2.5, 12., 0.069, 0.079),
        _ => (1.6, 5., 3.14, 0.95),
    };
    let shift = if kind == Kind::Beacon { 0.83 } else { 0. };
    for _ in 0..44 {
        let radius = rng.range(near + shift, far + shift);
        let side = if kind == Kind::Bundle {
            3.14
        } else if kind == Kind::Joint && r.built == 0 {
            1.45
        } else {
            0.63
        };
        let a = rng.range(-side, side);
        let eye = V::new(
            point.x + radius * a.sin(),
            EYE + rng.range(-0.03, 0.03),
            point.z - radius * a.cos(),
        );
        if level.supported(eye, r.built)
            && level
                .bundles
                .iter()
                .enumerate()
                .all(|(k, &p)| r.has(k) || (p - eye).xz() > 0.71)
        {
            r.camera.eye = eye;
            break;
        }
    }
    look(&mut r, point, rng.range(-dx, dx), rng.range(-dy, dy));
    r
}

fn label(level: &Level, r: &Runner, box_: Region) -> [f32; 6] {
    let (x, y) = box_.center();
    let view = View::new(r.camera);
    let mut best = f32::MAX;
    let mut target = [0.; 6];
    r.targets(level, |kind, _, point| {
        let Some(p) = view.project(point) else {
            return;
        };
        if p.x < 0. || p.y < 0. || p.x >= W as f32 || p.y >= H as f32 {
            return;
        }
        let lamp = kind == Kind::Beacon;
        let size = F * p.z * (if lamp { 1.1 } else { 0.47 });
        let dx = (x - p.x).abs() / (size + 2.);
        let dy = (y - p.y).abs() / (size + 2.);
        let w = box_.width() as f32 / size;
        let h = box_.height() as f32 / size;
        if dx > 0.44
            || dy > 0.42
            || !(0.27..2.24).contains(&w)
            || !(0.25..2.05).contains(&h)
            || dx + dy >= best
        {
            return;
        }
        let (yaw, pitch) = r.camera.face(point);
        let radius = (point - r.camera.eye).xz();
        let close = if lamp { 2.43 } else { 1.51 };
        let use_now = radius <= close + 0.27 && yaw.hypot(pitch) < 0.081;
        let speed =
            ((radius - close + 0.14) / 1.28).clamp(0., 1.) * (1. - 1.56 * yaw.abs()).max(0.);
        target = [
            kind as u8 as f32,
            yaw,
            pitch,
            (radius / 2.4).ln(),
            speed,
            f32::from(use_now),
        ];
        best = dx + dy;
    });
    target
}

#[test]
#[ignore = "generate 384x216 views and labels into a new temporary directory"]
fn bridge_views() {
    let dir = PathBuf::from(std::env::var_os("BRIDGE_EXAMPLES").unwrap());
    std::fs::create_dir(&dir).unwrap();
    let count = std::env::var("BRIDGE_LEVELS")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(360);
    assert!((1..=500).contains(&count));
    let mut out = BufWriter::new(std::fs::File::create_new(dir.join("objects.f32")).unwrap());
    let mut horizon = BufWriter::new(std::fs::File::create_new(dir.join("horizon.f32")).unwrap());
    let mut rng = Rng(0x073c_83d1);
    let mut frame = Frame::new();
    let mut sensor = Sensor::default();
    let mut types = [0; 4];
    let mut ready = 0;
    let mut seeds = BufWriter::new(std::fs::File::create_new(dir.join("seeds.txt")).unwrap());
    for n in 0..count {
        let level = Level::new(rng.bits(), false);
        writeln!(seeds, "{}", level.seed).unwrap();
        for i in 0..48 {
            let r = pose(&level, &mut rng, i);
            draw::render(&mut frame, &level, &r);
            for v in horizon_features(&frame.rgb)
                .into_iter()
                .chain([r.camera.pitch, n as f32])
            {
                horizon.write_all(&v.to_le_bytes()).unwrap();
            }
            let mut boxes = sensor.scan(&frame.rgb).to_vec();
            let mut distractors = 0;
            while !boxes.is_empty() {
                let b = boxes.swap_remove(rng.pick(boxes.len() as u32) as usize);
                let target = label(&level, &r, b);
                if target[0] == 0. {
                    if distractors >= 2 {
                        continue;
                    }
                    distractors += 1;
                }
                types[target[0] as usize] += 1;
                ready += target[5] as u32;
                for v in b
                    .features(&frame.rgb)
                    .into_iter()
                    .chain(target)
                    .chain([(n * 48 + i) as f32, n as f32])
                {
                    out.write_all(&v.to_le_bytes()).unwrap();
                }
            }
        }
        if (n + 1) % 40 == 0 || n + 1 == count {
            eprintln!("{} levels, N={types:?}, ready={ready}", n + 1);
        }
    }
    seeds.flush().unwrap();
    out.flush().unwrap();
    horizon.flush().unwrap();
}

#[test]
#[ignore = "write purely rendered views of the bridge for visual inspection"]
fn bridge_gallery() {
    let path = PathBuf::from(std::env::var_os("BRIDGE_GALLERY").unwrap());
    std::fs::create_dir(&path).unwrap();
    let mut frame = Frame::new();
    let mut sensor = Sensor::default();
    for i in 0..8 {
        let level = Level::new(if i <= 5 { 5891 } else { 915717 }, i >= 6);
        let mut r = Runner::new(&level);
        if i == 1 {
            r.camera.eye = V::new(-1., EYE, -3.8);
            look(&mut r, level.joint(0).unwrap(), 0., 0.12);
        }
        if i == 2 || i == 3 {
            r.collected = (1 << level.bundles.len()) - 1;
            r.built = if i == 2 { 0 } else { level.bundles.len() - 1 };
            r.camera.eye = V::new(
                level.lane + 0.31,
                EYE,
                CLIFF + level.span * r.built as f32 - if i == 2 { 1.81 } else { 4.4 },
            );
            let joint = level.joint(r.built).unwrap();
            look(&mut r, joint, 0., 0.15);
        }
        if i == 4 || i == 5 || i == 7 {
            r.collected = (1 << level.bundles.len()) - 1;
            r.built = level.bundles.len();
            r.camera.eye = V::new(
                level.lane,
                EYE,
                if i == 5 {
                    level.end() + 1.1
                } else {
                    CLIFF - 0.81
                },
            );
            look(&mut r, level.beacon, 0., -0.118);
        }
        draw::render(&mut frame, &level, &r);
        let mut list = vec![];
        for &b in sensor.scan(&frame.rgb) {
            let t = label(&level, &r, b);
            if t[0] != 0. {
                list.push((b.center(), b.width(), b.height(), t));
            }
        }
        eprintln!("{} scene {:?}", i, list);
        image::save_buffer(
            path.join(format!("view{i}.png")),
            &frame.rgb,
            W as u32,
            H as u32,
            image::ColorType::Rgb8,
        )
        .unwrap();
    }
}
