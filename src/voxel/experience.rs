//! Offline training generator. The simulator labels its own rendered views.
//! World coordinates never enter the inference module.
use super::render::{Frame, View, F, H, W};
use super::scene::{Rng, Run, World, ALT, LAMPS, V};
use super::vision::{Region, Sensor, INPUT};
use std::f32::consts::TAU;
use std::io::{BufWriter, Write};
use std::time::Instant;

fn place(world: &World, run: &mut Run, rng: &mut Rng, kind: usize) {
    run.points = rng.pick(LAMPS as u32) as usize;
    run.time = rng.range(0., 44.);
    let light = run.lamp(world, run.points);
    let radius = match kind {
        0..=4 => rng.range(2.15, 5.95),
        5..=7 => rng.range(5.5, 15.),
        _ => rng.range(13., 36.),
    };
    let mut eye = V::new(0., ALT, 0.);
    for _ in 0..36 {
        let a = rng.range(-TAU / 2., TAU / 2.);
        let candidate = V::new(
            light.x + a.sin() * radius,
            ALT + rng.range(-0.05, 0.05),
            light.z + a.cos() * radius,
        );
        if candidate.xz() < 26.8 && world.lights.iter().all(|v| (candidate - *v).xz() > 1.85) {
            eye = candidate;
            break;
        }
    }
    let (dx, dy) = match kind {
        0 | 1 => (0.053, 0.054),
        2 | 3 => (0.147, 0.15),
        5 | 8 => (0.03, 0.03),
        11 => (TAU / 2., 0.38),
        _ => (0.73, 0.43),
    };
    let v = light - eye;
    run.camera.eye = eye;
    run.camera.yaw = v.x.atan2(v.z) + rng.range(-dx, dx);
    run.camera.pitch = (v.y.atan2(v.xz()) + rng.range(-dy, dy)).clamp(-0.76, 0.76);
}

fn matching(region: Region, point: V) -> bool {
    let (x, y) = region.center();
    let unit = point.z * F;
    let w = region.width() as f32;
    let h = region.height() as f32;
    (x - point.x).abs() < 0.55 * unit + 1.
        && (y - point.y).abs() < 0.36 * unit + 1.
        && w > unit * 0.32
        && w < unit * 2.1
        && h > unit * 0.58
        && h < unit * 1.95
}

#[test]
#[ignore = "writes RGB experience examples to a new temporary file"]
fn voxel_experience() {
    let Some(path) = std::env::var_os("SHIRO_VOXEL_EXAMPLES") else {
        return;
    };
    let count: usize = std::env::var("SHIRO_VOXEL_WORLDS")
        .unwrap_or_else(|_| "360".into())
        .parse()
        .unwrap();
    assert!((1..=600).contains(&count));
    let mut out = BufWriter::new(std::fs::File::create_new(path).unwrap());
    let mut rng = Rng(8_452_318);
    let mut frame = Frame::new();
    let mut sensor = Sensor::default();
    let mut frames = 0;
    let mut positives = 0;
    let mut negatives = 0;
    let mut ready = 0;
    let mut visible = 0;
    let start = Instant::now();
    for i in 0..count {
        let world = World::new(rng.bits());
        let mut run = Run::new(&world);
        for pose in 0..36 {
            place(&world, &mut run, &mut rng, pose % 12);
            frame.render(&world, &run);
            let aim = run.lamp(&world, run.points);
            let view = View::new(run.camera);
            let point = view.project(aim);
            let distance = (aim - run.camera.eye).distance();
            let (yaw, pitch) = run.camera.face(aim);
            let forward =
                ((distance - 3.05) / 3.4).clamp(0., 1.) * (1. - yaw.abs() * 1.2).clamp(0.18, 1.);
            let select = run.can_select(&world) && distance <= 4.22 && yaw.hypot(pitch) < 0.075;
            let mut distractors = Vec::new();
            let mut matched = None;
            if point.is_some_and(|p| p.x > 0. && p.x < W as f32 && p.y > 0. && p.y < H as f32) {
                visible += 1;
            }
            for &region in sensor.scan(&frame.rgb) {
                if point.is_some_and(|p| matching(region, p)) {
                    if matched.is_none() {
                        matched = Some(region);
                    }
                } else {
                    distractors.push(region);
                }
            }
            for _ in 0..3.min(distractors.len()) {
                let n = rng.pick(distractors.len() as u32) as usize;
                let region = distractors.swap_remove(n);
                write_example(
                    &mut out,
                    region,
                    &frame,
                    [0., 0., 0., 0., 0., 0., frames as f32, i as f32],
                );
                negatives += 1;
            }
            if let Some(region) = matched {
                write_example(
                    &mut out,
                    region,
                    &frame,
                    [
                        1.,
                        yaw,
                        pitch,
                        forward,
                        f32::from(select),
                        distance,
                        frames as f32,
                        i as f32,
                    ],
                );
                positives += 1;
                ready += usize::from(select);
            }
            frames += 1;
        }
        if (i + 1) % 40 == 0 || i + 1 == count {
            out.flush().unwrap();
            eprintln!("worlds={} frames={frames} visible={visible} positives={positives} ready={ready} negatives={negatives} elapsed={:.1}",i+1,start.elapsed().as_secs_f64());
        }
    }
}

fn write_example(out: &mut impl Write, region: Region, frame: &Frame, labels: [f32; 8]) {
    let feat = region.features(&frame.rgb);
    let mut row = [0u8; (INPUT + 8) * 4];
    for (value, ptr) in feat
        .iter()
        .chain(labels.iter())
        .zip(row.chunks_exact_mut(4))
    {
        ptr.copy_from_slice(&value.to_le_bytes());
    }
    out.write_all(&row).unwrap();
}

#[test]
#[ignore = "writes RGB horizon training examples to a new temporary file"]
fn voxel_horizon_experience() {
    let Some(path) = std::env::var_os("SHIRO_VOXEL_HORIZON") else {
        return;
    };
    let mut out = BufWriter::new(std::fs::File::create_new(path).unwrap());
    let mut rng = Rng(83_185_277);
    let mut frame = Frame::new();
    for i in 0..360 {
        let world = World::new(rng.bits());
        let mut run = Run::new(&world);
        for pose in 0..36 {
            place(&world, &mut run, &mut rng, pose % 12);
            if pose % 4 == 0 {
                run.camera.eye = V::new(0., ALT, -2.);
            }
            run.camera.yaw = rng.range(-TAU / 2., TAU / 2.);
            run.camera.pitch = rng.range(-0.82, 0.82).clamp(-0.77, 0.77);
            frame.render(&world, &run);
            let features = super::vision::horizon_features(&frame.rgb);
            for value in features.into_iter().chain([run.camera.pitch, i as f32]) {
                out.write_all(&value.to_le_bytes()).unwrap();
            }
        }
    }
    out.flush().unwrap();
}
