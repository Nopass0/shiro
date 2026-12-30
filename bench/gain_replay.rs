//! Offline camera calibration only. The trajectory is fixed by the recording.
#![allow(dead_code)]
#[path = "../src/voxel/motion.rs"]
mod motion;
#[path = "../src/voxel/optical.rs"]
mod optical;
#[path = "../src/voxel/render.rs"]
mod render;
#[path = "../src/voxel/scene.rs"]
mod scene;
use motion::Decision;
use optical::Sensor;
use std::io::{self, Read, Write};

fn mouse(yaw: f32) -> Decision {
    Decision {
        yaw,
        ..Decision::default()
    }
}

/// Record *past* mouse input. Reconstruct the net turn in the estimator via
/// the public API, without changing any decision or camera pixel. Large inputs
/// are divided into bounded increments. No additional images are interposed.
fn recorded(sensor: &mut Sensor, yaw: f32) {
    assert!(yaw.is_finite() && yaw.abs() <= 720.);
    if yaw.abs() < 1e-6 {
        return;
    }
    let amp = sensor.clone().apply(mouse(1.)).yaw;
    let n = (yaw.abs() / 12.).ceil() as u32;
    let request = mouse(yaw / (amp * n as f32));
    let mut sum = 0.;
    for _ in 0..n {
        sum += sensor.apply(request).yaw;
    }
    assert!((sum - yaw).abs() < 0.001);
}

fn main() -> io::Result<()> {
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 2, "gain_replay LOGGED_YAWS_F32LE");
    let actions = std::fs::read(&a[1])?;
    assert_eq!(actions.len() % 16, 0);
    let mut pixels = vec![0u8; 3 * render::W * render::H];
    let mut input = io::stdin().lock();
    let mut log = io::BufWriter::new(io::stdout().lock());
    let mut sensors = vec![Sensor::new(); 12];
    writeln!(log, "tick,period,column,scale")?;
    for (tick, raw) in actions.chunks_exact(16).enumerate() {
        input.read_exact(&mut pixels)?;
        for (j, &period) in [1, 2, 4].iter().enumerate() {
            for (i, part) in raw.chunks_exact(4).enumerate() {
                let yaw = f32::from_le_bytes(part.try_into().unwrap());
                let sensor = &mut sensors[j * 4 + i];
                if tick % period == 0 {
                    let _ = sensor.observe(&pixels);
                }
                writeln!(log, "{tick},{period},{i},{:.6}", sensor.scale())?;
                recorded(sensor, yaw);
            }
        }
    }
    let mut end = [0; 1];
    assert_eq!(input.read(&mut end)?, 0);
    log.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_larger_than_one_command_preserves_net_yaw() {
        let frames = |shift: i32| {
            let mut rgb = vec![0; 3 * render::W * render::H];
            for row in rgb.chunks_mut(3 * render::W) {
                for i in [99, 175, 190, 300, 360] {
                    let idx = (i + shift) as usize * 3;
                    row[idx] = 255;
                }
            }
            rgb
        };
        let mut sensor = Sensor::new();
        assert!(sensor.observe(&frames(0)).is_none());
        recorded(&mut sensor, 135.);
        recorded(&mut sensor, -106.5);
        let (_, _, turn) = sensor.observe(&frames(-30)).unwrap();
        assert!((turn - 28.5).abs() < 0.001);
    }
}
