#![cfg_attr(
    all(windows, not(test), not(feature = "reel")),
    windows_subsystem = "windows"
)]
//! Ши́ро and the moving beacons. All motion stays inside this simulation.
#![allow(dead_code)]
mod calibrate;
mod draw;
mod policy;
mod scene;
mod sight;
#[cfg(test)]
mod tests;
mod trial;
fn main() {
    #[cfg(not(windows))]
    eprintln!("Ши́ро · Маяки поддерживает Windows 10 и 11 x64.");
}
