#![cfg_attr(
    all(windows, not(test), not(feature = "reel")),
    windows_subsystem = "windows"
)]
//! Ши́ро and the moving beacons. All motion stays inside this simulation.
#![allow(dead_code)]
mod calibrate;
mod draw;
#[cfg(feature = "tempo")]
#[path = "policy.rs"]
mod driver;
#[cfg(not(feature = "tempo"))]
mod policy;
#[cfg(feature = "tempo")]
#[path = "tempo.rs"]
mod policy;
mod scene;
mod sight;
#[cfg(test)]
mod tests;
mod trial;
#[cfg(windows)]
mod ui;
fn main() {
    #[cfg(windows)]
    if let Err(e) = ui::run() {
        eprintln!("{e}");
        std::process::exit(2);
    }

    #[cfg(not(windows))]
    eprintln!("Ши́ро · Маяки поддерживает Windows 10 и 11 x64.");
}
