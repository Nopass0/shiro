#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]
//! Prism is a self-contained two-lane RGB experiment. No connection to a game.
mod body;
#[path = "../../course/src/brain.rs"]
#[allow(dead_code)]
mod brain;
#[cfg(not(prism_coast))]
mod control;
#[cfg(prism_coast)]
#[path = "coast.rs"]
mod control;
#[cfg(prism_coast)]
mod examples;
mod render;
#[cfg(prism_coast)]
#[allow(dead_code)]
mod steer;
#[cfg(test)]
mod tests;
mod trial;
#[cfg(windows)]
mod ui;
#[path = "../../course/src/world.rs"]
#[allow(dead_code)]
mod world;
fn main() {
    #[cfg(windows)]
    if let Err(err) = ui::run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
