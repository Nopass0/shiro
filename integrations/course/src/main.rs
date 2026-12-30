#![cfg_attr(
    all(windows, not(test), not(feature = "reel")),
    windows_subsystem = "windows"
)]
//! Shiro Gates. Local-only virtual movement. No access to other applications.
mod brain;
mod deadline;
mod recovery;
#[cfg(test)]
mod tests;
mod trial;
#[cfg(windows)]
mod ui;
mod world;

fn main() {
    #[cfg(windows)]
    if let Err(e) = ui::run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
    #[cfg(not(windows))]
    eprintln!("Ши́ро · Ворота поддерживает Windows 10 и 11 x64.");
}
