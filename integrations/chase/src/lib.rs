//! CPU-only core shared by the console trainer and the Windows client.
//! Neither the standalone window nor its input hooks are linked here.
mod calibrate;
mod draw;
#[path = "policy.rs"]
pub mod driver;
#[path = "tempo.rs"]
pub mod policy;
pub mod relay;
pub mod scene;
pub mod sight;
pub mod trial;

pub fn weights() -> (sight::Sight, policy::Motor) {
    (
        sight::Sight::decode(
            include_bytes!("../../../models/motion/chase_watch.bin"),
            b"CSE1",
        ),
        policy::Motor::decode(
            include_bytes!("../../../models/motion/chase_motor.bin"),
            b"CSM1",
        ),
    )
}
