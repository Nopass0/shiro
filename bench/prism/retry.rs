//! Dynamic one-course retry benchmark. Claimed end points must be replayed
//! by a new controller. The course id and scores below are reporter data.
#![allow(dead_code)]
#[path = "../../integrations/prism/src/body.rs"]
mod body;
#[path = "../../integrations/course/src/brain.rs"]
mod brain;
#[path = "../../integrations/prism/src/tutor.rs"]
mod control;
#[path = "../../integrations/prism/src/lesson.rs"]
mod lesson;
#[path = "../../integrations/prism/src/render.rs"]
mod render;
#[path = "../../integrations/prism/src/steer.rs"]
mod steer;
#[path = "../../integrations/prism/src/trial.rs"]
mod trial;
#[path = "../../integrations/course/src/world.rs"]
mod world;
use brain::Action;
use lesson::{Plan, Prior, ARMS, STEPS};
use std::collections::BTreeSet;
use std::io::{self, Write};
use std::time::Instant;
use steer::Policy;
use trial::{Config, Mode, Rate, Trial, TICKS};

const PRIOR: &[u8] = include_bytes!("../../models/motion/lesson.bin");
const FIXED: [usize; ARMS] = [0, 1, 2, 7, 4, 3, 6, 5];
const TRAIN_RANGES: [(u32, u32); 6] = [
    (801000, 1000),
    (2181000, 1000),
    (941281, 80),
    (1536931, 32),
    (3571771, 96),
    (4561811, 2200),
];
const MAIN: u32 = 5_076_391;
const HELD: usize = 424;
const TRANSFER: usize = 120;
const EXTRA: usize = 80;

// Dedupe by integerised obstacle geometry. Reflection about the view axis
// is also treated as the same map, regardless of texture and camera pose.
fn geometry(seed: u32) -> [i16; 6] {
    let layout = render::corridor(seed, false).map;
    let gates = layout.gates;
    let sign = if gates.iter().map(|k| k.x).find(|&k| k != 0.).unwrap_or(0.) < 0. {
        -1
    } else {
        1
    };
    [
        sign * gates[0].x as i16,
        sign * gates[1].x as i16,
        sign * gates[2].x as i16,
        gates[0].z as i16,
        gates[1].z as i16,
        gates[2].z as i16,
    ]
}
fn banned() -> BTreeSet<[i16; 6]> {
    let mut used = BTreeSet::new();
    for (base, n) in TRAIN_RANGES {
        for k in base..base + n {
            used.insert(geometry(k));
        }
    }
    used
}
fn maps() -> Vec<u32> {
    let mut used = banned();
    let list: Vec<_> = (MAIN..MAIN + 200_000)
        .filter(|&k| used.insert(geometry(k)))
        .take(HELD + TRANSFER + EXTRA)
        .collect();
    assert_eq!(list.len(), HELD + TRANSFER + EXTRA);
    list
}

struct Rand(u64);
impl Rand {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f64 {
        (f64::from(self.next()) + 0.5) / 4294967296.
    }
    fn order(&mut self) -> [usize; ARMS] {
        let mut order = std::array::from_fn(|i| i);
        for k in 1..ARMS {
            let j = self.next() as usize % (k + 1);
            order.swap(j, k);
        }
        order
    }
}
#[derive(Clone, Copy)]
struct Start {
    seed: u32,
    rolling: bool,
    x: f64,
    yaw: f32,
    mode: Rate,
    phase: u16,
}
impl Start {
    fn main(seed: u32, rolling: bool) -> Self {
        Self {
            seed,
            rolling,
            x: 0.,
            yaw: 0.,
            mode: Rate::Quarter,
            phase: 0,
        }
    }
    fn pose(self, rng: &mut Rand) -> Self {
        Self {
            x: (rng.unit() - 0.5) * 0.32,
            yaw: (rng.unit() - 0.5) as f32 * 3.0,
            ..self
        }
    }
    fn shift(self, phase: u16) -> Self {
        assert!(phase <= 2);
        Self { phase, ..self }
    }
}
#[derive(Clone, Copy, Debug)]
struct Run {
    finish: u16,
    stop: u16,
    ticks: u16,
    hits: u16,
    stale: u16,
    late: u16,
    steps: u16,
    skipped: u16,
    together: u16,
    changed: u16,
    code: u64,
    time: u64,
    peak: u64,
}
impl Run {
    fn valid(self) -> bool {
        self.finish != 0 || self.ticks == TICKS && self.stop == TICKS
    }
}
fn run(s: Start, plan: Plan, blind: u16, cancel: u16) -> (Run, lesson::Trace) {
    let mut t = Trial::new(
        Config {
            seed: s.seed,
            rolling: s.rolling,
            rate: s.mode,
        },
        Mode::Learn,
    );
    t.controller.plan = plan;
    t.controller.policy = Policy::Coast;
    t.world.x += s.x;
    t.yaw += s.yaw;
    t.body = body::Body::new(&t.world, s.rolling);
    let mut code = 0u64;
    let (mut stale, mut late, mut changed) = (0, 0, 0);
    let (mut time, mut peak) = (0, 0);
    while !t.stopped {
        let instant = Instant::now();
        // A phase shift changes the first gap only. All subsequent ticks
        // advance on the standard 20 Hz grid, with updates every four ticks.
        if t.tick == 0 && s.phase > 0 {
            assert_eq!(s.mode, Rate::Quarter);
            t.cfg.rate = if s.phase == 1 { Rate::Full } else { Rate::Half };
        }
        t.step(blind != 0 && t.tick >= blind);
        if t.tick == 1 && s.phase > 0 {
            t.cfg.rate = Rate::Quarter;
        }
        let took = instant.elapsed().as_nanos() as u64;
        time += took;
        peak = peak.max(took);
        if !t.changed || !t.walking {
            stale += 1;
            late += u16::from(t.action != Action::default());
        } else {
            changed += 1;
        }
        for q in [
            u64::from(t.action.keys),
            u64::from(t.action.pitch.to_bits()),
            u64::from(t.action.yaw.to_bits()),
            t.world.x.to_bits(),
            t.world.y.to_bits(),
            t.world.z.to_bits(),
        ] {
            code = code.rotate_left(11).wrapping_mul(6364136223846793005) ^ q;
        }
        if cancel != 0 && t.tick == cancel {
            t.cancel();
            for _ in 0..20 {
                t.step(false);
                assert!(t.stopped && t.tick == cancel && t.action == Action::default())
            }
        }
    }
    let run = Run {
        finish: t.finish,
        stop: t.stop,
        ticks: t.tick,
        hits: t.world.hits,
        stale,
        late,
        steps: t.controller.postponed,
        skipped: t.controller.skipped,
        together: t.world.joint,
        changed,
        code,
        time,
        peak,
    };
    (run, t.controller.history)
}

fn idx(plan: Plan) -> usize {
    match plan {
        Plan::Normal => 0,
        Plan::Retry(k) => k + 1,
    }
}

fn log(
    out: &mut impl Write,
    s: Start,
    scenario: &str,
    method: &str,
    n: usize,
    plan: Plan,
    r: Run,
    update: u64,
) {
    writeln!(out,"{},{},{:.7},{:.7},{},{scenario},{method},{n},{},{},{},{},{},{},{},{},{},{},{},{:016x},{},{},{update}",
        s.seed,u8::from(s.rolling),s.x,s.yaw,s.phase,idx(plan),r.finish,r.stop,r.ticks,r.hits,r.stale,r.late,
        r.steps,r.skipped,r.together,r.changed,r.code,r.time,r.peak).unwrap();
}
struct Cache {
    start: Start,
    observed: [Option<Run>; ARMS + 1],
}
impl Cache {
    fn new(start: Start) -> Self {
        Self {
            start,
            observed: [None; ARMS + 1],
        }
    }
    fn get(&mut self, plan: Plan) -> Run {
        *self.observed[idx(plan)].get_or_insert_with(|| run(self.start, plan, 0, 0).0)
    }
}

fn episode(out: &mut impl Write, p: &Prior, s: Start, seed: u64) -> Option<Plan> {
    let mut rng = Rand(seed);
    let random = rng.order();
    let (initial, trace) = run(s, Plan::Normal, 0, 0);
    log(out, s, "start", "base", 0, Plan::Normal, initial, 0);
    if initial.finish != 0 || !initial.valid() {
        return None;
    }
    let now = Instant::now();
    let Some(lesson) = p.start(&trace) else {
        return None;
    };
    let setup = now.elapsed().as_nanos() as u64;
    let frozen = lesson.frozen_order();
    let mut winner = None;
    let mut profiles = [Plan::Normal; STEPS];
    // Baselines share identical replay results when two policies make the
    // same choice on the same start. The no-change reference is executed on
    // each repeat. A separate trial from rest confirms any learned success.
    let mut cache = Cache::new(s);
    for method in ["updates", "fixed", "frozen", "random", "same"] {
        let mut state = lesson.clone();
        for i in 0..STEPS {
            let t = Instant::now();
            let plan = match method {
                "updates" => state.next().unwrap(),
                "fixed" => Plan::Retry(FIXED[i]),
                "frozen" => Plan::Retry(frozen[i]),
                "random" => Plan::Retry(random[i]),
                _ => Plan::Normal,
            };
            let mut overhead = t.elapsed().as_nanos() as u64;
            let r = if method == "same" {
                let ref_run = run(s, plan, 0, 0).0;
                assert_eq!(ref_run.code, initial.code);
                ref_run
            } else {
                cache.get(plan)
            };
            if method == "updates" {
                profiles[i] = plan;
                if i == 0 {
                    overhead += setup;
                }
                let now = Instant::now();
                if r.valid() {
                    assert!(state.observe(plan, r.finish != 0));
                }
                overhead += now.elapsed().as_nanos() as u64;
            }
            log(out, s, "retry", method, i + 1, plan, r, overhead);
            if !r.valid() {
                break;
            }
            if r.finish != 0 {
                if method == "updates" {
                    let w = state.winner().unwrap();
                    assert_eq!(w, plan);
                    let r2 = run(s, w, 0, 0).0;
                    log(out, s, "check", "repeat", 1, w, r2, 0);
                    assert_eq!((r.code, r.finish), (r2.code, r2.finish));
                    winner = Some(w);
                }
                break;
            }
        }
    }
    // Freeze one policy after observing the initial race + at most three
    // corrective trials. Repeat it at matched poses and matched new phases.
    // Include failures to learn, for which the only retained policy is Normal.
    let selected = winner.unwrap_or_default();
    for scenario in ["pose", "phase", "both"] {
        let shift = (rng.next() % 2 + 1) as u16;
        for i in 0..STEPS {
            let mut start = s;
            if scenario != "phase" {
                start = start.pose(&mut rng);
            }
            if scenario != "pose" {
                start = start.shift(if i == 0 {
                    shift
                } else if i == 1 {
                    3 - shift
                } else {
                    shift
                });
            }
            let mut c = Cache::new(start);
            for (method, plan) in [
                ("normal", Plan::Normal),
                ("first", profiles[0]),
                ("retained", selected),
            ] {
                log(out, start, scenario, method, i + 1, plan, c.get(plan), 0);
            }
        }
    }
    winner
}

fn main() -> io::Result<()> {
    let mode = std::env::args().nth(1).expect("dev, held or maps");
    let mut out = io::BufWriter::new(io::stdout().lock());
    let dev = mode == "dev";
    let ids = if dev {
        (941281..941361).collect::<Vec<_>>()
    } else {
        maps()
    };
    if mode == "maps" {
        for k in ids {
            write!(out, "{k}")?;
            for q in geometry(k) {
                write!(out, ",{q}")?;
            }
            writeln!(out)?;
        }
        return out.flush();
    }
    assert!(dev || mode == "held");
    let p = Prior::decode(PRIOR).unwrap();
    let mut learned = Vec::new();
    writeln!(out,"seed,rolling,x,yaw,phase,scenario,method,attempt,arm,finish,stop,ticks,hits,stale,late,jump_removed,side_removed,joint,changed,code,elapsed_ns,peak_ns,update_ns")?;
    let mut rng = Rand(0xdd_3d_a9_4f);
    for &seed in ids.iter().take(HELD) {
        let rolling = rng.next() & 1 == 0;
        for flag in [rolling, !rolling] {
            let s = Start::main(seed, flag);
            if let Some(k) = episode(&mut out, &p, s, u64::from(rng.next())) {
                learned.push(k);
            }
            out.flush()?;
        }
    }
    if dev {
        return Ok(());
    }
    for (i, &seed) in ids[HELD..HELD + TRANSFER].iter().enumerate() {
        let start = Start::main(seed, rng.next() & 1 == 0).pose(&mut rng);
        // Transfer once, in learning order, to a new layout with no feedback.
        let plan = learned.get(i).copied().unwrap_or_default();
        for (name, act) in [("normal", Plan::Normal), ("foreign", plan)] {
            log(
                &mut out,
                start,
                "transfer",
                name,
                1,
                act,
                run(start, act, 0, 0).0,
                0,
            );
        }
        out.flush()?;
    }
    for (i, &seed) in ids[HELD + TRANSFER..].iter().enumerate() {
        let start = Start::main(seed, rng.next() & 1 == 0).pose(&mut rng);
        let plan = Plan::Retry(i % ARMS);
        for (name, mode, blind, cancel) in [
            ("20", Rate::Full, 0, 0),
            ("10", Rate::Half, 0, 0),
            ("mixed", Rate::Mixed, 0, 0),
            ("fault", Rate::Fault, 0, 0),
            ("cut", Rate::Quarter, 48, 0),
            ("esc", Rate::Quarter, 0, 49),
        ] {
            let s = Start { mode, ..start };
            for (driver, k) in [("normal", Plan::Normal), ("forced", plan)] {
                log(
                    &mut out,
                    s,
                    name,
                    driver,
                    1,
                    k,
                    run(s, k, blind, cancel).0,
                    0,
                );
            }
        }
        out.flush()?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_excludes_train_and_reflection() {
        let mut used = banned();
        let mut count = 0;
        for seed in maps() {
            let arr = geometry(seed);
            assert!(used.insert(arr));
            assert!(arr[..3].iter().find(|&&x| x != 0).is_none_or(|&x| x > 0));
            count += 1;
        }
        assert_eq!(count, 624);
    }
    #[test]
    fn invalid_prior_or_truncated_step_is_not_a_lesson() {
        assert!(Prior::decode(&PRIOR[1..]).is_none());
        let mut corrupt = PRIOR.to_vec();
        corrupt[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Prior::decode(&corrupt).is_none());
        let mut corrupt = PRIOR.to_vec();
        let n = corrupt.len();
        corrupt[n - 4..].copy_from_slice(&0f32.to_le_bytes());
        assert!(Prior::decode(&corrupt).is_none());
        let p = Prior::decode(PRIOR).unwrap();
        let mut h = lesson::Trace::default();
        assert!(p.start(&h).is_none());
        let image = vec![255; world::FRAME];
        let a = Action::default();
        for t in (1..160).step_by(4) {
            h.add(&image, t, a, a);
            if t < 157 {
                assert!(p.start(&h).is_none());
            }
        }
        h.add(&image, 157, a, a); // duplicate invalidates a previously complete trace
        assert!(p.start(&h).is_none());
    }
    #[test]
    fn updates_use_the_observed_option_once_only() {
        let (r, h) = run(Start::main(941281, false), Plan::Normal, 0, 0);
        assert_eq!((r.finish, r.stop), (0, 160));
        let p = Prior::decode(PRIOR).unwrap();
        let mut a = p.start(&h).unwrap();
        let first = a.next().unwrap();
        assert_eq!(idx(first), 1);
        assert!(!a.observe(Plan::Retry(ARMS), true));
        assert!(!a.observe(Plan::Normal, true));
        assert_eq!(a.attempts(), 0);
        let mut b = a.clone();
        assert!(b.observe(first, true));
        assert_eq!(b.winner(), Some(first));
        assert_eq!(b.next(), None);
        assert!(!b.observe(first, true));
        assert!(a.observe(first, false));
        assert!(!a.observe(first, true));
        for _ in 1..STEPS {
            let k = a.next().unwrap();
            assert_ne!(k, first);
            assert!(a.observe(k, false));
        }
        assert_eq!(a.attempts(), STEPS);
        assert_eq!(a.winner(), None);
        assert_eq!(a.next(), None);
        assert_eq!(p.start(&h).unwrap().next(), Some(first));
    }
    #[test]
    fn inert_at_high_rates_and_fails_closed_on_disconnection() {
        let s = Start::main(941281, false);
        for mode in [Rate::Full, Rate::Half, Rate::Mixed] {
            let s = Start { mode, ..s };
            let before = run(s, Plan::Normal, 0, 0).0;
            let after = run(s, Plan::Retry(0), 0, 0).0;
            assert_eq!(before.code, after.code);
            assert_eq!((after.steps, after.skipped, after.late), (0, 0, 0));
        }
        for (blind, cancel, stop) in [(48, 0, 49), (0, 49, 49)] {
            let (r, h) = run(s, Plan::Retry(0), blind, cancel);
            assert_eq!((r.stop, r.late), (stop, 0));
            assert!(!r.valid() && !h.complete());
        }
        let (r, h) = run(
            Start {
                mode: Rate::Fault,
                ..s
            },
            Plan::Retry(0),
            0,
            0,
        );
        assert_eq!((r.stop, r.ticks, r.late), (60, 76, 0));
        assert!(!r.valid() && !h.complete());
    }
}
