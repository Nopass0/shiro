use super::{
    motion::Decision,
    scene::Rng,
    slalom::brain::{Driver, Head},
    teacher, Frame, State, Track, GATES,
};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

#[derive(Default, Clone, Copy)]
struct Learn {
    previous: f32,
    x: f32,
    xx: f32,
    xy: f32,
    pairs: u32,
}

impl Learn {
    fn update(&mut self, value: f32, scale: f32, prior: f32, adapt: bool) -> f32 {
        let motion = self.x;
        let change = self.previous - value;
        self.previous = value;
        // Robust one-dimensional least squares with a small prior. Reject
        // changes of target, sudden image cuts and frames with no excitation.
        if adapt && motion.abs() > scale * 0.18 && (change - prior * motion).abs() < scale * 0.32 {
            self.xx = self.xx * 0.972 + motion * motion;
            self.xy = self.xy * 0.972 + motion * change;
            self.pairs += 1;
        }
        let ridge = 1.8 * scale * scale;
        ((ridge * prior + self.xy) / (ridge + self.xx)).clamp(0.1, 0.58)
    }
}

// Comparison with simple proportional and least-squares corrections.
#[derive(Default)]
struct Compensator {
    yaw: Learn,
    pitch: Learn,
    gains: [f32; 2],
}
impl Compensator {
    fn adjust(
        &mut self,
        mut action: Decision,
        backlog: &[Decision],
        gain: f32,
        adapt: bool,
    ) -> Decision {
        if gain > 0. {
            let k = self.yaw.update(action.yaw, 7., gain, adapt);
            let q = self.pitch.update(action.pitch, 4., gain, adapt);
            self.gains = [k, q];
            for command in backlog.iter() {
                action.yaw -= k * command.yaw;
                action.pitch -= q * command.pitch;
            }
            action.yaw = action.yaw.clamp(-14., 14.);
            action.pitch = action.pitch.clamp(-9., 9.);
        }
        self.yaw.x = backlog[0].yaw;
        self.pitch.x = backlog[0].pitch;
        action
    }
}

fn read_net(file: &str) -> Option<Head> {
    if matches!(file, "base" | "teacher" | "planned" | "no_turn") {
        None
    } else {
        Some(Head::read(&std::fs::read(file).unwrap()).expect("Invalid adapter"))
    }
}

pub fn eval(args: &[String]) {
    let file = args[2].as_str();
    let first = args[3].parse::<u32>().unwrap();
    let count = args[4].parse::<u32>().unwrap();
    let pattern = args[5].as_str();
    let variant = args[6].as_str();
    let mode = match variant {
        "gust-double-record" | "gust-double-dump" => "gust-double",
        "gust-delay-record" | "gust-delay-dump" => "gust-delay",
        _ => variant,
    };
    assert!(
        count > 0
            && matches!(
                mode,
                "mixed"
                    | "easy"
                    | "hard"
                    | "blind"
                    | "flip"
                    | "record"
                    | "flip-record"
                    | "dump"
                    | "drop"
                    | "delay"
                    | "gust"
                    | "gust-record"
                    | "gust-flip"
                    | "gust-dump"
                    | "gust-delay"
                    | "gust-drop"
                    | "gust-double"
            ),
        "unknown experiment or empty batch"
    );
    let mut driver = Driver::default();
    driver.threshold = args
        .get(7)
        .map(|s| s.parse::<f32>().unwrap())
        .unwrap_or(0.58);
    let gain = args.get(8).map(|s| s.parse::<f32>().unwrap()).unwrap_or(0.);
    let adapt = args.get(9).is_some_and(|s| s == "adapt");
    assert!((0.0..=0.58).contains(&gain));
    let net = read_net(file);
    let mut actions = BufWriter::new(File::create(format!("{pattern}.csv")).unwrap());
    let mut log = BufWriter::new(File::create(format!("{pattern}.episodes.csv")).unwrap());
    writeln!(
        log,
        "index,seed,goal,hard,ticks,gates,bars,faults,extra,jumps,knocks,status,scale"
    )
    .unwrap();
    writeln!(actions,"index,tick,done,mask,yaw,pitch,proto,yaw0,pitch0,steer,clear,obstacle,x,z,height,angle,distance,render_ns,decide_ns,total_ns,knocks,gusts,ky,kp,pairs_y,pairs_p").unwrap();
    let mut record = if variant.ends_with("record") {
        Some(BufWriter::new(
            File::create(format!("{pattern}.rgb")).unwrap(),
        ))
    } else {
        None
    };
    let mut debug = if variant.ends_with("dump") {
        Some(BufWriter::new(
            File::create(format!("{pattern}.float")).unwrap(),
        ))
    } else {
        None
    };
    let mut frame = Frame::new();
    let (mut gates, mut ok, mut hits, mut ticks) = (0, 0, 0, 0u64);
    for n in 0..count {
        let seed = first + n / 2;
        let goal = (n % 2) as usize;
        let hard = match mode {
            "easy" => false,
            "hard" | "flip" | "blind" | "flip-record" | "record" | "gust" | "gust-record"
            | "gust-delay" | "gust-flip" | "gust-dump" | "gust-drop" | "gust-double" => true,
            _ => n % 4 >= 2,
        };
        let mut t = Track::new(seed, goal, hard);
        t.late = mode.starts_with("gust");
        let mut drop_rng = Rng(seed ^ 0x521b1187);
        let mut queued = Decision::default();
        let mut comp = Compensator::default();
        let mut delayed = super::slalom::lag::Pending::default();
        let delay = if mode == "gust-double" {
            2
        } else if mode == "delay" || mode == "gust-delay" {
            1
        } else {
            0
        };
        driver.reset();
        while t.state == State::Running {
            let token = match mode {
                "blind" => 0,
                "flip" | "flip-record" | "gust-flip" => 1 - goal,
                _ => goal,
            };
            let timer = Instant::now();
            t.paint(&mut frame);
            let rendered = timer.elapsed().as_nanos();
            let policy = Instant::now();
            let mut a = match file {
                "teacher" => teacher::decision(teacher::target(&t)),
                "planned" => teacher::decision(teacher::queued(&t, delayed.planned(delay))),
                "no_turn" => Decision {
                    mask: 33,
                    ..Decision::default()
                },
                _ => driver.planned(net.as_ref(), &frame.rgb, token, delayed.planned(delay)),
            };
            if delay != 0 {
                a = comp.adjust(a, delayed.planned(delay), gain, adapt);
                a = delayed.push(a, delay);
                driver.sensor.acted(a);
            }
            if (mode == "drop" || mode == "gust-drop") && t.ticks > 1 && drop_rng.pick(10) == 0 {
                a = queued;
                driver.sensor.acted(a);
            }
            if mode == "drop" || mode == "gust-drop" {
                queued = a;
            }
            let inference = policy.elapsed().as_nanos();
            let index = t.done;
            let d = t.route[index].z - t.cam.eye.z;
            let x = t.cam.eye.x;
            let z = t.cam.eye.z;
            let height = t.cam.eye.y - super::slalom::track::EYE;
            let az = t.cam.yaw;
            t.step(a);
            let total = timer.elapsed().as_nanos();
            let base = driver.sensor.base;
            writeln!(actions,"{n},{},{index},{},{:.6},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{x:.5},{z:.5},{height:.5},{az:.5},{d:.4},{rendered},{inference},{total},{},{},{:.6},{:.6},{},{}",
                t.ticks-1,a.mask,a.yaw,a.pitch,base.mask,base.yaw,base.pitch,driver.out[6],driver.out[3],driver.out[8],t.knocks,t.gusts,comp.gains[0],comp.gains[1],comp.yaw.pairs,comp.pitch.pairs).unwrap();
            if let Some(f) = record.as_mut() {
                f.write_all(&frame.rgb).unwrap();
            }
            if let Some(f) = debug.as_mut() {
                for value in driver.sensor.vector.into_iter().chain(driver.out) {
                    f.write_all(&value.to_le_bytes()).unwrap();
                }
            }
        }
        writeln!(
            log,
            "{n},{seed},{goal},{},{},{},{},{},{},{},{},{:?},{:.6}",
            hard as u8,
            t.ticks,
            t.done,
            t.bars,
            t.faults,
            t.extra,
            t.jumps,
            t.knocks,
            t.state,
            t.scale
        )
        .unwrap();
        gates += t.done;
        ok += (t.done == GATES) as u32;
        hits += t.faults;
        ticks += u64::from(t.ticks);
    }
    eprintln!(
        "{} {mode} {ok}/{count}, {gates}/{} gates, {hits} collisions, {ticks} ticks",
        file,
        count * GATES as u32
    );
}
