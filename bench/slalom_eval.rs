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

fn read_net(file: &str) -> Option<Head> {
    if matches!(file, "base" | "teacher" | "no_turn") {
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
    let mode = &args[6];
    assert!(
        count > 0
            && matches!(
                mode.as_str(),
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
    let net = read_net(file);
    let mut actions = BufWriter::new(File::create(format!("{pattern}.csv")).unwrap());
    let mut log = BufWriter::new(File::create(format!("{pattern}.episodes.csv")).unwrap());
    writeln!(
        log,
        "index,seed,goal,hard,ticks,gates,bars,faults,extra,jumps,knocks,status,scale"
    )
    .unwrap();
    writeln!(actions,"index,tick,done,mask,yaw,pitch,proto,yaw0,pitch0,steer,clear,obstacle,x,z,height,angle,distance,render_ns,decide_ns,total_ns,knocks,gusts").unwrap();
    let mut record = if mode == "record" || mode == "flip-record" || mode == "gust-record" {
        Some(BufWriter::new(
            File::create(format!("{pattern}.rgb")).unwrap(),
        ))
    } else {
        None
    };
    let mut debug = if mode == "dump" || mode == "gust-dump" {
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
        let hard = match mode.as_str() {
            "easy" => false,
            "hard" | "flip" | "blind" | "flip-record" | "record" | "gust" | "gust-record"
            | "gust-delay" | "gust-flip" | "gust-dump" | "gust-drop" | "gust-double" => true,
            _ => n % 4 >= 2,
        };
        let mut t = Track::new(seed, goal, hard);
        t.late = mode.starts_with("gust");
        let mut drop_rng = Rng(seed ^ 0x521b1187);
        let mut queued = Decision::default();
        let mut extra = Decision::default();
        driver.reset();
        while t.state == State::Running {
            let token = match mode.as_str() {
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
                "no_turn" => Decision {
                    mask: 33,
                    ..Decision::default()
                },
                _ => driver.command(net.as_ref(), &frame.rgb, token),
            };
            if mode == "delay" || mode == "gust-delay" || mode == "gust-double" {
                std::mem::swap(&mut queued, &mut a);
                if mode == "gust-double" {
                    std::mem::swap(&mut extra, &mut a);
                }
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
            writeln!(actions,"{n},{},{index},{},{:.6},{:.6},{},{:.6},{:.6},{:.6},{:.6},{:.6},{x:.5},{z:.5},{height:.5},{az:.5},{d:.4},{rendered},{inference},{total},{},{}",
                t.ticks-1,a.mask,a.yaw,a.pitch,base.mask,base.yaw,base.pitch,driver.out[6],driver.out[3],driver.out[8],t.knocks,t.gusts).unwrap();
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
