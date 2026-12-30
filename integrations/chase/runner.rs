use crate::policy::{Drive, Motor};
use crate::scene::*;
use crate::sight::Sight;
use crate::trial::*;

const HEAD:&str="seed,hard,rate,drive,mode,ticks,done,goals,wrong,tags,springs,joint,moved,lateral,degrees,first,guided,views,selected,bad,old,unobserved,stale,missing,longest,switched,switch_at,delay,abandoned,stop_time,p50,p95,peak,sig";
fn run(
    seed: u32,
    hard: bool,
    rate: Rate,
    drive: Drive,
    mode: &str,
    sight: &Sight,
    net: &Motor,
    log: bool,
    optics: &str,
) {
    let mut a = Arena::new(seed, hard, rate);
    match optics {
        "default" => {}
        "shift" => a.w.vary(true, 1., false),
        "low" => a.w.vary(false, 0.63, false),
        "high" => a.w.vary(false, 1.52, false),
        "ramp" => {
            a.w.vary(true, if seed & 1 == 0 { 1.37 } else { 0.63 }, true)
        }
        _ => panic!("Expected the optical condition"),
    }
    let mut hash = 0xcbf29ce484222325u64;
    let mut costs = vec![];
    let mut changed = 0;
    let mut before = 255;
    let mut delay = 0;
    let mut abandoned = 0;
    let mut stop = 0;
    let mut got_movement = false;
    while a.state == State::Active {
        let time = a.w.step + 1;
        if time == 1 && mode == "hidden" {
            a.hide = true;
        }
        if mode == "freeze" && time == 23 {
            a.freeze();
            stop = a.stamp;
        }
        if mode == "switch" && changed == 0 && (got_movement || time == 36) {
            let active = a.next;
            before = active;
            a.issue(active ^ 1);
            changed = time;
        }
        let e = a.step(sight, drive, Some(net));
        let action = e.read.action;
        assert!(action.bounded());
        if e.fresh {
            costs.push(e.us);
        }
        if changed > 0 && delay == 0 {
            if e.hit {
                delay = time - changed + 1;
            }
            if action.keys & TAG != 0 && e.truth == before {
                abandoned += 1;
            }
        }
        if action.keys & FWD != 0 {
            got_movement = true;
        }
        for word in [
            e.moment,
            e.goal as u32,
            e.fresh as u32,
            e.hit as u32,
            e.truth as u32,
            action.keys as u32,
            action.yaw.to_bits(),
            action.pitch.to_bits(),
        ] {
            hash = (hash ^ word as u64).wrapping_mul(0x100000001b3);
        }
        if log && (e.fresh || e.moment == changed || a.state != State::Active) {
            let t = e.read.track.unwrap_or_default();
            let q = a.w.relative(a.w.orb(e.goal, 0.));
            println!("t{:>3} id{} saw{}({}) d{:>5.2}/{:>5.2} yaw{:>6.1}/{:>6.1} pitch{:>5.1}/{:>5.1} rise{:.2} k{:02x} command{:>6.1},{:>5.1} hit{} bad{}",
        e.moment,e.goal,e.truth,e.read.known,t.distance,q.metres,t.yaw,q.yaw,t.pitch,q.pitch,a.w.up,action.keys,action.yaw,action.pitch,u8::from(e.hit),u8::from(e.wrong));
        }
    }
    let s = a.score;
    if changed > 0 && delay == 0 {
        delay = END - changed + 2;
    }
    let elapsed = if stop > 0 { a.w.step - stop } else { 0 };
    costs.sort_unstable_by(f64::total_cmp);
    let stat = |pc: usize| costs[(pc * costs.len()).div_ceil(100) - 1];
    println!("{seed},{},{rate:?},{drive:?},{mode},{},{},{},{},{},{},{},{},{},{:.1},{},{},{},{},{},{},{},{},{},{},{},{changed},{delay},{abandoned},{elapsed},{:.2},{:.2},{:.2},{hash:016x}",u8::from(hard),a.w.step,u8::from(a.state==State::Done),s.good_tags,s.wrong,s.tags,s.springs,s.simultaneous,s.moved,s.lateral,s.yaw_sum,s.first,s.guided,s.found,s.chosen,s.false_choice,s.old,s.unobserved,s.stale,s.missing,s.longest,s.switch,stat(50),stat(95),stat(100));
}
pub fn suite(a: &[String], eyes: &Sight, net: &Motor) {
    let first: u32 = a[3].parse().unwrap();
    let count: u32 = a[4].parse().unwrap();
    let hard = &a[5] == "1";
    let log = a[1] == "log";
    println!("{HEAD}");
    for seed in first..first + count {
        for rate in RATES {
            if a[6] != "*" && !a[6].split(',').any(|s| s == format!("{rate:?}")) {
                continue;
            }
            for drive in [
                Drive::Colour,
                Drive::Reflex,
                Drive::Short,
                Drive::Chase,
                Drive::Align,
                Drive::Steady,
                Drive::Lens,
                Drive::Local,
            ] {
                if a[7] != "*" && !a[7].split(',').any(|s| s == format!("{drive:?}")) {
                    continue;
                }
                for mode in a[8].split(',') {
                    assert!(matches!(mode, "route" | "switch" | "freeze" | "hidden"));
                    run(
                        seed,
                        hard,
                        rate,
                        drive,
                        mode,
                        eyes,
                        net,
                        log,
                        a.get(9).map_or("default", |s| s.as_str()),
                    );
                }
            }
        }
    }
}
