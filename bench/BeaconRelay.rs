//! Offline test of the identical multi-map controller. Link only the local
//! crate with rustc --crate-type lib; this benchmark has no UI dependencies.
use shiro_chase::{
    relay::{Config, Series, GOALS, ROUNDS},
    scene::{Action, FWD, K},
    trial::{Rate, State, END},
};
use std::time::Instant;

fn main() {
    let (eyes, net) = shiro_chase::weights();
    println!("seed,view,rate,commands,state,ticks,hits,errors,jumps,mixed,turn_move,forward,stale,changed,request_count,applied,frames,cpu_step_ms,decision_us,last,peak");
    for varied in [false, true] {
        for k in 0..100 {
            let seed = 1_281_501 + ROUNDS * k;
            for rate in [Rate::Full, Rate::Half, Rate::Mixed, Rate::Slow] {
                for commands in [false, true] {
                    let mut game = Series::new(Config {
                        seed,
                        rate,
                        varied,
                        walk: false,
                    });
                    let mut moments = [0u32; 32];
                    let (mut turn, mut forward, mut fresh, mut stale, mut sent) =
                        (0u32, 0u32, 0u32, 0u32, 0usize);
                    let (mut last, mut peak, mut total) = (0u32, 0u32, 0.);
                    let began = Instant::now();
                    for tick in 1..=ROUNDS * END {
                        if commands && tick % 61 == 0 {
                            sent += 1;
                            moments[sent] = tick;
                            let id = ((seed + tick) % K as u32) as u8;
                            assert!(game.request(sent as u64, id));
                        }
                        let s = game.tick(&eyes, &net);
                        assert!(s.action.bounded() && s.tick == tick);
                        let moved = s.action.keys & FWD != 0;
                        forward += u32::from(moved);
                        turn += u32::from(moved && s.action.yaw.abs() >= 0.6);
                        stale += u32::from(!s.fresh && s.action != Action::default());
                        if s.fresh {
                            fresh += 1;
                            total += s.decision_us;
                        }
                        if let Some((time, goal)) = s.applied {
                            if time == tick {
                                let issue = moments[s.revision as usize];
                                assert_eq!(goal, ((seed + issue) % K as u32) as u8);
                                last = tick - issue;
                                peak = peak.max(last);
                            }
                        }
                        if s.state != State::Active {
                            break;
                        }
                    }
                    let s = game.status();
                    let elapsed = began.elapsed().as_secs_f64() * 1000.;
                    assert!(s.state != State::Active && s.hits <= GOALS);
                    assert_eq!(s.state == State::Done, s.hits == GOALS);
                    assert_eq!(stale, 0);
                    assert!(peak <= 3);
                    println!("{seed},{varied},{rate:?},{commands},{:?},{},{},{},{},{},{turn},{forward},{stale},{},{sent},{},{fresh},{:.3},{:.3},{last},{peak}",
                        s.state,s.tick,s.hits,s.mistakes,s.jumps,s.mixed,s.changes,s.revision,elapsed/s.tick as f64,total/fresh as f64);
                }
            }
        }
    }
}
