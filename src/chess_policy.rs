//! Quiet-move policy learned from a deeper search of local self-play games.
//! No position identifier, game history, search score or external engine at inference.
use super::{destination, Board, Move, Piece, Square};
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Color,
};

const FACTORS: usize = 12;
const FEATURES: usize = 1302;

#[inline]
fn attacks(p: Piece, sq: Square, side: Color, all: BitBoard) -> BitBoard {
    match p {
        Piece::Pawn => get_pawn_attacks(sq, side),
        Piece::Knight => get_knight_moves(sq),
        Piece::Bishop => get_bishop_moves(sq, all),
        Piece::Rook => get_rook_moves(sq, all),
        Piece::Queen => get_bishop_moves(sq, all) | get_rook_moves(sq, all),
        Piece::King => get_king_moves(sq),
    }
}

#[inline]
fn control(b: &Board, square: Square, us: Color, blockers: BitBoard) -> usize {
    let hostile = b.colors(!us);
    let our_pawns = b.colored_pieces(us, Piece::Pawn);
    let their_pawns = b.colored_pieces(!us, Piece::Pawn);
    let minor = (get_knight_moves(square) & b.pieces(Piece::Knight))
        | (get_bishop_moves(square, blockers) & b.pieces(Piece::Bishop));
    let rook = get_rook_moves(square, blockers) & b.pieces(Piece::Rook);
    let queen = attacks(Piece::Queen, square, us, blockers) & b.pieces(Piece::Queen);
    let king = get_king_moves(square) & b.pieces(Piece::King);
    let guarded = ((minor | rook | queen | king) & b.colors(us) & blockers)
        | (get_pawn_attacks(square, !us) & our_pawns & blockers);
    let cheapest = if !(get_pawn_attacks(square, us) & their_pawns).is_empty() {
        1
    } else if !(minor & hostile).is_empty() {
        2
    } else if !(rook & hostile).is_empty() {
        3
    } else if !(queen & hostile).is_empty() {
        4
    } else if !(king & hostile).is_empty() {
        5
    } else {
        0
    };
    cheapest + if guarded.is_empty() { 0 } else { 6 }
}

#[inline]
fn threat(b: &Board, targets: BitBoard) -> usize {
    if targets.is_empty() {
        0
    } else if !(targets & b.pieces(Piece::King)).is_empty() {
        5
    } else if !(targets & b.pieces(Piece::Queen)).is_empty() {
        4
    } else if !(targets & b.pieces(Piece::Rook)).is_empty() {
        3
    } else if !(targets & (b.pieces(Piece::Knight) | b.pieces(Piece::Bishop))).is_empty() {
        2
    } else {
        1
    }
}

#[inline]
fn features(b: &Board, m: Move, piece: Piece) -> [usize; FACTORS] {
    let us = b.side_to_move();
    let own = b.colors(us);
    let enemy = b.colors(!us);
    let to = destination(b, m);
    let all = b.occupied();
    let from = m.from;
    let next = (all ^ from.bitboard()) | to.bitboard();
    let p = piece as usize;
    let a = attacks(piece, from, us, all);
    let z = attacks(piece, to, us, next);
    let origin = threat(b, a & enemy);
    let target = threat(b, z & enemy);
    let mobility =
        ((z & !(own ^ from.bitboard())).len() as i32 - (a & !own).len() as i32).clamp(-8, 8);
    let file = to.file().bitboard();
    let pawns = b.colored_pieces(us, Piece::Pawn) & !from.bitboard();
    let file_info = usize::from(!(file & pawns).is_empty())
        + 2 * usize::from(!(file & b.colored_pieces(!us, Piece::Pawn)).is_empty())
        + 4 * usize::from(!(to.file().adjacent() & pawns).is_empty());
    let phase = (all.len() as usize / 8).min(3);
    let y = to.rank().relative_to(us) as usize;
    let t = from.rank().relative_to(us) as usize;
    let support = (z & own & !from.bitboard()).len().min(3) as usize
        + 4 * usize::from(to != m.to || !(z & enemy).is_empty());
    [
        64 * p + from.relative_to(us) as usize,
        384 + 64 * p + to.relative_to(us) as usize,
        768 + 4 * p + phase,
        792 + 12 * p + control(b, from, us, all),
        864 + 12 * p + control(b, to, us, next),
        936 + 17 * p + (mobility + 8) as usize,
        1038 + 6 * origin + target,
        1074 + 6 * p + target,
        1110 + 8 * p + file_info,
        1158 + 8 * p + y,
        1206 + 8 * p + t,
        1254 + 8 * p + support,
    ]
}

pub(super) const MIN_DEPTH: i8 = 2;
const WIDTH: usize = 16;
const WEIGHTS: &[u8; FEATURES * WIDTH] = include_bytes!("../models/chess_policy.bin");

/// Sum twelve signed embedding rows, then apply ReLU and a fixed signed
/// readout. The maximum lane sum is 12*128 and fits an i16. No allocation.
#[inline]
fn predict(ids: [usize; FACTORS]) -> i32 {
    let mut state = [0i16; WIDTH];
    for index in ids {
        let row = &WEIGHTS[index * WIDTH..][..WIDTH];
        for (cell, &weight) in state.iter_mut().zip(row) {
            *cell += i16::from(weight as i8);
        }
    }
    let mut value = 0;
    for lane in 0..WIDTH / 2 {
        value += i32::from(state[lane].max(0)) - i32::from(state[lane + WIDTH / 2].max(0));
    }
    value
}

pub(super) fn bonus(b: &Board, m: Move, p: Piece) -> i32 {
    (predict(features(b, m, p)) * 4).clamp(-1800, 1800)
}

#[cfg(test)]
mod experiments {
    use super::super::{bare_material, captured, repetition_key, GameStatus, Search, INF};
    use super::*;
    use std::{
        collections::HashSet,
        fs::File,
        io::{BufWriter, Write},
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };

    struct Sampler(u64);
    impl Sampler {
        fn roll(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 as usize % n
        }
    }

    #[test]
    #[ignore = "writes a temporary training corpus of local self-play positions"]
    fn chess_policy_data() {
        let Some(path) = std::env::var_os("SHIRO_CHESS_TRAIN") else {
            eprintln!(
                "Set SHIRO_CHESS_TRAIN to a new temporary file to generate training positions."
            );
            return;
        };
        let games: u32 = std::env::var("SHIRO_CHESS_GAMES")
            .unwrap_or_else(|_| "180".into())
            .parse()
            .unwrap();
        assert!((1..=1000).contains(&games));
        let mut out = BufWriter::new(File::create_new(path).unwrap());
        out.write_all(b"SCP1").unwrap();
        for n in [FEATURES as u32, FACTORS as u32, games] {
            out.write_all(&n.to_le_bytes()).unwrap();
        }
        let cancel = AtomicBool::new(false);
        let start = Instant::now();
        let mut rng = Sampler(0xd16f_f106_b203_153a);
        let mut seen = HashSet::new();
        let mut n = 0;
        let mut nodes = 0;
        for game in 0..games {
            let mut engine =
                Search::new(&cancel, start + Duration::from_secs(10800), vec![], i8::MAX);
            let opening = 3 + rng.roll(9);
            let mut board = Board::default();
            for ply in 0..96 {
                if board.status() != GameStatus::Ongoing || bare_material(&board) {
                    break;
                }
                let key = repetition_key(&board);
                if engine.prior.iter().filter(|&&v| v == key).count() >= 2 {
                    break;
                }
                engine.prior.push(key);
                let mut moves = Vec::new();
                board.generate_moves(|group| {
                    moves.extend(group);
                    false
                });
                if ply < opening {
                    let mut options: Vec<_> = moves
                        .iter()
                        .copied()
                        .filter(|m| {
                            matches!(
                                board.piece_on(m.from),
                                Some(Piece::Pawn | Piece::Knight | Piece::Bishop)
                            )
                        })
                        .collect();
                    if options.is_empty() || rng.roll(5) == 0 {
                        options = moves;
                    }
                    board.play(options[rng.roll(options.len())]);
                    continue;
                }
                let mut labels = Vec::new();
                let mut choices = Vec::new();
                for m in moves {
                    let mut child = board.clone();
                    child.play_unchecked(m);
                    let score = -engine
                        .search(&child, 2, 1, -INF, INF)
                        .expect("teacher timeout");
                    let jitter = rng.roll(75) as i32 + rng.roll(75) as i32;
                    choices.push((score + jitter, m));
                    if captured(&board, m).is_none() && m.promotion.is_none() {
                        labels.push((score, features(&board, m, board.piece_on(m.from).unwrap())));
                    }
                }
                if labels.len() >= 5 && board.checkers().is_empty() && seen.insert(key) {
                    n += 1;
                    out.write_all(&game.to_le_bytes()).unwrap();
                    out.write_all(&[u8::try_from(labels.len()).unwrap()])
                        .unwrap();
                    for (score, ids) in labels {
                        out.write_all(&(score as i16).to_le_bytes()).unwrap();
                        for index in ids {
                            assert!(index < FEATURES);
                            out.write_all(&(index as u16).to_le_bytes()).unwrap();
                        }
                    }
                }
                let chosen = if rng.roll(45) == 0 {
                    choices[rng.roll(choices.len())].1
                } else {
                    choices.iter().max_by_key(|(s, _)| *s).unwrap().1
                };
                board.play(chosen);
            }
            nodes += engine.nodes;
            if game < 2 || (game + 1) % 10 == 0 || game + 1 == games {
                out.flush().unwrap();
                eprintln!(
                    "games={} positions={n} nodes={nodes} elapsed={:.1}",
                    game + 1,
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
}

#[cfg(test)]
mod checks {
    use super::super::{analyse_at, captured, forcing_targets, repetition_key, Search, INF};
    use super::*;
    use cozy_chess::util::{display_uci_move, parse_uci_move};
    use std::{
        sync::atomic::AtomicBool,
        time::{Duration, Instant},
    };

    // Unseen continuations, two sparse endgames, castling, promotion and en
    // passant. Keep this set separate from training and tuning positions.
    const CASES: [&str; 14] = [
        "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 e8g8",
        "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c4d5 e6d5 c1g5 f8e7 e2e3 e8g8",
        "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 g1f3 b8c6 d2d4 c5d4 c3d4 d7d6",
        "c2c4 e7e5 b1c3 g8f6 g2g3 f8b4 f1g2 e8g8 e2e4 d7d6 g1e2",
        "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8 f1e2 e7e5 e1g1 b8c6 d4d5 c6e7",
        "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7 g1f3 e8g8 e1g1 d5c4",
        "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6 b1c3 f8b4 d4c6 b7c6",
        "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5 e4g3 f5g6 h2h4 h7h6 g1f3 b8d7",
        "e2e4 e7e6 d2d4 d7d5 b1d2 c7c5 e4d5 e6d5 g1f3 b8c6 f1b5",
        "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5",
        "8/2p5/3k1p2/pp5p/2PPp2P/1P3PP1/P3R1K1/4r3 w - - 0 44",
        "2b5/8/p2n1k2/1p3p1p/1P1P1P2/P1B3P1/2K1N2P/8 b - - 0 35",
        "r3k2r/pp2bppp/2p1pn2/8/2P1P3/2N2N2/PP3PPP/R3K2R w KQkq - 2 14",
        "1k6/6P1/8/3pP3/8/8/8/K7 w - d6 0 1",
    ];

    fn position(input: &str) -> (Board, Vec<u64>) {
        if input.contains('/') {
            return (input.parse().unwrap(), vec![]);
        }
        let mut b = Board::default();
        let mut prior = vec![];
        for token in input.split_whitespace() {
            prior.push(repetition_key(&b));
            b.play(parse_uci_move(&b, token).unwrap());
        }
        (b, prior)
    }

    #[test]
    fn forcing_filter_preserves_all_tactical_moves() {
        let mut ep = false;
        let mut promotion = false;
        for input in CASES {
            let (b, _) = position(input);
            let (victims, pawns) = forcing_targets(&b);
            b.generate_moves(|group| {
                for m in group {
                    let gain = captured(&b, m);
                    ep |= gain.is_some() && b.piece_on(m.to).is_none();
                    promotion |= m.promotion.is_some();
                    let eligible = if group.piece == Piece::Pawn {
                        pawns
                    } else {
                        victims
                    };
                    assert_eq!(eligible.has(m.to), gain.is_some() || m.promotion.is_some());
                }
                false
            });
        }
        assert!(ep && promotion);
    }

    #[test]
    fn relative_features_and_integer_agreement() {
        let start = Board::default();
        let flipped: Board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
            .parse()
            .unwrap();
        let a = features(
            &start,
            parse_uci_move(&start, "g1f3").unwrap(),
            Piece::Knight,
        );
        let b = features(
            &flipped,
            parse_uci_move(&flipped, "g8f6").unwrap(),
            Piece::Knight,
        );
        assert_eq!(a, b);
        let mut predictions = std::collections::HashSet::new();
        for input in CASES {
            let (board, _) = position(input);
            board.generate_moves(|group| {
                for m in group {
                    if captured(&board, m).is_some() || m.promotion.is_some() {
                        continue;
                    }
                    let ids = features(&board, m, group.piece);
                    assert!(ids.windows(2).all(|w| w[0] < w[1]));
                    let expected = (0..WIDTH)
                        .map(|j| {
                            let hidden: i32 = ids
                                .iter()
                                .map(|i| i32::from(WEIGHTS[i * WIDTH + j] as i8))
                                .sum();
                            hidden.max(0) * if j < WIDTH / 2 { 1 } else { -1 }
                        })
                        .sum::<i32>();
                    assert_eq!(predict(ids), expected);
                    predictions.insert(expected);
                }
                false
            });
        }
        assert!(predictions.len() > 20);
    }

    fn fixed(b: &Board, prior: Vec<u64>, depth: i8, min_depth: i8) -> (i32, Move, u64) {
        let cancel = AtomicBool::new(false);
        let mut search = Search::new(
            &cancel,
            Instant::now() + Duration::from_secs(60),
            prior,
            min_depth,
        );
        let mut score = 0;
        for d in 1..=depth {
            score = search.search(b, d, 0, -INF, INF).unwrap();
        }
        let line = search.line(b, depth);
        let mut played = b.clone();
        for &m in &line {
            played.try_play(m).unwrap();
        }
        (score, line[0], search.nodes)
    }

    #[test]
    fn ordering_preserves_scores_and_legal_variations() {
        for &i in &[0, 7, 10, 12, 13] {
            let (b, prior) = position(CASES[i]);
            let reference = fixed(&b, prior.clone(), 3, i8::MAX);
            let active = fixed(&b, prior, 3, MIN_DEPTH);
            assert_eq!(reference.0, active.0, "{}", CASES[i]);
            assert!(b.is_legal(active.1));
        }
    }

    #[test]
    #[ignore = "fixed-depth and deadline comparison, run one release test thread"]
    fn chess_policy_report() {
        let mut values = vec![];
        let mut timed = vec![];
        let cancel = AtomicBool::new(false);
        for (i, &description) in CASES.iter().enumerate() {
            let (b, prior) = position(description);
            for &minimum in &[i8::MAX, MIN_DEPTH] {
                let start = Instant::now();
                let (score, m, nodes) = fixed(&b, prior.clone(), 5, minimum);
                values.push(serde_json::json!({"case":i,"policy":minimum==MIN_DEPTH,
                    "score_side_to_move":score,"nodes":nodes,"time_us":start.elapsed().as_micros(),
                    "move":display_uci_move(&b,m).to_string()}));
            }
            for round in 0..2 {
                for &ms in &[100, 280, 600] {
                    for k in 0..2 {
                        let active = (k + i + round) % 2 == 0;
                        let minimum = if active { MIN_DEPTH } else { i8::MAX };
                        let result = analyse_at(&b, prior.clone(), ms, &cancel, minimum).unwrap();
                        let mut played = b.clone();
                        for &m in &result.line {
                            played.try_play(m).unwrap();
                        }
                        timed.push(serde_json::json!({"case":i,"policy":active,"round":round,
                            "budget_ms":ms,"elapsed_us":result.elapsed.as_micros(),"depth":result.depth,
                            "nodes":result.nodes,"move":display_uci_move(&b,result.line[0]).to_string()}));
                    }
                }
            }
        }
        let report = serde_json::json!({
            "platform":std::env::consts::OS,"arch":std::env::consts::ARCH,"threads":1,
            "policy_min_depth":MIN_DEPTH,"fixed_depth":5,"cases":CASES,
            "fixed":values,"timed":timed
        });
        println!("CHESS_POLICY {report}");
    }
}
