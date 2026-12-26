//! Local standard chess. No UCI subprocess, online opening book or desktop input.
use cozy_chess::{
    get_bishop_moves, get_knight_moves, get_pawn_attacks, get_rook_moves,
    util::{display_san_move, display_uci_move, parse_san_move, parse_uci_move},
    BitBoard, Board, Color, File, GameStatus, Move, Piece, Rank, Square,
};
use egui::{pos2, vec2, Color32, Painter, Pos2, Rect, RichText, Sense, Shape, Stroke, Ui};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MINT: Color32 = Color32::from_rgb(101, 223, 194);
const LILAC: Color32 = Color32::from_rgb(180, 160, 255);
const PANEL: Color32 = Color32::from_rgb(27, 36, 56);
const MUTED: Color32 = Color32::from_rgb(162, 178, 202);
const ALERT: Color32 = Color32::from_rgb(254, 151, 117);
const LEVELS: [(&str, u64); 3] = [("65 мс", 65), ("280 мс", 280), ("1,2 с", 1200)];
const PROMOS: [Piece; 4] = [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight];

// Values are in hundredths of a pawn, from the side to move's perspective.
const MATE: i32 = 28_000;
const INF: i32 = 30_000;
const TABLE_SIZE: usize = 1 << 16;
const MAX_PLY: usize = 32;
const KILLER_PRIORITY: i32 = 16_000;
#[path = "chess_policy.rs"]
mod policy;

fn value(p: Piece) -> i32 {
    match p {
        Piece::Pawn => 100,
        Piece::Knight => 320,
        Piece::Bishop => 330,
        Piece::Rook => 505,
        Piece::Queen => 940,
        Piece::King => 0,
    }
}

fn bare_material(b: &Board) -> bool {
    if !(b.pieces(Piece::Pawn) | b.pieces(Piece::Rook) | b.pieces(Piece::Queen)).is_empty() {
        return false;
    }
    let bishops = b.pieces(Piece::Bishop);
    let knights = b.pieces(Piece::Knight);
    if (bishops | knights).len() <= 1 {
        return true;
    }
    // Any number of bishops confined to one colour, with no knights.
    let dark = 0xaa55_aa55_aa55_aa55;
    knights.is_empty() && (bishops.0 & dark == 0 || bishops.0 & !dark == 0)
}

fn evaluate(b: &Board) -> i32 {
    let all = b.occupied();
    let phase = (4 * b.pieces(Piece::Queen).len()
        + 2 * b.pieces(Piece::Rook).len()
        + b.pieces(Piece::Bishop).len()
        + b.pieces(Piece::Knight).len())
    .min(24) as i32;
    let side = |us| {
        let own = b.colors(us);
        let pawns = b.colored_pieces(us, Piece::Pawn);
        let enemy = b.colored_pieces(!us, Piece::Pawn);
        let mut score = if b.colored_pieces(us, Piece::Bishop).len() >= 2 {
            28
        } else {
            0
        };
        for p in Piece::ALL {
            for s in b.colored_pieces(us, p) {
                let y = s.rank().relative_to(us) as i32;
                let x = s.file() as i32;
                let distance = (2 * x - 7).abs() + (2 * y - 7).abs();
                let file = s.file().bitboard();
                score += value(p)
                    + match p {
                        Piece::Pawn => {
                            let nearby = s.file().adjacent();
                            let isolated = (nearby & pawns).is_empty() as i32;
                            let doubled = ((file & pawns).len() > 1) as i32;
                            let passed = !(enemy & (file | nearby))
                                .into_iter()
                                .any(|t| (t.rank().relative_to(us) as i32) > y);
                            5 * y - 2 * distance - 12 * isolated - 9 * doubled
                                + if passed { y * y * (42 - phase) / 9 } else { 0 }
                        }
                        Piece::Knight => {
                            30 - 5 * distance + 3 * (get_knight_moves(s) & !own).len() as i32
                        }
                        Piece::Bishop => {
                            8 - 2 * distance + 3 * (get_bishop_moves(s, all) & !own).len() as i32
                        }
                        Piece::Rook => {
                            let open = (pawns & file).is_empty() as i32;
                            13 * open
                                + 18 * (y == 6) as i32
                                + 2 * (get_rook_moves(s, all) & !own).len() as i32
                        }
                        Piece::Queen => 8 - distance,
                        Piece::King => {
                            let cover = (get_pawn_attacks(s, us) & pawns).len() as i32;
                            let safe = 10 * cover + 24 * (x == 6 || x == 2) as i32 - 12 * y;
                            (phase * safe + (24 - phase) * (38 - 6 * distance)) / 24
                        }
                    };
            }
        }
        score
    };
    side(b.side_to_move()) - side(!b.side_to_move()) + 7
}

// A double pawn move changes repetition rights only if a *legal* capture exists.
fn repetition_key(b: &Board) -> u64 {
    if let Some(file) = b.en_passant() {
        let us = b.side_to_move();
        let to = Square::new(file, Rank::Sixth.relative_to(us));
        for from in get_pawn_attacks(to, !us) & b.colored_pieces(us, Piece::Pawn) {
            if b.is_legal(Move {
                from,
                to,
                promotion: None,
            }) {
                return b.hash();
            }
        }
    }
    b.hash_without_ep()
}

fn table_key(b: &Board) -> u64 {
    b.hash() ^ (b.halfmove_clock() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn captured(b: &Board, m: Move) -> Option<Piece> {
    // Cozy represents castling as a capture of your own rook.
    if b.color_on(m.to) == Some(b.side_to_move()) {
        return None;
    }
    if b.piece_on(m.from) == Some(Piece::Pawn) && m.from.file() != m.to.file() {
        return Some(b.piece_on(m.to).unwrap_or(Piece::Pawn));
    }
    b.piece_on(m.to)
}

// For quiescence outside check, an empty square is forcing only if a
// legal pawn move to it promotes or captures en passant.
fn forcing_targets(b: &Board) -> (BitBoard, BitBoard) {
    let us = b.side_to_move();
    let captures = b.colors(!us);
    let mut pawns = captures | Rank::Eighth.relative_to(us).bitboard();
    if let Some(file) = b.en_passant() {
        pawns |= Square::new(file, Rank::Sixth.relative_to(us)).bitboard();
    }
    (captures, pawns)
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Upper,
    Lower,
}

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    best: Move,
    depth: i8,
    score: i32,
    bound: Bound,
}

fn adjust_mate(score: i32, delta: i32) -> i32 {
    if score.abs() >= MATE - MAX_PLY as i32 {
        score + delta * score.signum()
    } else {
        score
    }
}

struct Analysis {
    line: Vec<Move>,
    depth: i8,
    score_white: i32,
    nodes: u64,
    elapsed: Duration,
}

struct Search<'a> {
    cancel: &'a AtomicBool,
    deadline: Instant,
    nodes: u64,
    table: Vec<Option<Entry>>,
    killers: [[Option<Move>; 2]; MAX_PLY],
    history: [[i32; 64]; 64],
    prior: Vec<u64>,
    // Children append to a disjoint suffix, avoiding an allocation per node.
    moves: Vec<(i32, Move)>,
    policy_depth: i8,
}

impl<'a> Search<'a> {
    fn new(cancel: &'a AtomicBool, deadline: Instant, prior: Vec<u64>, policy_depth: i8) -> Self {
        Self {
            cancel,
            deadline,
            prior,
            policy_depth,
            nodes: 0,
            table: vec![None; TABLE_SIZE],
            killers: [[None; 2]; MAX_PLY],
            history: [[0; 64]; 64],
            moves: Vec::with_capacity(512),
        }
    }

    fn entry(&self, b: &Board) -> Option<Entry> {
        let key = table_key(b);
        self.table[key as usize & (TABLE_SIZE - 1)].filter(|e| e.key == key)
    }

    fn order(&self, b: &Board, m: Move, p: Piece, pv: Option<Move>, ply: usize) -> i32 {
        if pv == Some(m) {
            return 100_000;
        }
        let gain = captured(b, m).map(value).unwrap_or(0) + m.promotion.map(value).unwrap_or(0);
        if gain > 0 {
            return 20_000 + 12 * gain - value(p);
        }
        if self.killers[ply].contains(&Some(m)) {
            return KILLER_PRIORITY;
        }
        self.history[m.from as usize][m.to as usize].min(15_000)
    }

    /// Iterative deepening is interrupted by returning None through the entire
    /// active iteration. Only a *finished* root iteration is shown to the player.
    fn search(
        &mut self,
        b: &Board,
        depth: i8,
        ply: usize,
        mut alpha: i32,
        beta: i32,
    ) -> Option<i32> {
        self.nodes += 1;
        if (self.nodes & 127 == 1 || ply == 0)
            && (self.cancel.load(Ordering::Relaxed) || Instant::now() >= self.deadline)
        {
            return None;
        }

        let check = !b.checkers().is_empty();
        let hash = repetition_key(b);
        let seen = self
            .prior
            .iter()
            .rev()
            .take(b.halfmove_clock() as usize)
            .filter(|&&n| n == hash)
            .count();
        if seen >= 2 || bare_material(b) || b.halfmove_clock() == 100 {
            return Some(if check && !b.generate_moves(|_| true) {
                -MATE + ply as i32
            } else {
                0
            });
        }

        let quiet = depth <= 0;
        let stand = if quiet { evaluate(b) } else { -INF };
        if ply >= MAX_PLY - 1 || depth <= -9 {
            return Some(match b.status() {
                GameStatus::Ongoing => stand,
                GameStatus::Drawn => 0,
                GameStatus::Won => -MATE + ply as i32,
            });
        }

        let initial = alpha;
        let hit = if quiet { None } else { self.entry(b) };
        if let Some(e) = hit {
            if ply > 0 && e.depth >= depth && seen == 0 {
                let score = adjust_mate(e.score, -(ply as i32));
                if match e.bound {
                    Bound::Exact => true,
                    Bound::Lower => score >= beta,
                    Bound::Upper => score <= alpha,
                } {
                    return Some(score);
                }
            }
        }
        let mut best = if quiet && !check { stand } else { -INF };
        if best >= beta {
            return Some(if b.generate_moves(|_| true) { best } else { 0 });
        }
        alpha = alpha.max(best);
        let start = self.moves.len();
        let mut has_legal = false;
        let forcing_only = quiet && !check;
        let learned = !check && depth >= self.policy_depth;
        let mut first_quiet = start;
        let tactical = forcing_only.then(|| forcing_targets(b));
        b.generate_moves(|mut group| {
            has_legal = true;
            if let Some((captures, pawn_options)) = tactical {
                group.to &= if group.piece == Piece::Pawn {
                    pawn_options
                } else {
                    captures
                };
            }
            for m in group {
                let score = self.order(b, m, group.piece, hit.map(|e| e.best), ply);
                self.moves.push((score, m));
                if learned && score >= KILLER_PRIORITY {
                    let last = self.moves.len() - 1;
                    self.moves.swap(first_quiet, last);
                    first_quiet += 1;
                }
            }
            false
        });
        if !has_legal {
            return Some(if check { -MATE + ply as i32 } else { 0 });
        }
        let count = self.moves.len() - start;
        if count == 0 {
            return Some(best);
        }
        let prefix = if learned { first_quiet } else { start + count };
        self.moves[start..prefix].sort_unstable_by_key(|&(rank, _)| -rank);
        self.prior.push(hash);
        let mut chosen = self.moves[start].1;
        for index in 0..count {
            // If the hash move, captures, promotions or killers cut off, no
            // neural evaluation is needed. Only rank the remaining quiet suffix.
            if start + index == prefix {
                let tail = &mut self.moves[prefix..];
                if tail.len() > 1 {
                    for (rank, m) in tail.iter_mut() {
                        *rank += policy::bonus(b, *m, b.piece_on(m.from).unwrap());
                    }
                    tail.sort_unstable_by_key(|&(rank, _)| -rank);
                }
            }
            let m = self.moves[start + index].1;
            let mut child = b.clone();
            child.play_unchecked(m);
            let mut score = if index == 0 || quiet {
                -self.search(&child, depth - 1, ply + 1, -beta, -alpha)?
            } else {
                -self.search(&child, depth - 1, ply + 1, -alpha - 1, -alpha)?
            };
            if index > 0 && !quiet && score > alpha && score < beta {
                score = -self.search(&child, depth - 1, ply + 1, -beta, -alpha)?;
            }
            if score > best {
                best = score;
                chosen = m;
            }
            alpha = alpha.max(best);
            if alpha >= beta {
                if !quiet && m.promotion.is_none() && captured(b, m).is_none() {
                    if self.killers[ply][0] != Some(m) {
                        self.killers[ply] = [Some(m), self.killers[ply][0]];
                    }
                    self.history[m.from as usize][m.to as usize] += i32::from(depth).pow(2);
                }
                break;
            }
        }
        self.moves.truncate(start);
        self.prior.pop();
        if !quiet && (seen == 0 || ply == 0) {
            let bound = if best <= initial {
                Bound::Upper
            } else if best >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            let key = table_key(b);
            self.table[key as usize & (TABLE_SIZE - 1)] = Some(Entry {
                key,
                best: chosen,
                depth,
                bound,
                score: adjust_mate(best, ply as i32),
            });
        }
        Some(best)
    }

    fn line(&self, b: &Board, depth: i8) -> Vec<Move> {
        let mut b = b.clone();
        let mut line = Vec::new();
        for _ in 0..depth.min(6) {
            let Some(e) = self.entry(&b) else { break };
            if !b.is_legal(e.best) {
                break;
            }
            b.play_unchecked(e.best);
            line.push(e.best);
        }
        line
    }
}

fn analyse(b: &Board, prior: Vec<u64>, ms: u64, cancel: &AtomicBool) -> Option<Analysis> {
    analyse_at(b, prior, ms, cancel, policy::MIN_DEPTH)
}

fn analyse_at(
    b: &Board,
    prior: Vec<u64>,
    ms: u64,
    cancel: &AtomicBool,
    policy_depth: i8,
) -> Option<Analysis> {
    if cancel.load(Ordering::Relaxed) || b.status() != GameStatus::Ongoing || bare_material(b) {
        return None;
    }
    let start = Instant::now();
    let mut engine = Search::new(
        cancel,
        start + Duration::from_millis(ms),
        prior,
        policy_depth,
    );
    let mut depth = 0;
    let mut score = evaluate(b);
    let mut line = Vec::new();
    for d in 1..=12 {
        let Some(result) = engine.search(b, d, 0, -INF, INF) else {
            break;
        };
        let pv = engine.line(b, d);
        if pv.is_empty() {
            return None;
        }
        line = pv;
        depth = d;
        score = result;
        if score.abs() >= MATE - MAX_PLY as i32 {
            break;
        }
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    if line.is_empty() {
        // A slow or suspended computer might miss even the first deadline.
        b.generate_moves(|moves| {
            line.extend(moves.into_iter().take(1));
            true
        });
    }
    Some(Analysis {
        depth,
        line,
        nodes: engine.nodes,
        elapsed: start.elapsed(),
        score_white: if b.side_to_move() == Color::White {
            score
        } else {
            -score
        },
    })
}

fn file_name(t: &str) -> Option<File> {
    Some(match t {
        "a" | "а" | "эй" => File::A,
        "b" | "б" | "бэ" | "бе" | "би" | "в" => File::B,
        "c" | "с" | "ц" | "це" | "цэ" | "си" => File::C,
        "d" | "д" | "дэ" | "де" | "ди" => File::D,
        "e" | "е" | "э" | "йе" => File::E,
        "f" | "ф" | "эф" | "еф" => File::F,
        "g" | "г" | "ге" | "гэ" | "джи" | "жэ" | "же" | "ж" => File::G,
        "h" | "х" | "аш" | "эйч" | "ха" => File::H,
        _ => return None,
    })
}

fn rank_name(t: &str) -> Option<Rank> {
    Some(match t {
        "1" | "один" | "одна" | "раз" => Rank::First,
        "2" | "два" | "две" => Rank::Second,
        "3" | "три" => Rank::Third,
        "4" | "четыре" => Rank::Fourth,
        "5" | "пять" => Rank::Fifth,
        "6" | "шесть" => Rank::Sixth,
        "7" | "семь" => Rank::Seventh,
        "8" | "восемь" => Rank::Eighth,
        _ => return None,
    })
}

fn piece_name(t: &str) -> Option<Piece> {
    Some(match t {
        "ферзь" | "ферзя" | "ферзем" | "королева" | "королеву" | "q" => {
            Piece::Queen
        }
        "ладья" | "ладьи" | "ладью" | "ладьей" | "r" => Piece::Rook,
        "слон" | "слона" | "слоном" | "b" => Piece::Bishop,
        "конь" | "коня" | "конем" | "n" => Piece::Knight,
        "король" | "короля" | "королем" => Piece::King,
        "пешка" | "пешку" | "пешкой" => Piece::Pawn,
        _ => return None,
    })
}

fn normalized(text: &str) -> String {
    text.trim()
        .trim_end_matches(['.', '!', '?', ','])
        .to_lowercase()
        .replace('ё', "е")
}

fn tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for token in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
    {
        let mut start = 0;
        let mut digit = token.starts_with(|c: char| c.is_ascii_digit());
        for (i, ch) in token.char_indices() {
            if ch.is_ascii_digit() != digit {
                out.push(&token[start..i]);
                start = i;
                digit = !digit;
            }
        }
        out.push(&token[start..]);
    }
    out
}

#[derive(Debug)]
enum Spoken {
    Castle {
        long: bool,
    },
    Destination {
        piece: Piece,
        to: Square,
    },
    Pair {
        from: Square,
        to: Square,
        promotion: Option<Piece>,
        named: Option<Piece>,
    },
}

fn spoken(text: &str) -> Option<Spoken> {
    if text.len() > 512 {
        return None;
    }
    let t = normalized(text);
    let t = t.trim_end_matches(['+', '#']);
    let t = t.strip_prefix("шахматы ").unwrap_or(t);
    if matches!(t, "o-o" | "0-0" | "о-о") {
        return Some(Spoken::Castle { long: false });
    }
    if matches!(t, "o-o-o" | "0-0-0" | "о-о-о") {
        return Some(Spoken::Castle { long: true });
    }
    let words = tokens(t);
    if words
        .iter()
        .any(|x| x.starts_with("рокиров") || x.starts_with("рокиру"))
    {
        if !words.iter().all(|x| {
            matches!(
                *x,
                "широ"
                    | "shiro"
                    | "шахматы"
                    | "сделай"
                    | "давай"
                    | "пожалуйста"
                    | "рокировка"
                    | "рокировку"
                    | "рокируй"
                    | "рокируйся"
                    | "длинная"
                    | "длинную"
                    | "короткая"
                    | "короткую"
                    | "большая"
                    | "большую"
                    | "малая"
                    | "малую"
                    | "в"
                    | "на"
                    | "ферзевый"
                    | "королевский"
                    | "фланг"
            )
        }) {
            return None;
        }
        return Some(Spoken::Castle {
            long: words.iter().any(|x| {
                x.starts_with("длинн") || x.starts_with("больш") || x.starts_with("ферзев")
            }),
        });
    }
    let mut squares = vec![];
    let mut named = None;
    let mut promotion = None;
    let mut i = 0;
    while i < words.len() {
        let w = words[i];
        if let Some((f, r)) = file_name(w).zip(words.get(i + 1).and_then(|n| rank_name(n))) {
            squares.push(Square::new(f, r));
            i += 2;
            continue;
        }
        if let Some(p) = piece_name(w) {
            if squares.is_empty() && named.is_none() {
                named = Some(p);
            } else if squares.len() == 2 && PROMOS.contains(&p) && promotion.is_none() {
                promotion = Some(p);
            } else {
                return None;
            }
        } else if !matches!(
            w,
            "широ"
                | "shiro"
                | "шахматы"
                | "в"
                | "ход"
                | "ходи"
                | "иду"
                | "хожу"
                | "сыграй"
                | "переставь"
                | "передвинь"
                | "сходи"
                | "давай"
                | "мой"
                | "сделай"
                | "с"
                | "из"
                | "на"
                | "по"
                | "до"
                | "бьет"
                | "берет"
                | "x"
                | "превращение"
                | "преврати"
                | "пожалуйста"
                | "шах"
                | "мат"
                | "поле"
                | "клетку"
        ) {
            return None;
        }
        i += 1;
    }
    if let ([to], Some(piece)) = (squares.as_slice(), named) {
        return Some(Spoken::Destination { piece, to: *to });
    }
    if squares.len() != 2 {
        return None;
    }
    Some(Spoken::Pair {
        from: squares[0],
        to: squares[1],
        promotion,
        named,
    })
}

/// Conservative routing helper. It never consults or modifies a game.
pub fn looks_like_move(text: &str) -> bool {
    spoken(text).is_some()
}

fn coordinate_move(b: &Board, from: Square, to: Square, promo: Option<Piece>) -> Option<Move> {
    let raw = Move {
        from,
        to,
        promotion: promo,
    }
    .to_string();
    let m = parse_uci_move(b, &raw).ok()?;
    if !b.is_legal(m) || display_uci_move(b, m).to_string() != raw {
        return None;
    }
    Some(m)
}

fn destination(b: &Board, m: Move) -> Square {
    if b.color_on(m.to) == Some(b.side_to_move()) {
        let file = if m.to.file() == File::H {
            File::G
        } else {
            File::C
        };
        Square::new(file, m.to.rank())
    } else {
        m.to
    }
}

fn spoken_square(s: Square) -> String {
    let file = ["а", "бэ", "цэ", "дэ", "е", "эф", "жэ", "аш"][s.file() as usize];
    let rank = [
        "один",
        "два",
        "три",
        "четыре",
        "пять",
        "шесть",
        "семь",
        "восемь",
    ][s.rank() as usize];
    format!("{file} {rank}")
}

fn say_move(b: &Board, m: Move) -> String {
    let to = destination(b, m);
    if to != m.to {
        return if to.file() == File::C {
            "длинная рокировка"
        } else {
            "короткая рокировка"
        }
        .into();
    }
    let suffix = match m.promotion {
        Some(Piece::Queen) => ", превращение в ферзя",
        Some(Piece::Rook) => ", превращение в ладью",
        Some(Piece::Knight) => ", превращение в коня",
        Some(Piece::Bishop) => ", превращение в слона",
        _ => "",
    };
    format!("{} на {}{suffix}", spoken_square(m.from), spoken_square(to))
}

struct Turn {
    before: Board,
    played: Move,
    san: String,
    uci: String,
}

struct Worker {
    hint: bool,
    cancel: Arc<AtomicBool>,
    handle: JoinHandle<Option<Analysis>>,
}

struct Preview {
    hint: Option<Move>,
    line: String,
    score: String,
    stats: String,
}

impl Preview {
    fn new(b: &Board, result: &Analysis, hint: bool) -> Self {
        let mut board = b.clone();
        let mut moves = vec![];
        for &m in &result.line {
            moves.push(display_san_move(&board, m).to_string());
            board.play_unchecked(m);
        }
        let v = result.score_white;
        let score = if result.depth == 0 {
            "Время истекло".into()
        } else if v.abs() >= MATE - MAX_PLY as i32 {
            let who = if v > 0 { "Белые" } else { "Чёрные" };
            format!("{who} ставят мат в {}", (MATE - v.abs() + 1) / 2)
        } else {
            format!("Оценка белых  {:+.2}", v as f32 / 100.0)
        };
        Self {
            hint: hint.then_some(result.line[0]),
            line: moves.join("  "),
            score,
            stats: format!(
                "Гл. {}  ·  {} узл.  ·  {} мс",
                result.depth,
                result.nodes,
                result.elapsed.as_millis()
            ),
        }
    }
}

pub struct Chess {
    completed: Option<bool>,
    board: Board,
    turns: Vec<Turn>,
    /// None means both sides are controlled locally.
    player: Option<Color>,
    flip: bool,
    selected: Option<Square>,
    promotion: Option<(Square, Square)>,
    preview: Option<Preview>,
    level: usize,
    job: Option<Worker>,
    input: String,
    notice: String,
}

impl Default for Chess {
    fn default() -> Self {
        Self {
            completed: None,
            board: Board::default(),
            turns: Vec::new(),
            player: Some(Color::White),
            flip: false,
            selected: None,
            promotion: None,
            preview: None,
            level: 1,
            job: None,
            input: String::new(),
            notice: "Выберите фигуру и поле или скажите «е два е четыре».".into(),
        }
    }
}

impl Drop for Chess {
    fn drop(&mut self) {
        self.cancel_search();
    }
}

impl Chess {
    pub fn take_result(&mut self) -> Option<bool> {
        self.completed.take()
    }

    fn end(&self) -> Option<&'static str> {
        match self.board.status() {
            GameStatus::Won if self.board.side_to_move() == Color::White => {
                Some("Мат. Чёрные победили.")
            }
            GameStatus::Won => Some("Мат. Белые победили."),
            GameStatus::Drawn if !self.board.generate_moves(|_| true) => Some("Ничья. Пат."),
            GameStatus::Drawn => Some("Ничья по правилу пятидесяти ходов."),
            _ if bare_material(&self.board) => Some("Ничья. Недостаточно материала."),
            _ if self
                .turns
                .iter()
                .rev()
                .take(self.board.halfmove_clock() as usize)
                .filter(|t| t.before.same_position(&self.board))
                .nth(1)
                .is_some() =>
            {
                Some("Ничья. Троекратное повторение.")
            }
            _ => None,
        }
    }

    fn turn_label(&self) -> &'static str {
        if let Some(status) = self.end() {
            return status;
        }
        match (self.board.side_to_move(), self.board.checkers().is_empty()) {
            (Color::White, true) => "Ход белых",
            (Color::Black, true) => "Ход чёрных",
            (Color::White, false) => "Шах. Ход белых",
            (Color::Black, false) => "Шах. Ход чёрных",
        }
    }

    fn engine_turn(&self) -> bool {
        self.player == Some(!self.board.side_to_move()) && self.end().is_none()
    }

    fn cancel_search(&mut self) {
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
            let _ = job.handle.join();
        }
    }

    pub fn stop(&mut self) {
        self.cancel_search();
        self.selected = None;
        self.promotion = None;
        self.notice = "Остановлено. Позиция сохранена.".into();
    }

    fn start_search(&mut self, hint: bool) -> String {
        if let Some(result) = self.end() {
            return result.into();
        }
        if self.job.is_some() {
            return "Уже считаю варианты.".into();
        }
        if self.promotion.is_some() {
            return "Сначала выберите фигуру для превращения.".into();
        }
        self.selected = None;
        self.preview = None;
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let b = self.board.clone();
        let prior = self
            .turns
            .iter()
            .rev()
            .take(b.halfmove_clock() as usize)
            .rev()
            .map(|t| repetition_key(&t.before))
            .collect();
        let ms = LEVELS[self.level].1;
        match thread::Builder::new()
            .name("shiro-chess".into())
            .spawn(move || analyse(&b, prior, ms, &flag))
        {
            Ok(handle) => {
                self.job = Some(Worker {
                    hint,
                    cancel,
                    handle,
                });
                if hint {
                    "Ищу подсказку."
                } else {
                    "Думаю над ходом."
                }
                .into()
            }
            Err(_) => "Не удалось запустить поиск. Можно играть вручную.".into(),
        }
    }

    fn poll(&mut self) -> Option<String> {
        if !self.job.as_ref()?.handle.is_finished() {
            return None;
        }
        let job = self.job.take()?;
        let result = job.handle.join().ok().flatten();
        let response = if let Some(a) =
            result.filter(|a| !a.line.is_empty() && self.board.is_legal(a.line[0]))
        {
            let m = a.line[0];
            let preview = Preview::new(&self.board, &a, job.hint);
            let response = if job.hint {
                format!("Подсказка. {}.", say_move(&self.board, m))
            } else {
                self.play(m, true)
            };
            self.preview = Some(preview);
            response
        } else {
            "Поиск прерван. Позиция сохранена.".into()
        };
        self.notice.clone_from(&response);
        Some(response)
    }

    fn reset_to(&mut self, board: Board, player: Option<Color>) -> String {
        self.stop();
        self.board = board;
        self.turns.clear();
        self.preview = None;
        self.input.clear();
        self.set_player(player)
    }

    fn set_player(&mut self, player: Option<Color>) -> String {
        self.cancel_search();
        self.player = player;
        self.flip = player == Some(Color::Black);
        self.selected = None;
        self.promotion = None;
        let title = match player {
            Some(Color::White) => "Вы играете белыми.",
            Some(Color::Black) => "Вы играете чёрными.",
            None => "Оба цвета под вашим управлением.",
        };
        if self.engine_turn() {
            format!("{title} {}", self.start_search(false))
        } else {
            format!("{title} {}.", self.turn_label().trim_end_matches('.'))
        }
    }

    fn play(&mut self, m: Move, engine: bool) -> String {
        if let Some(result) = self.end() {
            return result.into();
        }
        if !self.board.is_legal(m) {
            return "Недопустимый ход.".into();
        }
        self.cancel_search();
        self.selected = None;
        self.promotion = None;
        self.preview = None;
        let label = if engine { "Мой ход" } else { "Ход" };
        let mut answer = format!("{label} — {}.", say_move(&self.board, m));
        self.turns.push(Turn {
            before: self.board.clone(),
            played: m,
            san: display_san_move(&self.board, m).to_string(),
            uci: display_uci_move(&self.board, m).to_string(),
        });
        self.board.play_unchecked(m);
        if let Some(result) = self.end() {
            if self.board.status() == GameStatus::Won {
                self.completed = self.player.map(|me| me != self.board.side_to_move());
            }
            answer.push(' ');
            answer.push_str(result);
        } else {
            if !self.board.checkers().is_empty() {
                answer.push_str(" Шах.");
            }
            if !engine && self.engine_turn() {
                let started = self.start_search(false);
                if self.job.is_none() {
                    answer.push(' ');
                    answer.push_str(&started);
                }
            }
        }
        answer
    }

    fn undo(&mut self) -> String {
        self.stop();
        let Some(t) = self.turns.pop() else {
            return "Ходов пока нет.".into();
        };
        self.board = t.before;
        if self.player == Some(!self.board.side_to_move()) {
            if let Some(t) = self.turns.pop() {
                self.board = t.before;
            }
        }
        self.preview = None;
        format!("Ход отменён. {}.", self.turn_label().trim_end_matches('.'))
    }

    fn try_pair(&mut self, from: Square, to: Square, promo: Option<Piece>) -> String {
        if let Some(m) = coordinate_move(&self.board, from, to, promo) {
            return self.play(m, false);
        }
        if promo.is_none() && coordinate_move(&self.board, from, to, Some(Piece::Queen)).is_some() {
            self.cancel_search();
            self.preview = None;
            self.promotion = Some((from, to));
            self.selected = None;
            return "Превращение. Выберите ферзя, ладью, слона или коня.".into();
        }
        "Так ходить нельзя. Выберите другое поле.".into()
    }

    pub fn command(&mut self, text: &str) -> String {
        let answer = self.respond(text);
        self.notice.clone_from(&answer);
        answer
    }

    fn respond(&mut self, text: &str) -> String {
        let raw = text.trim().trim_end_matches(['.', '!', '?']);
        if raw.len() > 512 {
            return "Слишком длинная команда.".into();
        }
        if raw.contains('/') {
            let fen = raw
                .strip_prefix("fen ")
                .or_else(|| raw.strip_prefix("FEN "))
                .unwrap_or(raw);
            if fen.is_ascii() && fen.matches('/').count() == 7 {
                if let Ok(board) = Board::from_fen(fen, false) {
                    return self.reset_to(board, None);
                }
            }
            return "Не получается прочитать FEN. Позиция не изменилась.".into();
        }
        let txt = normalized(raw);
        let txt = txt
            .strip_prefix("широ")
            .or_else(|| txt.strip_prefix("shiro"))
            .filter(|s| s.starts_with([' ', ',']))
            .map(|s| s.trim_start_matches([' ', ',']))
            .unwrap_or(&txt);
        let t = txt.strip_prefix("шахматы ").unwrap_or(txt).trim();
        if matches!(
            t,
            "стоп" | "пауза" | "остановись" | "останови поиск" | "отмени поиск"
        ) {
            self.stop();
            return self.notice.clone();
        }
        if matches!(
            t,
            "отмена"
                | "отмени ход"
                | "верни ход"
                | "ход назад"
                | "назад"
                | "откат"
                | "отменить ход"
        ) {
            return self.undo();
        }
        if matches!(
            t,
            "переверни" | "перевернуть" | "поверни доску" | "переверни доску"
        ) {
            self.flip = !self.flip;
            self.selected = None;
            return "Доска повёрнута.".into();
        }
        if matches!(
            t,
            "подсказка"
                | "подскажи"
                | "подскажи ход"
                | "лучший ход"
                | "подскажи лучший ход"
                | "посоветуй ход"
                | "какой ход"
                | "какой ход сделать"
                | "какой ход лучше"
                | "оцени позицию"
                | "анализ"
                | "анализ позиции"
                | "проанализируй позицию"
        ) {
            return self.start_search(true);
        }
        if matches!(
            t,
            "сделай ход"
                | "твой ход"
                | "ход широ"
                | "ходи"
                | "сыграй ход"
                | "продолжить"
                | "продолжай"
        ) {
            return self.start_search(false);
        }
        if matches!(t, "последний ход" | "какой был ход") {
            return self.turns.last().map_or_else(
                || "Ходов пока нет.".into(),
                |v| format!("Последний ход — {}.", say_move(&v.before, v.played)),
            );
        }
        if matches!(
            t,
            "чей ход" | "позиция" | "шахматы" | "статус" | "открой шахматы" | "играть в шахматы"
        ) {
            return format!("{}.", self.turn_label().trim_end_matches('.'));
        }
        let player = if t.contains("вдвоем") || t.contains("два игрока") || t == "ручной режим"
        {
            Some(None)
        } else if t.contains("черн") {
            Some(Some(Color::Black))
        } else if t.contains("белы") {
            Some(Some(Color::White))
        } else {
            None
        };
        if t.starts_with("новая партия")
            || t.starts_with("новая игра")
            || t.starts_with("начни партию")
            || t.starts_with("начни новую партию")
            || t.starts_with("начать партию")
            || matches!(
                t,
                "заново" | "сначала" | "новую партию" | "сыграем в шахматы"
            )
        {
            return self.reset_to(Board::default(), player.unwrap_or(self.player));
        }
        if let Some(side) = player.filter(|_| {
            !t.split_whitespace()
                .any(|w| matches!(w, "не" | "чем" | "какой" | "что" | "почему" | "как"))
        }) {
            if t.starts_with("играй ") || t.starts_with("широ играй ") {
                return self.set_player(side.map(|c| !c));
            }
            return self.set_player(side);
        }
        if let Some(status) = self.end() {
            return status.into();
        }
        if self.job.as_ref().is_some_and(|j| !j.hint) {
            return "Сейчас мой ход. Чтобы прервать поиск, скажите «стоп».".into();
        }
        if let Some((from, to)) = self.promotion {
            if let Some(p) = piece_name(t.trim_start_matches("в ")).filter(|p| PROMOS.contains(p))
            {
                return self.try_pair(from, to, Some(p));
            }
        }
        if let Some(coords) = spoken(t) {
            return match coords {
                Spoken::Destination { piece, to } => {
                    let side = self.board.side_to_move();
                    let mut source = None;
                    let ambiguous = self.board.generate_moves_for(
                        self.board.colored_pieces(side, piece),
                        |moves| {
                            for m in moves {
                                if destination(&self.board, m) != to {
                                    continue;
                                }
                                if source.is_some_and(|s| s != m.from) {
                                    return true;
                                }
                                source = Some(m.from);
                            }
                            false
                        },
                    );
                    if ambiguous {
                        "Так могут пойти несколько фигур. Назовите оба поля.".into()
                    } else if let Some(from) = source {
                        self.try_pair(from, to, None)
                    } else {
                        "Эта фигура не может туда пойти.".into()
                    }
                }
                Spoken::Castle { long } => {
                    let rank = Rank::First.relative_to(self.board.side_to_move());
                    let target = Square::new(if long { File::C } else { File::G }, rank);
                    let from = Square::new(File::E, rank);
                    if self.board.piece_on(from) != Some(Piece::King) {
                        return "Рокировка невозможна.".into();
                    }
                    self.try_pair(from, target, None)
                }
                Spoken::Pair {
                    from,
                    to,
                    promotion,
                    named,
                } => {
                    if named.is_some() && self.board.piece_on(from) != named {
                        "На исходном поле нет такой фигуры.".into()
                    } else {
                        self.try_pair(from, to, promotion)
                    }
                }
            };
        }
        if raw.is_ascii() {
            if let Ok(m) = parse_san_move(&self.board, raw) {
                return self.play(m, false);
            }
        }
        "Назовите оба поля, например «е два е четыре», или попросите подсказку.".into()
    }
}

// All six silhouettes are built in a 32-unit square. An outline pass beneath
// the overlapping convex parts keeps a single clean contour at small sizes.
fn draw_piece(p: &Painter, center: Pos2, size: f32, piece: Piece, color: Color) {
    let unit = size / 32.0;
    let at = |x: f32, y: f32| center + vec2(x - 16., y - 16.) * unit;
    let white = color == Color::White;
    let (ink, rim, detail) = if white {
        (
            Color32::from_rgb(255, 247, 222),
            Color32::from_rgb(28, 48, 65),
            Color32::from_rgb(72, 97, 119),
        )
    } else {
        (
            Color32::from_rgb(26, 35, 57),
            Color32::from_rgb(9, 20, 34),
            Color32::from_rgb(151, 181, 208),
        )
    };
    let width = if piece == Piece::Pawn { 7.1 } else { 9.3 };
    p.rect_filled(
        Rect::from_min_max(at(15.7 - width, 26.), at(16.5 + width, 29.4)),
        4,
        Color32::from_black_alpha(53),
    );
    for pass in [true, false] {
        let stroke = if pass {
            Stroke::new((1.6 * unit).max(1.), rim)
        } else {
            Stroke::NONE
        };
        let fill = if pass { rim } else { ink };
        let poly = |v: &[(f32, f32)]| {
            p.add(Shape::convex_polygon(
                v.iter().map(|&(x, y)| at(x, y)).collect(),
                fill,
                stroke,
            ));
        };
        let oval = |x, y, r| {
            p.circle(at(x, y), r * unit, fill, stroke);
        };
        let bar = |x0, y0, x1, y1| {
            p.rect(
                Rect::from_min_max(at(x0, y0), at(x1, y1)),
                1,
                fill,
                stroke,
                egui::StrokeKind::Middle,
            );
        };
        poly(&[
            (17. - width, 24.),
            (15. + width, 24.),
            (16. + width, 26.),
            (16. + width, 27.5),
            (16. - width, 27.5),
            (16. - width, 26.),
        ]);
        let waist = if piece == Piece::Pawn { 2.7 } else { 4.7 };
        poly(&[
            (16. - waist, 14.),
            (16. + waist, 14.),
            (16. + width - 3., 24.5),
            (19. - width, 24.5),
        ]);
        match piece {
            Piece::Pawn => {
                oval(16., 11., 5.2);
                bar(11.4, 15., 20.6, 16.7);
            }
            Piece::Knight => {
                poly(&[
                    (9., 23.8),
                    (14., 15.5),
                    (14., 7.),
                    (19., 6.),
                    (23., 10.),
                    (25., 17.),
                    (24., 24.5),
                ]);
                poly(&[
                    (5., 15.),
                    (10., 7.),
                    (15., 6.),
                    (18., 11.),
                    (16., 15.),
                    (8., 18.),
                    (5., 17.),
                ]);
                poly(&[(10., 10.), (10., 3.5), (15., 8.)]);
                poly(&[(14., 8.), (15., 3.), (19., 8.)]);
            }
            Piece::Rook => {
                bar(8., 8.8, 24., 13.);
                for x in [8., 14., 20.] {
                    bar(x, 5., x + 4., 10.);
                }
                poly(&[(8., 12.), (24., 12.), (20.6, 16.), (11.4, 16.)]);
                bar(9.5, 22., 22.5, 24.5);
            }
            Piece::Bishop => {
                oval(16., 12., 6.);
                poly(&[(10., 12.), (11.6, 8.), (16., 4.2), (20.4, 8.), (22., 12.)]);
                oval(16., 4., 1.65);
                bar(9.7, 16.4, 22.3, 18.4);
            }
            Piece::Queen => {
                for (x, y, spread) in [
                    (5.4, 8.2, 7.),
                    (10.3, 5.4, 4.),
                    (16., 4., 0.),
                    (21.7, 5.4, -4.),
                    (26.6, 8.2, -7.),
                ] {
                    poly(&[
                        (x, y),
                        (19.4 - spread * 0.6, 17.),
                        (12.6 - spread * 0.6, 17.),
                    ]);
                    oval(x, y, 1.6);
                }
                bar(9., 15.7, 23., 18.2);
            }
            Piece::King => {
                bar(15., 2., 17., 10.);
                bar(12.6, 4.1, 19.4, 6.);
                oval(11.6, 12.5, 4.8);
                oval(20.4, 12.5, 4.8);
                poly(&[
                    (7., 13.),
                    (14., 10.),
                    (18., 10.),
                    (25., 13.),
                    (21., 19.),
                    (11., 19.),
                ]);
            }
        }
    }
    let line = |ps: &[(f32, f32)]| {
        p.add(Shape::line(
            ps.iter().map(|&(x, y)| at(x, y)).collect(),
            Stroke::new((unit * 1.1).max(0.7), detail),
        ));
    };
    line(&[(17.8 - width, 24.3), (14.2 + width, 24.3)]);
    match piece {
        Piece::Knight => {
            p.circle_filled(at(11.8, 10.), unit, detail);
            p.circle_filled(at(7.7, 14.9), unit * 0.65, detail);
            line(&[(10., 17.), (15., 14.), (16., 11.7)]);
            line(&[(17., 7.), (21.2, 11.2), (23., 17.7)]);
        }
        Piece::Rook => line(&[(10., 12.7), (22., 12.7)]),
        Piece::Bishop => {
            line(&[(19.9, 8.), (15.4, 12.8)]);
            line(&[(10.7, 17.3), (21.3, 17.3)]);
        }
        Piece::Queen => line(&[(10., 16.5), (22., 16.5)]),
        Piece::King => {
            line(&[(10.5, 17.), (16., 16.), (21.5, 17.)]);
            line(&[(14.1, 9.3), (16., 11.4), (17.9, 9.3)]);
        }
        Piece::Pawn => line(&[(12.6, 16.), (19.4, 16.)]),
    }
}

#[derive(Clone, Copy)]
struct Grid {
    rect: Rect,
    flip: bool,
}

impl Grid {
    fn tile(self) -> f32 {
        self.rect.width() * 0.125
    }
    fn at(self, p: Pos2) -> Option<Square> {
        let xy = (p - self.rect.min) / self.tile();
        if !(0.0..8.).contains(&xy.x) || !(0.0..8.).contains(&xy.y) {
            return None;
        }
        let (x, y) = (xy.x as usize, xy.y as usize);
        let (f, r) = if self.flip { (7 - x, y) } else { (x, 7 - y) };
        Some(Square::new(File::index(f), Rank::index(r)))
    }
    fn cell(self, s: Square) -> Rect {
        let (f, r) = (s.file() as usize, s.rank() as usize);
        let (x, y) = if self.flip { (7 - f, r) } else { (f, 7 - r) };
        Rect::from_min_size(
            self.rect.min + vec2(x as f32, y as f32) * self.tile(),
            egui::Vec2::splat(self.tile()),
        )
    }
}

impl Chess {
    fn click(&mut self, square: Square) -> Option<String> {
        if self.end().is_some() || self.job.as_ref().is_some_and(|j| !j.hint) {
            return None;
        }
        if self.board.color_on(square) == Some(self.board.side_to_move()) {
            self.selected = (self.selected != Some(square)).then_some(square);
            return None;
        }
        let from = self.selected?;
        Some(self.try_pair(from, square, None))
    }

    fn board_ui(&mut self, ui: &mut Ui, size: f32) -> Option<String> {
        let (outer, response) =
            ui.allocate_exact_size(egui::Vec2::splat(size), Sense::click_and_drag());
        let grid = Grid {
            rect: outer.shrink((0.034 * size).clamp(10., 18.)),
            flip: self.flip,
        };
        let tile = grid.tile();
        let pointer = response.interact_pointer_pos();
        let hover = response.hover_pos().and_then(|p| grid.at(p));
        let mut answer = None;
        if response.secondary_clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.selected = None;
            self.promotion = None;
        }
        let locked = self.job.as_ref().is_some_and(|j| !j.hint) || self.end().is_some();
        if self.promotion.is_none() && !locked {
            if response.drag_started_by(egui::PointerButton::Primary) {
                self.selected = ui
                    .input(|i| i.pointer.press_origin())
                    .and_then(|p| grid.at(p))
                    .filter(|&s| self.board.color_on(s) == Some(self.board.side_to_move()));
            }
            if response.clicked()
                || (response.drag_stopped_by(egui::PointerButton::Primary)
                    && self.selected.is_some())
            {
                if let Some(square) = pointer.and_then(|p| grid.at(p)) {
                    answer = self.click(square);
                } else {
                    self.selected = None;
                }
            }
        }
        if !locked && hover.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }

        let mut legal = [false; 64];
        if let Some(from) = self.selected {
            self.board.generate_moves_for(from.bitboard(), |moves| {
                for m in moves {
                    legal[destination(&self.board, m) as usize] = true;
                }
                false
            });
        }
        let p = ui.painter_at(outer);
        let dragging = response.dragged_by(egui::PointerButton::Primary) && self.selected.is_some();
        p.rect_filled(outer, 12, PANEL);
        let last = self
            .turns
            .last()
            .map(|t| [t.played.from, destination(&t.before, t.played)]);
        let label = egui::FontId::monospace((tile * 0.22).clamp(9., 13.));
        for s in Square::ALL {
            let cell = grid.cell(s);
            let dark = (s.file() as usize + s.rank() as usize) % 2 == 0;
            let fill = if dark {
                Color32::from_rgb(88, 119, 140)
            } else {
                Color32::from_rgb(190, 214, 213)
            };
            p.rect_filled(cell, 0, fill);
            if last.is_some_and(|ss| ss.contains(&s)) {
                p.rect_filled(cell, 0, Color32::from_rgba_unmultiplied(151, 117, 247, 126));
            }
            if !self.board.checkers().is_empty() && self.board.king(self.board.side_to_move()) == s
            {
                p.rect_filled(cell.shrink(1.), 4, ALERT);
            }
            if Some(s) == self.selected {
                p.rect_filled(cell, 0, MINT);
            } else if Some(s) == hover && !locked {
                p.rect_stroke(
                    cell.shrink(1.),
                    3,
                    Stroke::new(2.0_f32, MINT),
                    egui::StrokeKind::Inside,
                );
            }
            if let Some(piece) = self.board.piece_on(s) {
                if !dragging || self.selected != Some(s) {
                    draw_piece(
                        &p,
                        cell.center(),
                        tile * 0.96,
                        piece,
                        self.board.color_on(s).unwrap(),
                    );
                }
            }
            if legal[s as usize] {
                if self.board.piece_on(s).is_some() {
                    p.circle_stroke(cell.center(), tile * 0.44, Stroke::new(tile * 0.063, MINT));
                } else {
                    p.circle_filled(cell.center(), tile * 0.115, Color32::from_rgb(22, 101, 105));
                }
            }
            if s.file() == if self.flip { File::H } else { File::A } {
                p.text(
                    pos2((cell.left() + outer.left()) * 0.5, cell.center().y),
                    egui::Align2::CENTER_CENTER,
                    s.rank().to_string(),
                    label.clone(),
                    MUTED,
                );
            }
            if s.rank() == if self.flip { Rank::Eighth } else { Rank::First } {
                p.text(
                    pos2(cell.center().x, (cell.bottom() + outer.bottom()) * 0.5),
                    egui::Align2::CENTER_CENTER,
                    s.file().to_string(),
                    label.clone(),
                    MUTED,
                );
            }
        }
        if let Some(m) = self.preview.as_ref().and_then(|s| s.hint) {
            if self.selected.is_none() && self.promotion.is_none() {
                let from = grid.cell(m.from).center();
                let to = grid.cell(destination(&self.board, m)).center();
                let v = (to - from).normalized();
                let a = from + v * (0.3 * tile);
                let b = to - v * (0.13 * tile);
                let neck = b - v * (0.28 * tile);
                let wing = v.rot90() * (0.17 * tile);
                let color = Color32::from_rgb(0, 136, 110);
                p.line_segment([a, neck], Stroke::new(tile * 0.11, color));
                p.add(Shape::convex_polygon(
                    vec![b, neck - wing, neck + wing],
                    color,
                    Stroke::NONE,
                ));
            }
        }
        if dragging {
            if let Some((pos, piece)) =
                pointer.zip(self.selected.and_then(|s| self.board.piece_on(s)))
            {
                draw_piece(&p, pos, tile, piece, self.board.side_to_move());
            }
        }
        if let Some((from, to)) = self.promotion {
            p.rect_filled(grid.rect, 0, Color32::from_black_alpha(165));
            let c = grid.rect.center();
            p.text(
                c - vec2(0., tile * 0.9),
                egui::Align2::CENTER_CENTER,
                "Выберите фигуру",
                egui::FontId::proportional((tile * 0.36).clamp(12., 19.)),
                Color32::WHITE,
            );
            for (idx, piece) in PROMOS.into_iter().enumerate() {
                let center = c + vec2((idx as f32 - 1.5) * tile * 1.22, 0.);
                let rect = Rect::from_center_size(center, egui::Vec2::splat(tile * 1.1));
                let hovered = response.hover_pos().is_some_and(|m| rect.contains(m));
                p.rect_filled(rect, 7, if hovered { MINT } else { MUTED });
                draw_piece(&p, center, tile, piece, self.board.side_to_move());
                if response.clicked() && pointer.is_some_and(|m| rect.contains(m)) {
                    answer = Some(self.try_pair(from, to, Some(piece)));
                }
            }
            p.text(
                c + vec2(0., tile * 0.9),
                egui::Align2::CENTER_CENTER,
                "Esc — отмена",
                egui::FontId::proportional(12.),
                MUTED,
            );
        }
        answer
    }
}

fn panel(ui: &mut Ui, show: impl FnOnce(&mut Ui)) {
    let width = ui.available_width();
    egui::Frame::new()
        .fill(PANEL)
        .corner_radius(11)
        .inner_margin(12)
        .show(ui, |ui| {
            ui.set_width((width - 24.).max(1.));
            show(ui);
        });
}

impl Chess {
    fn controls(&mut self, ui: &mut Ui, output: &mut Option<String>) {
        ui.spacing_mut().button_padding = vec2(6., 4.);
        ui.spacing_mut().item_spacing = vec2(6., 4.);
        ui.spacing_mut().interact_size.y = 24.;
        panel(ui, |ui| {
            ui.label(RichText::new("Вы играете").color(MUTED).size(12.));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 3.;
                for (side, title) in [
                    (Some(Color::White), "Белыми"),
                    (Some(Color::Black), "Чёрными"),
                    (None, "Вдвоём"),
                ] {
                    if ui.selectable_label(self.player == side, title).clicked()
                        && self.player != side
                    {
                        *output = Some(self.set_player(side));
                    }
                }
            });
            ui.add_space(4.);
            ui.label(RichText::new("Лимит поиска").color(MUTED).size(12.));
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 3.;
                for (i, (label, ms)) in LEVELS.iter().enumerate() {
                    ui.selectable_value(&mut self.level, i, *label)
                        .on_hover_text(format!("До {ms} мс на поиск"));
                }
            });
            ui.add_space(6.);
            if let Some(job) = self.job.as_ref() {
                let hint = job.hint;
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(if hint {
                        "Анализирую…"
                    } else {
                        "Думаю…"
                    });
                    if ui.button("Стоп").clicked() {
                        *output = Some(self.command("стоп"));
                    }
                });
            } else {
                let can_start = self.end().is_none() && self.promotion.is_none();
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .add_enabled(
                            can_start,
                            egui::Button::new(RichText::new("Подсказка").color(MINT)),
                        )
                        .clicked()
                    {
                        *output = Some(self.start_search(true));
                    }
                    if ui
                        .add_enabled(can_start, egui::Button::new("Ход Широ"))
                        .on_hover_text("Сделать один ход за текущую сторону")
                        .clicked()
                    {
                        *output = Some(self.start_search(false));
                    }
                });
            }
            ui.add_space(3.);
            ui.horizontal(|ui| {
                let field = ui.add(
                    egui::TextEdit::singleline(&mut self.input)
                        .desired_width((ui.available_width() - 57.).max(40.))
                        .char_limit(512)
                        .hint_text("e2e4, Nf3 или FEN"),
                );
                if (field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                    || ui.button("Ход").clicked()
                {
                    let entry = std::mem::take(&mut self.input);
                    if !entry.is_empty() {
                        *output = Some(self.command(&entry));
                        field.request_focus();
                    }
                }
            });
        });
        ui.add_space(3.);
        panel(ui, |ui| {
            if let Some(preview) = &self.preview {
                let label = if preview.hint.is_some() {
                    "Подсказка"
                } else {
                    "Расчёт до хода Широ"
                };
                ui.label(RichText::new(label).color(LILAC).strong());
                ui.label(RichText::new(&preview.line).monospace().color(MINT));
                ui.label(&preview.score);
                ui.label(RichText::new(&preview.stats).color(MUTED).size(11.));
                ui.add_space(4.);
            }
            ui.label(&self.notice);
        });
        if self.turns.is_empty() {
            ui.add_space(3.);
            panel(ui, |ui| {
                ui.label(RichText::new("Управление").color(LILAC).strong());
                ui.label("Для рокировки передвиньте короля на два поля или скажите «короткая рокировка».");
                ui.add_space(3.);
                ui.label(
                    RichText::new("Чтобы разобрать позицию, вставьте FEN в поле хода.")
                        .color(MUTED),
                );
            });
            return;
        }
        ui.add_space(3.);
        panel(ui, |ui| {
            ui.label(RichText::new("Ходы партии").color(MUTED).size(12.));
            ui.spacing_mut().interact_size.y = ui.text_style_height(&egui::TextStyle::Monospace);
            let row_height = ui
                .text_style_height(&egui::TextStyle::Monospace)
                .max(ui.spacing().interact_size.y);
            let height =
                (row_height + ui.spacing().item_spacing.y) * 4. - ui.spacing().item_spacing.y;
            egui::ScrollArea::vertical()
                .id_salt("shiro-chess-log")
                .max_height(height)
                .stick_to_bottom(true)
                .show_rows(ui, row_height, self.turns.len(), |ui, range| {
                    for i in range {
                        let t = &self.turns[i];
                        ui.horizontal(|ui| {
                            let dots = if t.before.side_to_move() == Color::White {
                                "."
                            } else {
                                "..."
                            };
                            let n = format!("{}{}", t.before.fullmove_number(), dots);
                            ui.label(RichText::new(format!("{n:<6}")).color(MUTED).monospace());
                            let color = if i + 1 == self.turns.len() {
                                MINT
                            } else {
                                ui.visuals().text_color()
                            };
                            ui.label(
                                RichText::new(format!("{:<7}", t.san))
                                    .color(color)
                                    .monospace(),
                            );
                            ui.label(RichText::new(&t.uci).monospace().color(MUTED));
                        });
                    }
                });
        });
    }

    pub fn ui(&mut self, ui: &mut Ui) -> Option<String> {
        let mut output = self.poll();
        let height = ui.available_height();
        egui::ScrollArea::vertical()
            .id_salt("shiro-chess")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Шахматы").strong().size(20.));
                    let status_color = if self.board.checkers().is_empty() {
                        MINT
                    } else {
                        ALERT
                    };
                    ui.label(RichText::new(self.turn_label()).color(status_color));
                    ui.add_space(6.);
                    if ui.button("Новая партия").clicked() {
                        output = Some(self.reset_to(Board::default(), self.player));
                    }
                    if ui
                        .add_enabled(!self.turns.is_empty(), egui::Button::new("Назад"))
                        .clicked()
                    {
                        output = Some(self.undo());
                    }
                    if ui.button("Повернуть").clicked() {
                        self.flip = !self.flip;
                    }
                });
                ui.add_space(8.);
                let width = ui.available_width();
                if width >= 584. {
                    let size = (width - 251.).min((height - 50.).clamp(330., 740.));
                    ui.horizontal_top(|ui| {
                        if let Some(result) = self.board_ui(ui, size) {
                            output = Some(result);
                        }
                        ui.vertical(|ui| {
                            self.controls(ui, &mut output);
                        });
                    });
                } else {
                    if let Some(result) = self.board_ui(ui, width.max(72.)) {
                        output = Some(result);
                    }
                    ui.add_space(5.);
                    self.controls(ui, &mut output);
                }
            });
        if self.job.is_some() {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
        if let Some(reply) = &output {
            self.notice.clone_from(reply);
            ui.ctx().request_repaint();
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manual() -> Chess {
        let mut game = Chess::default();
        game.command("игра вдвоём");
        assert!(game.player.is_none());
        game
    }

    fn play_all(game: &mut Chess, moves: &str) {
        for command in moves.split_whitespace() {
            let before = game.turns.len();
            let answer = game.command(command);
            assert_eq!(game.turns.len(), before + 1, "{command}: {answer}");
        }
    }

    #[test]
    fn russian_moves_are_unambiguous_and_checked() {
        for cmd in [
            "е два е четыре",
            "Е2 — Е4",
            "e2e4",
            "е2 на e4",
            "Широ, сходи с Е два на е четыре!",
            "пешка е два е четыре",
        ] {
            assert!(looks_like_move(cmd), "{cmd}");
            let mut g = manual();
            g.command(cmd);
            assert_eq!(g.board.piece_on(Square::E4), Some(Piece::Pawn), "{cmd}");
            assert_eq!(g.turns[0].uci, "e2e4");
        }
        let mut g = manual();
        for bad in [
            "не ходи е два е четыре",
            "e2e4q",
            "e2e4а",
            "e2 e4 e5",
            "e1e2",
            "конь е два е четыре",
            "е девять е четыре",
        ] {
            g.command(bad);
            assert_eq!(g.board, Board::default(), "{bad}");
        }
        for cmd in [
            "е два е четыре",
            "е семь е пять",
            "жэ один эф три",
            "бэ восемь цэ шесть",
            "Bb5",
        ] {
            g.command(cmd);
        }
        assert_eq!(g.turns.len(), 5);
        assert_eq!(g.turns[4].uci, "f1b5");
    }

    #[test]
    fn piece_and_destination_require_a_unique_source() {
        let mut game = manual();
        game.command("Широ, сходи конём на эф три");
        assert_eq!(game.turns[0].uci, "g1f3");
        game.command("7k/8/8/8/8/2N3N1/8/K7 w - - 0 1");
        assert!(game.command("конь е четыре").contains("оба поля"));
        assert!(game.turns.is_empty());
        game.command("конь цэ три е четыре");
        assert_eq!(game.turns[0].uci, "c3e4");
        assert!(game.command("Shiro, посоветуй ход").contains("подсказку"));
        game.stop();
    }

    #[test]
    fn castle_uses_standard_uci_both_sides() {
        let mut g = manual();
        g.command("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        g.command("e1h1");
        assert!(g.turns.is_empty());
        g.command("e1g1");
        assert_eq!(g.board.king(Color::White), Square::G1);
        assert_eq!(g.board.piece_on(Square::F1), Some(Piece::Rook));
        assert_eq!(g.turns[0].uci, "e1g1");
        g.command("Длинная рокировка");
        assert_eq!(g.board.king(Color::Black), Square::C8);
        assert_eq!(g.turns[1].uci, "e8c8");
        g.command("назад");
        g.command("O-O-O");
        assert_eq!(g.turns[1].san, "O-O-O");
        g.command("3kr3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
        g.command("короткая рокировка");
        assert!(g.turns.is_empty());
    }

    #[test]
    fn en_passant_pin_and_repetition_key() {
        let mut g = manual();
        play_all(&mut g, "e2e4 a7a6 e4e5 d7d5");
        let before = g.board.clone();
        assert_ne!(repetition_key(&before), before.hash_without_ep());
        play_all(&mut g, "e5d6");
        assert!(g.board.piece_on(Square::D5).is_none());
        assert_eq!(g.turns.last().unwrap().san, "exd6");
        g.undo();
        assert_eq!(before, g.board);
        g.command("4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        g.command("e5d6");
        assert!(g.turns.is_empty());
        assert_eq!(repetition_key(&g.board), g.board.hash_without_ep());
    }

    #[test]
    fn promotions_allow_underpromotion_and_voice_followup() {
        let mut g = manual();
        for (command, expected) in [
            ("a7a8r", Piece::Rook),
            ("a7a8b", Piece::Bishop),
            ("а семь а восемь в коня", Piece::Knight),
            ("a7a8q", Piece::Queen),
        ] {
            g.command("7k/P7/8/8/8/8/8/7K w - - 0 1");
            g.command(command);
            assert_eq!(g.board.piece_on(Square::A8), Some(expected), "{command}");
        }
        g.command("7k/P7/8/8/8/8/8/7K w - - 0 1");
        g.command("а семь а восемь");
        assert!(g.promotion.is_some());
        assert!(g.turns.is_empty());
        g.command("в коня");
        assert_eq!(g.turns[0].uci, "a7a8n");
    }

    #[test]
    fn initiative_only_for_checkmate_against_one_player() {
        for (player, expected) in [
            (Some(Color::White), Some(false)),
            (Some(Color::Black), Some(true)),
            (None, None),
        ] {
            let mut game = manual();
            play_all(&mut game, "f2f3 e7e5 g2g4");
            game.player = player;
            let m = coordinate_move(&game.board, Square::D8, Square::H4, None).unwrap();
            game.play(m, player == Some(Color::White));
            assert_eq!(game.take_result(), expected);
            assert_eq!(game.take_result(), None);
        }
    }

    #[test]
    fn final_positions_are_locked_and_undoable() {
        let mut g = manual();
        for _ in 0..2 {
            play_all(&mut g, "g1f3 g8f6 f3g1 f6g8");
        }
        assert_eq!(g.end(), Some("Ничья. Троекратное повторение."));
        g.command("e2e4");
        assert_eq!(g.turns.len(), 8);
        g.undo();
        assert!(g.end().is_none());
        for (fen, outcome) in [
            ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "Пат"),
            ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "Мат"),
            ("7k/8/6K1/8/8/8/8/8 b - - 0 1", "материала"),
            ("7k/8/6K1/8/8/8/8/1R6 b - - 100 80", "пятидесяти"),
        ] {
            let s = g.command(fen);
            assert!(s.contains(outcome), "{s}");
            assert!(g.end().is_some());
        }
        let old = g.board.clone();
        g.command("8/8/8/8/8/8/8/8 w - - 0 1");
        assert_eq!(old, g.board);
    }

    #[test]
    fn forced_mate_and_winning_capture() {
        let mut g = manual();
        play_all(&mut g, "f2f3 e7e5 g2g4");
        let answer = analyse(&g.board, vec![], 250, &AtomicBool::new(false)).unwrap();
        assert_eq!(answer.line[0].to_string(), "d8h4");
        assert_eq!(answer.score_white, -MATE + 1);
        g.command("4k3/8/8/8/3q4/8/3R4/4K3 w - - 0 1");
        let answer = analyse(&g.board, vec![], 140, &AtomicBool::new(false)).unwrap();
        assert_eq!(answer.line[0].to_string(), "d2d4");
        for m in answer.line {
            assert!(g.board.try_play(m).is_ok());
        }
    }

    fn await_reply(g: &mut Chess) -> String {
        let start = Instant::now();
        while start.elapsed().as_secs() < 5 {
            if let Some(reply) = g.poll() {
                return reply;
            }
            thread::yield_now();
        }
        panic!("No response from chess worker");
    }

    #[test]
    fn cancellation_hints_and_full_turn_undo() {
        let mut g = Chess::default();
        g.command("e2e4");
        g.stop();
        assert!(g.job.is_none() && g.poll().is_none());
        assert_eq!(g.turns.len(), 1);
        g.undo();
        assert_eq!(g.board, Board::default());
        g.level = 0;
        g.command("подсказка");
        assert!(await_reply(&mut g).contains("Подсказка"));
        assert!(g.turns.is_empty());
        assert!(g.preview.as_ref().unwrap().hint.is_some());
        g.command("е два е четыре");
        await_reply(&mut g);
        assert_eq!(g.turns.len(), 2);
        g.undo();
        assert_eq!(g.board, Board::default());
        g.command("новая партия за чёрных");
        assert!(g.flip);
        await_reply(&mut g);
        assert_eq!(g.board.side_to_move(), Color::Black);
        assert_eq!(g.turns.len(), 1);
    }

    #[test]
    fn pointer_drag_plays_a_legal_move() {
        let ctx = egui::Context::default();
        let mut game = manual();
        let screen = Rect::from_min_size(Pos2::ZERO, vec2(400., 400.));
        let grid = Grid {
            rect: screen.shrink(13.6),
            flip: false,
        };
        let from = grid.cell(Square::E2).center();
        let to = grid.cell(Square::E4).center();
        let press = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        for events in [
            vec![],
            vec![egui::Event::PointerMoved(from), press(from, true)],
            vec![egui::Event::PointerMoved(to)],
            vec![press(to, false)],
        ] {
            let input = egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ctx, |ui| {
                        game.board_ui(ui, 400.);
                    });
            });
        }
        assert_eq!(game.turns.len(), 1);
        assert_eq!(game.turns[0].uci, "e2e4");
    }

    #[test]
    fn grid_roundtrip_both_perspectives_and_headless_ui() {
        for flip in [false, true] {
            let grid = Grid {
                rect: Rect::from_min_size(pos2(13., 19.), vec2(417., 417.)),
                flip,
            };
            for s in Square::ALL {
                assert_eq!(grid.at(grid.cell(s).center()), Some(s));
            }
            assert_eq!(grid.at(grid.rect.max), None);
        }
        let mut g = manual();
        g.click(Square::E2);
        assert!(g.click(Square::E4).is_some());
        let ctx = egui::Context::default();
        for (w, h) in [(760., 580.), (350., 420.), (1240., 800.)] {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(w, h))),
                ..Default::default()
            };
            let out = ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    g.ui(ui);
                });
            });
            assert!(out.shapes.len() > 400);
        }
    }
}

#[cfg(test)]
mod quality {
    use super::*;

    fn perft(b: &Board, depth: usize) -> usize {
        if depth == 0 {
            return 1;
        }
        let mut n = 0;
        b.generate_moves(|group| {
            for m in group {
                let uci = display_uci_move(b, m).to_string();
                assert_eq!(parse_uci_move(b, &uci).ok(), Some(m));
                assert_eq!(
                    coordinate_move(b, m.from, destination(b, m), m.promotion),
                    Some(m)
                );
                let mut child = b.clone();
                child.play_unchecked(m);
                n += perft(&child, depth - 1);
            }
            false
        });
        n
    }

    #[test]
    fn uci_roundtrip_in_opening_and_special_positions() {
        assert_eq!(perft(&Board::default(), 3), 8902);
        for fen in [
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "1k6/6P1/8/3pP3/8/8/8/K7 w - d6 0 1",
            "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        ] {
            let sample: Board = fen.parse().unwrap();
            assert!(perft(&sample, 2) > 0);
        }
    }

    #[test]
    #[ignore = "reproducible search benchmark, use --release --ignored --nocapture"]
    fn games_chess_report() {
        let positions = [
            "",
            "e2e4",
            "e2e4 e7e5 g1f3 b8c6 f1c4",
            "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7 e2e3 e8g8",
            "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6",
            "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
            "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4",
            "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5",
        ];
        let mut runs = vec![];
        let cancel = AtomicBool::new(false);
        for &ms in &[65, 280] {
            for sequence in positions {
                let mut board = Board::default();
                let mut prior = Vec::new();
                for s in sequence.split_whitespace() {
                    prior.push(repetition_key(&board));
                    board.play(parse_uci_move(&board, s).unwrap());
                }
                let start = Instant::now();
                let a = analyse(&board, prior, ms, &cancel).unwrap();
                let elapsed = start.elapsed().as_micros();
                let uci = display_uci_move(&board, a.line[0]).to_string();
                for m in a.line {
                    assert!(board.try_play(m).is_ok());
                }
                runs.push(format!(
                    concat!(
                        "{{\"moves\":\"{}\",\"budget_ms\":{},\"time_us\":{},",
                        "\"legal_uci\":\"{}\",\"depth\":{},\"nodes\":{}}}"
                    ),
                    sequence, ms, elapsed, uci, a.depth, a.nodes
                ));
            }
        }
        let tactics = [
            (
                "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq g3 0 2",
                "mate",
            ),
            ("6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1", "mate"),
            ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", "mate"),
            ("4r1k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", "mate"),
            ("4k3/8/8/8/3q4/8/3R4/4K3 w - - 0 1", "d2d4"),
            ("4k3/3r4/8/3Q4/8/8/8/4K3 b - - 0 1", "d7d5"),
        ];
        let mut solved = 0;
        let mut puzzles = vec![];
        for (fen, expect) in tactics {
            let mut b: Board = fen.parse().unwrap();
            let a = analyse(&b, vec![], 65, &cancel).unwrap();
            let uci = display_uci_move(&b, a.line[0]).to_string();
            b.play(a.line[0]);
            let correct = if expect == "mate" {
                b.status() == GameStatus::Won
            } else {
                uci == expect
            };
            solved += usize::from(correct);
            puzzles.push(format!(
                "{{\"fen\":\"{fen}\",\"expect\":\"{expect}\",\"uci\":\"{uci}\",\"ok\":{correct}}}"
            ));
        }
        println!(
            concat!(
                "GAMES_CHESS {{\"platform\":\"{}-{}\",\"threads\":1,",
                "\"scope\":\"direct_cpu_search_no_thread_start_ui_or_voice\",",
                "\"timed_runs\":[{}],\"elementary_tactics_budget_ms\":65,",
                "\"tactics_solved\":{},\"tactics\":[{}]}}"
            ),
            std::env::consts::OS,
            std::env::consts::ARCH,
            runs.join(","),
            solved,
            puzzles.join(",")
        );
    }
}
