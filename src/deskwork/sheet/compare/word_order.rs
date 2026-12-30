//! Определение и предмет или действие и дополнение, в обоих порядках.
//! Сопоставляем с колонками, только если сеть и словарь согласны.
//! Office Order, отдельные веса на аннотациях UD Russian GSD, CC BY-SA 4.0.

use super::declension::{self, ADJ, NOUN, PART, VERB};

const N: usize = 2048;
const E: usize = 8;
const H: usize = 24;
const K: usize = 5;
const GATE: f32 = 0.97;
const REV: [usize; K] = [0, 2, 1, 4, 3];
const F: usize = H * (1 + E * 2) + K * (1 + H);
const SIZE: usize = 16 + F * 4 + N * E;

pub(super) const MODEL: &[u8; SIZE] = include_bytes!("../../../../models/office-order.bin");
#[cfg(test)]
pub(super) const CONTROL: &[u8; SIZE] =
    include_bytes!("../../../../tests/deskwork/fixtures/office-order-control.bin");

fn feature(raw: &[u8]) -> usize {
    raw.iter()
        .fold(5381, |h, v| (h * 33 + usize::from(*v)) & (N - 1))
}

fn embed(s: &str, table: &[u8], scale: f32) -> Option<[f32; E]> {
    if !(6..=56).contains(&s.len()) || !s.chars().all(|v| ('а'..='я').contains(&v)) {
        return None;
    }
    let x = s.as_bytes();
    let len = [b'#', b'0' + (s.len() / 2).min(9) as u8];
    let ids = [
        feature(&x[x.len() - 2..]),
        feature(&x[x.len() - 4..]),
        feature(&x[x.len() - 6..]),
        feature(&len),
    ];
    Some(std::array::from_fn(|k| {
        let sum: i32 = ids.iter().map(|i| table[E * i + k] as i8 as i32).sum();
        sum as f32 * scale
    }))
}

fn unpack(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}

fn run(a: [f32; E], b: [f32; E], w: &[u8]) -> [f32; K] {
    let read = |j: usize| unpack(&w[j * 4..]);
    let h: [f32; H] = std::array::from_fn(|i| {
        let start = H + 2 * E * i;
        let s = a
            .iter()
            .chain(&b)
            .enumerate()
            .fold(read(i), |sum, (j, v)| sum + v * read(start + j));
        s.max(0.0)
    });
    let base = (1 + 2 * E) * H;
    let mut r: [f32; K] = std::array::from_fn(|i| {
        let start = base + K + H * i;
        h.iter()
            .enumerate()
            .fold(read(base + i), |sum, (j, v)| sum + v * read(start + j))
    });
    let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in &mut r {
        *v = (*v - max).exp();
    }
    let total = r.iter().sum::<f32>();
    r.map(|v| v / total)
}

// 1, 2 — определение до, после названия. 3, 4 — действие до, после него.
// Отказ (0) ничего не меняет. Отдельно проверяется соответствие заголовку.
pub(super) fn raw(x: &str, y: &str, packed: &[u8]) -> u8 {
    if packed.len() != SIZE || packed[..12] != *b"SOY1\0\x08\x08\x04\x18\x05\0\0" {
        return 0;
    }
    let scale = unpack(&packed[12..]);
    if !(scale > 0. && scale <= 1.) {
        return 0;
    }
    let (w, table) = packed[16..].split_at(F * 4);
    let (Some(a), Some(b)) = (embed(x, table, scale), embed(y, table, scale)) else {
        return 0;
    };
    let p = run(a, b, w);
    let q = run(b, a, w);
    (1..K)
        .find(|&i| p[i] >= GATE && q[REV[i]] >= GATE)
        .unwrap_or_default() as u8
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    #[cfg(test)]
    Strict,
    #[cfg(test)]
    Suffix,
    #[cfg(test)]
    Control,
    Joint,
}

// При однозначной паре сеть не нужна. В остальных случаях допускаем
// только определение с явным окончанием и границами слова, когда
// существительное известно точно, а уточнение отсутствует или омонимично.
pub(super) fn role(x: &str, y: &str, method: Method) -> u8 {
    let tag = |s: &str| declension::pair(s, s).unwrap_or_default().0;
    let (a, b) = (tag(x), tag(y));
    let (word, mask, modifier, action) = match (a, b) {
        (_, NOUN) => (x, a, 1, 3),
        (NOUN, _) => (y, b, 2, 4),
        _ => return 0,
    };
    if mask == VERB {
        return action;
    }
    if mask != 0 && mask & !(ADJ | PART) == 0 {
        return modifier;
    }
    #[cfg(test)]
    if method == Method::Strict {
        return 0;
    }
    if (mask != 0 && (mask & (ADJ | PART) == 0 || mask & VERB != 0))
        || !(10..=56).contains(&word.len())
        || !word.chars().all(|c| ('а'..='я').contains(&c))
        || !["ый", "ий", "ая", "яя", "ые", "ие", "ое", "ее", "ую", "юю"]
            .iter()
            .any(|s| word.ends_with(s))
    {
        return 0;
    }
    let vote = match method {
        #[cfg(test)]
        Method::Strict => 0,
        #[cfg(test)]
        Method::Suffix => modifier,
        #[cfg(test)]
        Method::Control => raw(x, y, CONTROL),
        Method::Joint => raw(x, y, MODEL),
    };
    if vote == modifier {
        modifier
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn word_order_weights_are_bounded_and_symmetric() {
        let yes = ("расходы", "общие");
        assert_eq!(role(yes.0, yes.1, Method::Joint), 2);
        assert_eq!(role(yes.1, yes.0, Method::Joint), 1);
        assert_eq!(role("рулонов", "приняли", Method::Joint), 4);
        assert_eq!(role("приняли", "рулонов", Method::Joint), 3);
        for (a, b) in [
            ("чистый", "доход"),
            ("ночные", "расходы"),
            ("рабочие", "часы"),
        ] {
            assert_eq!(role(a, b, Method::Joint), 1);
            assert_eq!(role(b, a, Method::Joint), 2);
            assert_eq!(role(a, b, Method::Strict), 0);
        }
        assert_eq!(raw(yes.0, yes.1, &MODEL[1..]), 0);
        let mut damaged = MODEL.to_vec();
        for i in 0..12 {
            damaged[i] ^= 1;
            assert_eq!(raw(yes.0, yes.1, &damaged), 0);
            damaged[i] ^= 1;
        }
        for value in [0., -1., f32::NAN, f32::INFINITY] {
            damaged[12..16].copy_from_slice(&value.to_le_bytes());
            assert_eq!(raw(yes.0, yes.1, &damaged), 0);
        }
        for q in [
            "",
            "я",
            "счeт",
            "фактическая2",
            "за",
            "без",
            "налог",
            "2025",
        ] {
            assert_eq!(role(q, "расходы", Method::Joint), 0, "{q}");
        }
        assert_ne!(MODEL, CONTROL);
    }
}
