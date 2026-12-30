//! Подсказка о сходстве словоформ. Не выбирает столбцы и не заменяет проверку
//! признаков: валют, номеров, отрицаний, названий показателей или ключа.

const WIDTH: usize = 16384;
const HIDDEN: usize = 12;
const IDS: usize = 12;
const SIZE: usize = 16 + (HIDDEN * 2 + 1) * 4 + WIDTH * HIDDEN;
const DATA: &[u8; SIZE] = include_bytes!("../../../../models/office-inflect.bin");
const COMMON: &[u8; 2482 * 16] = include_bytes!("../../../../models/office-endings.bin");
const _: () = assert!(WIDTH.is_power_of_two());

struct Net<'a> {
    scale: f32,
    offset: [f32; HIDDEN],
    readout: [f32; HIDDEN],
    bias: f32,
    table: &'a [u8],
}

fn unpack(data: &[u8]) -> Option<Net<'_>> {
    if data.len() != SIZE
        || &data[..4] != b"SOI1"
        || u32::from_le_bytes(data[4..8].try_into().ok()?) as usize != WIDTH
        || u16::from_le_bytes(data[8..10].try_into().ok()?) as usize != HIDDEN
        || u16::from_le_bytes(data[10..12].try_into().ok()?) as usize != IDS
    {
        return None;
    }
    let mut header = data[12..SIZE - HIDDEN * WIDTH].chunks_exact(4);
    let mut read = || {
        let value = f32::from_le_bytes(header.next()?.try_into().ok()?);
        (value.is_finite() && value.abs() <= 100.).then_some(value)
    };
    let scale = read()?;
    if !(0.0 < scale && scale <= 1.0) {
        return None;
    }
    let mut offset = [0.; HIDDEN];
    let mut readout = [0.; HIDDEN];
    for number in offset.iter_mut().chain(&mut readout) {
        *number = read()?;
    }
    Some(Net {
        scale,
        offset,
        readout,
        bias: read()?,
        table: &data[SIZE - HIDDEN * WIDTH..],
    })
}

fn h(s: &[&str]) -> usize {
    let mut v = 5381;
    for b in s.iter().flat_map(|s| s.bytes()) {
        v = (v * 33 + b as usize) & (WIDTH - 1);
    }
    v
}

fn parts<'a>(x: &'a str, y: &'a str) -> Option<(&'a str, &'a str, &'a str)> {
    // Вход только из русских строчных букв, каждая занимает два байта.
    if x.len().max(y.len()) > 160
        || !x
            .chars()
            .chain(y.chars())
            .all(|ch| ('а'..='я').contains(&ch))
    {
        return None;
    }
    let n = x.chars().zip(y.chars()).take_while(|(a, b)| a == b).count() * 2;
    if n < 6 || x.len().max(y.len()) - n > 14 || x == y {
        return None;
    }
    let stem = &x[n - 4..n];
    let (a, b) = if x < y {
        (&x[n..], &y[n..])
    } else {
        (&y[n..], &x[n..])
    };
    Some((stem, a, b))
}

fn features(x: &str, y: &str) -> Option<[usize; IDS]> {
    let (stem, a, b) = parts(x, y)?;
    let last = &stem[2..];
    let left = &a[a.len().saturating_sub(4)..];
    let right = &b[b.len().saturating_sub(4)..];
    let lengths = [
        b'#',
        b'0' + (a.len() / 2) as u8,
        b':',
        b'0' + (b.len() / 2) as u8,
    ];
    Some([
        h(&["=", a, ":", b]),
        h(&["^", last, a, ":", b]),
        h(&["^", stem, a, ":", b]),
        h(&["L", a]),
        h(&["R", b]),
        h(&["l", last, a]),
        h(&["r", last, b]),
        h(&[std::str::from_utf8(&lengths).ok()?]),
        h(&["A", left]),
        h(&["B", right]),
        h(&["T", left, "|", right]),
        h(&["D", &a[..a.len().min(4)], "|", &b[..b.len().min(4)]]),
    ])
}

pub(super) fn score(x: &str, y: &str) -> Option<f32> {
    let indexes = features(x, y)?;
    let net = unpack(DATA)?;
    let mut sums = [0_i32; HIDDEN];
    for ix in indexes {
        for (target, w) in sums
            .iter_mut()
            .zip(&net.table[ix * HIDDEN..(ix + 1) * HIDDEN])
        {
            *target += *w as i8 as i32;
        }
    }
    let mut score = net.bias;
    for (j, sum) in sums.iter().enumerate() {
        score += (net.scale * (*sum as f32) + net.offset[j]).max(0.) * net.readout[j];
    }
    Some(score)
}

// Дополнительное подтверждение. По меньшей мере 30 различных именных
// основ в обучении имеют именно эту пару окончаний и последние две буквы
// общей части. Переходы кодируются без хеширования и без коллизий.
fn supported(x: &str, y: &str) -> bool {
    let Some((stem, a, b)) = parts(x, y) else {
        return false;
    };
    let mut sample = [0u8; 16];
    for (offset, term) in [(0, stem), (2, a), (9, b)] {
        for (i, c) in term.chars().enumerate() {
            sample[offset + i] = 1 + (c as u32 - 'а' as u32) as u8;
        }
    }
    let (mut start, mut end) = (0, COMMON.len() / 16);
    while start < end {
        let mid = (start + end) / 2;
        match COMMON[16 * mid..16 * mid + 16].cmp(&sample) {
            std::cmp::Ordering::Less => start = mid + 1,
            std::cmp::Ordering::Greater => end = mid,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

pub(super) fn agrees(x: &str, y: &str) -> bool {
    score(x, y).is_some_and(|s| s >= 7. || (s >= 6.5 && supported(x, y)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn supported_noun_requires_both_kinds_of_evidence() {
        let ordered = COMMON.chunks_exact(16).collect::<Vec<_>>();
        assert!(ordered.windows(2).all(|r| r[0] < r[1]));
        assert!(ordered
            .iter()
            .all(|r| r[0] > 0 && r[1] > 0 && r.iter().all(|b| *b <= 32)));
        for (a, b) in [("мест", "места"), ("билетов", "билеты")] {
            assert!((6.5..7.).contains(&score(a, b).unwrap()));
            assert!(supported(a, b) && supported(b, a));
            assert!(agrees(a, b) && agrees(b, a));
        }
        for (a, b) in [
            ("дом", "доля"),
            ("цена", "ценность"),
            ("коды", "коду1"),
            ("платеж", "платёж"),
        ] {
            assert!(!agrees(a, b));
        }
    }
    #[test]
    fn inflect_rejects_bad_data_and_foreign_or_numeric_words() {
        for n in [0, 4, 12, 15, SIZE - 1] {
            assert!(unpack(&DATA[..n]).is_none());
        }
        for n in 0..12 {
            let mut b = DATA.to_vec();
            b[n] ^= 1;
            assert!(unpack(&b).is_none());
        }
        for n in [12, 16, 16 + 4 * HIDDEN, 16 + 8 * HIDDEN] {
            let mut b = DATA.to_vec();
            b[n..n + 4].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(unpack(&b).is_none());
        }
        for (x, y) in [
            ("три", "то"),
            ("мешок", "мешок2"),
            ("номер", "номеp"),
            ("2", "3"),
            ("", ""),
        ] {
            assert!(score(x, y).is_none());
        }
        assert_eq!(score("платеж", "платежа"), score("платежа", "платеж"));
    }
}
