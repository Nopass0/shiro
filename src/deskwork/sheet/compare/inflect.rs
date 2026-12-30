//! Подсказка о сходстве словоформ. Не выбирает столбцы и не заменяет проверку
//! признаков: валют, номеров, отрицаний, названий показателей или ключа.

const WIDTH: usize = 16384;
const HIDDEN: usize = 12;
const IDS: usize = 12;
const SIZE: usize = 16 + (HIDDEN * 2 + 1) * 4 + WIDTH * HIDDEN;
const DATA: &[u8; SIZE] = include_bytes!("../../../../models/office-inflect.bin");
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

fn features(x: &str, y: &str) -> Option<[usize; IDS]> {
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
    let last = &x[n - 2..n];
    let (a, b) = if x < y {
        (&x[n..], &y[n..])
    } else {
        (&y[n..], &x[n..])
    };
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

#[cfg(test)]
mod tests {
    use super::*;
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
