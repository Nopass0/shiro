//! Две проекции одного заголовка на словарь ролей. Поле и единица проверены
//! до обращения к классификатору. На входе остаются только слова заголовка.

const BUCKETS: usize = 8192;
const KEYS: usize = 35;
const COUNT: usize = 65;
const SIZE: usize = 16 + COUNT * BUCKETS;
const DATA: &[u8; SIZE] = include_bytes!("../../../../models/office-fields.bin");
const _: () = assert!(BUCKETS.is_power_of_two());

struct Matrix<'a> {
    scale: f32,
    weights: &'a [u8],
}

fn read(data: &[u8]) -> Option<Matrix<'_>> {
    if data.len() != SIZE
        || &data[..4] != b"SOF1"
        || u16::from_le_bytes(data[4..6].try_into().ok()?) as usize != BUCKETS
        || u16::from_le_bytes(data[6..8].try_into().ok()?) as usize != COUNT
        || u16::from_le_bytes(data[8..10].try_into().ok()?) as usize != KEYS
        || data[10..12] != [0, 0]
    {
        return None;
    }
    let scale = f32::from_le_bytes(data[12..16].try_into().ok()?);
    (scale > 0. && scale <= 1.).then_some(Matrix {
        scale,
        weights: &data[16..],
    })
}

fn bucket(text: impl Iterator<Item = char>) -> usize {
    let mut h = 5381;
    for ch in text {
        for &byte in ch.encode_utf8(&mut [0; 4]).as_bytes() {
            h = (33 * h + byte as usize) & (BUCKETS - 1);
        }
    }
    h
}

#[derive(Clone, Copy)]
pub(super) struct Class {
    pub(super) id: usize,
    pub(super) score: f32,
}

pub(super) fn predict(words: &[&str], amount: bool) -> Option<Class> {
    let model = read(DATA)?;
    let mut ids = vec![];
    for word in words {
        ids.push(bucket(std::iter::once('=').chain(word.chars())));
        if word.chars().count() <= 2 {
            continue;
        }
        let letters: Vec<_> = std::iter::once('^')
            .chain(word.chars())
            .chain(std::iter::once('$'))
            .collect();
        for n in [3, 4] {
            for gram in letters.windows(n) {
                ids.push(bucket(gram.iter().copied()));
            }
        }
    }
    if ids.is_empty() {
        return None;
    }
    ids.sort_unstable();
    ids.dedup();
    let (start, end) = if amount { (KEYS, COUNT) } else { (0, KEYS) };
    let mut sums = [0_i32; COUNT];
    for id in &ids {
        let offset = id * COUNT;
        for (out, raw) in sums[start..end]
            .iter_mut()
            .zip(&model.weights[offset + start..offset + end])
        {
            *out += *raw as i8 as i32;
        }
    }
    let mut winner = start;
    for i in start + 1..end {
        if sums[i] > sums[winner] {
            winner = i;
        }
    }
    let temperature = model.scale / (ids.len() as f32).sqrt();
    let denom = sums[start..end]
        .iter()
        .map(|n| (((*n - sums[winner]) as f32) * temperature).exp())
        .sum::<f32>();
    Some(Class {
        id: winner,
        score: 1. / denom,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn rejects_invalid_layout_and_scaling() {
        use super::*;
        assert!(read(DATA).is_some());
        for size in [0, 15, 16, SIZE - 1] {
            assert!(read(&DATA[..size]).is_none());
        }
        for at in 0..12 {
            let mut bad = DATA.to_vec();
            bad[at] ^= 1;
            assert!(read(&bad).is_none());
        }
        for value in [f32::NAN, f32::INFINITY, -1., 0., 1.1] {
            let mut bad = DATA.to_vec();
            bad[12..16].copy_from_slice(&value.to_le_bytes());
            assert!(read(&bad).is_none());
        }
    }
}
