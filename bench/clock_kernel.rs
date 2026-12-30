//! Single-threaded reference kernel. CPU f32 contiguous rows with int8 momentum.
//! No I/O. Only the current row is dequantized. Build with
//! rustc -O --edition 2021 --crate-type cdylib bench/clock_kernel.rs -o runs/relay/libclock.so
use std::slice::{from_raw_parts as view, from_raw_parts_mut as view_mut};

#[inline]
fn norm(v: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    for group in v.chunks_exact(8) {
        for i in 0..8 {
            sums[i] += group[i] * group[i];
        }
    }
    let mut sum = sums.into_iter().sum::<f32>();
    for &x in v.chunks_exact(8).remainder() {
        sum += x * x;
    }
    sum
}

// SAFETY: input shapes/dtypes checked in the Python bridge, state buffers
// exclusively owned by a single training worker. Indices must be unique.
#[no_mangle]
pub unsafe extern "C" fn update_clock(
    count: usize,
    rows: usize,
    n: usize,
    idx: *const i64,
    grad: *const f32,
    w: *mut f32,
    m: *mut i8,
    scales: *mut f32,
    v: *mut f32,
    z: *mut f32,
    ages: *mut i32,
    lr: f32,
    b1: f32,
    b2: f32,
    response: f32,
    align: f32,
    eps: f32,
    cap: f32,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if count > rows
        || rows == 0
        || n == 0
        || n > 2_000_000
        || rows > isize::MAX as usize / 4 / n
        || n.checked_mul(2).is_none()
        || !(b1 >= 0. && b1 < 1. && b2 >= 0. && b2 < 1. && cap > 0. && eps > 0.)
    {
        return 1;
    }
    let values = view(grad, count * n);
    let keys = if idx.is_null() {
        None
    } else {
        Some(view(idx, count))
    };
    let w = view_mut(w, rows * n);
    let m = view_mut(m, rows * n);
    let scales = view_mut(scales, rows);
    let z = view_mut(z, rows);
    let v = view_mut(v, rows);
    let ages = view_mut(ages, rows);
    let mut decoded = vec![0f32; n];
    let mut d = vec![0f32; n];
    let mut previous = None;
    for j in 0..count {
        let k = keys.map_or(j, |ii| ii[j] as usize);
        if k >= rows || previous.is_some_and(|x| x >= k) {
            return 2;
        }
        previous = Some(k);
        let g = &values[j * n..(j + 1) * n];
        let e = norm(g) / (n as f32);
        if e == 0. {
            continue;
        }
        if !e.is_finite() || ages[k] < 0 || ages[k] == i32::MAX {
            return 3;
        }
        let s = scales[k];
        let row = &mut w[k * n..(k + 1) * n];
        let bits = &mut m[k * n..(k + 1) * n];
        ages[k] += 1;
        v[k] = b2 * v[k] + (1. - b2) * e;
        let level = v[k] / (1. - b2.powi(ages[k]));
        let ratio = (e / (level + eps * eps)).min(16.);
        let gain = ((1. - b1) * (1. + response * (ratio - 1.).max(0.))).min(1.);
        z[k] += (1. - z[k]) * gain;
        let inv = 1. / (level.sqrt() + eps);
        let iz = 1. / z[k].max(1e-20);
        for l in 0..n {
            let h = (bits[l] as f32) * s;
            decoded[l] = h + (g[l] * inv - h) * gain;
            d[l] = decoded[l] * iz;
        }
        if align > 0. {
            let ip = g.iter().zip(d.iter()).map(|(a, b)| a * b).sum::<f32>() * inv;
            let extra = (align - ip / (e * (n as f32) * inv * inv).max(1e-25)).max(0.) * inv;
            for l in 0..n {
                d[l] += extra * g[l];
            }
        }
        let step = lr * cap / (norm(&d) / (n as f32)).sqrt().max(cap);
        let mut maxima = [1.0e-30_f32; 8];
        for group in decoded.chunks_exact(8) {
            for l in 0..8 {
                maxima[l] = maxima[l].max(group[l].abs());
            }
        }
        let mut peak = maxima.into_iter().fold(0f32, f32::max);
        for x in decoded.chunks_exact(8).remainder() {
            peak = peak.max(x.abs());
        }
        let scale = peak / 127.;
        scales[k] = scale;
        let rec = 1. / scale;
        for l in 0..n {
            row[l] -= step * d[l];
            bits[l] = (decoded[l] * rec).round_ties_even().clamp(-127., 127.) as i8;
        }
    }
    0
}
