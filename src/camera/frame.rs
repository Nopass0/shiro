//! The only wire image is tightly packed RGB, top to bottom, in the same
//! orientation as the preview. Do not assume a contiguous or top-down DIB.
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Size {
    Hd,
    Full,
}
impl Size {
    pub fn accepts(self, w: usize, h: usize) -> bool {
        let (long, short) = match self {
            Self::Hd => (1280, 720),
            Self::Full => (1920, 1080),
        };
        w.min(h) > 0 && w.max(h) <= long && w.min(h) <= short
    }
}

pub(super) struct Image {
    pub at: Instant,
    pub w: usize,
    pub h: usize,
    pub rgb: Vec<u8>,
}

impl Image {
    pub fn valid(&self, size: Size) -> bool {
        size.accepts(self.w, self.h) && self.rgb.len() == 3 * self.w * self.h
    }
}

#[cfg(any(windows, test))]
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub w: usize,
    pub h: usize,
    pub stride: i32,
    pub degrees: u32,
}

#[cfg(any(windows, test))]
impl Layout {
    // IMFMediaBuffer::Lock gives the lowest address even for bottom-up data.
    pub fn first(self) -> Option<usize> {
        if self.stride < 0 {
            self.h
                .checked_sub(1)?
                .checked_mul(self.stride.unsigned_abs() as usize)
        } else {
            Some(0)
        }
    }

    /// The driver owns the locked allocation for the duration of this call.
    /// Its BGR channels must be initialized. Row padding and X need not be.
    pub unsafe fn unpack(self, start: *const u8, bytes: usize, first: usize) -> Option<Image> {
        let Self {
            w,
            h,
            stride,
            degrees,
        } = self;
        let pitch = stride.unsigned_abs() as usize;
        if start.is_null()
            || bytes > 64 * 1024 * 1024
            || !Size::Full.accepts(w, h)
            || pitch < 4 * w
            || !matches!(degrees, 0 | 90 | 180 | 270)
        {
            return None;
        }
        let distance = (h - 1).checked_mul(pitch)?;
        let last = if stride < 0 {
            first.checked_sub(distance)?
        } else {
            first.checked_add(distance)?
        };
        if first.max(last).checked_add(4 * w)? > bytes {
            return None;
        }
        let (width, height) = if degrees % 180 == 0 { (w, h) } else { (h, w) };
        let mut rgb = vec![0; width * height * 3];
        for y in 0..h {
            let row = if stride < 0 {
                first - pitch * y
            } else {
                first + pitch * y
            };
            let ptr = unsafe { start.add(row) };
            for x in 0..w {
                let i = match degrees {
                    0 => y * w + x,
                    90 => x * h + h - 1 - y,
                    180 => (h - 1 - y) * w + w - 1 - x,
                    _ => (w - 1 - x) * h + y,
                } * 3;
                // SAFETY: the first and last row extents above bound every pixel.
                unsafe {
                    let p = ptr.add(4 * x);
                    rgb[i] = *p.add(2);
                    rgb[i + 1] = *p.add(1);
                    rgb[i + 2] = *p;
                }
            }
        }
        Some(Image {
            at: Instant::now(),
            w: width,
            h: height,
            rgb,
        })
    }
}
