//! Keep native 24 kHz mono synthesis until the device. Echo reference and
//! input stay at 16 kHz. The WASAPI callbacks do no
//! inference, blocking pipe writes, disk I/O or JSON work.
use crate::bridge::{Hook, Sender};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    path::Path,
    sync::{
        atomic::{
            AtomicBool, AtomicU32, AtomicU64,
            Ordering::{AcqRel, Acquire, Release},
        },
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread,
};

const RATE: usize = 16_000;
const BLOCK: usize = 512;
const MAX_AUDIO: usize = 24_000 * 90;
const MAX_RESERVE_MS: usize = 300;
#[derive(Default)]
struct Player {
    token: u64,
    samples: VecDeque<i16>,
    // Number of source samples left to wait. Counts down on the audio
    // callback's clock, independent of the UI and the synthesis thread.
    reserve: usize,
    reference: VecDeque<i16>,
    fraction: usize,
    source_rate: usize,
    echo_acc: f32,
    echo_fill: usize,
    flushing: usize,
}

impl Player {
    fn render<T: Copy>(
        &mut self,
        out: &mut [T],
        channels: usize,
        rate: usize,
        paused: bool,
        convert: impl Fn(f32) -> T,
    ) {
        let hz = self.source_rate.max(RATE);
        for frame in out.chunks_mut(channels) {
            let (a, b) = if paused || self.reserve != 0 {
                (0., 0.)
            } else {
                let a = self.samples.front().copied().unwrap_or(0) as f32;
                (a, self.samples.get(1).copied().map(f32::from).unwrap_or(a))
            };
            let sample = (a + (b - a) * self.fraction as f32 / rate as f32) / 32768.;
            frame.fill(convert(sample));
            self.fraction += hz;
            while self.fraction >= rate {
                self.fraction -= rate;
                let x = if self.reserve != 0 {
                    self.reserve -= 1;
                    0
                } else if paused {
                    0
                } else {
                    self.samples.pop_front().unwrap_or_default()
                };
                self.flushing = if x != 0 {
                    hz / 6
                } else {
                    self.flushing.saturating_sub(1)
                };
                let mut width = RATE;
                while width != 0 {
                    let take = width.min(hz - self.echo_fill);
                    self.echo_acc += (x as f32) * take as f32;
                    self.echo_fill += take;
                    width -= take;
                    if self.echo_fill == hz {
                        if self.reference.len() >= BLOCK * 2 {
                            self.reference.pop_front();
                        }
                        self.reference
                            .push_back((self.echo_acc / hz as f32).round() as i16);
                        self.echo_fill = 0;
                        self.echo_acc = 0.;
                    }
                }
            }
        }
    }
    fn reference(&mut self, bytes: &mut [i16; BLOCK]) -> bool {
        // Drop excess silence or drift instead of making echo latency grow.
        while self.reference.len() > BLOCK + 160 {
            self.reference.pop_front();
        }
        for s in bytes.iter_mut() {
            *s = self.reference.pop_front().unwrap_or_default();
        }
        self.flushing > 0 || bytes.iter().any(|x| *x != 0)
    }
}
#[derive(Default)]
pub struct Sound {
    player: Mutex<Player>,
    pub generation: AtomicU64,
    held: AtomicU64,
    pub overflow: AtomicBool,
    pub device_error: AtomicBool,
    pub mic_level: AtomicU32,
    pub desktop_level: AtomicU32,
    pub out_level: AtomicU32,
}
impl Sound {
    pub fn new() -> Arc<Self> {
        let s = Arc::new(Self::default());
        let mut p = s.player.lock().unwrap();
        p.reference.reserve(2 * BLOCK);
        p.samples.reserve(24 * 24_000);
        drop(p);
        s
    }

    pub fn hook(self: &Arc<Self>) -> Hook {
        let s = self.clone();
        Arc::new(move |v| s.accept(v))
    }
    pub fn set_input(&self, generation: u64) {
        self.generation.store(generation, Release);
        self.held.store(0, Release);
        self.mic_level.store(0, Release);
        self.desktop_level.store(0, Release);
    }
    pub fn release(&self, id: u64) {
        let _ = self.held.compare_exchange(id, 0, AcqRel, Acquire);
    }
    pub fn held(&self) -> bool {
        self.held.load(Acquire) != 0
    }
    pub fn reset(&self, token: u64) {
        let mut p = self.player.lock().unwrap();
        p.token = token;
        p.reserve = 0;
        p.samples.clear();
    }
    pub fn queued(&self) -> usize {
        self.player.lock().unwrap().samples.len()
    }
    fn accept(&self, v: &Value) -> bool {
        if v["event"] == "finished" || v["event"] == "error" {
            if let Some(token) = v["token"].as_u64() {
                let mut p = self.player.lock().unwrap();
                if p.token == token {
                    p.reserve = 0;
                }
            }
        }
        if v["event"] == "pcm" {
            if let (Some(token), Some(pcm)) = (v["token"].as_u64(), v["pcm"].as_str()) {
                if let Ok(data) = STANDARD.decode(pcm) {
                    if data.len() % 2 == 0 {
                        let rate = match v.get("rate") {
                            None => RATE,
                            Some(x) if matches!(x.as_u64(), Some(16_000 | 24_000)) => {
                                x.as_u64().unwrap() as usize
                            }
                            _ => return true,
                        };
                        let wait = v["reserve_ms"]
                            .as_u64()
                            .unwrap_or(0)
                            .min(MAX_RESERVE_MS as u64);
                        self.stream(
                            token,
                            rate,
                            wait as usize,
                            data.chunks_exact(2)
                                .map(|b| i16::from_le_bytes([b[0], b[1]])),
                        );
                    }
                }
            }
            return true;
        }
        if let (Some(g), Some(id)) = (v["generation"].as_u64(), v["id"].as_u64()) {
            if g != self.generation.load(Acquire) || g == 0 {
                return true;
            }
            if v["event"] == "voicing" || v["event"] == "stop" {
                self.held.fetch_max(id, AcqRel);
            }
        }
        false
    }
    fn enqueue(&self, token: u64, rate: usize, samples: impl ExactSizeIterator<Item = i16>) {
        self.stream(token, rate, 0, samples);
    }
    fn stream(
        &self,
        token: u64,
        rate: usize,
        reserve_ms: usize,
        samples: impl ExactSizeIterator<Item = i16>,
    ) {
        let mut p = self.player.lock().unwrap();
        if p.token != token || samples.len() == 0 {
            return;
        }
        if p.source_rate != rate {
            if !p.samples.is_empty() {
                self.overflow.store(true, Release);
                return;
            }
            p.source_rate = rate;
            p.fraction = 0;
            p.echo_acc = 0.;
            p.echo_fill = 0;
        }
        if p.samples.len() + samples.len() > MAX_AUDIO
            || p.samples.len() + samples.len() > rate * 90
        {
            self.overflow.store(true, Release);
            return;
        }
        // Never delay speech already playing. Packet two gives additional
        // headroom immediately, even if the original hold has not expired.
        if p.samples.is_empty() {
            p.reserve = reserve_ms.min(MAX_RESERVE_MS) * rate / 1000;
        } else {
            p.reserve = p.reserve.saturating_sub(samples.len());
        }
        p.samples.extend(samples);
    }
    pub fn preset(&self, root: &Path, name: &str, token: u64) -> bool {
        if !name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')
            || name.len() > 20
            || name.is_empty()
        {
            return false;
        }
        let Ok(mut w) =
            hound::WavReader::open(root.join("assets/voice").join(format!("{name}.wav")))
        else {
            return false;
        };
        let spec = w.spec();
        if spec.channels != 1
            || spec.bits_per_sample != 16
            || spec.sample_rate < 8000
            || w.duration() > spec.sample_rate.saturating_mul(12)
        {
            return false;
        }
        let Ok(data) = w.samples::<i16>().collect::<Result<Vec<_>, _>>() else {
            return false;
        };
        if matches!(spec.sample_rate, 16_000 | 24_000) && !data.is_empty() {
            self.enqueue(token, spec.sample_rate as usize, data.into_iter());
            return true;
        }
        let mut rate = Resample::new(spec.sample_rate);
        let mut out = Vec::with_capacity(data.len());
        for x in data {
            rate.push(x as f32, |v| out.push(v));
        }
        if out.is_empty() {
            return false;
        }
        self.enqueue(token, RATE, out.into_iter());
        true
    }
}

// Rational, area-weighted downsampling. Retain the fractional part between callbacks.
struct Resample {
    from: u32,
    fill: u32,
    acc: f32,
}
impl Resample {
    fn new(from: u32) -> Self {
        assert!(from != 0);
        Self {
            from,
            fill: 0,
            acc: 0.,
        }
    }
    fn push(&mut self, x: f32, mut emit: impl FnMut(i16)) {
        let mut count = RATE as u32;
        while count != 0 {
            let take = count.min(self.from - self.fill);
            self.acc += x * take as f32;
            count -= take;
            self.fill += take;
            if self.fill == self.from {
                emit((self.acc / self.from as f32).round() as i16);
                self.acc = 0.;
                self.fill = 0;
            }
        }
    }
}
struct Packet {
    generation: u64,
    desktop: bool,
    samples: [i16; BLOCK],
    reference: [i16; BLOCK],
    playing: bool,
}
fn b64(x: &[i16]) -> String {
    let mut data = [0u8; BLOCK * 2];
    for (p, n) in data.chunks_exact_mut(2).zip(x) {
        p.copy_from_slice(&n.to_le_bytes());
    }
    STANDARD.encode(&data[..x.len().min(BLOCK) * 2])
}
fn packets(s: &Arc<Sound>, pipe: Sender) -> SyncSender<Packet> {
    let (tx, rx) = mpsc::sync_channel::<Packet>(10);
    let s = s.clone();
    thread::spawn(move || {
        for p in rx {
            if p.generation != s.generation.load(Acquire) {
                continue;
            }
            let mut msg = json!({"cmd":"frame","generation":p.generation,"source":if p.desktop{"desktop"}else{"mic"},"pcm":b64(&p.samples),"playing":p.playing});
            if !p.desktop {
                msg["ref"] = b64(&p.reference).into();
            }
            if !pipe.send(msg) {
                s.overflow.store(true, Release);
            }
        }
    });
    tx
}

struct Recorder {
    resample: Resample,
    data: [i16; BLOCK],
    len: usize,
    peak: u32,
    generation: u64,
    desktop: bool,
    sound: Arc<Sound>,
    tx: SyncSender<Packet>,
}
impl Recorder {
    fn new(rate: u32, desktop: bool, sound: Arc<Sound>, tx: SyncSender<Packet>) -> Self {
        let generation = sound.generation.load(Acquire);
        Self {
            resample: Resample::new(rate),
            data: [0; BLOCK],
            len: 0,
            peak: 0,
            generation,
            desktop,
            sound,
            tx,
        }
    }
    fn push(&mut self, x: f32) {
        let Self {
            resample,
            data,
            len,
            peak,
            generation,
            desktop,
            sound,
            tx,
        } = self;
        resample.push(x.clamp(-1., 1.) * 32767., |v| {
            data[*len] = v;
            *len += 1;
            *peak = (*peak).max(v.unsigned_abs() as u32);
            if *len == BLOCK {
                let meter = if *desktop {
                    &sound.desktop_level
                } else {
                    &sound.mic_level
                };
                meter.store(*peak, Release);
                *peak = 0;
                *len = 0;
                if *generation == 0 || *generation != sound.generation.load(Acquire) {
                    return;
                }
                let mut p = Packet {
                    generation: *generation,
                    desktop: *desktop,
                    samples: *data,
                    reference: [0; BLOCK],
                    playing: false,
                };
                if let Ok(mut player) = sound.player.try_lock() {
                    p.playing = if *desktop {
                        player.flushing != 0
                    } else {
                        player.reference(&mut p.reference)
                    };
                }
                if tx.try_send(p).is_err() {
                    sound.overflow.store(true, Release);
                }
            }
        });
    }
}
#[cfg(windows)]
mod windows_audio {
    use super::*;
    use cpal::{
        traits::{DeviceTrait, HostTrait, StreamTrait},
        Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    };
    #[derive(Default)]
    pub struct Devices {
        out: Option<Stream>,
        mic: Option<Stream>,
        desktop: Option<Stream>,
    }
    fn input<T: SizedSample>(
        device: &Device,
        cfg: &StreamConfig,
        mut rec: Recorder,
    ) -> Result<Stream, String>
    where
        f32: FromSample<T>,
    {
        let c = cfg.channels as usize;
        let s = rec.sound.clone();
        device
            .build_input_stream(
                cfg,
                move |b: &[T], _| {
                    for f in b.chunks_exact(c) {
                        let sum = f.iter().map(|x| f32::from_sample(*x)).sum::<f32>();
                        rec.push(sum / c as f32);
                    }
                },
                move |_| s.device_error.store(true, Release),
                None,
            )
            .map_err(|e| e.to_string())
    }
    fn output<T: SizedSample + FromSample<f32>>(
        device: &Device,
        cfg: &StreamConfig,
        s: Arc<Sound>,
    ) -> Result<Stream, String> {
        let c = cfg.channels as usize;
        let rate = cfg.sample_rate.0 as usize;
        let err = s.clone();
        device
            .build_output_stream(
                cfg,
                move |b: &mut [T], _| {
                    if let Ok(mut p) = s.player.try_lock() {
                        let mut peak = 0.;
                        p.render(b, c, rate, s.held(), |x| T::from_sample(x));
                        // Meter the reference, without crossing the UI thread.
                        for x in p.reference.iter().rev().take(160) {
                            peak = f32::max(peak, x.unsigned_abs() as f32);
                        }
                        s.out_level.store(peak as u32, Release);
                    } else {
                        b.fill(T::EQUILIBRIUM);
                    }
                },
                move |_| err.device_error.store(true, Release),
                None,
            )
            .map_err(|e| e.to_string())
    }
    macro_rules! stream {
        ($format:expr,$op:ident,$device:expr,$cfg:expr,$arg:expr) => {
            match $format {
                SampleFormat::F32 => $op::<f32>($device, $cfg, $arg),
                SampleFormat::I16 => $op::<i16>($device, $cfg, $arg),
                SampleFormat::I32 => $op::<i32>($device, $cfg, $arg),
                SampleFormat::U16 => $op::<u16>($device, $cfg, $arg),
                SampleFormat::F64 => $op::<f64>($device, $cfg, $arg),
                _ => Err("Неподдерживаемый формат звука.".into()),
            }
        };
    }
    impl Devices {
        pub fn listen(
            &mut self,
            s: &Arc<Sound>,
            pipe: Sender,
            mic: bool,
            desktop: bool,
        ) -> Result<(), String> {
            self.stop_input();
            let host = cpal::default_host();
            let tx = packets(s, pipe);
            let create = |system| -> Result<Stream, String> {
                let device = if system {
                    host.default_output_device()
                } else {
                    host.default_input_device()
                }
                .ok_or("Не найдено устройство записи.")?;
                // WASAPI automatically enables shared loopback for a render device.
                let config = if system {
                    device.default_output_config()
                } else {
                    device.default_input_config()
                }
                .map_err(|e| e.to_string())?;
                let rec = Recorder::new(config.sample_rate().0, system, s.clone(), tx.clone());
                let stream = stream!(
                    config.sample_format(),
                    input,
                    &device,
                    &config.config(),
                    rec
                )?;
                stream.play().map_err(|e| e.to_string())?;
                Ok(stream)
            };
            let microphone = if mic { Some(create(false)?) } else { None };
            let system = if desktop { Some(create(true)?) } else { None };
            self.mic = microphone;
            self.desktop = system;
            Ok(())
        }
        pub fn stop_input(&mut self) {
            self.mic = None;
            self.desktop = None;
        }
        pub fn enable(&mut self, s: &Arc<Sound>) -> Result<(), String> {
            if self.out.is_some() {
                return Ok(());
            }
            let device = cpal::default_host()
                .default_output_device()
                .ok_or("Нет устройства воспроизведения.")?;
            let config = device.default_output_config().map_err(|e| e.to_string())?;
            // One OS quantum is too short on machines doing simultaneous capture
            // and software rendering. Request ~50 ms, then let the device pick a
            // supported size if its driver doesn't support that specific duration.
            let mut output_cfg = config.config();
            output_cfg.buffer_size = cpal::BufferSize::Fixed(output_cfg.sample_rate.0.div_ceil(20));
            let stream = stream!(
                config.sample_format(),
                output,
                &device,
                &output_cfg,
                s.clone()
            )
            .or_else(|_| {
                stream!(
                    config.sample_format(),
                    output,
                    &device,
                    &config.config(),
                    s.clone()
                )
            })?;
            stream.play().map_err(|e| e.to_string())?;
            self.out = Some(stream);
            Ok(())
        }
        pub fn mute(&mut self) {
            self.out = None;
        }
    }
}
#[cfg(windows)]
pub use windows_audio::Devices;
#[cfg(not(windows))]
#[derive(Default)]
pub struct Devices;
#[cfg(not(windows))]
impl Devices {
    pub fn listen(&mut self, _: &Arc<Sound>, _: Sender, _: bool, _: bool) -> Result<(), String> {
        Err("Требуется Windows 10 или 11.".into())
    }
    pub fn stop_input(&mut self) {}
    pub fn enable(&mut self, _: &Arc<Sound>) -> Result<(), String> {
        Err("Требуется Windows 10 или 11.".into())
    }
    pub fn mute(&mut self) {}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_rates() {
        for sample_rate in [8000, 16000, 22050, 24000, 44100, 48000, 96000, 192000] {
            let mut r = Resample::new(sample_rate);
            let mut out = vec![];
            for _ in 0..sample_rate {
                r.push(47., |x| out.push(x));
            }
            assert_eq!(out, vec![47; RATE]);
        }
    }
    #[test]
    fn interruption_and_epochs() {
        let s = Sound::new();
        s.set_input(1);
        s.reset(3);
        s.accept(&json!({"event":"pcm","token":3,"pcm":b64(&[777;BLOCK])}));
        s.accept(&json!({"event":"voicing","generation":1,"id":13}));
        let mut data = [1i16; 6];
        s.player
            .lock()
            .unwrap()
            .render(&mut data, 2, 48000, s.held(), |x| (x * 32768.) as i16);
        assert_eq!(data, [0; 6]);
        assert_eq!(s.queued(), BLOCK);
        s.release(12);
        assert!(s.held());
        s.release(13);
        assert!(!s.held());
        s.player
            .lock()
            .unwrap()
            .render(&mut data, 2, 48000, s.held(), |x| (x * 32768.) as i16);
        assert_eq!(data, [777; 6]);
        assert_eq!(s.queued(), BLOCK - 1);
        s.reset(4);
        s.accept(&json!({"event":"pcm","token":3,"pcm":b64(&[777;BLOCK])}));
        s.set_input(2);
        s.accept(&json!({"event":"stop","id":14,"generation":1}));
        assert_eq!(s.queued(), 0);
        assert!(!s.held());
    }
    #[test]
    fn voice_clock_is_separate_from_mic_clock() {
        let s = Sound::new();
        s.reset(4);
        let bytes = [2345i16; 768];
        for part in bytes.chunks(73) {
            s.accept(&json!({"event":"pcm","token":4,"rate":24000,"pcm":b64(part)}));
        }
        s.accept(&json!({"event":"pcm","token":4,"rate":1,"pcm":b64(&[76])}));
        s.accept(&json!({"event":"pcm","token":3,"rate":16000,"pcm":b64(&[76])}));
        assert_eq!(s.queued(), 768);
        let mut buffer = [0f32; 1536];
        let mut p = s.player.lock().unwrap();
        for chunk in buffer.chunks_mut(57) {
            p.render(chunk, 1, 48000, false, |x| x);
        }
        assert!(p.samples.is_empty());
        assert_eq!(p.reference.len(), BLOCK);
        assert!(p.reference.iter().all(|&x| x == 2345));
        assert!(buffer.iter().all(|&x| x == 2345. / 32768.));
    }
    #[test]
    fn reference_is_what_was_played() {
        let s = Sound::new();
        s.set_input(1);
        let (tx, rx) = mpsc::sync_channel(1);
        let mut rec = Recorder::new(48000, false, s.clone(), tx);
        s.enqueue(0, RATE, (0..BLOCK).map(|i| i as i16));
        let mut data = [0f32; BLOCK * 3];
        s.player
            .lock()
            .unwrap()
            .render(&mut data, 1, 48000, false, |x| x);
        for x in data {
            rec.push(x);
        }
        let p = rx.recv().unwrap();
        assert_eq!(p.samples, p.reference);
        assert!(p.playing);
    }
}

#[cfg(test)]
#[path = "audio_buffer_tests.rs"]
mod buffer_tests;

#[cfg(test)]
#[path = "audio_session_tests.rs"]
mod session_tests;
