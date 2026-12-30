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
#[path = "audio_ring.rs"]
mod ring;
use ring::{Playback, Reference};

#[derive(Default)]
struct Player {
    // Owned by the output callback. The producer cannot hold it while
    // preparing the next 24 kHz packet.
    reservation_start: u64,
    original: usize,
    // Number of source samples left to wait. Counts down on the audio
    // callback's clock, independent of the UI and the synthesis thread.
    reserve: usize,
    reference: VecDeque<i16>,
    fraction: usize,
    source_rate: usize,
    echo_acc: f32,
    echo_fill: usize,
    flushing: usize,
    // The output callback owns the recovery time. Even if Python dies after
    // a speculative dip, the next 128 ms of device frames recover full gain.
    dip: usize,
    dip_generation: u64,
    level: f32,
    // The user's setting is independent of temporary interruption ducking.
    volume: f32,
    playing: bool,
}

impl Player {
    fn open() -> Self {
        Self {
            level: 1.,
            volume: 1.,
            reference: VecDeque::with_capacity(ring::ECHO_WINDOW),
            ..Default::default()
        }
    }
    fn render<T: Copy>(
        &mut self,
        sound: &Sound,
        out: &mut [T],
        channels: usize,
        rate: usize,
        paused: bool,
        convert: impl Fn(f32) -> T,
    ) {
        let s = sound.pcm.span();
        let hz = s.hz;
        if hz != self.source_rate {
            self.fraction = 0;
            self.echo_acc = 0.;
            self.echo_fill = 0;
            self.source_rate = hz;
        }
        // The producer can reduce or release a reserve while output
        // counts it down, but never restart the clock on old samples.
        if self.reservation_start != s.first || self.original != s.hold {
            let spent = if self.reservation_start == s.first {
                self.original.saturating_sub(self.reserve)
            } else {
                0
            };
            self.reserve = s.hold.saturating_sub(spent);
            self.original = s.hold;
            self.reservation_start = s.first;
        }
        let generation = sound.generation.load(Acquire);
        let request = sound.prevoice.swap(0, AcqRel);
        if generation == 0 || paused || s.len() == 0 || generation != self.dip_generation {
            self.dip = 0;
            self.level = 1.;
        }
        if request != 0 && generation == request && !paused && s.len() != 0 {
            self.dip = (rate * 128).div_ceil(1000);
            self.dip_generation = request;
        }
        let attack = (1.0 - 0.2) / ((rate * 4).div_ceil(1000) as f32);
        let release = (1.0 - 0.2) / ((rate * 16).div_ceil(1000) as f32);
        // One atomic read per callback, also used for the microphone echo
        // reference. While speaking, slew over up to 12 ms to avoid clicks.
        // At rest, apply the setting immediately so mute never leaks an onset.
        let target = sound.output_percent() as f32 / 100.;
        if !self.playing || paused || s.len() == 0 {
            self.volume = target;
        }
        self.playing = !paused && s.len() != 0;
        let step = 1. / (rate * 12).div_ceil(1000) as f32;
        let mut next = s.first;
        for frame in out.chunks_mut(channels) {
            if self.dip > 0 {
                self.level = if self.dip > (rate * 16).div_ceil(1000) {
                    (self.level - attack).max(0.2)
                } else {
                    (self.level + release).min(1.)
                };
                self.dip -= 1;
            } else {
                self.level = 1.;
            }
            self.volume += (target - self.volume).clamp(-step, step);
            let gain = self.level * self.volume;
            let (a, b) = if paused || self.reserve != 0 || next >= s.last {
                (0., 0.)
            } else {
                let a = sound.pcm.at(next) as f32;
                (
                    a,
                    if next + 1 < s.last {
                        sound.pcm.at(next + 1) as f32
                    } else {
                        a
                    },
                )
            };
            let sample = (a + (b - a) * self.fraction as f32 / rate as f32) / 32768.;
            frame.fill(convert(sample * gain));
            self.fraction += hz;
            while self.fraction >= rate {
                self.fraction -= rate;
                let x = if self.reserve != 0 {
                    self.reserve -= 1;
                    0
                } else if paused || next >= s.last {
                    0
                } else {
                    let x = sound.pcm.at(next);
                    next += 1;
                    x
                };
                self.flushing = if x != 0 && gain > 0. {
                    hz / 6
                } else {
                    self.flushing.saturating_sub(1)
                };
                let mut width = RATE;
                while width != 0 {
                    let take = width.min(hz - self.echo_fill);
                    self.echo_acc += (x as f32) * gain * take as f32;
                    self.echo_fill += take;
                    width -= take;
                    if self.echo_fill == hz {
                        if self.reference.len() >= ring::ECHO_WINDOW {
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
        if !sound.pcm.commit(s.first, next) {
            // A cancel raced this callback. Never replay its stale prefix.
            out.fill(convert(0.));
            self.reference.make_contiguous().fill(0);
            self.echo_acc = 0.;
            self.echo_fill = 0;
            self.fraction = 0;
            self.flushing = 0;
            self.playing = false;
        }
        let peak = self
            .reference
            .iter()
            .rev()
            .take(160)
            .map(|x| x.unsigned_abs() as u32)
            .max()
            .unwrap_or(0);
        sound.out_level.store(peak, Release);
        sound
            .reference
            .publish(&mut self.reference, self.flushing > 0);
    }
}
#[derive(Default)]
pub struct Sound {
    pcm: Playback,
    reference: Reference,
    pub generation: AtomicU64,
    // A stop key or a final, current-generation stop word can silence the
    // isolated simulation even if the UI thread is currently stalled.
    pub simulation_stop: Arc<AtomicU64>,
    held: AtomicU64,
    prevoice: AtomicU64,
    captured: AtomicU64,
    processed: AtomicU64,
    #[cfg(test)]
    native_hints: AtomicU32,
    #[cfg(test)]
    transport_trace: AtomicU64,
    pub overflow: AtomicBool,
    #[cfg(test)]
    lost_output: AtomicU32,
    #[cfg(test)]
    lost_transport: AtomicU32,
    #[cfg(test)]
    lost_capture: AtomicU32,
    #[cfg(test)]
    packet_trace: packet_probe::Trace,
    pub device_error: AtomicBool,
    pub mic_level: AtomicU32,
    pub desktop_level: AtomicU32,
    pub out_level: AtomicU32,
    // Default zero attenuation is bit-identical to the original player.
    attenuation_percent: AtomicU32,
}
impl Sound {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn output_percent(&self) -> u32 {
        100 - self.attenuation_percent.load(Acquire)
    }

    pub fn set_output_percent(&self, percent: u32) {
        self.attenuation_percent
            .store(100u32.saturating_sub(percent), Release);
    }

    pub fn hook(self: &Arc<Self>) -> Hook {
        let s = self.clone();
        Arc::new(move |v| s.accept(v))
    }
    /// Обычный выходной callback без звукового устройства, моно 24 кГц.
    #[cfg(test)]
    pub(crate) fn lab_player(&self) -> impl FnMut(&mut [i16]) -> usize + '_ {
        let mut player = Player::open();
        move |out| {
            let before = self.pcm.span().first;
            player.render(self, out, 1, 24_000, self.held(), |x| (x * 32768.) as i16);
            self.pcm.span().first.saturating_sub(before) as usize
        }
    }
    pub fn set_input(&self, generation: u64) {
        self.generation.store(0, Release);
        self.captured.store(0, Release);
        self.processed.store(0, Release);
        self.generation.store(generation, Release);
        self.held.store(0, Release);
        self.prevoice.store(0, Release);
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
        self.prevoice.store(0, Release);
        self.pcm.reset(token);
    }
    pub fn queued(&self) -> usize {
        self.pcm.span().len()
    }
    fn accept(&self, v: &Value) -> bool {
        if v["event"] == "finished" || v["event"] == "error" {
            if let Some(token) = v["token"].as_u64() {
                self.pcm.finish(token);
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
            if v["event"] == "mic_progress" {
                if id > 0 && id <= self.captured.load(Acquire) {
                    self.processed.fetch_max(id, AcqRel);
                }
                return true;
            }
            if v["event"] == "prevoice" {
                if id != 0 && !self.held() && self.queued() != 0 {
                    self.prevoice.store(g, Release);
                }
                // Pass through for test timestamps. Engine ignores this.
                return false;
            }
            if v["event"] == "stop" {
                self.simulation_stop.fetch_add(1, AcqRel);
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
        if !self.pcm.write(token, rate, reserve_ms, samples) {
            #[cfg(test)]
            self.lost_output.fetch_add(1, AcqRel);
            self.overflow.store(true, Release);
        }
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

mod contact;
mod onset;
mod resample;
use resample::Resample;

struct Packet {
    generation: u64,
    #[cfg(test)]
    sent: Option<std::time::Instant>,
    sequence: u64,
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
#[cfg(test)]
mod packet_probe;

fn packets(s: &Arc<Sound>, pipe: Sender) -> SyncSender<Packet> {
    let (tx, rx) = mpsc::sync_channel::<Packet>(10);
    let s = s.clone();
    thread::spawn(move || {
        #[cfg(test)]
        s.packet_trace.begin();
        let mut contact = contact::Backoff::default();
        for p in rx {
            if p.generation != s.generation.load(Acquire) {
                continue;
            }
            #[cfg(test)]
            let received = p.sent.map(|_| std::time::Instant::now());
            let mut msg = json!({"cmd":"frame","generation":p.generation,"source":if p.desktop{"desktop"}else{"mic"},"pcm":b64(&p.samples),"playing":p.playing});
            if !p.desktop {
                msg["ref"] = b64(&p.reference).into();
                msg["sequence"] = p.sequence.into();
                let first = s.processed.load(Acquire);
                #[cfg(test)]
                s.transport_trace
                    .fetch_max(p.sequence.saturating_sub(first + 1), AcqRel);
                if contact.push(
                    p.generation,
                    p.sequence,
                    first,
                    &p.samples,
                    &p.reference,
                    p.playing,
                ) && !s.held()
                    && s.queued() != 0
                    && s.generation.load(Acquire) == p.generation
                    && s.captured.load(Acquire).saturating_sub(p.sequence) <= 1
                {
                    s.prevoice.store(p.generation, Release);
                    #[cfg(test)]
                    s.native_hints.fetch_add(1, AcqRel);
                }
            }
            if !pipe.send(msg) {
                #[cfg(test)]
                s.lost_transport.fetch_add(1, AcqRel);
                s.overflow.store(true, Release);
            }
            #[cfg(test)]
            if let (Some(queued), Some(read)) = (p.sent, received) {
                s.packet_trace.save(p.sequence, queued, read);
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
                    #[cfg(test)]
                    sent: sound.packet_trace.stamp(*desktop),
                    sequence: if *desktop {
                        0
                    } else {
                        sound.captured.fetch_add(1, AcqRel) + 1
                    },
                    desktop: *desktop,
                    samples: *data,
                    reference: [0; BLOCK],
                    playing: false,
                };
                p.playing = if *desktop {
                    sound.reference.active.load(Acquire)
                } else {
                    sound.reference.take(&mut p.reference)
                };
                if tx.try_send(p).is_err() {
                    #[cfg(test)]
                    sound.lost_capture.fetch_add(1, AcqRel);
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
        let mut player = Player::open();
        device
            .build_output_stream(
                cfg,
                move |b: &mut [T], _| {
                    player.render(&s, b, c, rate, s.held(), T::from_sample);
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
    fn output_percent_reaches_reference_and_survives_interruption() {
        for rate in [16_000, 24_000, 44_100, 48_000, 96_000] {
            let s = Sound::new();
            s.set_input(4);
            s.reset(3);
            s.set_output_percent(51);
            s.enqueue(3, 24000, std::iter::repeat_n(10000, 24000));
            let mut p = Player::open();
            let mut out = vec![0f32; rate / 20];
            p.render(&s, &mut out, 1, rate, false, |v| v);
            assert!(out.iter().all(|&x| (x * 32768. - 5100.).abs() < 0.01));
            let mut echo = [0; BLOCK];
            assert!(s.reference.take(&mut echo));
            assert!(echo.iter().all(|&v| v == 5100));
            assert_eq!(s.out_level.load(Acquire), 5100);
            let before = s.queued();
            p.render(&s, &mut out, 1, rate, true, |v| v);
            assert!(out.iter().all(|&x| x == 0.));
            assert_eq!(s.queued(), before);
            s.reset(4);
            s.enqueue(4, 16000, std::iter::repeat_n(10000, 8000));
            p.render(&s, &mut out, 1, rate, false, |v| v);
            assert!(out.iter().all(|&x| (x * 32768. - 5100.).abs() < 0.01));
            s.set_output_percent(u32::MAX);
            assert_eq!(s.output_percent(), 100);
        }
    }
    #[test]
    fn live_output_change_is_smooth_and_never_unmutes_the_microphone_reference() {
        let s = Sound::new();
        s.reset(1);
        s.enqueue(1, 24000, std::iter::repeat_n(16384, 48000));
        let mut p = Player::open();
        let mut out = [0f32; 1024];
        p.render(&s, &mut out, 1, 48000, false, |x| x);
        assert!(out.iter().all(|&x| x == 0.5));
        s.set_output_percent(0);
        for block in out.chunks_mut(31) {
            p.render(&s, block, 1, 48000, false, |x| x);
        }
        assert!(out[0] > 0.49 && out[0] < 0.5);
        assert!(out
            .windows(2)
            .all(|p| (0.0..=0.001).contains(&(p[0] - p[1]))));
        assert!(out[580..].iter().all(|&x| x == 0.));
        for _ in 0..12 {
            p.render(&s, &mut out, 1, 48000, false, |x| x);
        }
        assert_eq!(s.out_level.load(Acquire), 0);
        let mut echo = [1; BLOCK];
        assert!(!s.reference.take(&mut echo));
        assert_eq!(echo, [0; BLOCK]);
        assert_eq!(s.queued(), 48000 - 14 * 512);
        s.set_output_percent(70);
        p.render(&s, &mut out, 1, 48000, false, |x| x);
        assert!(out[0] < 0.001);
        assert!(out
            .windows(2)
            .all(|p| (0.0..=0.001).contains(&(p[1] - p[0]))));
        assert!(out[580..].iter().all(|&x| x == 0.35));
    }
    #[test]
    fn prevoice_dips_then_recovers_without_consuming_extra_speech() {
        for rate in [16000, 44100, 48000, 96000] {
            let s = Sound::new();
            s.set_input(5);
            s.reset(3);
            s.enqueue(3, 16000, std::iter::repeat_n(16384, 8000));
            let mut p = Player::open();
            let request = json!({"event":"prevoice","generation":5,"id":20});
            s.accept(&request);
            assert!(!s.held());
            let mut out = vec![0.; rate / 5];
            for chunk in out.chunks_mut(391) {
                p.render(&s, chunk, 1, rate, s.held(), |v| v);
            }
            assert!(out[0] > 0.48);
            assert!((out[rate / 100] - 0.1).abs() < 0.001);
            assert!(out[(rate * 129) / 1000..].iter().all(|&v| v == 0.5));
            assert_eq!(s.queued(), 4800);
            s.accept(&request);
            p.render(&s, &mut out[..rate / 50], 1, rate, false, |v| v);
            assert!(out[rate / 50 - 1] < 0.11);
            s.set_input(6);
            s.accept(&request);
            p.render(&s, &mut out, 1, rate, false, |v| v);
            assert!(out.iter().all(|&v| v == 0.5));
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
        Player::open().render(&s, &mut data, 2, 48000, s.held(), |x| (x * 32768.) as i16);
        assert_eq!(data, [0; 6]);
        assert_eq!(s.queued(), BLOCK);
        s.release(12);
        assert!(s.held());
        s.release(13);
        assert!(!s.held());
        Player::open().render(&s, &mut data, 2, 48000, s.held(), |x| (x * 32768.) as i16);
        assert_eq!(data, [777; 6]);
        assert_eq!(s.queued(), BLOCK - 1);
        s.reset(4);
        s.accept(&json!({"event":"pcm","token":3,"pcm":b64(&[777;BLOCK])}));
        s.set_input(2);
        s.accept(&json!({"event":"stop","id":14,"generation":1}));
        assert_eq!(s.queued(), 0);
        assert!(!s.held());
        assert_eq!(s.simulation_stop.load(Acquire), 0);
        s.accept(&json!({"event":"stop","id":15,"generation":2}));
        assert_eq!(s.simulation_stop.load(Acquire), 1);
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
        let mut p = Player::open();
        for chunk in buffer.chunks_mut(57) {
            p.render(&s, chunk, 1, 48000, false, |x| x);
        }
        assert_eq!(s.queued(), 0);
        let mut echo = [0; BLOCK];
        assert!(s.reference.take(&mut echo));
        assert!(echo.iter().all(|&x| x == 2345));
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
        Player::open().render(&s, &mut data, 1, 48000, false, |x| x);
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
