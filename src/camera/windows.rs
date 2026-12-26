//! Only the camera thread initializes COM, enumerates devices or owns a reader.
//! Asynchronous ReadSample avoids waiting for a missing frame on shutdown.
//! COM interfaces never cross to egui. The callback copies the active pixels.
use super::{frame::Layout, Device, Feed, Image, Mode};
use std::{
    ffi::c_void,
    ptr,
    sync::{mpsc, Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};
use windows::{
    core::{implement, s, w, Error, Interface, Ref, Result, GUID, HRESULT, PCWSTR},
    Win32::{
        Foundation::{E_FAIL, E_POINTER},
        Media::MediaFoundation::*,
        System::{
            Com::{CoInitializeEx, CoTaskMemFree, CoUninitialize, COINIT_MULTITHREADED},
            LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_LIBRARY_SEARCH_SYSTEM32},
        },
    },
};

const VIDEO: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
type Raw = *mut c_void;

// Windows N can lack all three libraries. Resolve the small entry point set
// lazily, only from System32. The generated windows interfaces handle COM.
struct Api {
    startup: unsafe extern "system" fn(u32, u32) -> HRESULT,
    shutdown: unsafe extern "system" fn() -> HRESULT,
    attributes: unsafe extern "system" fn(*mut Option<IMFAttributes>, u32) -> HRESULT,
    media_type: unsafe extern "system" fn(*mut Option<IMFMediaType>) -> HRESULT,
    stride: unsafe extern "system" fn(u32, u32, *mut i32) -> HRESULT,
    list: unsafe extern "system" fn(Raw, *mut *mut Option<IMFActivate>, *mut u32) -> HRESULT,
    source: unsafe extern "system" fn(Raw, *mut Option<IMFMediaSource>) -> HRESULT,
    reader: unsafe extern "system" fn(Raw, Raw, *mut Option<IMFSourceReader>) -> HRESULT,
}

impl Api {
    unsafe fn load() -> Option<Self> {
        // Once per process. Keep the modules resident for late MF callbacks.
        let platform = LoadLibraryExW(w!("mfplat.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
        let devices = LoadLibraryExW(w!("mf.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
        let reader =
            LoadLibraryExW(w!("mfreadwrite.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
        // SAFETY: each signature above matches the same-named Windows SDK function.
        macro_rules! entry {
            ($module:ident, $name:literal) => {
                std::mem::transmute(GetProcAddress($module, s!($name))?)
            };
        }
        Some(Self {
            startup: entry!(platform, "MFStartup"),
            shutdown: entry!(platform, "MFShutdown"),
            attributes: entry!(platform, "MFCreateAttributes"),
            media_type: entry!(platform, "MFCreateMediaType"),
            stride: entry!(platform, "MFGetStrideForBitmapInfoHeader"),
            list: entry!(devices, "MFEnumDeviceSources"),
            source: entry!(devices, "MFCreateDeviceSource"),
            reader: entry!(reader, "MFCreateSourceReaderFromMediaSource"),
        })
    }

    unsafe fn attrs(&self, count: u32) -> Result<IMFAttributes> {
        let mut a = None;
        (self.attributes)(&mut a, count).ok()?;
        a.ok_or_else(|| E_POINTER.into())
    }
}

struct Runtime(&'static Api);
impl Runtime {
    fn open() -> std::result::Result<Self, String> {
        static API: OnceLock<Option<Api>> = OnceLock::new();
        let api = API
            .get_or_init(|| unsafe { Api::load() })
            .as_ref()
            .ok_or("Media Foundation недоступна. На Windows N нужен Media Feature Pack.")?;
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED)
                .ok()
                .map_err(message)?;
            if let Err(err) = (api.startup)(MF_VERSION, MFSTARTUP_FULL).ok() {
                CoUninitialize();
                return Err(message(err));
            }
        }
        Ok(Self(api))
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.0.shutdown)();
            CoUninitialize();
        }
    }
}

struct Source(IMFMediaSource);
impl Drop for Source {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.Shutdown();
        }
    }
}

fn message(err: Error) -> String {
    let code = err.code().0 as u32;
    match code {
        0x80070005 => "Доступ закрыт. В параметрах конфиденциальности Windows разреши камеру для классических приложений.".into(),
        0x80070020 | 0xC00D3EA3 => "Камера занята. Закрой другое приложение с камерой и повтори.".into(),
        0x80070002 | 0x8007001F | 0xC00D3EA2 => "Камера отключена. Подключи её и обнови список.".into(),
        0xC00D36B4 => "Камера не поддерживает этот режим. Выбери другое разрешение.".into(),
        _ => format!("Камера недоступна (0x{code:08X}). Проверь подключение и доступ в Windows."),
    }
}

unsafe fn wide(a: &IMFAttributes, key: &GUID) -> Option<Vec<u16>> {
    let n = a.GetStringLength(key).ok()? as usize;
    if !(1..=4096).contains(&n) {
        return None;
    }
    let mut data = vec![0; n + 1];
    a.GetString(key, &mut data, None).ok()?;
    (!data[..n].contains(&0) && data[n] == 0).then_some(data)
}

unsafe fn enumerate(api: &Api, attrs: &IMFAttributes) -> Result<Vec<Device>> {
    let mut ptr = ptr::null_mut();
    let mut n = 0;
    (api.list)(attrs.as_raw(), &mut ptr, &mut n).ok()?;
    if ptr.is_null() {
        return Ok(vec![]);
    }
    let mut devices = Vec::new();
    for i in 0..n as usize {
        // MFEnumDeviceSources returns n owned interface references in a
        // CoTaskMem allocation. Release every entry, even past the UI limit.
        let Some(a) = (*ptr.add(i)).take() else {
            continue;
        };
        if devices.len() >= 64 {
            continue;
        }
        let Some(link) = wide(&a, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK) else {
            continue;
        };
        let label = wide(&a, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME)
            .map(|s| super::clean(&String::from_utf16_lossy(&s[..s.len() - 1]), 64))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Видеоустройство".into());
        devices.push(Device {
            label: format!("{}. {label}", devices.len() + 1),
            link,
        });
    }
    CoTaskMemFree(Some(ptr.cast()));
    Ok(devices)
}

unsafe fn size(mt: &IMFMediaType) -> Result<(usize, usize)> {
    let packed = mt.GetUINT64(&MF_MT_FRAME_SIZE)?;
    Ok(((packed >> 32) as usize, packed as u32 as usize))
}

unsafe fn layout(
    api: &Api,
    reader: &IMFSourceReader,
    mode: Mode,
    native_turn: u32,
) -> Result<Layout> {
    let mt = reader.GetCurrentMediaType(VIDEO)?;
    let (w, h) = size(&mt)?;
    if w.min(h) < 32
        || !mode.size.accepts(w, h)
        || mt.GetGUID(&MF_MT_SUBTYPE)? != MFVideoFormat_RGB32
    {
        return Err(MF_E_INVALIDMEDIATYPE.into());
    }
    let mut stride = mt.GetUINT32(&MF_MT_DEFAULT_STRIDE).unwrap_or_default() as i32;
    if stride == 0 {
        (api.stride)(MFVideoFormat_RGB32.data1, w as u32, &mut stride).ok()?;
    }
    let degrees = mode.turn.unwrap_or_else(|| {
        let angle = mt.GetUINT32(&MF_MT_VIDEO_ROTATION).unwrap_or(native_turn);
        if matches!(angle, 90 | 180 | 270) {
            angle
        } else {
            0
        }
    });
    Ok(Layout {
        w,
        h,
        stride,
        degrees,
    })
}

// Use an actual camera mode. Do not invent a frame rate or stretch a 4:3 source.
// For equally sized choices prefer rates near 15 fps, then simple pixel formats.
unsafe fn configure(api: &Api, reader: &IMFSourceReader, mode: Mode) -> Result<(Layout, u32)> {
    reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)?;
    reader.SetStreamSelection(VIDEO, true)?;
    let formats = [
        MFVideoFormat_RGB32,
        MFVideoFormat_NV12,
        MFVideoFormat_YUY2,
        MFVideoFormat_RGB24,
        MFVideoFormat_UYVY,
        MFVideoFormat_I420,
        MFVideoFormat_YV12,
        MFVideoFormat_MJPG,
        MFVideoFormat_H264,
    ];
    let mut choices = vec![];
    for i in 0..512 {
        let Ok(mt) = reader.GetNativeMediaType(VIDEO, i) else {
            break;
        };
        let Ok((w, h)) = size(&mt) else { continue };
        if w.min(h) < 32 || !mode.size.accepts(w, h) {
            continue;
        }
        let Ok(fmt) = mt.GetGUID(&MF_MT_SUBTYPE) else {
            continue;
        };
        let Some(rank) = formats.iter().position(|f| *f == fmt) else {
            continue;
        };
        let rate = mt.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or((15 << 32) | 1);
        let fps = ((rate >> 32) as u32).checked_div(rate as u32).unwrap_or(0);
        choices.push((
            (fps < 5, std::cmp::Reverse(w * h), fps.abs_diff(15), rank),
            mt,
        ));
    }
    choices.sort_by_key(|item| item.0);
    let mut requested = None;
    (api.media_type)(&mut requested).ok()?;
    let rgb = requested.ok_or_else(|| Error::from(E_POINTER))?;
    rgb.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
    rgb.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
    for (_, native) in choices {
        if reader.SetCurrentMediaType(VIDEO, None, &native).is_err() {
            continue;
        }
        rgb.SetUINT64(&MF_MT_FRAME_SIZE, native.GetUINT64(&MF_MT_FRAME_SIZE)?)?;
        if reader.SetCurrentMediaType(VIDEO, None, &rgb).is_err() {
            continue;
        }
        let turn = native.GetUINT32(&MF_MT_VIDEO_ROTATION).unwrap_or_default();
        if let Ok(info) = layout(api, reader, mode, turn) {
            return Ok((info, turn));
        }
    }
    Err(MF_E_INVALIDMEDIATYPE.into())
}

unsafe fn pixels(sample: &IMFSample, mut format: Layout) -> Result<Image> {
    let buffer = if sample.GetBufferCount()? == 1 {
        sample.GetBufferByIndex(0)?
    } else {
        sample.ConvertToContiguousBuffer()?
    };
    let (mut start, mut len) = (ptr::null_mut(), 0);
    // An allocated surface can have a pitch different from MF_MT_DEFAULT_STRIDE.
    if let Ok(surface) = buffer.cast::<IMF2DBuffer2>() {
        let mut top = ptr::null_mut();
        let mut pitch = 0;
        if surface
            .Lock2DSize(
                MF2DBuffer_LockFlags_Read,
                &mut top,
                &mut pitch,
                &mut start,
                &mut len,
            )
            .is_ok()
        {
            format.stride = pitch;
            let result = (top as usize)
                .checked_sub(start as usize)
                .and_then(|offset| format.unpack(start, len as usize, offset));
            surface.Unlock2D()?;
            return result.ok_or_else(|| E_FAIL.into());
        }
    }
    buffer.Lock(&mut start, None, Some(&mut len))?;
    let result = format
        .first()
        .and_then(|offset| format.unpack(start, len as usize, offset));
    buffer.Unlock()?;
    result.ok_or_else(|| E_FAIL.into())
}

enum Packet {
    Frame(Image),
    Skipped,
    Empty,
    Changed,
    Error(HRESULT),
}

#[implement(IMFSourceReaderCallback)]
struct Callback {
    feed: Arc<Feed>,
    format: Arc<Mutex<Option<Layout>>>,
    reply: mpsc::SyncSender<Packet>,
}

impl IMFSourceReaderCallback_Impl for Callback_Impl {
    fn OnReadSample(
        &self,
        status: HRESULT,
        _stream: u32,
        flags: u32,
        _pts: i64,
        sample: Ref<'_, IMFSample>,
    ) -> Result<()> {
        if self.feed.stopped() {
            return Ok(());
        }
        let packet = if status.is_err() {
            Packet::Error(status)
        } else if flags & (MF_SOURCE_READERF_ERROR.0 | MF_SOURCE_READERF_ENDOFSTREAM.0) as u32 != 0
        {
            Packet::Error(MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED)
        } else if flags
            & (MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0
                | MF_SOURCE_READERF_NATIVEMEDIATYPECHANGED.0) as u32
            != 0
        {
            Packet::Changed
        } else if let Some(sample) = sample.as_ref() {
            if !self.feed.wanted() {
                Packet::Skipped
            } else if let Some(format) = self.format.lock().ok().and_then(|v| *v) {
                match unsafe { pixels(sample, format) } {
                    Ok(image) => Packet::Frame(image),
                    Err(err) => Packet::Error(err.code()),
                }
            } else {
                Packet::Error(E_FAIL)
            }
        } else {
            Packet::Empty
        };
        let _ = self.reply.try_send(packet);
        Ok(())
    }
    fn OnEvent(&self, _: u32, _: Ref<'_, IMFMediaEvent>) -> Result<()> {
        Ok(())
    }
    fn OnFlush(&self, _: u32) -> Result<()> {
        Ok(())
    }
}

unsafe fn capture(
    api: &Api,
    attrs: &IMFAttributes,
    device: Device,
    mode: Mode,
    feed: Arc<Feed>,
) -> Result<()> {
    attrs.SetString(
        &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK,
        PCWSTR(device.link.as_ptr()),
    )?;
    let _ = attrs.SetUINT32(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_MAX_BUFFERS, 2);
    let mut source = None;
    if feed.stopped() {
        return Ok(());
    }
    (api.source)(attrs.as_raw(), &mut source).ok()?;
    let source = Source(source.ok_or_else(|| Error::from(E_POINTER))?);
    if feed.stopped() {
        return Ok(());
    }
    let format = Arc::new(Mutex::new(None));
    let (reply, incoming) = mpsc::sync_channel(1);
    let callback: IMFSourceReaderCallback = Callback {
        feed: feed.clone(),
        format: format.clone(),
        reply,
    }
    .into();
    let settings = api.attrs(4)?;
    settings.SetUnknown(&MF_SOURCE_READER_ASYNC_CALLBACK, &callback)?;
    settings.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)?;
    settings.SetUINT32(&MF_SOURCE_READER_DISCONNECT_MEDIASOURCE_ON_SHUTDOWN, 1)?;
    settings.SetUINT32(&MF_LOW_LATENCY, 1)?;
    let mut reader = None;
    (api.reader)(source.0.as_raw(), settings.as_raw(), &mut reader).ok()?;
    let reader = reader.ok_or_else(|| Error::from(E_POINTER))?;
    let (layout0, turn) = configure(api, &reader, mode)?;
    *format.lock().map_err(|_| Error::from(E_FAIL))? = Some(layout0);
    let mut received = Instant::now();
    let mut ready = Instant::now();
    let mut pending = false;
    while !feed.stopped() {
        if received.elapsed() > Duration::from_secs(8) {
            let _ = reader.Flush(VIDEO);
            return Err(MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED.into());
        }
        if !pending {
            if Instant::now() < ready {
                std::thread::sleep(Duration::from_millis(8));
                continue;
            }
            reader.ReadSample(VIDEO, 0, None, None, None, None)?;
            pending = true;
            ready = Instant::now() + Duration::from_millis(if feed.wanted() { 125 } else { 500 });
        }
        let packet = match incoming.recv_timeout(Duration::from_millis(15)) {
            Ok(p) => p,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => return Err(E_FAIL.into()),
        };
        pending = false;
        match packet {
            Packet::Frame(image) => {
                received = Instant::now();
                feed.publish(image);
            }
            Packet::Skipped => received = Instant::now(),
            Packet::Changed => {
                let current = layout(api, &reader, mode, turn)?;
                *format.lock().map_err(|_| Error::from(E_FAIL))? = Some(current);
            }
            Packet::Empty => (),
            Packet::Error(code) => return Err(code.into()),
        }
    }
    let _ = reader.Flush(VIDEO);
    Ok(())
}

pub(super) fn run(
    device: Option<Device>,
    mode: Mode,
    feed: Arc<Feed>,
) -> std::result::Result<Vec<Device>, String> {
    if feed.stopped() {
        return Ok(vec![]);
    }
    let runtime = Runtime::open()?;
    let api = runtime.0;
    unsafe {
        let attrs = api.attrs(2).map_err(message)?;
        attrs
            .SetGUID(
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
            )
            .map_err(message)?;
        if let Some(device) = device {
            capture(api, &attrs, device, mode, feed).map_err(message)?;
            Ok(vec![])
        } else {
            enumerate(api, &attrs).map_err(message)
        }
    }
}
