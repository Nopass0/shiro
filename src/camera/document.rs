//! Один кадр для локальной проверки документа. Запрос списка камер не
//! начинает видеопоток. Один вызов read снимает только выбранную камеру.
//! Отдельный Halt не отменяет остальные задания после закрытия камеры.

use super::*;
use std::sync::atomic::Ordering::Acquire;
use std::thread;

const MISSING: &str = "Не удалось получить один кадр. Проверь выбор камеры и доступ в Windows.";
const OCCUPIED: &str = "Предыдущая проверка камеры ещё завершается.";
static ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Clone)]
pub(crate) struct Choice(Device);
impl Choice {
    pub(crate) fn name(&self) -> &str {
        &self.0.label
    }
}

struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.store(false, Release);
    }
}

/// Даже при зависании драйвера помечаем старый сеанс закрытым. Обработчик
/// capture после возврата из драйвера не публикует поздние кадры.
struct StopFeed(Halt);
impl Drop for StopFeed {
    fn drop(&mut self) {
        self.0.stop();
    }
}

fn start(
    select: Option<Device>,
    stop: &Halt,
    global: &Halt,
) -> Result<(Vec<Device>, Option<Arc<Image>>), String> {
    stop.check()?;
    global.check()?;
    if ACTIVE
        .compare_exchange(false, true, Acquire, Acquire)
        .is_err()
    {
        return Err(OCCUPIED.into());
    }
    let release = Guard;
    let read = select.is_some();
    let feed = Arc::new(Feed {
        halt: Halt::default(),
        want: AtomicBool::new(read),
        latest: Mutex::new(None),
        repaint: Context::default(),
    });
    let guard = StopFeed(feed.halt.clone());
    let source = feed.clone();
    let worker = thread::Builder::new()
        .name("shiro-document-camera".into())
        .spawn(move || {
            let _release = release;
            media::run(select, Mode::default(), source)
        })
        .map_err(|_| MISSING)?;
    let start = Instant::now();
    let mut first = None;
    while !worker.is_finished() {
        stop.check()?;
        global.check()?;
        if start.elapsed() > CONNECT {
            return Err(MISSING.into());
        }
        if read && first.is_none() {
            let mut slot = feed.latest.lock().map_err(|_| MISSING)?;
            if let Some(image) = slot.take() {
                first = Some(image);
                feed.want.store(false, Release);
                guard.0.stop();
            }
        }
        thread::sleep(Duration::from_millis(8));
    }
    let devices = worker.join().map_err(|_| MISSING)??;
    stop.check()?;
    global.check()?;
    Ok((devices, first))
}

pub(crate) fn list(stop: &Halt, global: &Halt) -> Result<Vec<Choice>, String> {
    let (devices, _) = start(None, stop, global)?;
    if devices.is_empty() {
        return Err("Камера не найдена. Можно выбрать снимок PNG или JPEG.".into());
    }
    Ok(devices.into_iter().map(Choice).collect())
}

pub(crate) fn read(device: &Choice, stop: &Halt, global: &Halt) -> Result<image::RgbImage, String> {
    let (_, image) = start(Some(device.0.clone()), stop, global)?;
    let data = image
        .filter(|a| a.valid(Size::Full) && a.at.elapsed() < CONNECT)
        .ok_or(MISSING)?;
    image::RgbImage::from_raw(data.w as u32, data.h as u32, data.rgb.clone())
        .ok_or_else(|| MISSING.into())
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn receipt_camera_does_nothing_when_already_stopped() {
        let stop = Halt::default();
        stop.stop();
        assert!(list(&stop, &Halt::default()).is_err());
        assert!(read(&Choice(Device::default()), &Halt::default(), &stop).is_err());
    }
}
