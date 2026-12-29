//! Features for a small residual on top of the general sentence ranker.
//! The same Rust extractor is used by the training driver and desktop.
//! These classes are cues, not labels. They may co-occur or be absent.
pub const D: usize = 44;
pub const H: usize = 12;
pub const N: usize = D * H + 2 * H + 1;
pub type Extra = [f32; D];

const CAL: u32 = 1;
const CLOCK: u32 = 2;
const PERSON: u32 = 4;
const PLACE: u32 = 8;
const QUANTITY: u32 = 16;
const MONEY: u32 = 32;
const ID: u32 = 64;
const CONTACT: u32 = 128;
const SHIP: u32 = 256;
const ARRIVE: u32 = 512;
const PLAN: u32 = 1024;
const REST: u32 = 2048;
const PAY: u32 = 4096;
const KEEP: u32 = 8192;
const MEET: u32 = 16384;
const ACCEPT: u32 = 32768;
const ACTIVE: u32 = 65536;
const OLD: u32 = 131072;
const CURRENT: u32 = 262144;
const UNKNOWN: u32 = 524288;
const GOAL: u32 = 1048576;
const TYPES: u32 = CAL | CLOCK | PERSON | PLACE | QUANTITY | MONEY | ID | CONTACT;
const STAGE: u32 = SHIP | ARRIVE | PLAN | REST | PAY | KEEP | MEET | ACCEPT | ACTIVE | GOAL;
const GROUPS: [u32; 18] = [
    CAL, CLOCK, PERSON, PLACE, QUANTITY, MONEY, ID, CONTACT, SHIP, ARRIVE, PLAN, REST, PAY, KEEP,
    MEET, ACCEPT, ACTIVE, GOAL,
];

#[derive(Default)]
pub struct Summary {
    signals: u32,
    digits: usize,
    long: bool,
    name: bool,
    office: bool,
    amount: bool,
}
fn norm(s: &str) -> String {
    s.to_lowercase()
        .replace('ё', "е")
        .replace(['\u{0301}', '\u{0300}'], "")
}
impl Summary {
    pub fn read(s: &str, question: bool) -> Self {
        let mut a = Self::default();
        let mut flag = 0;
        let lower = norm(s);
        let mut prev = "";
        let mut numeric = false;
        for (j, v) in s
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .enumerate()
        {
            if j != 0 && v.starts_with(char::is_uppercase) {
                a.name = true;
            }
        }
        for w in lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
        {
            let digit = w.bytes().any(|v| v.is_ascii_digit());
            let is = |set: &[&str]| set.contains(&w);
            let pref = |set: &[&str]| set.iter().any(|z| w.starts_with(z));
            if digit {
                a.digits += 1;
                a.long |= w.len() >= 4;
                a.amount |= w.len() < 4;
            }
            if question {
                if is(&[
                    "когда",
                    "числа",
                    "дата",
                    "дату",
                    "даты",
                    "день",
                    "срок",
                    "сроки",
                    "дню",
                    "дня",
                    "месяце",
                    "when",
                ]) {
                    flag |= CAL;
                }
                if is(&["время", "времени", "час", "часу", "часов"])
                    || prev == "во" && w == "сколько"
                {
                    flag |= CLOCK;
                }
                if is(&[
                    "кто",
                    "кому",
                    "кем",
                    "чье",
                    "чья",
                    "чей",
                    "чьи",
                    "кого",
                    "фамилия",
                    "имя",
                    "who",
                ]) {
                    flag |= PERSON;
                }
                if is(&["где", "куда", "откуда", "место", "места", "месте", "where"])
                    || pref(&["адрес"])
                {
                    flag |= PLACE;
                }
                if is(&["сколько", "количество", "скольких", "число"]) && prev != "во"
                {
                    flag |= QUANTITY;
                }
            } else if pref(&[
                "понедельн",
                "вторник",
                "среду",
                "среды",
                "среда",
                "среде",
                "четверг",
                "пятниц",
                "суббот",
                "воскресен",
                "завтра",
                "послезавтра",
                "сегодня",
                "вчера",
                "январ",
                "феврал",
                "март",
                "апрел",
                "июн",
                "июл",
                "август",
                "сентябр",
                "октябр",
                "ноябр",
                "декабр",
            ]) || is(&["май", "мая", "маю", "мае"])
            {
                flag |= CAL;
            }
            if pref(&[
                "утром",
                "вечером",
                "днем",
                "полден",
                "полуд",
                "полноч",
                "часа",
                "часо",
                "часу",
                "минут",
            ]) {
                flag |= CLOCK;
            }
            if is(&[
                "цена",
                "цену",
                "стоит",
                "цене",
                "счету",
                "ценой",
                "итого",
                "бюджет",
                "тариф",
                "руб",
                "долл",
                "eur",
                "usd",
                "коп",
            ]) || pref(&[
                "сумм",
                "стоимост",
                "рубл",
                "евро",
                "доллар",
                "оплат",
                "заплат",
                "взнос",
            ]) {
                flag |= MONEY;
            }
            if pref(&[
                "номер",
                "идентифик",
                "шифр",
                "код",
                "артикул",
                "индекс",
                "серий",
            ]) {
                flag |= ID;
            }
            if pref(&[
                "телефон",
                "добавочн",
                "почт",
                "емейл",
                "контакт",
                "звон",
                "связат",
                "позвон",
            ]) || is(&["email", "mail"])
            {
                flag |= CONTACT;
            }
            if pref(&[
                "отгруз",
                "отправ",
                "выеха",
                "выед",
                "вышл",
                "выезд",
                "уеха",
                "уед",
                "послал",
                "послан",
                "выслан",
                "выслал",
                "отбыл",
                "отошл",
                "отгруж",
                "погруж",
                "погруз",
                "отпуст",
                "отпущ",
                "вывез",
            ]) {
                flag |= SHIP;
            }
            if pref(&[
                "привез",
                "привоз",
                "прибыл",
                "прибуд",
                "прибыт",
                "приех",
                "приед",
                "достав",
                "получ",
                "поступ",
                "доех",
                "дошл",
                "дойде",
                "доед",
                "принес",
                "пришл",
                "придет",
                "везут",
                "довез",
                "вруч",
                "задерж",
                "опозд",
                "курьер",
            ]) {
                flag |= ARRIVE;
            }
            if pref(&[
                "заплан",
                "планир",
                "заказан",
                "заказал",
                "просил",
                "попрос",
                "нужн",
                "нужно",
                "запрос",
                "просьб",
                "заявк",
                "ожидал",
                "потреб",
                "требов",
                "хотел",
                "оформил",
                "требуе",
                "заявлен",
            ]) {
                flag |= PLAN;
            }
            if pref(&[
                "остат",
                "остал",
                "остаю",
                "остае",
                "остане",
                "недост",
                "нехват",
                "неполуч",
                "разниц",
                "свободн",
                "недопла",
                "долг",
                "должн",
                "доплат",
            ]) {
                flag |= REST;
            }
            if pref(&[
                "оплат",
                "уплат",
                "заплат",
                "платеж",
                "перечис",
                "перевел",
                "внес",
                "переведе",
                "списан",
                "аванс",
                "отдал",
                "выплат",
                "оплачен",
                "уплачен",
            ]) {
                flag |= PAY;
            }
            if pref(&[
                "леж",
                "стои",
                "хран",
                "наход",
                "полож",
                "оставил",
                "местополож",
                "размещ",
                "спрят",
                "убра",
                "поставил",
                "искать",
                "ищи",
                "ключ",
                "папк",
                "бумаг",
                "находит",
            ]) {
                flag |= KEEP;
            }
            if pref(&[
                "встреч",
                "собран",
                "собрат",
                "собер",
                "собираем",
                "совещ",
                "созвон",
                "конференц",
                "планерк",
                "заседан",
                "переговор",
                "прием",
                "лекци",
                "начал",
                "начнет",
                "начин",
            ]) {
                flag |= MEET;
            }
            if pref(&[
                "принима",
                "принял",
                "приемк",
                "регистри",
                "приня",
                "получ",
                "подпис",
                "одобр",
                "согласов",
                "утверд",
                "зарегистр",
            ]) {
                flag |= ACCEPT;
            }
            if pref(&[
                "ответствен",
                "отвеча",
                "ответит",
                "ведет",
                "занимает",
                "руковод",
                "исполнител",
                "куратор",
                "заня",
                "провер",
                "дежур",
                "назначен",
                "поруч",
                "возглав",
                "организ",
            ]) {
                flag |= ACTIVE;
            }
            if pref(&[
                "сначала",
                "стар",
                "устаре",
                "вчераш",
                "отмен",
                "прошл",
                "раньше",
                "прошед",
                "первонач",
                "первая",
                "первой",
                "предыдущ",
                "прежн",
                "ранее",
                "архив",
                "вначале",
                "отозв",
                "прошлый",
                "чернов",
                "предвар",
                "неактуа",
                "изначал",
            ]) || is(&["вместо", "был", "была", "были"])
            {
                flag |= OLD;
            }
            if pref(&[
                "факти",
                "окончат",
                "актуаль",
                "сейчас",
                "действу",
                "итог",
                "теперь",
                "обнов",
                "вместо",
                "последн",
                "перене",
                "исправ",
                "сменил",
                "заменил",
                "поменял",
                "новы",
                "нова",
                "ново",
                "повторн",
                "стало",
                "уточн",
                "подтвер",
                "реальн",
            ]) {
                flag |= CURRENT;
            }
            if is(&[
                "нет",
                "неизвестно",
                "уточняется",
                "неизвестна",
                "неизвестен",
            ]) || prev == "не"
                && pref(&[
                    "сообщ",
                    "извест",
                    "указ",
                    "назва",
                    "опред",
                    "решен",
                    "записан",
                    "отражен",
                    "зафикс",
                    "привед",
                ])
            {
                flag |= UNKNOWN;
            }
            if pref(&[
                "склад",
                "пункт",
                "офис",
                "магазин",
                "базу",
                "базе",
                "приемк",
                "терминал",
                "адресат",
                "получат",
                "покупател",
                "клиент",
                "филиал",
                "стеллаж",
                "полку",
                "полке",
                "ящик",
                "корпус",
                "здание",
                "здании",
                "двер",
                "кабинет",
                "отделен",
                "зал",
                "шкаф",
                "комнат",
                "полк",
                "подъезд",
            ]) {
                flag |= GOAL;
                if !question {
                    flag |= PLACE;
                }
            }
            if !question
                && (pref(&[
                    "переул",
                    "проспект",
                    "улиц",
                    "набереж",
                    "адрес",
                    "останов",
                    "шоссе",
                    "площад",
                    "этаж",
                    "проезд",
                ]) || is(&["ул", "д", "пос", "пр"]))
            {
                flag |= PLACE;
            }
            if !question
                && (pref(&[
                    "штук",
                    "короб",
                    "мест",
                    "пач",
                    "ящик",
                    "единиц",
                    "детал",
                    "посыло",
                    "набор",
                    "лист",
                    "билет",
                    "тонн",
                    "мешк",
                    "угол",
                    "сотруд",
                    "экземпл",
                    "участник",
                    "вагон",
                    "машин",
                    "заказов",
                ]) || is(&["шт", "кг", "л", "м", "км"]))
                && (numeric || a.digits > 0)
            {
                flag |= QUANTITY;
            }
            if !question
                && pref(&[
                    "координатор",
                    "автор",
                    "сотрудник",
                    "оператор",
                    "секретар",
                    "начальн",
                    "диспетч",
                    "заместител",
                    "менеджер",
                    "мастер",
                    "директор",
                    "коллег",
                ])
            {
                flag |= PERSON;
            }
            if pref(&[
                "накладн",
                "заказ",
                "заявк",
                "груз",
                "участок",
                "партия",
                "партии",
                "партию",
                "постав",
                "посыл",
                "договор",
                "счет",
                "документ",
                "инвойс",
                "курьер",
                "график",
                "планерк",
                "склад",
                "проект",
                "филиал",
                "выдач",
                "достав",
                "отгру",
                "отчет",
                "бронь",
                "броню",
                "броня",
                "билет",
                "посылк",
            ]) {
                a.office = true;
            }
            numeric = digit;
            prev = w;
        }
        if s.contains(['₽', '$', '€']) {
            flag |= MONEY;
        }
        if s.contains('№') {
            flag |= ID;
        }
        if s.contains('@') {
            flag |= CONTACT;
        }
        if !question {
            let b = s.as_bytes();
            if b.windows(3)
                .any(|t| t[0].is_ascii_digit() && t[1] == b':' && t[2].is_ascii_digit())
            {
                flag |= CLOCK;
            }
            if b.windows(5).any(|t| {
                t[0].is_ascii_digit()
                    && t[1] == b'.'
                    && t[2].is_ascii_digit()
                    && t[3].is_ascii_digit()
                    && matches!(t[4], b'.' | b'/')
            }) {
                flag |= CAL;
            }
            if a.name && flag & (ACTIVE | ACCEPT | PLAN | SHIP | PERSON) != 0 {
                flag |= PERSON;
            }
            if a.digits > 0 && flag & (ARRIVE | SHIP | PLAN | REST | GOAL | ACCEPT) != 0 {
                flag |= QUANTITY;
            }
        }
        a.signals = flag;
        a
    }
}

pub fn features(q: &Summary, row: &str, base: &[f32; 64], logit: f32, n: usize) -> Extra {
    let s = Summary::read(row, false);
    let a = q.signals;
    let b = s.signals;
    let mut x = [0.; D];
    let bit = |v: bool| v as u8 as f32;
    let hit = |m| bit(a & b & m != 0);
    for (i, m) in GROUPS.iter().enumerate() {
        x[i] = hit(*m);
    }
    x[18..].copy_from_slice(&[
        (a & b & STAGE).count_ones() as f32 / 2.,
        (a & b & TYPES).count_ones() as f32 / 2.,
        bit(a & STAGE != 0 && b & STAGE != 0 && a & b & STAGE == 0),
        bit(a & TYPES != 0 && b & TYPES != 0 && a & b & TYPES == 0),
        bit(a & PERSON != 0 && s.name),
        bit(a & ID != 0 && s.long),
        bit(a & QUANTITY != 0 && s.amount),
        bit(q.digits > 0 && base[10] > 0.),
        bit(q.digits > 0 && s.digits > 0 && base[10] == 0.),
        bit(q.office),
        bit(s.office),
        bit(b & OLD != 0),
        bit(b & CURRENT != 0),
        hit(OLD),
        hit(CURRENT),
        bit(a & OLD == 0 && b & OLD != 0 && b & CURRENT == 0),
        bit(a & OLD != 0 && b & CURRENT != 0),
        bit(b & UNKNOWN != 0),
        bit(b & (CLOCK | CAL) != 0),
        bit(b & PLACE != 0),
        bit(b & MONEY != 0),
        bit(b & QUANTITY != 0),
        bit(s.name),
        logit.clamp(-8., 8.) * 0.20,
        bit(n <= 4),
        base[1],
    ]);
    x
}

const BYTES: &[u8; 4 * N] = include_bytes!("../../models/reader-roles.bin");
pub fn adjust(x: &Extra) -> f32 {
    const SCALE: f32 = 3.2;
    static MODEL: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let w = MODEL.get_or_init(|| {
        std::array::from_fn(|i| f32::from_le_bytes(BYTES[4 * i..4 * i + 4].try_into().unwrap()))
    });
    let mut y = w[N - 1];
    for h in 0..H {
        let mut a = w[H * D + h];
        for (j, v) in x.iter().enumerate() {
            a += v * w[h * D + j];
        }
        y += a.tanh() * w[H * D + H + h];
    }
    SCALE * (y / SCALE).tanh()
}
