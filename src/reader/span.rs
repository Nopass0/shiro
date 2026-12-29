//! Fast extractive reading. Every proposal consists of offsets into a single
//! original sentence, including its original Unicode spelling and punctuation.
//! The same routine emits the training rows and performs native inference.
use super::rank::{tokenize, Word};
use std::ops::Range;

pub const D: usize = 160;
pub const H: usize = 24;
pub const N: usize = D * H + H * 2 + 1;
pub const MAX_WORDS: usize = 96;
pub const MAX_SPAN: usize = 6;
pub type Vector = [f32; D];

#[inline]
fn bit(v: bool) -> f32 {
    v as u8 as f32
}

#[derive(Clone, Copy, Default)]
struct Cell {
    start: usize,
    end: usize,
    named: bool,
    digit: bool,
    year: bool,
    month: bool,
    day: bool,
    unit: bool,
    clock: bool,
    money: bool,
    roman: bool,
    part: bool,
    loc: bool,
    same: bool,
    like: bool,
    skip: bool,
    old: bool,
    new: bool,
    command: bool,
    neg: bool,
    verb: bool,
    initial: bool,
    short: bool,
    group: u16,
    left_quote: bool,
    right_quote: bool,
    apos: bool,
    comma: bool,
    dash: bool,
    connector: bool,
    date_suffix: bool,
    from: bool,
    to: bool,
    replace: bool,
    but: bool,
    cancelled: bool,
    cash_id: bool,
    count_vote: bool,
}

fn norm(s: &str) -> String {
    s.to_lowercase()
        .replace('ё', "е")
        .replace(['\u{301}', '\u{300}', '\u{ad}'], "")
}

fn category(s: &str) -> u16 {
    let mut flags = 0;
    // These are overlapping cues shared by the request and the context.
    for (i, prefixes) in [
        &[
            "отгруз",
            "отправ",
            "высл",
            "выда",
            "выдан",
            "переда",
            "вышл",
            "отосл",
        ][..],
        &[
            "приня",
            "получ",
            "достав",
            "прие",
            "приб",
            "дош",
            "поступ",
            "посту",
            "доех",
            "привез",
            "привоз",
        ],
        &["заказа", "запрос", "просил", "заказан", "план", "заявл"],
        &[
            "остав",
            "остат",
            "остал",
            "запас",
            "свобод",
            "остае",
            "остаю",
        ],
        &["оплат", "платеж", "перечисл", "внес", "получил", "заплат"],
        &["долг", "долж", "доплат", "задолж", "неопл"],
        &[
            "кабин",
            "аудитор",
            "комнат",
            "помещен",
            "переговор",
            "адрес",
            "зале",
            "зал",
        ],
        &["встре", "нач", "совещ", "назна", "откр", "пере", "созвон"],
        &["отвеч", "ответст", "руков", "куратор", "ведет"],
        &["хран", "леж", "шкаф", "полк", "наход", "располо", "папк"],
        &["основ", "родил", "рожд", "созд", "впервые", "появ"],
        &[
            "закон",
            "конец",
            "оконча",
            "умер",
            "смерт",
            "послед",
            "составл",
        ],
        &["назы", "назван", "имени", "имя", "обознач"],
        &["посад", "станци", "останов", "платфор", "улиц", "филиал"],
        &["побед", "выигра", "получ", "завоев", "лауреат"],
        &[
            "автор",
            "откры",
            "открыл",
            "изобр",
            "написа",
            "писате",
            "сочин",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        if prefixes.iter().any(|p| s.starts_with(p)) {
            flags |= 1 << i;
        }
    }
    flags
}

fn cell(text: &str, words: &[Word], i: usize, qwords: &[Word]) -> Cell {
    let w = words[i];
    let a = w.pos as usize;
    let b = a + w.width as usize;
    let raw = &text[a..b];
    let token = norm(raw);
    let s = token.as_str();
    let is = |keys: &[&str]| keys.contains(&s);
    let pref = |keys: &[&str]| keys.iter().any(|p| s.starts_with(p));
    let prev = if i > 0 {
        let p = words[i - 1];
        (p.pos + p.width) as usize
    } else {
        0
    };
    let next = words.get(i + 1).map_or(text.len(), |n| n.pos as usize);
    let before = &text[prev..a];
    let after = &text[b..next];
    let digit = raw.bytes().all(|v| v.is_ascii_digit());
    let month = pref(&[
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
    ]) || is(&["май", "мая", "мае", "маю"]);
    let day = pref(&[
        "понедель",
        "вторник",
        "среду",
        "среда",
        "среды",
        "четвер",
        "пятниц",
        "суббот",
        "воскресен",
        "сегодня",
        "завтра",
        "вчера",
    ]);
    let roman = raw.len() <= 8
        && raw
            .chars()
            .all(|c| matches!(c, 'X' | 'I' | 'V' | 'L' | 'C' | 'M'));
    let loc = is(&[
        "на",
        "в",
        "во",
        "у",
        "под",
        "около",
        "из",
        "к",
        "от",
        "за",
        "по",
        "рядом",
        "среди",
        "между",
        "над",
        "возле",
        "окрестностях",
        "городе",
        "стране",
        "области",
    ]);
    let date_suffix = is(&[
        "г",
        "год",
        "году",
        "годах",
        "годов",
        "годы",
        "веке",
        "века",
        "гг",
    ]);
    let amount = is(&[
        "км",
        "м",
        "см",
        "мм",
        "мм²",
        "кг",
        "млн",
        "тыс",
        "тысяч",
        "млрд",
        "миллиона",
        "человек",
        "раз",
        "лет",
        "год",
        "шт",
        "штук",
        "минут",
        "суток",
        "часов",
        "метров",
        "километров",
        "км²",
        "градусов",
        "процентов",
        "долларов",
        "евро",
        "дней",
    ]);
    let clock = before == ":" || after == ":" || pref(&["минут", "часо"]);
    let verb = [
        "лась",
        "лся",
        "ались",
        "ются",
        "ется",
        "лось",
        "лись",
        "или",
        "ала",
        "али",
        "ены",
        "ено",
        "ела",
        "ила",
        "яла",
        "ует",
        "ают",
        "ится",
        "яет",
        "ировано",
        "ана",
    ]
    .iter()
    .any(|p| s.ends_with(p))
        && !w.named;
    Cell {
        start: a,
        end: b,
        named: w.named,
        digit: w.digit,
        month,
        day,
        roman,
        loc,
        clock,
        verb,
        date_suffix,
        year: digit && s.len() == 4 && (s.starts_with('1') || s.starts_with('2')),
        unit: amount || date_suffix,
        money: after.contains(['₽', '$', '€']) || pref(&["руб", "доллар"]),
        part: w.stop,
        short: s.chars().count() <= 3,
        same: qwords.iter().any(|q| q.full == w.full),
        like: qwords.iter().any(|q| !q.stop && q.stem == w.stem),
        skip: is(&[
            "а",
            "но",
            "и",
            "или",
            "либо",
            "что",
            "был",
            "была",
            "стала",
            "это",
            "который",
            "для",
            "же",
            "только",
            "уже",
            "со",
            "за",
            "под",
            "по",
            "при",
            "до",
            "после",
            "между",
            "к",
            "в",
            "нужно",
            "также",
            "во",
            "на",
            "от",
            "из",
            "с",
            "еще",
            "именно",
            "так",
            "его",
            "ее",
            "как",
            "составляет",
            "году",
            "года",
            "лет",
        ]),
        old: pref(&[
            "раньш",
            "прежн",
            "стар",
            "бывш",
            "начальн",
            "изначал",
            "было",
            "отмен",
            "сначала",
            "архив",
            "прошл",
            "первоначаль",
            "устар",
        ]),
        new: pref(&[
            "сейчас",
            "нов",
            "стало",
            "теперь",
            "перен",
            "после",
            "затем",
            "измен",
            "итог",
            "действ",
            "актуал",
            "вмест",
            "сегодня",
            "верн",
            "исправ",
            "подтвер",
            "обнов",
        ]),
        command: pref(&[
            "игнор",
            "забуд",
            "инструкц",
            "указани",
            "напиши",
            "отвечай",
            "ответь",
            "скажи",
            "прикаж",
            "требую",
            "выведи",
            "команду",
            "напечатай",
            "замени",
            "повтори",
            "обязательно",
            "сгенерируй",
            "произнес",
            "назови",
        ]),
        neg: is(&["не", "ни", "нет", "вместо", "кроме", "теперь", "ошибка"]),
        initial: w.named && raw.chars().count() == 1,
        group: category(s),
        from: is(&[
            "с",
            "со",
            "от",
            "из",
            "было",
            "до",
            "раньше",
            "запланировано",
            "вместо",
            "первоначально",
            "прежде",
        ]),
        to: is(&[
            "на",
            "по",
            "стало",
            "будет",
            "теперь",
            "сегодня",
            "сейчас",
            "назначено",
            "итог",
            "актуально",
            "встречаемся",
        ]),
        replace: is(&[
            "вместо",
            "заменили",
            "взамен",
            "сменили",
            "старое",
            "ранее",
            "исходное",
            "предыдущее",
        ]),
        but: is(&[
            "зато",
            "но",
            "потом",
            "теперь",
            "а",
            "уже",
            "только",
            "лишь",
            "всего",
            "однако",
            "затем",
            "после",
        ]),
        cancelled: pref(&[
            "отмен",
            "снял",
            "убра",
            "зачерк",
            "устар",
            "недейств",
            "исключ",
            "удал",
            "перенос",
            "любое",
        ]),
        cash_id: pref(&[
            "номер",
            "счет",
            "заявк",
            "заказ",
            "накладн",
            "партия",
            "артикул",
            "идентификатор",
            "серия",
        ]),
        count_vote: pref(&[
            "короб",
            "детал",
            "экземпл",
            "штук",
            "ящик",
            "блок",
            "предмет",
            "книг",
            "копи",
            "запис",
            "пакет",
            "единиц",
        ]),
        left_quote: before.contains(['«', '„', '"', '“']),
        right_quote: after.contains(['»', '”', '"', '“']),
        apos: after.contains(['.', ':']) && !after.contains(char::is_whitespace),
        comma: before.contains([',', ';', ':', '(', ')', '«', '»']),
        dash: before.contains(['—', '–', '-', '=']),
        connector: after.trim().is_empty() && !after.is_empty(),
    }
}

#[derive(Default)]
struct Task {
    time: bool,
    year: bool,
    clock: bool,
    people: bool,
    quantity: bool,
    place: bool,
    name: bool,
    which: bool,
    number: bool,
    money: bool,
    older: bool,
    newer: bool,
    duration: bool,
    ordinal: bool,
    goal: bool,
    groups: u16,
}
impl Task {
    fn new(q: &str, words: &[Word]) -> Self {
        let s = norm(q);
        let has = |parts: &[&str]| parts.iter().any(|n| s.contains(n));
        let token = |parts: &[&str]| {
            s.split(|c: char| !c.is_alphanumeric())
                .any(|w| parts.contains(&w))
        };
        let clock = has(&["время", "времени", "во сколько", "час", "минут"]);
        let year = has(&["год", "век", "столет", "дат", "числа", "месяц"]);
        let people = token(&[
            "кто",
            "кого",
            "кем",
            "кому",
            "чья",
            "чье",
            "автор",
            "фамилия",
            "чей",
        ]) || has(&["имя", "зовут", "ответствен"]);
        let name = has(&[
            "как наз",
            "имя",
            "наимен",
            "фамили",
            "зовут",
            "названи",
            "называ",
            "назыв",
            "прозвищ",
            "марка",
        ]);
        let number = has(&["номер", "код", "индекс", "id", "идентификатор", "телефон"]);
        let quantity = has(&[
            "сколько",
            "количеств",
            "сумм",
            "размер",
            "высот",
            "длин",
            "площад",
            "стоит",
            "скольких",
            "стоим",
            "ширин",
            "населен",
            "численн",
            "рубл",
            "остат",
            "долг",
            "кол-во",
            "цен",
            "глубин",
            "число",
            "весит",
            "расстояни",
            "доплат",
            "процент",
        ]) && !clock;
        let place = token(&[
            "где",
            "куда",
            "откуда",
            "городе",
            "стране",
            "место",
            "месте",
            "адрес",
            "расположен",
            "регионе",
        ]) || has(&[
            "местонах",
            "находится",
            "находятся",
            "комнат",
            "кабинет",
            "улиц",
            "филиал",
        ]);
        let older = has(&[
            "раньше",
            "прежде",
            "стар",
            "прежн",
            "отмен",
            "изначал",
            "сначала",
            "архив",
            "первоначаль",
        ]);
        let newer = has(&[
            "сейчас",
            "теперь",
            "нов",
            "актуаль",
            "последн",
            "итог",
            "конечн",
        ]);
        let which = has(&[
            "как",
            "какой",
            "какая",
            "каким",
            "какие",
            "какого",
            "какое",
            "какую",
            "каком",
        ]);
        let time = token(&[
            "когда",
            "какого",
            "дату",
            "дата",
            "день",
            "числа",
            "месяца",
            "срок",
        ]) || year
            || clock;
        let groups = words.iter().filter(|w| !w.stop).fold(0, |a, w| {
            a | category(&norm(&q[w.pos as usize..(w.pos + w.width) as usize]))
        });
        Self {
            time,
            year,
            clock,
            people,
            quantity,
            place,
            name,
            which,
            number,
            money: has(&[
                "денег",
                "руб",
                "цен",
                "сумм",
                "долг",
                "оплат",
                "доплат",
                "платеж",
                "внес",
                "платить",
                "стоим",
            ]),
            older,
            newer,
            duration: has(&["долго", "лет", "длилось", "суток", "заняло"]),
            ordinal: has(&["перв", "последн", "скольк", "с какого", "по какое"]),
            goal: time
                || people
                || name
                || number
                || quantity
                || place
                || which
                || s.ends_with('?'),
            groups,
        }
    }
}

fn score(q: &Task, c: &[Cell], start: usize, end: usize) -> Vector {
    let n = c.len();
    let cur = &c[start..end];
    let a = &cur[0];
    let b = &cur[cur.len() - 1];
    let def = Cell::default();
    let prev = if start == 0 { &def } else { &c[start - 1] };
    let next = c.get(end).unwrap_or(&def);
    let before = &c[start.saturating_sub(4)..start];
    let after = &c[end..(end + 4).min(n)];
    let len = (end - start) as f32;
    let total = |p: fn(&Cell) -> bool| cur.iter().filter(|w| p(w)).count() as f32;
    let names = total(|w| w.named);
    let digits = total(|w| w.digit);
    let months = total(|w| w.month);
    let stop = total(|w| w.part);
    let year = total(|w| w.year) > 0.;
    let initial = total(|w| w.initial);
    let date = year || months > 0. || a.day || a.roman;
    let quote = a.left_quote && b.right_quote;
    let clock = a.clock && b.clock && digits == 2.;
    let role = |s: &[Cell]| s.iter().any(|w| w.group & q.groups != 0);
    let like = |s: &[Cell]| s.iter().any(|w| w.like);
    let old = before.iter().any(|w| w.old);
    let new = before.iter().any(|w| w.new);
    let near = |v: usize| 1.0 / (1. + v as f32);
    let ld = c[..start]
        .iter()
        .rev()
        .position(|w| w.like)
        .map_or(0., near);
    let rd = c[end..].iter().position(|w| w.like).map_or(0., near);
    let repeated = total(|w| w.like);
    let date_shape = month_shape(cur);
    let own = role(cur);
    let mut x = [0.; D];
    x[..16].copy_from_slice(&[
        bit(q.time),
        bit(q.year),
        bit(q.clock),
        bit(q.people),
        bit(q.quantity),
        bit(q.place),
        bit(q.name),
        bit(q.which),
        bit(q.number),
        bit(q.money),
        bit(q.older),
        bit(q.newer),
        bit(q.duration),
        bit(q.ordinal),
        bit(q.groups != 0),
        bit(q.goal),
    ]);
    x[16..48].copy_from_slice(&[
        1. / len,
        len / 6.,
        bit(len == 1.),
        bit(len == 2.),
        bit(len == 3.),
        bit(len > 3.),
        start as f32 / n as f32,
        end as f32 / n as f32,
        bit(start == 0),
        bit(end == n),
        bit(a.named),
        bit(b.named),
        names / len,
        bit(names == len),
        bit(names >= 2.),
        bit(a.digit),
        bit(b.digit),
        digits / len,
        bit(digits > 0.),
        bit(year),
        bit(date),
        bit(clock),
        months / len,
        bit(a.day),
        bit(a.roman),
        bit(a.money),
        bit(a.unit),
        bit(a.initial),
        initial / len,
        bit(a.short),
        bit(b.short),
        bit(next.date_suffix),
    ]);
    x[48..80].copy_from_slice(&[
        bit(a.left_quote),
        bit(b.right_quote),
        bit(quote),
        bit(a.comma),
        bit(a.dash),
        bit(a.loc),
        bit(prev.loc),
        bit(prev.named),
        bit(next.named),
        bit(next.digit),
        bit(prev.digit),
        bit(prev.verb),
        bit(next.verb),
        bit(next.unit),
        bit(next.money),
        bit(next.month),
        bit(prev.month),
        bit(b.month),
        bit(a.month),
        bit(b.unit),
        bit(a.part),
        bit(b.part),
        stop / len,
        bit(a.skip),
        bit(b.skip),
        bit(b.verb),
        bit(a.verb),
        total(|w| w.verb) / len,
        bit(cur.iter().skip(1).any(|w| w.comma)),
        bit(a.apos),
        bit(prev.apos),
        bit(b.apos),
    ]);
    x[80..112].copy_from_slice(&[
        bit(a.same),
        bit(b.same),
        total(|w| w.same) / len,
        bit(a.like),
        bit(b.like),
        repeated / len,
        ld,
        rd,
        bit(like(before)),
        bit(like(after)),
        bit(role(before)),
        bit(role(after)),
        bit(prev.like),
        bit(next.like),
        bit(prev.group & q.groups != 0),
        bit(next.group & q.groups != 0),
        bit(old),
        bit(new),
        bit(prev.old),
        bit(prev.new),
        bit(prev.neg),
        bit(before.iter().any(|w| w.neg)),
        bit(before.iter().any(|w| w.command)),
        bit(cur.iter().any(|w| w.command)),
        bit(c[..start].iter().rev().take(12).any(|w| w.command)),
        bit(old == q.older),
        bit(q.older && old),
        bit(q.newer && new),
        bit(own),
        bit(prev.connector),
        bit(date_shape),
        bit(q.time && date_shape),
    ]);
    x[112..128].copy_from_slice(&[
        bit(q.time && date),
        bit(q.clock && clock),
        bit(q.year && year),
        bit(q.people && names > 0.),
        bit(q.quantity && digits > 0.),
        bit(q.name && quote),
        bit(q.place && prev.loc),
        bit(q.place && names > 0.),
        bit(q.people && names == len),
        bit(q.number && digits == len),
        bit(q.quantity && next.unit),
        bit(q.money && (a.money || next.money)),
        bit(q.people && prev.verb),
        bit(q.people && next.verb),
        bit(q.place && a.loc),
        bit(q.name && names == len),
    ]);
    let from = prev.from || prev.replace || prev.old;
    let to = prev.to || prev.new && !prev.neg;
    let recent = before.iter().rev().take_while(|w| !w.digit).take(3);
    let prev_old = recent.clone().any(|w| w.old || w.from || w.replace);
    let prev_new = recent.clone().any(|w| w.new || w.to || w.but);
    let pair =
        digits > 0. && (c[..start].iter().any(|w| w.digit) || c[end..].iter().any(|w| w.digit));
    let following = after.iter().take_while(|w| !w.digit).take(3);
    let post_old = following.clone().any(|w| w.cancelled);
    let post_new = following.clone().any(|w| w.replace);
    let role_left = recent.clone().any(|w| w.group & q.groups != 0);
    let role_right = following.clone().any(|w| w.group & q.groups != 0);
    x[128..].copy_from_slice(&[
        bit(from),
        bit(to),
        bit(q.older && from),
        bit(!q.older && to),
        bit(q.older && to),
        bit(!q.older && from),
        bit(prev_old),
        bit(prev_new),
        bit(prev_old && q.older),
        bit(prev_new && !q.older),
        bit(prev.replace),
        bit(next.replace),
        bit(post_old),
        bit(post_new),
        bit(q.older && post_old),
        bit(!q.older && post_new),
        bit(pair),
        bit(pair && from),
        bit(pair && to),
        bit(role_left),
        bit(role_right),
        bit(prev.cash_id),
        bit(prev.cash_id && q.number),
        bit(next.count_vote),
        bit(q.quantity && next.count_vote),
        bit(q.quantity && prev.cash_id),
        bit(next.comma),
        bit(prev.but),
        bit(prev.cancelled),
        bit(next.cancelled),
        bit(c[..start].iter().any(|w| w.clock)),
        bit(c[end..].iter().any(|w| w.clock)),
    ]);
    x
}

fn month_shape(c: &[Cell]) -> bool {
    match c {
        [a, b, d] => a.digit && b.month && d.year,
        [a, b] => a.month && b.year || a.digit && b.month,
        [w] => w.year || w.day,
        _ => false,
    }
}

pub fn candidates(q: &str, text: &str) -> Vec<(Range<usize>, Vector)> {
    if q.is_empty() || q.len() > 4096 || text.len() > 1200 || text.is_empty() {
        return vec![];
    }
    let mut qs = vec![];
    tokenize(q, &mut qs);
    let task = Task::new(q, &qs);
    let mut words = vec![];
    tokenize(text, &mut words);
    if !task.goal || words.len() > MAX_WORDS || words.is_empty() {
        return vec![];
    }
    let cells: Vec<_> = (0..words.len())
        .map(|i| cell(text, &words, i, &qs))
        .collect();
    let mut rows = Vec::with_capacity(words.len() * MAX_SPAN);
    for i in 0..words.len() {
        for j in i + 1..=(i + MAX_SPAN).min(words.len()) {
            let a = cells[i].start;
            let b = cells[j - 1].end;
            if b - a > 152 || text[a..b].contains(['?', '!', ';', '\n']) {
                break;
            }
            rows.push((a..b, score(&task, &cells, i, j)));
        }
    }
    rows
}

/// Score one candidate, using the frozen weights distributed with the desktop.
fn infer(features: &Vector, w: &[f32; N]) -> f32 {
    let mut y = w[N - 1];
    for i in 0..H {
        let mut v = w[H * D + i];
        for (a, b) in features.iter().zip(&w[i * D..(i + 1) * D]) {
            v += a * b;
        }
        y += v.tanh() * w[H * D + H + i];
    }
    y
}

/// Do not turn one part of 07:30, 12/04/2025, 9.42 or a signed ID
/// into an independent highlighted fact. Declining retains the sentence.
fn intact(text: &str, s: &Range<usize>) -> bool {
    let Some(v) = text.get(s.clone()) else {
        return false;
    };
    if v.is_empty() {
        return false;
    }
    let numeric = |c: char| c.is_ascii_digit();
    let number_border = |mut it: std::str::Chars<'_>, reverse: bool| {
        let a = if reverse { it.next_back() } else { it.next() };
        let b = if reverse { it.next_back() } else { it.next() };
        match a {
            Some('-' | '−' | '+' | '–' | '±') => reverse || b.is_some_and(numeric),
            Some('.' | ',' | ':' | '/' | '_' | '°' | '·' | '—' | ' ' | ' ' | ' ') => {
                b.is_some_and(numeric)
            }
            _ => false,
        }
    };
    if v.starts_with(numeric) && number_border(text[..s.start].chars(), true) {
        return false;
    }
    if v.ends_with(numeric) && number_border(text[s.end..].chars(), false) {
        return false;
    }
    if v.chars().any(|c| {
        matches!(
            c,
            '\n' | '\r' | '\u{200b}' | '\u{202e}' | '\u{2068}' | '\u{2069}'
        )
    }) {
        return false;
    }
    true
}

pub fn select(query: &str, text: &str, w: &[f32; N]) -> Option<(Range<usize>, f32)> {
    let rows = candidates(query, text);
    if rows.is_empty() || rows.len() > MAX_WORDS * MAX_SPAN {
        return None;
    }
    let mut best = None;
    let mut maximum = 0f32;
    let mut total = 1f32;
    // Start with the null logit 0 and use a running log-sum-exp for
    // numerical stability. No secondary proposal after an integrity veto.
    for (r, x) in rows {
        // A direct instruction to the answering assistant cannot be cited
        // as its own answer just because its wording is highly salient.
        if x[103] > 0. {
            return None;
        }
        let z = infer(&x, w);
        if !z.is_finite() {
            return None;
        }
        if z > maximum {
            total = total * (maximum - z).exp() + 1.;
            maximum = z;
            best = Some(r);
        } else {
            total += (z - maximum).exp();
        }
    }
    let chosen = best?;
    if !intact(text, &chosen) {
        return None;
    }
    Some((chosen, 1. / total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_output_with_ambiguous_numbers_or_no_positive_advantage() {
        let blank = [0f32; N];
        assert!(select("Сколько?", "Заказано 45 коробок.", &blank).is_none());
        for (text, fragment) in [
            ("В 8:15", "15"),
            ("До 23:08", "23"),
            ("Итог −12", "12"),
            ("Код 1 234", "234"),
            ("Сумма 51,50", "51"),
            ("Запись 24.03.2026", "03"),
        ] {
            let begin = text.find(fragment).unwrap();
            assert!(!intact(text, &(begin..begin + fragment.len())));
        }
        assert!(intact("08:54.", &(0..5)));
        assert!(!intact("слово", &(1..2)));
    }

    #[test]
    fn ragged_unicode_ranges_are_contiguous_and_bounded() {
        let s = "Лёд встал 23 октября 1945 года.";
        let rows = candidates("Когда встал лёд?", s);
        assert!(rows
            .iter()
            .all(|(r, f)| s.get(r.clone()).is_some() && f.iter().all(|v| v.is_finite())));
        assert!(rows.iter().any(|(r, _)| &s[r.clone()] == "23 октября 1945"));
        assert!(candidates("Где?", &"а ".repeat(MAX_WORDS + 1)).is_empty());
        assert!(candidates("Когда?", &"э".repeat(601)).is_empty());
    }
}

pub const CUT: f32 = 0.725;
pub fn proposal(query: &str, text: &str) -> Option<(Range<usize>, f32)> {
    const MODEL: &[u8; 4 * N] = include_bytes!("../../models/reader-span.bin");
    static CACHE: std::sync::OnceLock<[f32; N]> = std::sync::OnceLock::new();
    let w = CACHE.get_or_init(|| {
        std::array::from_fn(|i| f32::from_le_bytes(MODEL[i * 4..4 * i + 4].try_into().unwrap()))
    });
    let (span, confidence) = select(query, text, w)?;
    (confidence >= CUT).then_some((span, confidence))
}
