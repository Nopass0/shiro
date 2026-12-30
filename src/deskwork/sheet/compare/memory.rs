//! Локальное предпочтение для двух выгрузок. Обучение только по кнопке.
//! Вход специально ограничен заголовками, единицами и четырьмя индексами.
//! В памяти остаются разреженные веса и признаки без путей и значений строк.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
#[path = "roles.rs"]
mod roles;

// Класс отдельного слова нужен только как дополнительное подтверждение.
// Даже близкие по роли «вклад» и «платёж» нельзя заменять друг другом.
pub(super) fn action_agrees(a: &str, b: &str) -> bool {
    let (Some(x), Some(y)) = (roles::predict(&[a], true), roles::predict(&[b], true)) else {
        return false;
    };
    x.id == y.id && x.score.min(y.score) >= 0.98 && matches!(x.id, 38..=43 | 53..=54)
}

type Vector = Vec<(u64, f32)>;
pub(super) type Mapping = [[usize; 2]; 2];
#[derive(Clone, Copy)]
pub(super) struct Columns<'a> {
    pub(super) headers: &'a [String],
    pub(super) units: &'a [Option<String>],
}

fn tag<T: Hash>(value: T) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}

// Сохраняем отличительные части длинных слов. Одинаковые первые буквы
// («покупка» и «покупатель») не дают права подменить объект.
fn stem(word: &str) -> String {
    if word.chars().all(|ch| ('а'..='я').contains(&ch)) {
        if let Some(base) = word.strip_suffix("ок") {
            if base.chars().count() >= 4 {
                // Например, «поставок» и «поставки».
                return format!("{base}к");
            }
        }
        for end in [
            "ами", "ями", "ов", "ах", "ях", "ой", "ей", "ом", "ем", "а", "я", "ы", "и", "у", "е",
            "й", "ь",
        ] {
            if let Some(prefix) = word.strip_suffix(end) {
                if prefix.chars().count() >= 4 {
                    return prefix.to_owned();
                }
            }
        }
    }
    word.to_owned()
}

// Порядок слов, пробелы, регистр и обозначение единицы могут измениться.
// Не переносим решение на другое число, знак, отрицание или новый уточнитель.
struct Features {
    terms: Vec<u64>,
    vector: Vector,
    role: Option<roles::Class>,
    guards: Vec<u64>,
}
fn unit_for<'a>(header: &str, unit: Option<&'a str>) -> Option<&'a str> {
    let clean = header.trim().to_lowercase().replace('ё', "е");
    match (unit, clean.as_str()) {
        (None, "л/с") | (Some("л"), "номер л. счета" | "л. счет") => Some(""),
        _ => unit,
    }
}
fn features(header: &str, unit: Option<&str>) -> Option<Features> {
    let unit = unit_for(header, unit)?;
    let header = header
        .to_lowercase()
        .replace('ё', "е")
        .replace("кол-во", "количество")
        .replace('№', " номер ");
    let mut vector = vec![];
    let mut terms = vec![];
    let mut words = vec![];
    let mut guards = vec![];
    if header.contains(['+', '−', '%', '=', '!', '?', '±', '<', '>', '–', '—'])
        || !unit.is_empty() && header.contains('-')
    {
        return None;
    }
    for word in header.split(|c: char| !c.is_alphanumeric() && !matches!(c, '№' | '#')) {
        // Единица прошла проверку в Python. Здесь удаляем только её запись.
        if word.is_empty()
            || match unit {
                "₽" => matches!(word, "руб" | "рублей" | "рубля" | "рубль" | "rub" | "rur"),
                "$" => matches!(word, "usd" | "доллар" | "доллара" | "долларов"),
                "€" => matches!(word, "eur" | "евро"),
                "шт" => matches!(word, "шт" | "штук" | "штуки" | "штука" | "pcs"),
                "кг" => matches!(
                    word,
                    "кг" | "kg" | "килограмм" | "килограмма" | "килограммов"
                ),
                "л" => matches!(word, "л" | "литр" | "литра" | "литров"),
                "ч" => word == "ч",
                "м" | "см" | "км" | "мин" | "дн" => {
                    super::condition::unit_word(word) == Some(unit)
                }
                _ => false,
            }
        {
            continue;
        }
        let word = match word {
            "#" | "no" => "номер",
            "идентификатор" | "ид" => "id",
            "артикул" | "арт" => "артикул",
            _ => word,
        };
        let letters = word.chars().collect::<Vec<_>>();
        let term = tag(stem(word));
        if word.chars().any(char::is_numeric)
            || matches!(
                word,
                "не" | "нет"
                    | "без"
                    | "до"
                    | "после"
                    | "предыдущий"
                    | "прошлый"
                    | "вместо"
                    | "возврат"
                    | "налог"
                    | "ндс"
                    | "сегодня"
                    | "вчера"
                    | "завтра"
                    | "год"
                    | "месяц"
                    | "день"
                    | "период"
                    | "неделя"
                    | "прогноз"
                    | "утром"
                    | "вечером"
                    | "брутто"
                    | "нетто"
                    | "минус"
                    | "плюс"
                    | "заказчик"
                    | "поставщик"
                    | "отмена"
                    | "отменено"
                    | "черновик"
            )
        {
            guards.push(term);
        }
        words.push(word);
        terms.push(term);
        vector.push((tag((0, word)), 0.7));
        vector.push((tag((2, term)), 1.2));
        for gram in letters.windows(3) {
            vector.push((tag((1, gram)), 1.));
        }
    }
    if terms.is_empty() {
        return None;
    }
    terms.sort_unstable();
    guards.sort_unstable();
    let role = roles::predict(&words, !unit.is_empty());
    if let Some(x) = role.filter(|x| x.score >= 0.55 && x.id != 34 && x.id != 64) {
        vector.push((tag((3, x.id)), (vector.len() as f32 * 2.25).sqrt()));
    }
    vector.sort_unstable_by_key(|&(k, _)| k);
    vector.dedup_by_key(|p| p.0);
    let norm = dot(&vector, &vector).sqrt();
    for (_, v) in &mut vector {
        *v /= norm;
    }
    Some(Features {
        terms,
        vector,
        role,
        guards,
    })
}

fn dot(a: &Vector, b: &Vector) -> f32 {
    let mut sum = 0.;
    let mut j = 0;
    for &(i, x) in a {
        while j < b.len() && b[j].0 < i {
            j += 1;
        }
        if j == b.len() {
            break;
        }
        if b[j].0 == i {
            sum += x * b[j].1;
        }
    }
    sum
}

struct Ranker {
    support: Features,
    weights: Vector,
    competitors: usize,
}

impl Ranker {
    fn train(columns: &[Option<Features>], selected: usize) -> Option<Self> {
        let mut weights = std::collections::BTreeMap::<u64, f32>::new();
        let positive = columns.get(selected)?.as_ref()?;
        let mut deltas = Vec::new();
        for (i, other) in columns.iter().enumerate() {
            if i == selected {
                continue;
            }
            let Some(other) = other else {
                continue;
            };
            let mut delta = std::collections::BTreeMap::from_iter(positive.vector.iter().copied());
            for &(k, v) in &other.vector {
                *delta.entry(k).or_default() -= v;
            }
            let norm2 = delta.values().map(|x| x * x).sum::<f32>();
            if norm2 < 0.0001 {
                return None;
            }
            deltas.push((delta, norm2));
        }

        // Проекция пассивно-агрессивного алгоритма на w·(x+ − x−) ≥ 1.
        // Верхняя граница работы — 4 обхода по 39 конкурентам на роль.
        for _ in 0..4 {
            for (delta, norm2) in &deltas {
                let margin = delta
                    .iter()
                    .map(|(k, v)| v * weights.get(k).copied().unwrap_or(0.))
                    .sum::<f32>();
                if margin >= 1. {
                    continue;
                }
                let scale = (1. - margin) / norm2;
                for (&k, &v) in delta {
                    *weights.entry(k).or_default() += v * scale;
                }
            }
        }
        Some(Self {
            competitors: positive.role.map_or(0, |role| {
                columns
                    .iter()
                    .flatten()
                    .filter_map(|x| x.role)
                    .filter(|v| v.id == role.id && v.score > 0.25)
                    .count()
            }),
            support: Features {
                terms: positive.terms.clone(),
                vector: positive.vector.clone(),
                role: positive.role,
                guards: positive.guards.clone(),
            },
            weights: weights.into_iter().collect(),
        })
    }
    fn predict(&self, columns: &[Option<Features>]) -> Option<usize> {
        let mut exact = columns
            .iter()
            .enumerate()
            .filter_map(|(i, x)| (x.as_ref()?.terms == self.support.terms).then_some(i));
        if let Some(i) = exact.next() {
            if let Some(old) = self
                .support
                .role
                .filter(|old| old.score > 0.7 && old.id != 34 && old.id != 64)
            {
                if columns
                    .iter()
                    .flatten()
                    .filter_map(|x| x.role)
                    .filter(|v| v.id == old.id && v.score > 0.25)
                    .count()
                    > self.competitors
                {
                    return None;
                }
            }
            return exact.next().is_none().then_some(i);
        }
        let mut first = None;
        let mut best = f32::NEG_INFINITY;
        let mut runner = f32::NEG_INFINITY;
        for (i, col) in columns.iter().enumerate() {
            let Some(x) = col else {
                continue;
            };
            let score = dot(&x.vector, &self.weights);
            if score > best {
                runner = best;
                best = score;
                first = Some(i);
            } else {
                runner = runner.max(score);
            }
        }
        let i = first?;
        let x = columns[i].as_ref()?;
        // Потеря или добавление части заголовка может менять смысл. Снять
        // ограничение разрешают лишь идентификаторы и нейтральные обозначения.
        if self.support.terms.len() != x.terms.len() {
            let (short, long) = if x.terms.len() < self.support.terms.len() {
                (&x.terms, &self.support.terms)
            } else {
                (&self.support.terms, &x.terms)
            };
            if short.iter().all(|n| long.contains(n)) {
                let neutral = [
                    "код",
                    "номер",
                    "id",
                    "всего",
                    "сумма",
                    "объем",
                    "вес",
                    "масса",
                    "фактически",
                    "оценка",
                    "наименование",
                    "имя",
                    "число",
                    "количество",
                ];
                if long
                    .iter()
                    .filter(|n| !short.contains(n))
                    .any(|&n| !neutral.iter().any(|w| n == tag(stem(w))))
                {
                    return None;
                }
            }
        }
        {
            let old = self.support.role?;
            let new = x.role?;
            if old.id != new.id
                || old.score < 0.70
                || new.score < 0.70
                || old.id == 34
                || old.id == 64
                || self.support.guards != x.guards
                || columns
                    .iter()
                    .flatten()
                    .filter_map(|f| f.role)
                    .filter(|c| c.id == old.id && c.score > 0.25)
                    .count()
                    != 1
            {
                return None;
            }
        }
        (best >= 0.14 && best - runner >= 0.29 && dot(&x.vector, &self.support.vector) >= 0.50)
            .then_some(i)
    }
}

struct Side {
    key: Ranker,
    amount: Ranker,
}
impl Columns<'_> {
    fn encode(&self) -> Option<Vec<Option<Features>>> {
        if !(2..=40).contains(&self.headers.len()) || self.units.len() != self.headers.len() {
            return None;
        }
        Some(
            self.headers
                .iter()
                .zip(self.units)
                .map(|(header, unit)| features(header, unit.as_deref()))
                .collect(),
        )
    }
    fn unit(&self, [k, v]: [usize; 2]) -> Option<&str> {
        if unit_for(self.headers.get(k)?, self.units.get(k)?.as_deref()) != Some("") {
            return None;
        }
        unit_for(self.headers.get(v)?, self.units.get(v)?.as_deref()).filter(|s| !s.is_empty())
    }
}
impl Side {
    fn train(input: Columns<'_>, [k, v]: [usize; 2]) -> Option<Self> {
        let encoded = input.encode()?;
        Some(Self {
            key: Ranker::train(&encoded, k)?,
            amount: Ranker::train(&encoded, v)?,
        })
    }
    fn inspect(
        &self,
        input: Columns<'_>,
        encoded: &[Option<Features>],
        unit: &str,
    ) -> [Option<usize>; 2] {
        let key = self
            .key
            .predict(encoded)
            .filter(|&i| unit_for(&input.headers[i], input.units[i].as_deref()) == Some(""));
        let amount = self
            .amount
            .predict(encoded)
            .filter(|&i| unit_for(&input.headers[i], input.units[i].as_deref()) == Some(unit));
        [key, amount]
    }
}

pub(super) struct Memory {
    sides: [Side; 2],
    unit: String,
}

impl Memory {
    pub(super) fn train(pair: [Columns<'_>; 2], chosen: Mapping) -> Option<Self> {
        let [a, b] = pair;
        let [left, right] = chosen;
        let unit = a.unit(left)?;
        if unit != b.unit(right)? {
            return None;
        }
        let model = Self {
            sides: [Side::train(a, left)?, Side::train(b, right)?],
            unit: unit.to_owned(),
        };
        // Чтобы не запомнить неоднозначный ключ, проверяем всю пару.
        (model.predict(pair) == Some(chosen)).then_some(model)
    }

    pub(super) fn predict(&self, [a, b]: [Columns<'_>; 2]) -> Option<Mapping> {
        let [k, v] = self.sides[0].inspect(a, &a.encode()?, &self.unit);
        let [l, w] = self.sides[1].inspect(b, &b.encode()?, &self.unit);
        Some([[k?, v?], [l?, w?]])
    }
}

// Для переноса по умолчанию нужен полный ответ одного образца.
// Отдельное разрешение на ту же задачу допускает целую сторону
// из другого примера. Ключ и показатель не разбиваются.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Transfer {
    Ready(Mapping),
    SameTaskOnly(Mapping, u8),
    Uncertain(u8),
    Conflict,
    #[default]
    Empty,
}

impl Transfer {
    pub(super) fn mapping(self) -> Option<Mapping> {
        if let Self::Ready(m) = self {
            Some(m)
        } else {
            None
        }
    }

    pub(super) fn after_confirmation(self) -> Option<Mapping> {
        match self {
            Self::SameTaskOnly(m, _) => Some(m),
            _ => self.mapping(),
        }
    }
}

#[derive(Default)]
pub(super) struct Profiles(Vec<Memory>);

impl Profiles {
    pub(super) fn count(&self) -> usize {
        self.0.len()
    }

    pub(super) fn one(memory: Memory) -> Self {
        Self(vec![memory])
    }

    pub(super) fn add(&mut self, input: [Columns<'_>; 2], choice: Mapping) -> bool {
        if self.0.len() != 1 || self.inspect(input).mapping().is_some() {
            return false;
        }
        let Some(memory) = Memory::train(input, choice) else {
            return false;
        };
        self.0.push(memory);
        if self.inspect(input) != Transfer::Ready(choice) {
            self.0.pop();
            return false;
        }
        true
    }

    pub(super) fn inspect(&self, [a, b]: [Columns<'_>; 2]) -> Transfer {
        if self.0.is_empty() {
            return Transfer::Empty;
        }
        let (Some(left), Some(right)) = (a.encode(), b.encode()) else {
            return Transfer::Uncertain(15);
        };
        let mut answer = None;
        let mut unresolved = 15_u8;
        let mut seen = [None; 4];
        let mut sides = [None; 2];
        for memory in &self.0 {
            let mut mask = 0_u8;
            let fields = [
                memory.sides[0].inspect(a, &left, &memory.unit),
                memory.sides[1].inspect(b, &right, &memory.unit),
            ];
            // Сочетать можно лишь явно узнанную пару полей с одной и той же
            // единицей. Неточное смысловое сходство не переносим между примерами.
            for (index, encoded) in [&left, &right].into_iter().enumerate() {
                if let [Some(k), Some(v)] = fields[index] {
                    let side = &memory.sides[index];
                    if encoded[k]
                        .as_ref()
                        .is_some_and(|f| f.terms == side.key.support.terms)
                        && encoded[v]
                            .as_ref()
                            .is_some_and(|f| f.terms == side.amount.support.terms)
                    {
                        sides[index] = Some([k, v]);
                    }
                }
            }
            for (i, &candidate) in fields.iter().flatten().enumerate() {
                if let Some(index) = candidate {
                    if seen[i].is_some_and(|other| index != other) {
                        return Transfer::Conflict;
                    }
                    seen[i] = Some(index);
                } else {
                    mask |= 1 << i;
                }
            }
            match mask.count_ones().cmp(&unresolved.count_ones()) {
                std::cmp::Ordering::Less => unresolved = mask,
                std::cmp::Ordering::Equal => unresolved |= mask,
                std::cmp::Ordering::Greater => (),
            }
            if let [[Some(k), Some(v)], [Some(l), Some(w)]] = fields {
                answer = Some([[k, v], [l, w]]);
            }
        }
        if let Some(proposal) = answer {
            return Transfer::Ready(proposal);
        }
        if let [Some(left), Some(right)] = sides {
            if self.0.len() == 2 && self.0[0].unit == self.0[1].unit {
                return Transfer::SameTaskOnly([left, right], unresolved);
            }
        }
        Transfer::Uncertain(unresolved)
    }
}

// Только для снятия абляции в измерительном драйвере. Все проверки те же.
#[cfg(test)]
pub(super) fn cosine_only(
    x: [Columns<'_>; 2],
    chosen: Mapping,
    y: [Columns<'_>; 2],
) -> Option<Mapping> {
    let mut model = Memory::train(x, chosen)?;
    for side in &mut model.sides {
        for head in [&mut side.key, &mut side.amount] {
            head.weights = head.support.vector.clone();
        }
    }
    model.predict(y)
}

/// Та же нормализация без обучения и ранжирования.
#[cfg(test)]
pub(super) fn stems_only(
    x: [Columns<'_>; 2],
    chosen: Mapping,
    y: [Columns<'_>; 2],
) -> Option<Mapping> {
    let unit = x[0].unit(chosen[0])?;
    if x[1].unit(chosen[1])? != unit {
        return None;
    }
    let mut out = [[0; 2]; 2];
    for side in 0..2 {
        let cols = x[side].encode()?;
        let target = y[side].encode()?;
        for role in 0..2 {
            let a = &cols[chosen[side][role]].as_ref()?.terms;
            let mut matches = target
                .iter()
                .enumerate()
                .filter_map(|(i, v)| (v.as_ref()?.terms == *a).then_some(i));
            out[side][role] = matches.next()?;
            if matches.next().is_some() {
                return None;
            }
        }
        if y[side].unit(out[side])? != unit {
            return None;
        }
    }
    Some(out)
}
