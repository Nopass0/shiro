//! Необязательная поправка к одному искажённому слову после отказа строгого
//! разбора. Не разрешает выбирать похожие имена и не читает файлы.
use super::parse;

const VERBS: &[&str] = &["сверь", "проверь", "пересчитай"];
const START: &[&str] = &["выбери"];
pub(super) const WIDTH: usize = 24;

#[derive(Debug)]
pub(super) struct Candidate {
    pub index: usize,
    pub query: String,
    pub heard: String,
    pub suggested: &'static str,
    pub distance: usize,
    pub input: [f32; WIDTH],
}

fn vowel(c: char) -> bool {
    matches!(c, 'а' | 'о' | 'е' | 'э' | 'и' | 'ы' | 'у' | 'ю' | 'я')
}

fn group(c: char) -> u8 {
    match c {
        'е' | 'и' | 'э' | 'ы' => 1,
        'о' | 'а' | 'я' => 2,
        'ю' | 'у' => 3,
        'в' | 'ф' => 4,
        'б' | 'п' => 5,
        'ш' | 'щ' | 'ж' | 'ч' => 6,
        'г' | 'к' | 'х' => 7,
        'т' | 'д' => 8,
        'з' | 'с' | 'ц' => 9,
        'р' | 'л' => 10,
        'м' | 'н' => 11,
        'ь' | 'ъ' | 'й' => 12,
        _ => 0,
    }
}

fn edit<T: Eq>(a: &[T], b: &[T]) -> usize {
    debug_assert!(a.len() <= 15 && b.len() <= 15);
    let mut cost = [0usize; 16];
    for (j, p) in cost.iter_mut().enumerate() {
        *p = j;
    }
    for (i, x) in a.iter().enumerate() {
        let mut corner = cost[0];
        cost[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let old = cost[j + 1];
            cost[j + 1] = (corner + usize::from(x != y)).min(old.min(cost[j]) + 1);
            corner = old;
        }
    }
    cost[b.len()]
}

fn features(raw: &[char], expected: &[char], distance: usize, role: usize) -> [f32; WIDTH] {
    let prefix = raw.iter().zip(expected).take_while(|(x, y)| x == y).count();
    let suffix = raw
        .iter()
        .rev()
        .zip(expected.iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    let group_dist = edit(
        &raw.iter().copied().map(group).collect::<Vec<_>>(),
        &expected.iter().copied().map(group).collect::<Vec<_>>(),
    );
    let skeleton = |x: &[char]| x.iter().copied().filter(|c| !vowel(*c)).collect::<Vec<_>>();
    let sk_dist = edit(&skeleton(raw), &skeleton(expected));
    let n = expected.len() as f32;
    let m = raw.len() as f32;
    let d = distance as f32;
    let r = raw[0];
    let e = expected[0];
    let flag = |x: bool| if x { 1. } else { 0. };
    [
        1.,
        d / 3.,
        d / n,
        d / m,
        prefix as f32 / n,
        suffix as f32 / n,
        group_dist as f32 / n,
        sk_dist as f32 / n,
        (m - n) / 3.,
        n / 10.,
        m / 10.,
        flag(role == 0),
        flag(role == 1),
        flag(role == 2),
        flag(group_dist == 0),
        flag(sk_dist == 0),
        flag(r == e),
        flag(group(r) == group(e)),
        flag(raw.last() == expected.last()),
        flag(prefix >= 2),
        flag(suffix >= 2),
        flag(prefix + suffix >= expected.len().saturating_sub(1)),
        flag(m > n),
        flag(m < n),
    ]
}

/// Позиция исправления определяется *после* точного имени. Удалять
/// отрицания, предлоги, единицы, условия и хвосты команды запрещено.
pub(super) fn candidates(body: &str, names: &[&str]) -> Vec<Candidate> {
    if body.len() > 512
        || names.is_empty()
        || names.len() > 64
        || !body.chars().all(|c| {
            c == ' '
                || c.is_ascii_digit()
                || c.is_ascii_alphabetic()
                || matches!(c,'а'..='я'|'А'..='Я'|'ё'|'Ё')
        })
    {
        return vec![];
    }
    let text = body.to_lowercase().replace('ё', "е");
    let mut words = text.split_whitespace().collect::<Vec<_>>();
    if !(4..=23).contains(&words.len())
        || words.iter().any(|w| {
            matches!(
                *w,
                "не" | "ни"
                    | "нет"
                    | "без"
                    | "вместо"
                    | "кроме"
                    | "либо"
                    | "или"
                    | "отмени"
                    | "удали"
                    | "отправь"
                    | "сохрани"
                    | "останови"
                    | "ответь"
            )
        })
    {
        return vec![];
    }
    let (title, mail) = match words.as_slice() {
        ["таблица", ..] => (1, false),
        ["письмо", ..] => (1, true),
        [_, "таблицу", ..] => (2, false),
        [_, "письмо", ..] => (2, true),
        _ => return vec![],
    };
    let mut files = names.iter().enumerate().filter_map(|(i, name)| {
        let (stem, ext) = name.rsplit_once('.')?;
        let ext = ext.to_ascii_lowercase();
        if !(mail && ext == "eml" || !mail && matches!(ext.as_str(), "csv" | "xlsx")) {
            return None;
        }
        let key = stem.to_lowercase().replace('ё', "е");
        let parts = key.split_whitespace().collect::<Vec<_>>();
        if parts.is_empty() || !words[title..].starts_with(&parts) {
            return None;
        }
        let k = title + parts.len();
        let verb = k + usize::from(words.get(k) == Some(&"и"));
        (words.len() >= verb + 2).then_some((i, verb))
    });
    let Some((index, verb)) = files.next() else {
        return vec![];
    };
    if files.next().is_some() {
        return vec![];
    }
    let (role, position, allowed) = if title == 2 && words[0] != "выбери" {
        (0, 0, START)
    } else if !VERBS.contains(&words[verb]) {
        (1, verb, VERBS)
    } else {
        // Не исправляем вне списка показателей.
        let mut pos = verb + 1;
        while pos < words.len() && parse::COLUMNS.contains(&words[pos]) {
            if words.get(pos + 1) != Some(&"и") {
                return vec![];
            }
            pos += 2;
        }
        if pos >= words.len() {
            return vec![];
        }
        (2, pos, parse::COLUMNS)
    };
    let heard = words[position];
    let raw = heard.chars().collect::<Vec<_>>();
    if !(3..=15).contains(&raw.len())
        || !raw.iter().all(|c| matches!(*c, 'а'..='я'))
        || heard.starts_with("не")
        || heard.starts_with("ни")
        || heard.starts_with("без")
    {
        return vec![];
    }
    let mut suggestions = Vec::new();
    for &suggested in allowed {
        let expected = suggested.chars().collect::<Vec<_>>();
        let n = expected.len();
        if raw.len().abs_diff(n) > 3 {
            continue;
        }
        let distance = edit(&raw, &expected);
        if distance == 0 || distance > 3 || 2 * distance > n + 1 {
            continue;
        }
        words[position] = suggested;
        let corrected = words.join(" ");
        let Ok((actual, query)) = parse::suggestion(&corrected, names.iter().copied()) else {
            continue;
        };
        if actual != index || parse::optional_preview(&query).is_err() {
            continue;
        }
        suggestions.push(Candidate {
            index,
            query,
            heard: heard.into(),
            suggested,
            distance,
            input: features(&raw, &expected, distance, role),
        });
    }
    suggestions
}
