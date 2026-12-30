//! Частная диктовка одного адреса. Внешняя сверка доступна только после
//! двух разных действий — принятия полей и явного выбора источника.
use super::*;

const LIFETIME: Duration = Duration::from_secs(25);
const AGAIN: &str = "Не разобрала строку. Повтори номер по цифрам и назови столбец.";
const CANCELLED: &str = "Диктовка отменена. Поля не изменились.";

#[derive(PartialEq, Debug)]
struct Address {
    code: String,
    label: String,
}

fn parse_address(body: &str) -> Option<Address> {
    if body.len() > 300 {
        return None;
    }
    let low = body.trim().trim_end_matches('.').to_lowercase();
    let words = low.split_whitespace().collect::<Vec<_>>();
    // Не «чинить» похожие цифры, отрицания и повторные инструкции.
    let (prefix, tail) = words.split_first()?;
    let key = |s: &&str| matches!(*s, "заявка" | "номер" | "строка");
    let title = |s: &&str| matches!(*s, "столбец" | "колонка");
    let (digits, field) = if key(prefix) {
        let sep = tail.iter().position(title)?;
        (&tail[..sep], &tail[sep + 1..])
    } else if title(prefix) {
        let sep = tail.iter().position(key)?;
        (&tail[sep + 1..], &tail[..sep])
    } else {
        return None;
    };
    let mut code = String::new();
    for tok in digits {
        let single = tok.trim_end_matches(',');
        if !single.is_empty() && single.bytes().all(|b| b.is_ascii_digit()) {
            code.push_str(single);
        } else {
            code.push(match single {
                "ноль" | "нуль" => '0',
                "один" => '1',
                "два" => '2',
                "три" => '3',
                "четыре" => '4',
                "пять" => '5',
                "шесть" => '6',
                "семь" => '7',
                "восемь" => '8',
                "девять" => '9',
                _ => return None,
            });
        }
    }
    if !(4..=9).contains(&code.len()) {
        return None;
    }
    // Только короткое название. Не добавлять новую команду после него.
    let label = match field.join(" ").trim_end_matches(',') {
        "итого" | "и того" => "Итого",
        "итог" => "Итог",
        "сумма" => "Сумма",
        "цена" => "Цена",
        "долг" => "Долг",
        "остаток" => "Остаток",
        "оплата" => "Оплата",
        "к оплате" => "К оплате",
        "доход" => "Доход",
        "расход" => "Расход",
        "продажи" => "Продажи",
        "выручка" => "Выручка",
        "возврат" => "Возврат",
        "скидка" => "Скидка",
        "налог" => "Налог",
        _ => return None,
    };
    Some(Address {
        code,
        label: label.to_owned(),
    })
}

const TERMS: [&str; 15] = [
    "номер",
    "заявка",
    "строка",
    "столбец",
    "колонка",
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
];

fn one_edit(a: &str, b: &str) -> bool {
    let a = a.chars().collect::<Vec<_>>();
    let b = b.chars().collect::<Vec<_>>();
    let i = a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count();
    if i == a.len().min(b.len()) {
        return a.len().abs_diff(b.len()) == 1;
    }
    if a.len() == b.len() {
        a[i + 1..] == b[i + 1..]
    } else if a.len() > b.len() {
        a[i + 1..] == b[i..]
    } else {
        a[i..] == b[i + 1..]
    }
}

fn correction(raw: &str, proposal: &str) -> Option<(Address, String)> {
    if raw.len() > 300 || proposal.len() > 300 || parse_address(raw).is_some() {
        return None;
    }
    let original = raw.split_whitespace().collect::<Vec<_>>();
    let actual = proposal.split_whitespace().collect::<Vec<_>>();
    if original.len() != actual.len() || !(7..=13).contains(&actual.len()) {
        return None;
    }
    let mut change = None;
    for (old, new) in original.into_iter().zip(actual) {
        if !(old.chars().all(|z| ('а'..='я').contains(&z) || z == 'ё'))
            || matches!(
                old,
                "не" | "нет"
                    | "стой"
                    | "стоп"
                    | "пауза"
                    | "отмена"
                    | "или"
                    | "нуль"
                    | "десять"
                    | "сто"
            )
        {
            return None;
        }
        if old == new {
            continue;
        }
        if change.is_some()
            || !(3..=7).contains(&old.chars().count())
            || TERMS.contains(&old)
            || !TERMS.contains(&new)
            || !one_edit(old, new)
            || TERMS.iter().any(|w| *w != new && one_edit(old, w))
        {
            return None;
        }
        change = Some(format!("«{new}» вместо «{old}»?"));
    }
    Some((parse_address(proposal)?, change?))
}

#[derive(Default)]
pub(super) struct State {
    generation: Option<u64>,
    idle: bool,
    armed: Option<Instant>,
    turn: Option<u64>,
    offer: Option<Address>,
    replacement: Option<String>,
    message: &'static str,
}

impl State {
    pub(super) fn pending(&self) -> bool {
        self.armed.is_some()
    }

    pub(super) fn wait_for_input(&self) -> bool {
        self.pending() || self.message == AGAIN
    }

    pub(super) fn clear(&mut self) {
        self.armed = None;
        self.turn = None;
        self.offer = None;
        self.replacement = None;
        self.message = "";
    }

    pub(super) fn cancel(&mut self) {
        if self.pending() {
            self.clear();
            self.message = CANCELLED;
        }
    }

    fn active(&self) -> bool {
        self.armed.is_some_and(|t| t.elapsed() < LIFETIME)
    }

    fn refresh(&mut self, generation: Option<u64>, idle: bool) {
        if generation != self.generation || !self.active() {
            self.cancel();
        }
        self.generation = generation;
        self.idle = idle;
    }

    fn start(&mut self, turn: u64, generation: u64) -> bool {
        if !self.pending() {
            return false;
        }
        // Предыдущий адрес уже распознан. Новое высказывание снимает
        // предложение и остаётся обычным вопросом пользователя.
        if self.offer.is_some() {
            self.cancel();
            return false;
        }
        if !self.active() || self.turn.is_some() || self.generation != Some(generation) || turn == 0
        {
            self.cancel();
        } else {
            self.turn = Some(turn);
        }
        true
    }

    #[cfg(test)]
    fn finish(&mut self, turn: u64, generation: u64, body: &str) {
        self.review(turn, generation, body, &serde_json::Value::Bool(true));
    }

    fn review(&mut self, turn: u64, generation: u64, body: &str, vote: &serde_json::Value) {
        if !self.active() || self.turn != Some(turn) || self.generation != Some(generation) {
            self.cancel();
            return;
        }
        self.turn = None;
        // Без отдельной оценки нельзя проверить пропуск одного из
        // повторных нулей или созвучные «цена» и «сцена».
        let address = match vote {
            serde_json::Value::Bool(true) => parse_address(body),
            serde_json::Value::String(text) => correction(body, text).map(|(a, why)| {
                self.replacement = Some(why);
                a
            }),
            _ => None,
        };
        if let Some(a) = address {
            self.offer = Some(a);
            self.armed = Some(Instant::now());
        } else {
            self.clear();
            self.message = AGAIN;
        }
    }
}

impl Sheet {
    pub(in crate::deskwork) fn row_armed(&self) -> bool {
        self.saved.as_ref().is_some_and(|s| {
            let d = &s.statement.receipt.dictation;
            d.pending() && d.turn.is_none() && d.offer.is_none()
        })
    }
    fn row_voice(&mut self) -> Option<&mut State> {
        let r = &mut self.saved.as_mut()?.statement.receipt;
        (r.visible && !r.mode.cashier()).then_some(&mut r.dictation)
    }

    pub(in crate::deskwork::sheet) fn awaiting_row(&self) -> bool {
        self.saved
            .as_ref()
            .is_some_and(|s| s.statement.receipt.dictation.pending())
    }

    pub(in crate::deskwork::sheet) fn cancel_row(&mut self) {
        if let Some(d) = self.row_voice() {
            d.cancel();
        }
    }
    pub(in crate::deskwork::sheet) fn row_audio(&mut self, generation: Option<u64>, idle: bool) {
        let allowed =
            self.expanded && !self.training_only && self.job.is_none() && !self.global.stopped();
        if let Some(d) = self.row_voice() {
            d.refresh(generation.filter(|g| allowed && *g != 0), idle);
        }
    }
    pub(in crate::deskwork::sheet) fn start_row(&mut self, turn: u64, generation: u64) -> bool {
        self.row_voice().is_some_and(|v| v.start(turn, generation))
    }
    pub(in crate::deskwork::sheet) fn finish_row(
        &mut self,
        turn: u64,
        generation: u64,
        body: &str,
        vote: &serde_json::Value,
    ) -> bool {
        let allowed =
            self.expanded && !self.training_only && self.job.is_none() && !self.global.stopped();
        let Some(v) = self.row_voice() else {
            return false;
        };
        if allowed {
            v.review(turn, generation, body, vote);
        } else {
            v.cancel();
        }
        true
    }
}

impl Review {
    fn arm(&mut self, feedback: &mut spoken::Spoken) {
        if self.mode.cashier()
            || !self.visible
            || self.dictation.generation.is_none()
            || !self.dictation.idle
            || self.dictation.pending()
        {
            return;
        }
        self.edited(feedback);
        self.dictation.armed = Some(Instant::now());
    }

    fn apply(&mut self, feedback: &mut spoken::Spoken) -> bool {
        if !self.visible
            || self.mode.cashier()
            || !self.dictation.active()
            || !self.dictation.idle
            || self.dictation.generation.is_none()
        {
            self.dictation.cancel();
            return false;
        }
        let Some(a) = self.dictation.offer.take() else {
            return false;
        };
        self.label = a.label;
        self.code = a.code;
        // Даже если это первая проверка, подстановка полей сама по себе
        // не подтверждает сумму. Нужен свежий кадр либо ручная сверка.
        self.attempted = true;
        self.edited(feedback);
        true
    }

    pub(super) fn voice_panel(&mut self, ui: &mut Ui, feedback: &mut spoken::Spoken) {
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.dictation.cancel();
        }
        ui.horizontal_wrapped(|ui| {
            if !self.dictation.pending() {
                let sound = self.dictation.generation.is_some();
                if ui
                    .add_enabled_ui(sound && self.dictation.idle, |ui| {
                        key(ui, "Продиктовать строку", false)
                    })
                    .inner
                {
                    self.arm(feedback);
                }
                if !self.dictation.message.is_empty() {
                    ui.label(text(self.dictation.message, 13., AMBER));
                    if self.dictation.message == AGAIN && key(ui, "Оставить поля", false)
                    {
                        self.dictation.clear();
                    }
                } else if sound {
                    ui.label(text("Номер по цифрам и название столбца", 13., MUTE));
                } else {
                    ui.label(text("Для диктовки включи микрофон", 13., MUTE));
                }
            } else {
                ui.ctx().request_repaint_after(Duration::from_secs(1));
                if let Some(a) = self.dictation.offer.as_ref() {
                    if let Some(change) = &self.dictation.replacement {
                        ui.label(text(change, 13., AMBER));
                    }
                    ui.label(title(
                        format!("Сверь   {}   ·   {}", a.code, a.label),
                        15.,
                        MINT,
                    ));
                    if ui
                        .add_enabled_ui(self.dictation.idle, |ui| primary(ui, "Подставить поля"))
                        .inner
                        && self.apply(feedback)
                    {
                        draft::clear_editors(ui.ctx());
                    }
                } else {
                    ui.label(text(
                        "Скажи, например, «Номер ноль два три пять, столбец итого»",
                        14.,
                        MINT,
                    ));
                }
                if key(ui, "Отменить диктовку", false) {
                    self.dictation.cancel();
                }
            }
        });
    }
}

#[cfg(test)]
impl Sheet {
    pub(in crate::deskwork) fn row_review(&self) -> Option<serde_json::Value> {
        let r = &self.saved.as_ref()?.statement.receipt;
        let a = r.dictation.offer.as_ref()?;
        if !r.visible
            || !r.dictation.active()
            || r.mode.cashier()
            || !r.code.is_empty()
            || r.attempted
            || r.result.is_some()
            || r.ready()
        {
            return None;
        }
        Some(json!({"label":a.label,"code":a.code,"confirmed":false}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEXT: &str = "номер ноль ноль три два девять один столбец итого";

    #[test]
    fn row_dictation_preserves_leading_zeroes_and_requires_one_complete_address() {
        for s in [
            TEXT,
            "Столбец итого, заявка 003291.",
            "Строка нуль ноль 32 девять один колонка и того",
        ] {
            let a = parse_address(s).unwrap();
            assert_eq!((&*a.code, &*a.label), ("003291", "Итого"));
        }
        assert_eq!(
            parse_address("Колонка к оплате номер ноль один два три")
                .unwrap()
                .code,
            "0123"
        );
        for s in [
            "номер три два девять столбец долг",
            "колонка сумма номер 1234567890",
            "заявка 12.34 столбец цена",
            "номер два наль три один столбец итого",
            "номер семь восемь и один шесть столбец итого",
            "номер ноль ноль три девять не один столбец итого",
            "номер один два шесть восемь номер три столбец итого",
            "столбец долг номер 1234 и отправь",
            "выбери номер 1234 столбец цена",
            "столбец итого",
            "столбец итого номер ００３２９１",
            "столбец итого столбец долг номер 1234",
            "номер ноль ноль три два девять один столбец итога",
        ] {
            assert!(parse_address(s).is_none(), "{s}");
        }
    }

    fn sample() -> Review {
        let mut r = Review::default();
        r.fields.push(ColumnRef {
            row: 0,
            name: "План".into(),
            unit: "₽".into(),
            total: 300,
        });
        r.label = "Цена".into();
        r.code = "4012".into();
        r.enter();
        r.dictation.refresh(Some(7), true);
        r
    }

    #[test]
    fn row_voice_has_one_private_suggestion_and_two_separate_decisions() {
        let raw = "звявка ноль ноль три один семь ноль столбец долг";
        let patch = "заявка ноль ноль три один семь ноль столбец долг";
        let mut r = sample();
        let mut s = spoken::Spoken::default();
        r.arm(&mut s);
        assert!(r.dictation.start(9, 7));
        r.dictation.review(9, 7, raw, &json!(patch));
        assert_eq!(r.selection(), "Цена#4012");
        assert_eq!(
            r.dictation.replacement.as_deref(),
            Some("«заявка» вместо «звявка»?")
        );
        assert!(!r.ready() && r.result.is_none());
        assert!(r.apply(&mut s));
        assert_eq!(r.selection(), "Долг#003170");
        assert!(r.blocked() && r.ready() && r.result.is_none());
        assert!(r.dictation.replacement.is_none() && !r.apply(&mut s));
        // Повтор вопроса снимает предложение. Старое событие не имеет силы.
        r.arm(&mut s);
        assert!(r.dictation.start(10, 7));
        r.dictation.review(10, 7, raw, &json!(patch));
        assert!(!r.dictation.start(11, 7));
        r.dictation.review(10, 7, raw, &json!(patch));
        assert!(r.dictation.offer.is_none() && !r.apply(&mut s));
    }

    #[test]
    fn row_hint_is_not_permission_to_overwrite_a_number_or_header() {
        let raw = "заявка нол один ноль восемь столбец сумма";
        let patch = "заявка ноль один ноль восемь столбец сумма";
        assert!(correction(raw, patch).is_some());
        for (a, b) in [
            (raw.to_string(), patch.replace("один", "семь")),
            (patch.to_string(), patch.replace("сумма", "цена")),
            (patch.replace("один", "семь"), patch.to_string()),
            (patch.replace("один", "не"), patch.to_string()),
            (patch.replace("восемь", "семь"), patch.to_string()),
            (
                patch.replace("сумма", "сцена"),
                patch.replace("сумма", "цена"),
            ),
            (
                patch.replace("один", "десять"),
                patch.replace("один", "девять"),
            ),
            (format!("не {raw}"), patch.to_string()),
            (format!("{raw} отправь"), patch.to_string()),
            (patch.replace("ноль", "нол"), patch.to_string()),
        ] {
            assert!(correction(&a, &b).is_none(), "{a}");
        }
        let price = patch.replace("сумма", "цена");
        for vote in [json!(false), json!(null), json!({}), json!(""), json!(1)] {
            let mut r = sample();
            let mut s = spoken::Spoken::default();
            r.arm(&mut s);
            assert!(r.dictation.start(9, 7));
            r.dictation.review(9, 7, &price, &vote);
            assert!(r.dictation.offer.is_none() && !r.apply(&mut s));
            assert_eq!(r.selection(), "Цена#4012");
        }
    }

    #[test]
    fn row_dictation_invalidates_the_old_amount_and_needs_two_actions() {
        let mut r = sample();
        let mut s = spoken::Spoken::default();
        r.attempted = true;
        r.checked_by_user = true;
        r.result = Some(ResultView {
            preview: ColorImage::new([2, 2], egui::Color32::WHITE),
            texture: None,
            observed: 300,
            located: false,
            unit: "₽".into(),
            window: None,
        });
        r.fields[0].name = "Цена, ₽".into();
        assert!(r.exact() && !r.blocked());
        s.next = r.cue();
        r.arm(&mut s);
        assert!(s.next.is_none());
        assert!(r.blocked() && !r.ready() && r.result.is_none() && !r.checked_by_user);
        assert!(r.dictation.start(81, 7));
        r.dictation.finish(81, 7, TEXT);
        assert!(!r.ready() && r.blocked());
        assert_eq!(r.selection(), "Цена#4012");
        assert!(r.apply(&mut s));
        assert_eq!(r.selection(), "Итого#003291");
        assert!(r.ready() && r.blocked() && r.result.is_none());
        assert!(!r.apply(&mut s));
    }

    #[test]
    fn row_confirmation_never_survives_cancel_overlap_source_change_or_expiry() {
        for stage in 0..12 {
            let mut r = sample();
            let mut s = spoken::Spoken::default();
            r.arm(&mut s);
            assert!(r.dictation.start(3, 7));
            if stage == 0 {
                assert!(r.dictation.start(4, 7));
            }
            r.dictation.finish(if stage == 1 { 4 } else { 3 }, 7, TEXT);
            match stage {
                2 => r.dictation.refresh(Some(8), true),
                3 => r.dictation.refresh(None, true),
                4 => r.dictation.cancel(),
                5 => r.dictation.armed = Some(Instant::now() - LIFETIME),
                6 => r.edited(&mut s),
                7 => r.leave(),
                8 => assert!(!r.dictation.start(4, 7)),
                9 => r.dictation.finish(3, 7, TEXT),
                10 => r.dictation.refresh(Some(7), false),
                11 => r.mode = Mode::Paper,
                _ => {}
            }
            assert!(!r.apply(&mut s), "stage {stage}");
            assert_eq!((&*r.code, &*r.label), ("4012", "Цена"));
        }
    }

    #[test]
    fn uncertain_address_requires_new_voice_or_manual_input() {
        let mut r = sample();
        let mut s = spoken::Spoken::default();
        r.arm(&mut s);
        assert!(r.dictation.start(7, 7));
        r.dictation.finish(7, 7, "номер три один столбец цена");
        assert!(!r.ready() && !r.apply(&mut s));
        assert_eq!(r.selection(), "Цена#4012");
        r.code = "4013".into();
        r.edited(&mut s);
        assert!(r.ready());
    }

    #[test]
    #[ignore = "Файлы раздельных прогонов синтетических голосов bench.office_receipt.grid_speech"]
    fn grid_dictation_benchmark() {
        use std::{
            fs,
            io::{BufRead, BufReader},
        };
        let dir = PathBuf::from(std::env::var_os("SHIRO_GRID_TRIAL").unwrap());
        let mut results = vec![];
        for speaker in ["cl15", "denis", "natasha", "dmitri"] {
            let f = fs::File::open(dir.join(format!("{speaker}.jsonl"))).unwrap();
            let mut seen = 0;
            for (i, row) in BufReader::new(f).lines().enumerate() {
                let x: serde_json::Value = serde_json::from_str(&row.unwrap()).unwrap();
                assert_eq!(x["speaker"], speaker);
                assert_eq!(x["id"], i);
                let parse = |s: &str| {
                    parse_address(s)
                        .map(|a| json!([a.code, a.label]))
                        .unwrap_or_default()
                };
                assert_eq!(
                    parse(&x["text"].as_str().unwrap().replace('+', "")),
                    x["target"]
                );
                let mut out = json!({"id":i,"speaker":speaker,"sha256":x["sha256"]});
                for key in ["base", "q7"] {
                    out[key] = parse(x[key]["heard"].as_str().unwrap());
                }
                results.push(out);
                seen += 1;
            }
            assert_eq!(seen, 36);
        }
        let mut file = fs::File::create_new(dir.join("decisions.json")).unwrap();
        file.write_all(&serde_json::to_vec(&results).unwrap())
            .unwrap();
    }

    #[test]
    #[ignore = "Искусственные заявки bench.office_receipt.grid_speech_audit на русском языке"]
    fn grid_dictation_candidates() {
        use std::fs;
        let dir = PathBuf::from(std::env::var_os("SHIRO_GRID_COMPARE").unwrap());
        let payload = fs::read(dir.join("proposals.json")).unwrap();
        assert!(payload.len() <= 2_000_000);
        let packets: Vec<serde_json::Value> = serde_json::from_slice(&payload).unwrap();
        assert!(!packets.is_empty() && packets.len() <= 1000);
        let mut out = vec![];
        for x in packets {
            let parse = |s: &str| {
                parse_address(s)
                    .map(|a| json!([a.code, a.label]))
                    .unwrap_or_default()
            };
            assert_eq!(
                parse(&x["text"].as_str().unwrap().replace('+', "")),
                x["target"]
            );
            let mut result = json!({"id":x["id"],"speaker":x["speaker"],"sha256":x["sha256"]});
            for (method, proposal) in x["methods"].as_object().unwrap() {
                if method == "client" {
                    let mut state = State {
                        armed: Some(Instant::now()),
                        turn: Some(7),
                        generation: Some(5),
                        ..Default::default()
                    };
                    state.review(7, 5, x["heard"].as_str().unwrap(), proposal);
                    result[method] = state
                        .offer
                        .map(|a| json!([a.code, a.label]))
                        .unwrap_or_default();
                } else {
                    result[method] = parse(proposal.as_str().unwrap());
                }
            }
            out.push(result);
        }
        let mut file = fs::File::create_new(dir.join("decisions.json")).unwrap();
        file.write_all(&serde_json::to_vec(&out).unwrap()).unwrap();
    }
}
