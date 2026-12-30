//! Закрытая оценка даёт ровно те же названия и единицы, что рабочий клиент.
//! Сами данные и эталоны не участвуют в поиске показателей.
use super::*;

fn checked(sides: [&str; 2], ask: &str) -> Result<intent::Intent, &'static str> {
    let h = sides.map(|s| {
        s.split('|')
            .map(|h| h.trim().to_string())
            .collect::<Vec<_>>()
    });
    let u = h.each_ref().map(|side| {
        side.iter()
            .map(|h| {
                let text = h.to_lowercase();
                let unit = text
                    .trim_end_matches([')', '.', ' '])
                    .rsplit([' ', '('])
                    .next()
                    .and_then(condition::unit_word);
                Some(unit.unwrap_or("").to_owned())
            })
            .collect::<Vec<_>>()
    });
    let cols = [0, 1].map(|i| memory::Columns {
        headers: &h[i],
        units: &u[i],
    });
    intent::parse(ask, cols)
}

#[test]
fn named_pair_preserves_condition_and_accepts_declension_not_fragments() {
    let title = ["Выручка ₽|Базовая цена (руб.)", "Комиссия банка ₽|Тариф ₽"];
    for (cmd, pair, rest) in [
        ("Сверь базовую цену и тариф",[1,1],""),
        ("Сравни выручку с комиссией банка",[0,0],""),
        ("Сравни выручку в рублях и тариф, в письмо только дубли",[0,1],"В письмо только дубли"),
        ("Сопоставь выручку слева и тариф справа. Покажи рост больше 2,50 ₽",[0,1],"Покажи рост больше 2,50 ₽"),
        ("Давай сравним поля «выручка» и «комиссия банка» и в черновик только расхождения свыше ста рублей",[0,0],"В черновик только расхождения свыше ста рублей"),
        ("Сверь столбец Базовая цена из первой таблицы с тарифом из второй таблицы",[1,1],""),
    ] {
        let result=checked(title,cmd).unwrap_or_else(|e|panic!("{cmd}: {e}"));
        assert_eq!(result.fields,Some(pair));
        assert_eq!(result.query,Query::parse(rest).unwrap());
    }
    for cmd in [
        "Выручка и тариф",
        "Сравни цену и тариф",
        "Сверь выручку и комиссию",
        "Сравни не выручку, а тариф",
        "Сравни выручку или тариф",
        "Сверь выручку и тариф и отправь письмо",
        "Сверь выручку и тариф. В письмо только разницы от 1 евро",
        "Сравни выручку и тариф не больше ста",
        "Сверь выручку и тариф из первой таблицы",
        "Сверь выручку справа с тарифом слева",
        "Сверь выручку и тариф. Не сохраняй",
        "Сравни выручку за сегодня и тариф",
        "Сопоставь выручку с тарифом и с комиссией банка",
    ] {
        assert!(checked(title, cmd).is_err(), "{cmd}");
    }
}

#[test]
fn named_pair_declines_uncertain_units_and_duplicate_names() {
    let many = checked(
        ["Выручка ₽", "Поступления ₽"],
        "Сравни выручку с поступлениями. В письмо разницы больше ста рублей",
    )
    .unwrap();
    assert_eq!(many.query.unwrap().cutoff, Some(10_000));
    let sides = ["Сумма ₽|Сумма $", "Цена €|Цена $"];
    let pair = checked(sides, "Сравни сумму в долларах и цену в долларах").unwrap();
    assert_eq!(pair.fields, Some([1, 1]));
    for left in [
        "Сумма",
        "Сумма ₽",
        "Сумма ₽|Сумма $",
        "Сумма USD|Сумма $",
        "Сумма €|Сумма ₽",
    ] {
        assert!(checked([left, "Цена $"], "Сравни сумму с ценой").is_err());
    }
    let pair = checked(
        ["Вес кг|Рост кг", "Вес кг|Масса кг"],
        "Сравни вес в обеих таблицах",
    )
    .unwrap();
    assert_eq!(pair.fields, Some([0, 0]));
}

#[test]
#[ignore = "Запустить с SHIRO_PAIR_INTENT_BENCH только на учебных заголовках."]
fn named_pair_holdout() {
    let Some(file) = std::env::var_os("SHIRO_PAIR_INTENT_BENCH") else {
        return;
    };
    let requests = fs::read_to_string(file).unwrap();
    for (idx, row) in requests.lines().enumerate() {
        let parts = row.split('\t').collect::<Vec<_>>();
        let [left, right, _unused, ask] = parts.as_slice() else {
            panic!("Строка {}", idx + 1);
        };
        let now = std::time::Instant::now();
        let goal = checked([left, right], ask);
        let us = now.elapsed().as_micros();
        let choice = goal
            .as_ref()
            .ok()
            .and_then(|g| g.fields)
            .map_or("-".to_owned(), |[i, j]| format!("{}{}", i + 1, j + 1));
        let condition = goal.ok().and_then(|g| g.query);
        println!(
            "INTENT\t{}\t{choice}\t{us}\t{}",
            idx + 1,
            serde_json::to_string(&condition).unwrap()
        );
    }
}

#[test]
#[ignore = "Локальная временная пара CSV, без доступа к пользовательским данным."]
fn named_pair_requires_separate_confirmation_and_live_condition() {
    let temp = Fixture::new();
    let left = temp.first();
    let right = left.with_file_name("Пара.csv");
    fs::write(&left, "Номер заказа;Цена ₽;Ставка ₽\nA01;8;3\nA02;7;4\n").unwrap();
    fs::write(&right, "Номер заказа;Курс ₽;Тариф ₽\nA01;8;3\nA02;7;4\n").unwrap();
    let mut picks = [load(&left), load(&right)];
    for p in &mut picks {
        p.chosen = [Some(0), Some(1)];
    }
    let ctx = Context::default();
    let mut panel = Panel::default();
    panel.poll(&ctx, &root(), &Halt::default());
    panel.open();
    panel.slots = picks.clone().map(|p| {
        Some(Slot {
            source: p.source.clone(),
            layout: p.layout,
            tabs: p.view.tabs.clone(),
            loaded: Ok(p),
        })
    });
    let fields = |panel: &Panel| {
        panel
            .slots
            .each_ref()
            .map(|s| s.as_ref().unwrap().loaded.as_ref().unwrap().chosen)
    };
    let before = fields(&panel);
    panel.audio(Some(2), true);
    panel.voice.arm(&picks[0], &picks[1]);
    assert!(panel.start_voice(8, 2));
    let command = "Сравни ставку и тариф, в письмо только разницы свыше ста рублей";
    panel.finish_voice(8, 2, command);
    assert_eq!(panel.request, command);
    assert_eq!(fields(&panel), before);
    let expected = intent::interpret(&panel.request, picks.each_ref()).unwrap();
    panel.start(
        &ctx,
        Task::Compare(Box::new(picks.clone()), false, expected.query.clone()),
    );
    assert!(!panel.active());
    panel.request = "Сравни цену и курс".into();
    panel.apply_intent(&expected);
    assert_eq!(fields(&panel), before);
    panel.request = command.to_owned();
    panel.apply_intent(&expected);
    assert_eq!(fields(&panel), [[Some(0), Some(2)]; 2]);
    assert_eq!(Query::parse(&panel.request).unwrap(), expected.query);
    assert!(!panel.active() && panel.preview.is_none() && panel.saved.is_none());
    panel.start(&ctx, Task::Compare(Box::new(picks), false, None));
    assert!(!panel.active());
    assert!(!left.parent().unwrap().join("Сверка Shiro").exists());
}
