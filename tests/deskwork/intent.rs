//! Закрытая оценка даёт ровно те же названия и единицы, что рабочий клиент.
//! Сами данные и эталоны не участвуют в поиске показателей.
use super::*;

fn checked(sides: [&str; 2], ask: &str) -> Result<intent::Intent, &'static str> {
    checked_mode(sides, ask, intent::Mode::Full)
}

fn checked_mode(
    sides: [&str; 2],
    ask: &str,
    mode: intent::Mode,
) -> Result<intent::Intent, &'static str> {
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
    intent::parse(ask, cols, mode)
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
    let mode = match std::env::var("SHIRO_PAIR_INTENT_MODE").as_deref() {
        Ok("direct") => intent::Mode::Direct,
        Ok("forms") => intent::Mode::Forms,
        Ok("previous") => intent::Mode::Previous,
        Ok("grammar") => intent::Mode::Grammar,
        Ok("dictionary") => intent::Mode::Dictionary,
        Ok("strict") => intent::Mode::Strict,
        Ok("suffix") => intent::Mode::Suffix,
        Ok("control") => intent::Mode::Control,
        Ok("ordered") => intent::Mode::Ordered,
        Err(_) | Ok("full") => intent::Mode::Full,
        _ => panic!("Неизвестный режим проверки"),
    };
    for (idx, row) in requests.lines().enumerate() {
        let parts = row.split('\t').collect::<Vec<_>>();
        let [left, right, _unused, ask] = parts.as_slice() else {
            panic!("Строка {}", idx + 1);
        };
        let now = std::time::Instant::now();
        let goal = checked_mode([left, right], ask, mode);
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
    let by_order = "По заказам сравни ставку и тариф";
    assert!(intent::interpret(by_order, picks.each_ref()).is_ok());
    let mut no_key = picks.clone();
    no_key[0].chosen[0] = None;
    assert!(intent::interpret(by_order, no_key.each_ref()).is_err());
    no_key[0].chosen[0] = Some(0);
    no_key[1].view.headers[0] = "Номер заявки".into();
    assert!(intent::interpret(by_order, no_key.each_ref()).is_err());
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

#[test]
fn named_pair_declined_before_forms_can_be_reviewed() {
    let left = [
        "Выплачено дивидендов ₽|Оклад ₽",
        "Длительность перевозки ч|Срок доставки ч",
    ];
    let cases = [
        (
            ["Начисленные дивиденды ₽|Выдано ₽", left[0]],
            "Сравни начисленные дивиденды с выплаченными дивидендами",
        ),
        (
            ["Часы в пути ч|Длина пути кг", left[1]],
            "Проверь часы в пути против длительности перевозки",
        ),
        (
            ["Скидка ₽|Цена по акции ₽", "Скидка ₽|Фактическая цена ₽"],
            "Сумму и скидку сравни",
        ),
    ];
    for (idx, (pair, command)) in cases.into_iter().enumerate() {
        if idx == 2 {
            assert!(checked(pair, command).is_err());
            continue;
        }
        assert!(checked_mode(pair, command, intent::Mode::Direct).is_err());
        let answer = checked(pair, command).unwrap_or_else(|e| panic!("{command}: {e}"));
        assert!(answer.approximate);
        assert_eq!(answer.fields, Some([0, 0]));
    }
}

#[test]
fn named_pair_keeps_protected_words_and_digits() {
    let pair = [
        "Цена до скидки ₽|Выручка 2 ₽",
        "Тариф за доставку ₽|Выручка 3 ₽",
    ];
    for cmd in [
        "Сравни цену после скидки с тарифом за доставку",
        "Сопоставь выручку 3 и выручку 3",
        "Подмени цену до скидки тарифом за доставку",
        "Сравни цену до скидки с выручкой 2",
        "Сверь выручку 2 с выручкой 3 или тарифом за доставку",
        "Не сравнивай цену до скидки с тарифом за доставку",
        "Сопоставь выручку 2 с выручкой 3 по фамилии поставщика",
        "Сравни цену до скидки и выручку 3 и отправь в банк",
    ] {
        assert!(checked(pair, cmd).is_err(), "{cmd}");
    }
    assert!(checked(["За смену 1,2 ₽", "Доход ₽"], "Сравни за смену 1 2 и доход").is_err());
    assert!(checked(["Оплата ₽", "Снято ₽"], "Сравни перечисление и снято").is_err());
}

#[test]
fn named_pair_explicit_order_condition_cannot_disappear() {
    let title = ["Цена ₽|Вес кг", "Тариф ₽|Масса кг"];
    for command in [
        "Сравни цену с тарифом по каждому заказу. В письмо дубли",
        "Сравни цену с тарифом по номеру заказа, в письмо дубли",
        "По заказам сравни цену и тариф. В письмо дубли",
        "Проверь, совпадает ли цена в первом файле с тарифом во втором файле. В письмо дубли",
    ] {
        let goal = checked(title, command).unwrap_or_else(|e| panic!("{command}: {e}"));
        assert_eq!(goal.fields, Some([0, 0]));
        assert!(goal.query.unwrap().draft);
    }
}

#[test]
fn named_pair_measurements_use_exact_units_and_no_conversion() {
    for (a, b, s) in [
        (
            "Длина полотна, м",
            "Длина отреза, м",
            "Проверь длину полотна по длине отреза",
        ),
        (
            "Срок, дн",
            "Ожидание, дней",
            "Сравни срок с ожиданием в днях",
        ),
        (
            "Расстояние, км",
            "Маршрут, километров",
            "Сопоставь расстояние в километрах и маршрут",
        ),
        (
            "Задержка, мин",
            "Норма, минут",
            "Нужна сверка задержки с нормой",
        ),
        (
            "Ширина, см",
            "Размер, см",
            "Проверь ширину по сравнению с размером",
        ),
    ] {
        let choice = checked([a, b], s).unwrap_or_else(|e| panic!("{s}: {e}"));
        assert_eq!(choice.fields, Some([0, 0]));
        assert!(checked([a, b], &format!("{s}. В письмо разницы свыше трёх рублей")).is_err());
    }
    assert!(checked(["Длина, м", "Расстояние, км"], "Сравни длину и расстояние").is_err());
    assert!(checked(["Срок, дн", "Ожидание, мин"], "Сравни срок и ожидание").is_err());
    assert!(checked(
        ["Срок, дн", "Ожидание, дн"],
        "Сравни срок в часах и ожидание"
    )
    .is_err());
}

#[test]
fn named_pair_declension_and_action_are_evidence_only() {
    let cells = ["Начисления ₽|План ₽", "Удержание ₽|Итого ₽"];
    for q in [
        "Сравни начислили и удержали",
        "Сверь сколько начислили и сколько удержали",
    ] {
        let goal = checked(cells, q).unwrap_or_else(|e| panic!("{q}: {e}"));
        assert!(goal.approximate);
        assert_eq!(goal.fields, Some([0, 0]));
    }
    let cases = [
        (
            ["Отгрузка шт|Запас шт", "Принято шт|Коррекция шт"],
            "Сравни сколько отгрузили с тем сколько приняли",
        ),
        (
            ["Возврат ₽", "Оплачено ₽"],
            "Сравни сколько вернули и оплачено",
        ),
        (
            ["Расход ₽", "Выплата ₽"],
            "Сравни расходы и выплаты. В письмо разницы больше ста рублей",
        ),
        (
            ["Цена ₽", "Тариф ₽"],
            "Сравни цены с тарифами. В письмо разницы больше ста рублей",
        ),
    ];
    for (pair, q) in cases {
        assert!(checked_mode(pair, q, intent::Mode::Direct).is_err());
        let goal = checked(pair, q).unwrap_or_else(|e| panic!("{q}: {e}"));
        assert!(goal.approximate && goal.fields == Some([0, 0]));
    }
    for q in [
        "Сравни начисления с возвратом",
        "Сравни сколько начислят с тем сколько удержали",
        "Сверь предполагаемые начисления с удержанием",
        "Сверь начисления с удержанием по номеру отгрузки",
    ] {
        assert!(checked(cells, q).is_err());
    }
}

#[test]
fn named_pair_order_recovers_modifier_and_keeps_full_protection() {
    let rows = [
        "Доход чистый ₽|Расходы новые ₽",
        "Доход валовый ₽|Расходы старые ₽",
    ];
    let request = "Мне надо сравнить чистый доход и валовый доход. В письмо дубли";
    assert!(checked_mode(rows, request, intent::Mode::Strict).is_err());
    let choice = checked(rows, request).unwrap();
    assert_eq!(choice.fields, Some([0, 0]));
    assert!(choice.approximate);
    assert!(choice.query.unwrap().draft);
    assert_eq!(
        checked(rows, "Проверь новые расходы и старые расходы")
            .unwrap()
            .fields,
        Some([1, 1])
    );
    for inputs in [
        ["Доход чистый ₽|Чистый доход ₽", rows[1]],
        ["Доход после налога ₽", rows[1]],
        [rows[0], "Доход валовый €"],
        [rows[0], "Доход валовый 2 ₽"],
        [rows[0], "Доход от продажи ₽"],
    ] {
        assert!(checked(inputs, request).is_err(), "{inputs:?}");
    }
    for line in [
        "Посмотри чистый доход и валовый доход или другие",
        "Не надо сравнивать чистый доход и валовый доход",
        "В обеих таблицах сравни не чистый доход и валовый доход",
        "Мне нужно сравнить чистый доход и валовый доход и отправить",
        "Сравни чистый доход и валовый доход за прошлый месяц",
        "По номерам клиентов сравни чистый доход и валовый доход",
    ] {
        assert!(checked(rows, line).is_err(), "{line}");
    }
    assert!(checked(
        ["Стоимость заказа ₽", "Доход ₽"],
        "Сверь заказ стоимости и доход"
    )
    .is_err());
}

#[test]
fn named_pair_same_object_restored_only_without_competing_totals() {
    let inputs = [
        "Выдано наборов шт|Выдано папок шт",
        "Принято наборов шт|Принято папок шт",
    ];
    let command = "Давай сравним, сколько наборов выдали и сколько приняли";
    let result = checked(inputs, command).unwrap();
    assert!(result.approximate);
    assert_eq!(result.fields, Some([0, 0]));
    for alt in [
        "Принято наборов шт|Принято шт",
        "Принято папок шт",
        "Принято наборов кг",
        "Принято наборов шт|Наборов принято шт",
    ] {
        assert!(checked([inputs[0], alt], command).is_err(), "{alt}");
    }
    assert!(checked(inputs, "Сверь сколько наборов выдали и сколько не приняли").is_err());
    assert!(checked(inputs, "Сверь сколько наборов выдали или сколько приняли").is_err());
    assert!(checked(
        ["Отгружено шт", "Доставлено шт"],
        "Сверь сколько штук отгрузили и сколько доставили"
    )
    .is_ok());
}

#[test]
fn named_pair_explicit_currency_only_with_both() {
    let phrase = "В обеих таблицах проверь совпадает ли стоимость упаковки";
    assert!(checked(["Упаковка ₽", "Упаковка ₽"], phrase).is_ok());
    assert!(checked(["Упаковка шт", "Упаковка шт"], phrase).is_err());
    assert!(checked(["Упаковка ₽|Стоимость упаковки ₽", "Упаковка ₽"], phrase).is_err());
    assert!(checked(["Упаковка ₽", "Упаковка ₽"], "Сравни стоимость упаковки").is_err());
}

#[test]
fn named_pair_inversion_preserves_files_and_condition_direction() {
    let rows = [
        "Стоимость выгрузки ₽|Стоимость погрузки ₽",
        "Итог погрузки ₽|Сумма выгрузки ₽",
    ];
    for text in [
        "Пожалуйста, с суммой выгрузки сверь стоимость выгрузки по каждому заказу",
        "В каждом заказе сумму выгрузки надо сравнить со стоимостью выгрузки",
        "Сверь сумму выгрузки из второй таблицы со стоимостью выгрузки из первой таблицы",
        "Сравни сумму выгрузки и стоимость выгрузки. В письмо разницы больше ста рублей",
        "А сумму выгрузки со стоимостью выгрузки сможешь сравнить?",
    ] {
        let r = checked(rows, text).unwrap_or_else(|e| panic!("{text}: {e}"));
        assert_eq!(r.fields, Some([0, 1]));
        assert!(r.approximate && r.inverted);
    }
    for text in [
        "Сверь сумму выгрузки из первой таблицы со стоимостью выгрузки из второй",
        "Сравни сумму выгрузки и стоимость выгрузки. В письмо рост больше ста рублей",
        "Сравни сумму выгрузки и стоимость выгрузки. Только во второй",
        "Сравни сумму выгрузки и стоимость выгрузки. Снижение больше 100 ₽",
        "Сверь сумму и стоимость выгрузки по всем заказам",
    ] {
        assert!(checked(rows, text).is_err(), "{text}");
    }
    let colliding = ["Сумма выгрузки ₽|Стоимость выгрузки ₽"; 2];
    assert!(checked(colliding, "Проверь сумму выгрузки и стоимость выгрузки").is_err());
    let chosen = checked(
        colliding,
        "Проверь сумму выгрузки слева и стоимость выгрузки справа",
    )
    .unwrap();
    assert_eq!(chosen.fields, Some([0, 1]));
    assert!(!chosen.inverted);
    let regular = checked(
        rows,
        "Сверь стоимость выгрузки и сумму выгрузки. Рост больше 100 ₽",
    )
    .unwrap();
    assert!(!regular.inverted);
    assert_eq!(regular.query.unwrap().test, condition::Test::RiseGt);
}

#[test]
fn named_pair_reconstructs_only_a_fully_supported_shared_head() {
    let q = "По номеру заказа сравни расходы ткани и шнура";
    let left = "Расход ткани м|Выдано ткани м";
    let goal = checked([left, "Резерв шнура м|Расход шнура м"], q).unwrap();
    assert_eq!(goal.fields, Some([0, 1]));
    assert!(goal.approximate);
    let reverse = checked(["Резерв шнура м|Расход шнура м", left], q).unwrap();
    assert_eq!(reverse.fields, Some([1, 0]));
    assert!(reverse.inverted);
    let ambiguous = "Расход ткани м|Расход шнура м";
    assert!(checked([ambiguous, ambiguous], q).is_err());
    for right in [
        "Остаток шнура м",
        "Расход шнура кг",
        "Расход шнура м|Шнур м",
        "Расход шнура м|Расходы шнура м",
        "Расход шнура до раскроя м",
    ] {
        assert!(checked([left, right], q).is_err(), "{right}");
    }
    assert!(checked([left, "Расход шнура м"], "Сравни расходы и шнура").is_err());
    assert!(checked(
        [left, "Расход шнура м"],
        "Сравни расходы ткани и шнура без остатка"
    )
    .is_err());
    assert!(checked([left, "Расход шнура м"], "Сравни расходы ткани или шнура").is_err());
}

#[test]
fn named_pair_guards_prepositions_in_spoken_comparison() {
    let rows = ["Доставлено на юг шт", "Принято на юг шт"];
    let yes = "Давай сравним по каждому заказу, сколько доставлено на юг и сколько на юг принято";
    assert_eq!(checked(rows, yes).unwrap().fields, Some([0, 0]));
    for bad in [
        "из юга принято",
        "на север принято",
        "на юг не принято",
        "на юг принято в июне",
        "юг на принято",
    ] {
        assert!(
            checked(rows, &yes.replace("на юг принято", bad)).is_err(),
            "{bad}"
        );
    }
    let left = "Число годных плит шт";
    let right = "Принято плит шт";
    assert_eq!(
        checked([left, right], "Сравни число плит годных и принятые плиты")
            .unwrap()
            .fields,
        Some([0, 0])
    );
    assert!(checked([left, right], "Сравни число плит и принятые плиты").is_err());
}
