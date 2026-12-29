use super::*;
use crate::deskwork::sheet::tests::{mock, Fixture};

#[test]
fn sheet_integer_precision_and_mixed_units() {
    for (source, want) in [
        ("−9 014,08", -901408),
        ("-0.01", -1),
        ("+1,7", 170),
        ("9 999 999 999 999,99", 999_999_999_999_999),
    ] {
        assert_eq!(cents(source), Some(want));
    }
    for bad in [
        "",
        "12,",
        "1 2 3",
        "1.025",
        "-+4",
        "2e4",
        "10 000 000 000 000",
        "7₽",
    ] {
        assert!(cents(bad).is_none(), "{bad}");
    }
    for bad in [
        "итоги 100",
        "итоги руб больше 1300",
        "итоги $ наибольшие 0",
        "итоги ₽ наименьшие 11",
        "итоги шт больше 1,5",
        "итоги шт наибольшие 01",
        "итоги % выше 2",
        "итоги € ниже цены",
    ] {
        assert!(Filter::parse(bad).is_err(), "{bad}");
    }
    let query = Filter::parse("итоги ₽ не меньше −9,50").unwrap().unwrap();
    assert_eq!(
        query.decide(&[-951, -950, 1]).unwrap(),
        vec![false, true, true]
    );
    let dir = Fixture::new();
    let mut rows = mock(&dir).view.columns;
    assert!(query.preflight(&rows).is_err());
    rows[0].name = "Выручка, ₽".into();
    rows[1].name = "Сумма ₽".into();
    assert!(query.preflight(&rows).is_err());
    for row in &mut rows {
        row.amount_unit = "₽".into();
    }
    query.preflight(&rows).unwrap();
    for label in [
        "Сумма €",
        "Сумма $",
        "Сумма %",
        "Сумма",
        "Сумма ₽ €",
        "Сумма ₽ ₽",
    ] {
        rows[1].name = label.into();
        assert!(query.preflight(&rows).is_err(), "{label}");
    }
    rows[1].name = "Бонус ₽".into();
    rows[0].bad = 1;
    assert!(query.preflight(&rows).is_err());
    rows[0].bad = 0;
    rows[0].total = String::new();
    assert!(query.preflight(&rows).is_err());
}

#[test]
fn sheet_amount_requires_full_source_even_for_empty_columns() {
    let dir = Fixture::new();
    let mut view = mock(&dir).view;
    let query = Filter::parse("итоги шт наибольшие 1").unwrap().unwrap();
    for c in &mut view.columns {
        c.name.push_str(" шт");
        c.amount_unit = "шт".into();
        view.headers[c.index] = c.name.clone();
    }
    query.complete(&view).unwrap();
    view.headers.push("Остаток шт".into());
    assert!(query.complete(&view).is_err());
    view.headers.pop();
    view.columns[0].amount_unit = "".into();
    assert!(query.complete(&view).is_err());
}

#[test]
fn sheet_ranges_and_strict_rank_boundary() {
    let values = [400, 205, 205, 0, -205, -700];
    let pick = |command: &str| Filter::parse(command).unwrap().unwrap().decide(&values);
    assert_eq!(
        pick("итоги ₽ наибольшие 3"),
        Ok(vec![true, true, true, false, false, false])
    );
    assert_eq!(
        pick("итоги $ наименьшие 2"),
        Ok(vec![false, false, false, false, true, true])
    );
    assert_eq!(
        pick("итоги € ровно 2,05"),
        Ok(vec![false, true, true, false, false, false])
    );
    assert_eq!(
        pick("итоги ₽ выше 2,05"),
        Ok(vec![true, false, false, false, false, false])
    );
    assert_eq!(
        pick("итоги $ не больше -2.05"),
        Ok(vec![false, false, false, false, true, true])
    );
    assert_eq!(
        pick("итоги € меньше 0"),
        Ok(vec![false, false, false, false, true, true])
    );
    for q in [
        "итоги ₽ наибольшие 2",
        "итоги ₽ наименьшие 4",
        "итоги $ наименьшие 7",
        "итоги $ ровно 9",
    ] {
        assert_eq!(pick(q), Err(EMPTY), "{q}");
    }
    let query = Filter::parse("итоги шт больше 0").unwrap().unwrap();
    assert!(query.decide(&[1; 11]).is_err());
}

#[test]
fn sheet_readings_and_every_negative_decision_are_rechecked() {
    let dir = Fixture::new();
    let mut cols = mock(&dir).view.columns;
    cols[0].name = "Аванс ₽".into();
    cols[1].name = "Скидка ₽".into();
    for row in &mut cols {
        row.amount_unit = "₽".into();
    }
    cols[1].total = "−33,00".into();
    let proof = Proof {
        width: 250,
        height: 120,
        left: 0,
        top: 0,
        scale: 1.,
        hash: [0; 32],
    };
    let mut rows = Rows::default();
    let mut hits = vec![];
    for (i, c) in cols.iter().enumerate() {
        let y = (25 + i * 50) as u32;
        let rect = Rect::from_center_size(pos2(30., y as f32), egui::vec2(20., 20.));
        rows.boxes.push((c.index, rect, rect));
        hits.push(Hit {
            x: 30,
            y,
            label: c.name.clone(),
            unit: "₽".into(),
            value: cents(&c.total),
            score: 0.96,
            selected: Some(i == 1),
        });
    }
    let accept = |hits: &[Hit]| proof.verify("итоги ₽ меньше 0", &rows, &cols, hits);
    assert_eq!(accept(&hits), Ok(vec![2]));
    assert!(accept(&hits[1..]).is_err());
    hits[0].selected = Some(true);
    assert!(accept(&hits).is_err());
    hits[0].selected = Some(false);
    hits[0].value = Some(130001);
    assert!(accept(&hits).is_err());
    hits[0].value = Some(130000);
    hits[1].value = Some(3300);
    assert!(accept(&hits).is_err());
    hits[1].value = Some(-3300);
    hits[1].unit = "€".into();
    assert!(accept(&hits).is_err());
    hits[1].unit = "₽".into();
    hits[0].y = 75;
    assert!(accept(&hits).is_err());
    hits[0].y = 25;
    assert!(proof.verify("аванс", &rows, &cols, &hits).is_err());
}
#[path = "sheet_numbers.rs"]
mod window;
