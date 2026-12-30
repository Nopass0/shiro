use super::*;
use crate::deskwork::sheet::tests::{mock, Fixture};

const ASK: &str = "Сверь сумму и возвраты. При разнице покажи черновик";

fn from_folder(dir: &Fixture) -> Check {
    let mut plan = mock(dir);
    let stop = Halt::default();
    let files = Catalog::list(dir.first().parent().unwrap().to_owned(), &stop, &stop).unwrap();
    let item = files
        .items
        .into_iter()
        .find(|q| q.name() == "Первый.csv")
        .unwrap();
    plan.source = item.open(&stop).unwrap().0;
    assert!(plan.source.from_folder());
    plan
}

#[test]
fn sheet_follow_parses_only_complete_local_requests() {
    for phrase in [
        "Проверь сумму и возвраты, если итоги расходятся подготовь черновик",
        ASK,
        "Сверь сумму и возвраты, если есть расхождения покажи черновик",
    ] {
        let (fields, request) = folder::optional_preview(phrase).unwrap().unwrap();
        assert_eq!(request, folder::Requested::Letter);
        assert_eq!(fields, ["сумму", "возвраты"]);
    }
    for phrase in [
        "Проверь сумму. Если итоги сходятся покажи черновик",
        "Проверь сумму. При разнице покажи черновик и отправь",
        "Проверь сумму если есть",
        "Сверь неизвестное при разнице покажи черновик",
        "Сверь заказы и заказы при разнице покажи черновик",
        "Сверь заказы и при разнице покажи черновик",
        "Сверь расходы не при разнице покажи черновик",
        "Если сумма не сходится отправь черновик",
        "Сверь расходы. При разнице только расхождения",
        "Покажи только расхождения по расходам если есть и отправь",
    ] {
        assert!(folder::optional_preview(phrase).is_err(), "{phrase}");
    }
    for old in [
        "Сверь сумму",
        "Сумма в черновик только расхождения",
        "Покажи только расхождения по доходу",
    ] {
        assert_eq!(folder::optional_preview(old), Ok(None));
    }
}

#[test]
fn sheet_follow_needs_confirmed_scope_and_distinct_signature() {
    let dir = Fixture::new();
    let mut review = Review::default();
    let mut plan = from_folder(&dir);
    assert_eq!(
        review.start(ASK, &plan),
        Ok(("сверь сумму и возвраты".into(), true))
    );
    plan.only_differences = true;
    plan.selected = vec![1, 2];
    assert_eq!(review.decide(&plan), Next::Manual);
    review.read(&plan);
    assert_eq!(review.decide(&plan), Next::Show(1));
    for (k, value) in [(1, "Сумма, ₽"), (2, "Возвраты, ₽")] {
        plan.view.headers[k] = value.into();
        plan.view.columns[k - 1].name = value.into();
        assert_eq!(review.decide(&plan), Next::Unknown);
        plan.view.columns[k - 1].amount_unit = "₽".into();
        assert_eq!(review.decide(&plan), Next::Show(1));
    }
    plan.view.headers[0] = "Сумма, $".into();
    assert_eq!(review.decide(&plan), Next::Unknown);
    plan.view.headers[0] = "Суммы".into();
    plan.selected.pop();
    assert_eq!(review.decide(&plan), Next::Manual);
    plan.selected.push(2);
    plan.only_differences = false;
    assert_eq!(review.decide(&plan), Next::Manual);
    plan.only_differences = true;
    plan.view.sheet += 1;
    assert_eq!(review.decide(&plan), Next::Manual);
    plan.view.sheet -= 1;
    let mut selection = Selection::default();
    selection.review = review;
    assert_eq!(selection.next_step(&plan), Next::Show(1));
    selection.manual();
    assert_eq!(selection.next_step(&plan), Next::Manual);
}

#[test]
fn sheet_follow_compares_cents_including_negative_and_zero() {
    let dir = Fixture::new();
    let mut plan = from_folder(&dir);
    let mut review = Review::default();
    review.start(ASK, &plan).unwrap();
    plan.only_differences = true;
    plan.selected = vec![1, 2];
    review.read(&plan);
    let values = [
        ("0,00", "0,00", "0,00", "Совпало", Next::Same),
        ("−5,00", "−4,99", "0,01", "Расхождение", Next::Show(1)),
        ("−1,00", "−1,01", "−0,01", "Расхождение", Next::Show(1)),
        ("−0,01", "0,00", "−0,01", "Расхождение", Next::Unknown),
        ("10,00", "10,00", "0,00", "Расхождение", Next::Unknown),
        ("10,00", "11,00", "1,00", "Совпало", Next::Unknown),
        ("", "11,00", "", "Нет итога", Next::Unknown),
        ("лишнее", "11,00", "", "Итог не число", Next::Unknown),
    ];
    for (prior, amount, delta, state, result) in values {
        let item = &mut plan.view.columns[0];
        item.before = prior.into();
        item.total = amount.into();
        item.delta = delta.into();
        item.state = state.into();
        assert_eq!(review.decide(&plan), result);
    }
    plan.view.columns[1].bad = 1;
    assert_eq!(review.decide(&plan), Next::Unknown);
    let mut other = mock(&dir);
    assert!(review.start(ASK, &other).is_err());
    other.only_differences = true;
    other.selected = vec![1, 2];
    review.read(&other);
    assert_eq!(review.decide(&other), Next::Manual);
}

#[test]
fn sheet_follow_word_only_after_exact_review_and_nonzero_total() {
    let dir = Fixture::new();
    let mut plan = from_folder(&dir);
    let mut review = Review::default();
    for phrase in [
        "Сверь сумму и возвраты. При разнице покажи отчёт",
        "Проверь сумму и возвраты, если итоги расходятся подготовь отчет.",
        "Пересчитай сумму и возвраты, если есть расхождения покажи отчёт!",
    ] {
        assert_eq!(
            review.start(phrase, &plan),
            Ok(("сверь сумму и возвраты".into(), true))
        );
        plan.selected = vec![1, 2];
        plan.only_differences = true;
        assert_eq!(review.decide(&plan), Next::Manual);
        review.read(&plan);
        assert_eq!(review.decide(&plan), Next::Word(1));
        plan.view.columns[0].bad = 1;
        assert_eq!(review.decide(&plan), Next::Unknown);
        plan.view.columns[0].bad = 0;
        plan.only_differences = false;
        assert_eq!(review.decide(&plan), Next::Manual);
    }
    plan.only_differences = true;
    let value = &mut plan.view.columns[0];
    value.before = value.total.clone();
    value.delta = "0,00".into();
    value.state = "Совпало".into();
    assert_eq!(review.decide(&plan), Next::Same);
    for suffix in [
        "если есть расхождения отправь отчёт",
        "если есть расхождения не показывай отчёт",
        "если есть расхождения сохрани отчёт",
        "если итоги не расходятся покажи отчёт",
        "при разнице покажи отчёт и черновик",
        "при разнице покажи отчёт и открой в браузере",
        "при разнице покажи черновик отчёта",
        "при разнице отправь письмо, затем покажи отчёт",
    ] {
        let phrase = format!("Сверь сумму и возвраты, {suffix}");
        assert!(review.start(&phrase, &plan).is_err(), "{phrase}");
        assert_eq!(review.decide(&plan), Next::Manual);
    }
}
