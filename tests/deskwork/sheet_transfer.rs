use super::super::super::super::tests::{mock, Fixture};
use super::*;

const ASK: &str = "Сверь сумму и возвраты";

fn learned(dir: &Fixture) -> (Adapt, Check) {
    let mut plan = mock(dir);
    let mut task = Adapt::default();
    plan.selected = vec![1, 2];
    task.observe(ASK, &plan);
    plan.selected = vec![1];
    task.model = Model::learn(task.current.as_ref().unwrap(), &plan);
    task.invalidate();
    (task, plan)
}
fn approved(dir: &Fixture) -> Ticket {
    let (mut task, plan) = learned(dir);
    task.transfer.agreed = Some(Instant::now());
    task.take(&plan).unwrap()
}

#[test]
fn sheet_transfer_needs_consent_then_a_fresh_query_and_another_decision() {
    let first = Fixture::new();
    let second = Fixture::new();
    let (mut task, original) = learned(&first);
    let mut plan = mock(&second);
    assert!(task.take(&original).is_none());
    task.transfer.agreed = Some(Instant::now());
    let ticket = task.take(&original).unwrap();
    assert!(task.take(&original).is_none());
    task = Adapt::default();
    plan.view.headers.swap(1, 2);
    plan.view.columns.swap(0, 1);
    plan.view.columns[0].index = 1;
    plan.view.columns[1].index = 2;
    plan.view.columns[0].total = "11,00".into();
    plan.view.columns[1].total = "99,10".into();
    assert!(task.offer(&plan, ticket));
    assert!(task.model.is_none() && task.pending.is_none() && plan.selected.is_empty());
    plan.selected = vec![1, 2];
    task.observe("Проверь сумму и возвраты!", &plan);
    assert_eq!(task.pending, Some(vec![2]));
    assert_eq!(plan.selected, vec![1, 2]);
    let shown = preview(&plan, task.pending.as_ref().unwrap());
    assert!(shown.contains("Убрать «Возвраты» (11,00)"));
    assert!(shown.contains("Оставить «Сумма» (99,10)"));
    assert!(!shown.contains("1 300,00"));
    assert!(task.apply(ASK, &mut plan));
    assert_eq!(plan.selected, vec![2]);
    task.transfer.agreed = Some(Instant::now());
    assert!(task.take(&plan).is_none());
    assert!(!plan.source.output().exists());
}

#[test]
fn sheet_transfer_rejects_changed_schema_and_ambiguous_units() {
    let dir = Fixture::new();
    for i in 0..9 {
        let mut plan = mock(&dir);
        let mut task = Adapt::default();
        match i {
            0 => plan.view.headers[0] = "Замена".into(),
            1 => plan.view.sheets.push("Другое".into()),
            2 => plan.view.columns[0].amount_unit = "₽".into(),
            3 => plan.view.columns[1].bad = 1,
            4 => plan.view.has_total = false,
            5 => plan.view.sha256.push('0'),
            6 => plan.only_differences = true,
            7 => plan.selected.push(1),
            _ => plan.view.sheets[0] = "Другой лист".into(),
        }
        assert!(!task.offer(&plan, approved(&dir)));
        assert!(task.transfer.incoming.is_none() && task.model.is_none());
    }
}

#[test]
fn sheet_transfer_never_hides_discrepancies_or_uses_a_second_file() {
    let dir = Fixture::new();
    for issue in ["Нет итога", "Расхождение", "Итог не число", "unknown"]
    {
        let mut plan = mock(&dir);
        let mut task = Adapt::default();
        plan.view.columns[1].state = issue.into();
        assert!(task.offer(&plan, approved(&dir)));
        plan.selected = vec![1, 2];
        task.observe(ASK, &plan);
        assert!(task.pending.is_none() && task.model.is_none());
        assert!(!task.apply(ASK, &mut plan));
        assert_eq!(plan.selected, vec![1, 2]);
    }
    let mut plan = mock(&dir);
    let mut task = Adapt::default();
    assert!(task.offer(&plan, approved(&dir)));
    plan.selected = vec![1, 2];
    task.observe("Сверь все показатели", &plan);
    task.observe(ASK, &plan);
    assert!(task.pending.is_none() && task.model.is_none() && task.transfer.incoming.is_none());
}

#[test]
fn sheet_transfer_expires_even_during_review_and_stops_before_read() {
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    let mut task = Adapt::default();
    let mut stale = approved(&dir);
    stale.agreed = Instant::now() - TTL;
    assert!(!task.offer(&plan, stale));
    assert!(task.offer(&plan, approved(&dir)));
    plan.selected = vec![1, 2];
    task.observe(ASK, &plan);
    assert!(task.pending.is_some());
    task.transfer.imported = Some(Instant::now() - TTL);
    assert!(!task.apply(ASK, &mut plan));
    task.maintain(&Context::default());
    assert!(task.model.is_none() && task.pending.is_none());
    let mut sheet = Sheet::default();
    sheet.transfer = Some(approved(&dir));
    sheet.stop();
    assert!(sheet.transfer.is_none());
    sheet.transfer = Some(approved(&dir));
    sheet.drop_input(&Context::default(), &[]);
    assert!(sheet.transfer.is_none());
}
