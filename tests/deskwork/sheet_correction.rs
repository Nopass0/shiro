use super::super::super::tests::{mock, Fixture};
use super::*;

const QUERY: &str = "Сверь сумму и возвраты";

#[test]
fn sheet_learns_by_an_explicit_narrowing_after_a_verified_read() {
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    let mut task = Adapt::default();
    plan.selected = vec![1, 2];
    task.observe(QUERY, &plan);
    let initial = task.current.as_ref().unwrap();
    assert!(task.model.is_none() && task.pending.is_none());
    assert!(Model::learn(initial, &plan).is_none());
    plan.selected = vec![1];
    let m = Model::learn(initial, &plan).unwrap();
    assert!(dot(&m.weights, &features(&plan.view, 1).unwrap()) > 0.9);
    assert!(dot(&m.weights, &features(&plan.view, 2).unwrap()) < -0.9);
    task.model = Some(m);
    task.invalidate();
    plan.selected = vec![1, 2];
    task.observe("Проверь сумму и возвраты!", &plan);
    assert_eq!(task.pending, Some(vec![1]));
    assert_eq!(plan.selected, vec![1, 2]);
    assert!(task.apply("Проверь сумму и возвраты!", &mut plan));
    assert_eq!(plan.selected, vec![1]);
    assert!(task.pending.is_none());
    assert!(!task.apply(QUERY, &mut plan));
    assert!(!plan.source.output().exists());
}

#[test]
fn sheet_scope_change_missing_or_extra_columns_never_extend_permission() {
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    plan.selected = vec![1, 2];
    let evidence = Evidence::build(QUERY, &plan).unwrap();
    for indices in [vec![], vec![0], vec![1, 1], vec![1, 2, 3], vec![2, 1]] {
        plan.selected = indices;
        assert!(Model::learn(&evidence, &plan).is_none());
    }
    plan.selected = vec![2];
    let mut task = Adapt {
        model: Model::learn(&evidence, &plan),
        ..Default::default()
    };
    plan.selected = vec![1, 2];
    task.observe(QUERY, &plan);
    assert!(task.pending.is_some());
    for command in [
        "Сверь сумму и возвраты без налога",
        "Итоги ₽ ровно 5",
        "Только расхождения по сумме и возвратам",
    ] {
        task.observe(command, &plan);
        assert!(task.pending.is_none());
    }
    for problem in 0..8 {
        let mut other = mock(&dir);
        other.selected = vec![1, 2];
        task.observe(QUERY, &other);
        assert!(task.pending.is_some());
        match problem {
            0 => other.view.sha256.push('f'),
            1 => other.view.sheet += 1,
            2 => other.view.columns[1].amount_unit = "$".into(),
            3 => other.view.columns[1].name = "Пропуски".into(),
            4 => other.view.columns[1].name = "Сумма".into(),
            5 => other.view.columns[1].bad = 1,
            6 => other.only_differences = true,
            _ => other.selected.clear(),
        }
        let before = other.selected.clone();
        assert!(!task.apply(QUERY, &mut other));
        assert_eq!(other.selected, before);
        task.observe(QUERY, &other);
        assert!(task.pending.is_none());
    }
}

#[test]
fn sheet_stop_or_different_file_forgets_feedback() {
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    plan.selected = vec![1, 2];
    let evidence = Evidence::build(QUERY, &plan).unwrap();
    plan.selected = vec![2];
    for dropped in [false, true] {
        let mut sheet = Sheet::default();
        sheet.vision.correction.model = Model::learn(&evidence, &plan);
        assert!(sheet.vision.correction.model.is_some());
        if dropped {
            sheet.drop_input(&Context::default(), &[]);
        } else {
            sheet.stop();
        }
        assert!(sheet.vision.correction.model.is_none());
    }
}

#[test]
fn sheet_correction_stress_on_random_subsets_through_forty_columns() {
    // Генерируются и заголовки, и ручные отрицательные примеры.
    let dir = Fixture::new();
    let mut plan = mock(&dir);
    let mut rng = 1_755_053_u64;
    let mut random = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut times = Vec::new();
    let mut predictions = Vec::new();
    let mut labels = 0;
    let mut omitted = 0;
    for index in 0..256 {
        let n = 2 + (random() % 39) as usize;
        let all = (0..n).collect::<Vec<_>>();
        plan.view.columns = (0..n)
            .map(|j| {
                let name = format!("Группа {} Год {index}", random());
                let label = Column {
                    index: j,
                    name,
                    amount_unit: ["шт", "$", "€", "₽"][j % 4].into(),
                    bad: 0,
                    present: 2,
                    examples: vec![],
                    before: String::new(),
                    state: String::new(),
                    total: String::new(),
                    delta: String::new(),
                };
                label
            })
            .collect();
        plan.selected = all.clone();
        let base = Evidence::build(QUERY, &plan).unwrap();
        plan.selected = (0..n - 1)
            .filter(|j| *j == 0 || random() % 2 == 0)
            .collect();
        let now = Instant::now();
        let model = Model::learn(&base, &plan).expect("Не удалось разделить подписанные столбцы");
        times.push(now.elapsed().as_micros() as usize);
        let target = plan.selected.clone();
        plan.selected = all;
        let now = Instant::now();
        let refreshed = Evidence::build("Выбери сумму и возвраты", &plan).unwrap();
        let answer = model.recommend(&refreshed, &plan.view).unwrap();
        predictions.push(now.elapsed().as_micros() as usize);
        assert_eq!(answer, target);
        labels += n;
        omitted += n - target.len();
    }
    times.sort_unstable();
    predictions.sort_unstable();
    eprintln!("office.learn tasks={} labels={labels} removed={omitted} weights={} train_p50_us={} train_p95_us={} predict_p50_us={} predict_p95_us={}",times.len(),std::mem::size_of::<Features>(),times[127],times[243],predictions[127],predictions[243]);
}
