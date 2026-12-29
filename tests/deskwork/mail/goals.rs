//! Все комбинации по новым учебным письмам. Внешний ввод задаёт только
//! флажки цели. После выдачи квитанции наблюдаем и сохраняем результат.
use super::super::autoplay::{sample_download, Goal, Preview};
use super::*;
use crate::deskwork::edge::Download;

fn choose(lab: &mut Lab, fields: u8, inspect: bool, mail: bool) -> Goal {
    lab.app.work.loaded = true;
    lab.app.work.edge.expanded = true;
    lab.tick(vec![], None, None);
    lab.tick(vec![], None, None);
    assert!(lab.app.work.edge.selected_goal().is_none());
    lab.click("Разрешить Ши́ро самостоятельно сохранить учебные результаты");
    lab.tick(vec![], None, None);
    let current = lab.app.work.edge.selected_goal().unwrap().tokens();
    assert_eq!(current, (5, true, true));
    // Не снимаем последний показатель. Сначала включаем новые.
    for want in [true, false] {
        for (i, name) in Goal::COLUMNS.iter().enumerate() {
            if (fields ^ current.0) & (1 << i) != 0 && (fields & (1 << i) != 0) == want {
                lab.click(name);
                lab.tick(vec![], None, None);
            }
        }
    }
    if !inspect {
        lab.click(Goal::INSPECT);
    }
    if !mail {
        lab.click(Goal::MAIL);
    }
    lab.view("choice");
    let goal = lab.app.work.edge.selected_goal().unwrap();
    assert_eq!(goal.tokens(), (fields, inspect, mail));
    text_rect(&lab.out, &goal.name());
    goal
}

fn execute(lab: &mut Lab, file: &Download, goal: Goal) {
    lab.app.work.edge.stop();
    lab.app.work.edge.expanded = false;
    lab.app.work.rehearsal = Some(Preview::start(
        &lab.ctx,
        lab.app.root.clone(),
        Download {
            path: file.path.clone(),
            digest: file.digest.clone(),
        },
        goal,
        lab.app.state.halt.clone(),
    ));
}

#[test]
#[ignore = "Для 28 сеансов нужны CPU runtime, свободная папка office-goals и SHIRO_OFFICE_GOALS=1."]
fn office_practice_goals() {
    if std::env::var("SHIRO_OFFICE_GOALS").as_deref() != Ok("1") {
        return;
    }
    let out = std::env::current_dir()
        .unwrap()
        .join(if cfg!(windows) { "staging" } else { "runs" })
        .join("office-goals");
    fs::create_dir_all(out.parent().unwrap()).unwrap();
    fs::create_dir(&out).unwrap();
    let mut issues = vec![];
    let base: u32 = std::env::var("SHIRO_GOAL_SEED")
        .map(|s| s.parse().unwrap())
        .unwrap_or(591_711_487);
    assert!(base < 2_000_000_000);
    for id in 0..28u32 {
        let fields = ((id * 3 + 4) % 7 + 1) as u8;
        let inspect = (id % 4) & 1 == 0;
        let mail = (id % 4) & 2 == 0;
        let seed = base + id * 38_003;
        let scene = out.join(format!("{id:02}"));
        fs::create_dir(&scene).unwrap();
        eprintln!("Задача {} из 28. {seed} {fields} {inspect} {mail}", id + 1);
        let result = std::panic::catch_unwind(move || {
            let (_temp, file) = sample_download(seed);
            let message = fs::read(&file.path).unwrap();
            envelope::copy_checked(&file.path, &scene.join("Вход.eml"), 1 << 20);
            let mut lab = Lab::new(scene);
            lab.log("sample", json!({"seed":seed,"sha256":file.digest}));
            let goal = choose(&mut lab, fields, inspect, mail);
            execute(&mut lab, &file, goal);
            decision::app_goal(lab, file, message, goal.tokens());
        });
        if result.is_err() {
            issues.push(id);
        }
    }
    assert!(issues.is_empty(), "Не прошли задания {issues:?}");
}
