//! A plan removes penalties by exact name, regardless of order or multiplicity.
use ktuner_engine::rules::{Confidence, EvalResult, Recommendation};

fn finding(name: &str, confidence: Confidence) -> Recommendation {
    Recommendation {
        param: name.to_owned(),
        confidence,
        ..Recommendation::default()
    }
}

#[test]
fn plan_membership_preserves_original_weights_and_names() {
    // Exercise both a short plan and one with many distinct matches.
    for size in [0, 1, 16, 17, 64, 512] {
        let mut rows: Vec<_> = (0..size)
            .map(|i| {
                finding(
                    &format!("block/nvme{i}n1/queue/nr_requests"),
                    Confidence::High,
                )
            })
            .collect();
        let mut plan = rows.clone();
        plan.reverse();
        rows.extend([
            finding("vm.swappiness", Confidence::High),
            finding("vm.swappiness", Confidence::Medium),
            finding("net.ipv4.conf.Lan0.forwarding", Confidence::Medium),
            finding("fs.file-max", Confidence::High),
        ]);
        let eval = EvalResult {
            total_checked: rows.len(),
            recommendations: rows,
        };
        plan.extend([
            finding("fs.file-max", Confidence::Medium),
            finding("fs.file-max", Confidence::Medium),
            finding("net.ipv4.conf.lan0.forwarding", Confidence::High),
            finding("vm/swappiness", Confidence::High),
        ]);

        assert_eq!(eval.score_after_applying(&[]), eval.score());
        assert_eq!(eval.score_after_applying(&plan), 93);
        plan.push(finding("vm.swappiness", Confidence::Medium));
        assert_eq!(eval.score_after_applying(&plan), 98);
        plan.push(finding("net.ipv4.conf.Lan0.forwarding", Confidence::High));
        assert_eq!(eval.score_after_applying(&plan), 100);
    }
}

#[test]
fn a_larger_plan_matches_names_but_keeps_each_unmatched_weight() {
    let mut rows = vec![finding("vm.swappiness", Confidence::High); 17];
    rows.push(finding("vm.swappiness", Confidence::Medium));
    rows.push(finding("fs.file-max", Confidence::Medium));
    let eval = EvalResult {
        total_checked: rows.len(),
        recommendations: rows,
    };

    let mut plan = vec![finding("vm/swappiness", Confidence::High); 1024];
    assert_eq!(eval.score_after_applying(&plan), 45);
    plan.push(finding("fs.file-max", Confidence::High));
    assert_eq!(eval.score_after_applying(&plan), 47);
    plan.push(finding("vm.swappiness", Confidence::Medium));
    assert_eq!(eval.score_after_applying(&plan), 100);
}

#[test]
fn equal_length_does_not_guarantee_coverage() {
    let rows: Vec<_> = (0..36)
        .map(|i| finding(&format!("queue.{i}"), Confidence::Medium))
        .collect();
    let eval = EvalResult {
        total_checked: rows.len(),
        recommendations: rows.clone(),
    };
    let mut plan = rows;
    assert_eq!(eval.score(), 30);
    assert_eq!(eval.penalty(), 72);
    assert_eq!(eval.score_after_applying(&plan), 100);

    plan[35] = plan[0].clone();
    assert_eq!(eval.score_after_applying(&plan), 98);
    assert_eq!(eval.score_after_applying(&plan[..2]), 32);
    assert_eq!(eval.score_after_applying(&plan[..1]), 30);
    assert_eq!(eval.score_after_applying(&[]), 30);
}
