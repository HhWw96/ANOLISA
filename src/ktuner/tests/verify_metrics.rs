use ktuner_engine::bench::BenchResult;
use ktuner_engine::tuner::verify_and_report;

fn sample(name: &str, value: f64, unit: &str) -> BenchResult {
    BenchResult {
        name: name.into(),
        value,
        unit: unit.into(),
    }
}

#[test]
fn replaying_one_metric_cannot_reach_the_two_metric_rollback_threshold() {
    let before = sample("read", 100.0, "MiB/s");
    let repeated = [before.clone(), before];
    let slower = sample("read", 70.0, "MiB/s");
    let faster = sample("read", 120.0, "MiB/s");

    let result = verify_and_report(&repeated, &[slower.clone(), slower]);
    assert_eq!(result.degraded, ["read"]);
    assert_eq!(verify_and_report(&repeated, &[]).degraded, ["read"]);
    assert!(verify_and_report(&repeated, &[faster.clone(), faster])
        .degraded
        .is_empty());
}

#[test]
fn contradictory_after_samples_cannot_hide_a_metric_by_arriving_last() {
    let before = [sample("read", 100.0, "MiB/s"), sample("sync", 100.0, "ns")];
    let fast = sample("read", 130.0, "MiB/s");
    let slow = sample("read", 70.0, "MiB/s");
    let mut after = [slow, sample("sync", 140.0, "ns"), fast.clone(), fast];

    for _ in 0..after.len() {
        let result = verify_and_report(&before, &after);
        assert_eq!(result.degraded, ["read", "sync"]);
        after.rotate_left(1);
    }
}

#[test]
fn conflicting_baselines_are_unverifiable_once_in_first_seen_order() {
    let before = [
        sample("read", 100.0, "MiB/s"),
        sample("sync", 100.0, "ns"),
        sample("read", 110.0, "MiB/s"),
    ];
    let after = [sample("sync", 120.0, "ns"), sample("read", 200.0, "MiB/s")];

    assert_eq!(
        verify_and_report(&before, &after).degraded,
        ["read", "sync"]
    );
}

#[test]
fn duplicate_values_with_different_units_are_not_replays() {
    let before = [sample("sync", 100.0, "ns")];
    let after = [
        sample("sync", 100.0, "ns"),
        sample("sync", 100.0, "μs"),
        sample("extra", 500.0, "ns"),
        sample("extra", 900.0, "ns"),
    ];

    assert_eq!(verify_and_report(&before, &after).degraded, ["sync"]);
}
