//! Exercise the agent-facing benchmark command without starting I/O or TCP workloads.

use serde_json::Value;
use std::process::{Command, Output};

fn bench(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ktuner"))
        .arg("bench")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn runs_only_requested_metrics_once_in_request_order() {
    let output = bench(&["memory-bandwidth", "syscall", "memory-bandwidth"]);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (row, (metric, unit)) in rows
        .iter()
        .zip([("memory-bandwidth", "GB/s"), ("syscall", "ns/call")])
    {
        assert_eq!(row["metric"], metric);
        assert_eq!(row["unit"], unit);
        assert!(row["value"].as_f64().unwrap().is_finite());
    }
}

#[test]
fn no_metrics_is_a_usage_error() {
    let output = bench(&[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let report: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert!(report["error"].as_str().unwrap().contains("<METRIC>"));
}

#[test]
fn an_unknown_metric_rejects_the_whole_request() {
    let output = bench(&["syscall", "not-a-metric"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let report: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert!(report["error"].as_str().unwrap().contains("not-a-metric"));
}

#[test]
fn help_lists_all_metrics_and_describes_side_effects() {
    let output = bench(&["--help"]);
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let help = String::from_utf8(output.stdout).unwrap();
    for id in [
        "syscall",
        "context-switch",
        "memory-bandwidth",
        "memory-latency",
        "io-latency",
        "io-throughput",
        "tcp-latency",
    ] {
        assert!(help.contains(id), "missing {id} in {help}");
    }
    assert!(help.contains("temporary files"));
    assert!(help.contains("loopback"));
}
