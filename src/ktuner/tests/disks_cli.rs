//! Public JSON and command-line contract of the disk-only inventory.
use serde_json::Value;
use std::process::Command;

#[test]
fn disks_reports_only_sorted_device_rows() {
    let output = Command::new(env!("CARGO_BIN_EXE_ktuner"))
        .arg("disks")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report.as_object().unwrap().len(), 1);
    let rows = report["disks"].as_array().unwrap();
    let mut previous = "";
    for row in rows {
        let name = row["name"].as_str().unwrap();
        assert!(!name.is_empty() && previous <= name);
        previous = name;
        assert_eq!(row.as_object().unwrap().len(), 9);
        assert!(row["type"].is_string() && row["scheduler"].is_string());
        assert!(row["hidden"].is_boolean());
        assert!(row["holders"].is_array() && row["available_schedulers"].is_array());
        for key in ["nr_requests", "read_ahead_kb", "rq_affinity"] {
            let reading = row.get(key).expect("queue field must be present");
            assert!(reading.is_null() || reading.is_u64());
        }
    }
}

#[test]
fn disks_rejects_diagnosis_options() {
    let output = Command::new(env!("CARGO_BIN_EXE_ktuner"))
        .args(["disks", "--category", "io"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let body: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert!(body["error"].as_str().unwrap().contains("--category"));
}
