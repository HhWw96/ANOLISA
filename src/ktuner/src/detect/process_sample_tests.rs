//! All filters for one PID share the same command line.

use super::record_process;

#[test]
fn switching_between_excluded_commands_cannot_create_a_server() {
    let client = "clickhouse\0client\0";
    let exporter = "clickhouse_exporter\0";
    for (first, second) in [(client, exporter), (exporter, client)] {
        let mut samples = [first, second].into_iter();
        let mut processes = Vec::new();
        record_process(&mut processes, "clickhouse".into(), || {
            samples.next().map(str::to_owned)
        });
        assert_eq!(samples.next(), Some(second));
        assert!(processes.is_empty());
    }

    let mut processes = Vec::new();
    record_process(&mut processes, "clickhouse".into(), || {
        Some("clickhouse\0server\0".into())
    });
    assert_eq!(processes.len(), 1);
    assert_eq!(processes[0].name, "clickhouse");
}

#[test]
fn a_runtime_keeps_the_service_from_its_only_sample() {
    let mut samples = [
        "java\0kafka.Kafka\0",
        "java\0org.elasticsearch.bootstrap.Elasticsearch\0",
    ]
    .into_iter();
    let mut processes = Vec::new();
    record_process(&mut processes, "java".into(), || {
        samples.next().map(str::to_owned)
    });
    let names: Vec<_> = processes.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, ["kafka", "java"]);
    assert_eq!(samples.len(), 1);
}

#[test]
fn known_collectors_need_no_argv_and_missing_argv_keeps_comm() {
    let mut processes = Vec::new();
    let mut reads = 0;
    record_process(&mut processes, "node_exporter".into(), || {
        reads += 1;
        None
    });
    assert_eq!(reads, 0);
    assert!(processes.is_empty());
    record_process(&mut processes, "postgres".into(), || None);
    assert_eq!(processes.len(), 1);
    assert_eq!(processes[0].name, "postgres");
}
