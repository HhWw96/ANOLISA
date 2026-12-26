use super::*;
use std::ffi::OsStr;
use std::fs;
use std::os::unix::ffi::OsStrExt;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn scratch_collisions_leave_existing_files_and_links_untouched() {
    const CHILD: &str = "KTUNER_SCRATCH_COLLISION_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let deep = mode.ends_with("-deep");
        if deep {
            // This subprocess owns its cwd. Build the path one component at a time.
            let part = "d".repeat(200);
            while std::env::current_dir().unwrap().as_os_str().len() < libc::PATH_MAX as usize {
                fs::create_dir(&part).unwrap();
                std::env::set_current_dir(&part).unwrap();
            }
        }
        let cwd = std::env::current_dir().unwrap();
        // Never run the fixture against a fallback directory outside this sandbox.
        assert_eq!(std::path::Path::new(&bench_io_dir()), cwd);
        if mode == "covered" || mode == "unavailable" {
            // Simulate an absolute name that now points to another directory
            // without requiring a mount namespace or changing the test runner.
            let other = cwd.join("other");
            fs::create_dir(&other).unwrap();
            let reported = if mode == "covered" {
                Ok(other.clone())
            } else {
                Err(std::io::ErrorKind::PermissionDenied.into())
            };
            let dir = working_dir_path(reported).unwrap();
            assert_eq!(dir, Path::new("."));
            let full = bench_io_path(&dir, "ktuner_io_bench");
            let (path, _directory) = scratch_location(&full).unwrap();
            let name = full.file_name().unwrap();
            std::env::set_current_dir(&other).unwrap();
            {
                let _file = fs::File::create_new(&path).unwrap();
                let _cleanup = RemoveOnDrop(&path);
                assert!(cwd.join(name).is_file());
                assert!(!other.join(name).exists());
            }
            assert!(!cwd.join(name).exists());
            return;
        }
        let throughput = mode.starts_with("throughput");
        let name = if throughput {
            "ktuner_io_tput_bench"
        } else {
            "ktuner_io_bench"
        };
        let path = std::path::PathBuf::from(format!(".{name}.{}", std::process::id()));
        if mode.ends_with("fresh") {
            let result = if throughput {
                bench_io_throughput()
            } else {
                bench_io_latency()
            }
            .unwrap();
            assert!(result.value.is_finite());
            assert!(result.value > 0.0);
            assert!(!path.exists());
            return;
        }
        let original = b"existing file must survive a scratch-name collision";
        let target = cwd.join("fixture-target");
        if mode.ends_with("link") {
            fs::write(&target, original).unwrap();
            std::os::unix::fs::symlink(&target, &path).unwrap();
        } else {
            fs::write(&path, original).unwrap();
        }
        let result = if throughput {
            bench_io_throughput()
        } else {
            bench_io_latency()
        };
        let error = result.expect_err("a scratch-name collision must not truncate the file");
        assert_eq!(
            error.downcast_ref::<std::io::Error>().unwrap().kind(),
            std::io::ErrorKind::AlreadyExists
        );
        if mode.ends_with("-native") {
            // The replacement character names a different, existing directory.
            let message = error.to_string();
            let full = cwd.join(&path);
            assert!(message.contains(&format!("{full:?}")), "{message}");
        }
        assert_eq!(fs::read(&path).unwrap(), original);
        if mode.ends_with("link") {
            assert!(fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink());
            assert_eq!(fs::read(target).unwrap(), original);
        }
        return;
    }
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = bench_io_dir();
    if is_tmpfs(&base) {
        // No disk-backed candidate exists. Running a child would select the
        // shared /tmp fallback instead of its private fixture directory.
        eprintln!("skipping scratch fixtures: no disk-backed benchmark directory");
        return;
    }
    let root = std::path::Path::new(&base)
        .join(format!(".scratch-fixture-{}-{unique}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let mut failures = Vec::new();
    for mode in [
        "covered",
        "unavailable",
        "latency-file",
        "latency-link",
        "throughput-file",
        "throughput-link",
        "latency-fresh",
        "throughput-fresh",
        "latency-native",
        "throughput-native",
        "latency-deep",
        "throughput-deep",
    ] {
        let dir = root.join(mode);
        fs::create_dir(&dir).unwrap();
        let dir = if mode.ends_with("-native") {
            // Both names exist, so a lossy lookup would silently select the sibling.
            fs::create_dir(dir.join("data-\u{fffd}")).unwrap();
            let raw = dir.join(OsStr::from_bytes(b"data-\xff"));
            fs::create_dir(&raw).unwrap();
            raw
        } else {
            dir
        };
        let result = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "bench::collision_tests::scratch_collisions_leave_existing_files_and_links_untouched", "--nocapture"])
            .current_dir(&dir).env(CHILD, mode).output().unwrap();
        if !result.status.success() {
            failures.push(format!(
                "{mode}: {}\n{}",
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            ));
        }
    }
    fs::remove_dir_all(root).unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
