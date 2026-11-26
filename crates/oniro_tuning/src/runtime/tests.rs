use super::{
    CURVE_KEY, Cancellation, Completed, Curve, FailureKind, Gate, ObjectiveSource, Operation,
    RungReport, Runtime, Statistic, TRANSITIONS_KEY, Watch, WorkerProcesses, WorkerReply,
};
use crate::error::TuneError;
use crate::test_serial::{SerialGuard, SerialLock};
#[cfg(unix)]
use rustix::io::Errno;
#[cfg(unix)]
use rustix::process;
#[cfg(unix)]
use rustix::process::Pid;
use std::fs::Permissions;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use std::{fs, thread};

/// Serializes the tests that spawn workers: `kill_live_workers` reaches every registered group
/// in the process, including another test's.
static SPAWNING: SerialLock = SerialLock::new();

/// An empty curve as a worker serializes it.
const NO_CURVE: &str = r#"{"points":0,"non_finite":false,"sum":0.0,"best":null,"tail":[]}"#;

#[must_use]
fn spawning() -> SerialGuard {
    SPAWNING.lock()
}

/// A stand-in worker: a shell script that reads its request line and runs `body`.
#[must_use]
fn stub(dir: &Path, body: &str) -> WorkerProcesses {
    use std::os::unix::fs::PermissionsExt as _;
    let program = dir.join("stub-worker");
    fs::write(
        &program,
        format!("#!/bin/sh\nIFS= read -r request\n{body}\n"),
    )
    .expect("write succeeds");
    fs::set_permissions(&program, Permissions::from_mode(0o755)).expect("set_permissions succeeds");
    let logs = dir.join("logs");
    fs::create_dir_all(&logs).expect("create_dir_all succeeds");
    WorkerProcesses {
        program,
        log_dir: logs,
        grace: Duration::from_millis(200),
    }
}

#[must_use]
fn operation(timeout: Duration) -> Operation {
    Operation {
        config: oniro::RunConfig::default(),
        resume_from: None,
        source: ObjectiveSource::Eval,
        episodes: 1,
        curve_window: None,
        rungs: Vec::new(),
        timeout,
        label: "t00000-s1-g0".to_owned(),
    }
}

#[must_use]
fn completed_line(value: &str) -> String {
    format!(r#"echo '{{"completed":{{"run_dir":"/r","value":{value},"curve":{NO_CURVE}}}}}'"#)
}

#[test]
fn curves_summarize_exactly_and_merge_across_segments() {
    let mut curve = Curve::default();
    assert_eq!(curve.statistic(Statistic::Best, None), None);
    for value in [1.0, 5.0, 2.0] {
        curve.push(value, Curve::keep(Some(2)));
    }
    assert_eq!(curve.points(), 3);
    assert_eq!(curve.statistic(Statistic::Best, None), Some(5.0));
    assert_eq!(curve.statistic(Statistic::Last, None), Some(2.0));
    assert_eq!(curve.statistic(Statistic::Mean, None), Some(8.0 / 3.0));
    assert_eq!(curve.statistic(Statistic::Mean, Some(2)), Some(3.5));
    assert_eq!(curve.statistic(Statistic::Best, Some(1)), Some(2.0));

    let mut later = Curve::default();
    later.push(4.0, Curve::keep(Some(2)));
    curve.extend(&later, Curve::keep(Some(2)));
    assert_eq!(curve.points(), 4);
    assert_eq!(curve.statistic(Statistic::Best, None), Some(5.0));
    assert_eq!(curve.statistic(Statistic::Mean, Some(2)), Some(3.0));
    assert_eq!(curve.statistic(Statistic::Last, None), Some(4.0));

    let mut empty = Curve::default();
    empty.extend(&Curve::default(), 1);
    assert_eq!(empty.statistic(Statistic::Last, None), None);

    curve.push(f64::NAN, 2);
    assert!(
        curve
            .statistic(Statistic::Best, None)
            .expect("statistic succeeds")
            .is_nan()
    );
    let encoded = serde_json::to_string(&curve).expect("to_string succeeds");
    assert_eq!(
        serde_json::from_str::<Curve>(&encoded).expect("from_str succeeds"),
        curve
    );
}

#[test]
fn sources_map_to_their_statistics() {
    assert_eq!(ObjectiveSource::CurveBest.statistic(), Statistic::Best);
    assert_eq!(ObjectiveSource::CurveMean.statistic(), Statistic::Mean);
    for source in [
        ObjectiveSource::CurveLast,
        ObjectiveSource::Eval,
        ObjectiveSource::TrainMetric,
    ] {
        assert_eq!(source.statistic(), Statistic::Last);
    }
    assert!(ObjectiveSource::CurveLast.is_curve());
    assert!(!ObjectiveSource::Eval.is_curve());
}

#[test]
fn transitions_stay_uncounted_until_a_progress_event_counts_them() {
    let watch = Arc::new(Mutex::new(Watch::default()));
    let mut observe = super::watcher(
        &operation(Duration::from_mins(1)),
        &Cancellation::new(),
        Instant::now() + Duration::from_mins(1),
        None,
        Arc::clone(&watch),
    );
    let progress = |step| oniro::MetricEvent::new(step, "train", "progress");
    // A GPU-resident run's progress carries its evaluation but no transition count.
    observe(oniro::RunEvent::Progress(
        &progress(0).with_value(CURVE_KEY, 1.0),
    ))
    .expect("observe succeeds");
    assert_eq!(
        watch.lock().expect("the lock is not poisoned").transitions,
        None
    );
    for step in 1..3 {
        observe(oniro::RunEvent::Progress(
            &progress(step).with_value(TRANSITIONS_KEY, 64.0),
        ))
        .expect("observe succeeds");
    }
    assert_eq!(
        watch.lock().expect("the lock is not poisoned").transitions,
        Some(128)
    );
}

#[test]
fn a_poisoned_runtime_watch_stops_the_observer_with_an_error() {
    let watch = Arc::new(Mutex::new(Watch::default()));
    let poison = Arc::clone(&watch);
    assert!(
        thread::spawn(move || {
            let _guard = poison.lock().expect("the lock is not poisoned");
            panic!("poison runtime watch lock");
        })
        .join()
        .is_err()
    );

    let mut observe = super::watcher(
        &operation(Duration::from_mins(1)),
        &Cancellation::new(),
        Instant::now() + Duration::from_mins(1),
        None,
        watch,
    );
    let progress = oniro::MetricEvent::new(0, "train", "progress");
    let error = observe(oniro::RunEvent::Progress(&progress)).expect_err("observe is refused");
    assert!(error.to_string().contains("runtime watch mutex poisoned"));
    assert!(
        error
            .to_string()
            .contains("thread panicked while holding it")
    );
}

#[test]
fn a_gate_without_a_listener_lets_the_run_continue() {
    let (reports, received) = mpsc::channel();
    let (decide, decisions) = mpsc::channel();
    let gate = Gate { reports, decisions };
    drop(decide);
    assert!(gate.ask(3, 1.0));
    assert_eq!(
        received.recv().expect("the sender is alive"),
        RungReport {
            step: 3,
            value: 1.0
        }
    );
    drop(received);
    assert!(gate.ask(4, 1.0));
}

#[test]
fn a_worker_reply_is_returned_and_its_stderr_is_logged() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(
        dir.path(),
        &format!("echo progress >&2; {}", completed_line("1.5")),
    );
    let completed = workers
        .run(
            &operation(Duration::from_secs(30)),
            &Cancellation::new(),
            None,
        )
        .expect("run succeeds");
    assert_eq!(completed.run_dir, PathBuf::from("/r"));
    assert!((completed.value - 1.5).abs() < f64::EPSILON);
    let log = fs::read_to_string(dir.path().join("logs/t00000-s1-g0.log"))
        .expect("read_to_string succeeds");
    assert_eq!(log, "progress\n");
}

#[test]
fn rung_reports_reach_the_reporter_and_its_decisions_reach_the_worker() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(
        dir.path(),
        r#"echo '{"report":{"step":2,"value":1.0}}'
IFS= read -r decision; echo "$decision" >&2
echo '{"report":{"step":6,"value":3.0}}'
IFS= read -r decision; echo "$decision" >&2
echo '{"failed":{"kind":"pruned","message":"stub"}}'"#,
    );
    let mut operation = operation(Duration::from_secs(30));
    operation.rungs = vec![2, 6, 18];
    let mut seen = Vec::new();
    let mut reporter = |step: u64, value: f64| {
        seen.push((step, value));
        step < 5
    };
    let error = workers
        .run(&operation, &Cancellation::new(), Some(&mut reporter))
        .expect_err("run is refused");
    assert!(
        matches!(error, TuneError::Pruned(ref message) if message == "stub"),
        "{error}"
    );
    assert_eq!(seen, [(2, 1.0), (6, 3.0)]);
    let log = fs::read_to_string(dir.path().join("logs/t00000-s1-g0.log"))
        .expect("read_to_string succeeds");
    assert_eq!(log, "\"continue\"\n\"prune\"\n");
}

#[test]
fn unrequested_or_excess_rung_reports_break_the_protocol() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let report = r#"echo '{"report":{"step":1,"value":1.0}}'"#;
    let workers = stub(dir.path(), &format!("{report}; sleep 30"));
    let error = workers
        .run(
            &operation(Duration::from_secs(30)),
            &Cancellation::new(),
            None,
        )
        .expect_err("run is refused");
    assert!(matches!(error, TuneError::Worker(_)), "{error}");

    let workers = stub(
        dir.path(),
        &format!("{report}; IFS= read -r d; {report}; sleep 30"),
    );
    let mut operation = operation(Duration::from_secs(30));
    operation.rungs = vec![1];
    let mut reporter = |_: u64, _: f64| true;
    let started = Instant::now();
    let error = workers
        .run(&operation, &Cancellation::new(), Some(&mut reporter))
        .expect_err("run is refused");
    assert!(matches!(error, TuneError::Worker(_)), "{error}");
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn a_report_outside_the_requested_rungs_breaks_the_protocol() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    for script in [
        // Not a requested rung.
        r#"echo '{"report":{"step":3,"value":1.0}}'; sleep 30"#,
        // A requested rung, but out of order.
        r#"echo '{"report":{"step":6,"value":1.0}}'; IFS= read -r d
echo '{"report":{"step":2,"value":1.0}}'; sleep 30"#,
        // A requested rung reported twice.
        r#"echo '{"report":{"step":2,"value":1.0}}'; IFS= read -r d
echo '{"report":{"step":2,"value":1.0}}'; sleep 30"#,
    ] {
        let workers = stub(dir.path(), script);
        let mut operation = operation(Duration::from_secs(30));
        operation.rungs = vec![2, 6, 18];
        let mut seen = Vec::new();
        let mut reporter = |step: u64, _: f64| {
            seen.push(step);
            true
        };
        let started = Instant::now();
        let error = workers
            .run(&operation, &Cancellation::new(), Some(&mut reporter))
            .expect_err("run is refused");
        assert!(
            matches!(error, TuneError::Worker(ref message) if message.contains("requested rung")),
            "{script}: {error}"
        );
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(seen.len() <= 1, "{script}: {seen:?}");
    }
}

#[test]
fn a_hung_worker_is_killed_at_its_deadline() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(dir.path(), "sleep 30");
    let started = Instant::now();
    let error = workers
        .run(
            &operation(Duration::from_millis(100)),
            &Cancellation::new(),
            None,
        )
        .expect_err("run is refused");
    assert!(matches!(error, TuneError::Timeout(_)), "{error}");
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[cfg(unix)]
#[test]
fn kill_live_workers_reaps_every_running_worker_group() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(dir.path(), "sleep 30 & sleep 30");
    let started = Instant::now();
    let running = thread::spawn(move || {
        workers.run(
            &operation(Duration::from_mins(1)),
            &Cancellation::new(),
            None,
        )
    });
    while super::LIVE_WORKERS
        .lock()
        .expect("the lock is not poisoned")
        .is_empty()
    {
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "no worker registered"
        );
        thread::sleep(Duration::from_millis(10));
    }
    super::kill_live_workers();
    let error = running
        .join()
        .expect("the thread does not panic")
        .expect_err("expect is refused");
    assert!(matches!(error, TuneError::Worker(_)), "{error}");
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(
        super::LIVE_WORKERS
            .lock()
            .expect("the lock is not poisoned")
            .is_empty()
    );
}

#[cfg(unix)]
#[test]
fn a_panicking_reporter_leaves_no_live_worker() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(
        dir.path(),
        r#"echo '{"report":{"step":1,"value":1.0}}'; exec sleep 60"#,
    );
    let mut operation = operation(Duration::from_mins(1));
    operation.rungs = vec![1];
    let mut worker = None;
    let started = Instant::now();
    // A scoped thread observes the unwind at its join, without `catch_unwind`.
    let unwound = thread::scope(|scope| {
        scope
            .spawn(|| {
                let mut reporter = |_: u64, _: f64| -> bool {
                    worker = super::LIVE_WORKERS
                        .lock()
                        .expect("the lock is not poisoned")
                        .first()
                        .copied();
                    panic!("the reporter panicked");
                };
                workers.run(&operation, &Cancellation::new(), Some(&mut reporter))
            })
            .join()
    });
    assert!(unwound.is_err(), "the reporter's panic was swallowed");
    assert!(started.elapsed() < Duration::from_secs(10));
    let pid = worker.expect("the reporting worker was registered");
    let pid = Pid::from_raw(i32::try_from(pid).expect("try_from succeeds"))
        .expect("Pid::from_raw succeeds");
    // `ESRCH` means the worker is neither running nor an unreaped zombie.
    assert_eq!(
        process::test_kill_process(pid),
        Err(Errno::SRCH),
        "the worker outlived the panic or was never reaped"
    );
    assert!(
        super::LIVE_WORKERS
            .lock()
            .expect("the lock is not poisoned")
            .is_empty()
    );
}

#[test]
fn cancellation_kills_a_running_worker() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let workers = stub(dir.path(), "sleep 30");
    let cancel = Cancellation::new();
    let trigger = cancel.clone();
    let canceller = thread::spawn(move || {
        thread::sleep(Duration::from_millis(100));
        trigger.cancel();
    });
    let started = Instant::now();
    let error = workers
        .run(&operation(Duration::from_mins(1)), &cancel, None)
        .expect_err("run is refused");
    canceller.join().expect("the thread does not panic");
    assert!(matches!(error, TuneError::Cancelled(_)), "{error}");
    assert!(started.elapsed() < Duration::from_secs(10));
    assert!(matches!(
        workers.run(&operation(Duration::from_secs(1)), &cancel, None),
        Err(TuneError::Cancelled(_))
    ));
}

#[test]
fn crashed_silent_or_flooding_workers_are_worker_errors() {
    let _spawning = spawning();
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    for body in [
        "exit 9".to_owned(),
        "echo not-json".to_owned(),
        "head -c 1100000 /dev/zero | tr '\\0' x".to_owned(),
        completed_line("null"),
        r#"echo '{"report":{"step":1,"value":1.0}}'"#.to_owned(),
    ] {
        let workers = stub(dir.path(), &body);
        let error = workers
            .run(
                &operation(Duration::from_secs(30)),
                &Cancellation::new(),
                None,
            )
            .expect_err("run is refused");
        assert!(matches!(error, TuneError::Worker(_)), "{body}: {error}");
    }
    let missing = WorkerProcesses::new(dir.path().join("absent"), dir.path().join("logs"));
    assert!(matches!(
        missing.run(
            &operation(Duration::from_secs(1)),
            &Cancellation::new(),
            None
        ),
        Err(TuneError::Worker(_))
    ));
}

#[test]
fn replies_round_trip_and_failures_keep_their_class() {
    let mut curve = Curve::default();
    curve.push(0.5, 1);
    let ok = serde_json::to_string(&WorkerReply::Completed {
        run_dir: "/tmp/r".into(),
        value: 0.1 + 0.2,
        curve: curve.clone(),
        transitions: Some(96),
    })
    .expect("to_string succeeds");
    let completed = super::parse_reply(format!("noise\n{ok}\n").as_bytes(), "l", "0")
        .expect("parse_reply succeeds");
    assert_eq!(
        completed,
        Completed {
            run_dir: "/tmp/r".into(),
            value: 0.1 + 0.2,
            curve,
            transitions: Some(96),
        }
    );
    assert_eq!(completed.value.to_bits(), (0.1_f64 + 0.2).to_bits());

    for (kind, check) in [
        (FailureKind::Timeout, "timed out"),
        (FailureKind::Pruned, "pruned"),
    ] {
        let failed = serde_json::to_string(&WorkerReply::Failed {
            kind,
            message: "slow".to_owned(),
        })
        .expect("to_string succeeds");
        let error =
            super::parse_reply(failed.as_bytes(), "l", "0").expect_err("parse_reply is refused");
        assert!(error.to_string().contains(check), "{error}");
        assert_eq!(FailureKind::of(&error), kind);
    }
}

#[test]
fn malformed_empty_or_oversized_replies_are_worker_errors() {
    for bytes in [
        b"".to_vec(),
        b"{\"completed\":{}}".to_vec(),
        b"{\"completed\":{\"run_dir\":\"x\",\"value\":null}}".to_vec(),
        b"{\"report\":{\"step\":1,\"value\":1.0}}".to_vec(),
        vec![b' '; super::MAX_REPLY_BYTES + 1],
        vec![0xff, 0xfe],
    ] {
        assert!(
            matches!(
                super::parse_reply(&bytes, "l", "1"),
                Err(TuneError::Worker(_))
            ),
            "{bytes:?}"
        );
    }
}

#[test]
fn a_worker_answers_a_bad_request_with_a_failed_reply_or_an_error() {
    let mut output = Vec::new();
    assert!(super::serve_worker(&mut &b"not json\n"[..], &mut output).is_err());
    assert!(output.is_empty());

    let request = serde_json::json!({
        "backend": super::compiled_backend(),
        "config_toml": "[ppo]\nhiden = 1\n",
        "resume_from": null,
        "source": "curve-best",
        "episodes": 1,
        "curve_window": 3,
        "rungs": [1, 3],
        "timeout_millis": 1000,
        "label": "t",
    });
    let line = format!("{request}\n");
    super::serve_worker(&mut line.as_bytes(), &mut output).expect("serve_worker succeeds");
    let reply: WorkerReply = serde_json::from_slice(&output).expect("from_slice succeeds");
    assert!(
        matches!(
            reply,
            WorkerReply::Failed {
                kind: FailureKind::Config,
                ..
            }
        ),
        "{reply:?}"
    );

    // A driver built for the other backend is refused before the config is read.
    let mut request = request;
    request["backend"] = serde_json::json!(if super::compiled_backend() == "cpu" {
        "gpu"
    } else {
        "cpu"
    });
    let line = format!("{request}\n");
    let mut output = Vec::new();
    super::serve_worker(&mut line.as_bytes(), &mut output).expect("serve_worker succeeds");
    let reply: WorkerReply = serde_json::from_slice(&output).expect("from_slice succeeds");
    assert!(
        matches!(
            &reply,
            WorkerReply::Failed {
                kind: FailureKind::Other,
                message,
            } if message.contains("backend")
        ),
        "{reply:?}"
    );
}

/// The hang this guards is the training thread waiting on a decision the unwinding caller will
/// never send, so the run happens on a thread the test can abandon.
#[test]
fn a_panicking_reporter_prunes_the_run_and_still_panics() {
    let (finished, outcome) = mpsc::channel();
    thread::spawn(move || {
        let (asked, answer) = mpsc::channel();
        // The inner thread's join observes the unwind, without `catch_unwind`.
        let result = thread::spawn(move || {
            let mut reporter = |_step: u64, _value: f64| -> bool { panic!("reporter failed") };
            super::report_while_training("trial", &mut reporter, |gate: Gate| {
                asked.send(gate.ask(1, 0.5)).expect("the receiver is alive");
                Ok(())
            })
        })
        .join();
        finished
            .send((result.is_err(), answer.recv()))
            .expect("the receiver is alive");
    });

    let (panicked, keep) = outcome
        .recv_timeout(Duration::from_secs(30))
        .expect("a reporter panic must not leave the run waiting for a decision");
    assert!(panicked, "the reporter's panic must reach the caller");
    assert_eq!(
        keep,
        Ok(false),
        "the run must be pruned, not left to finish"
    );
}
