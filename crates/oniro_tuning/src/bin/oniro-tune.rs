//! Find Oniro training settings with atune.
//!
//! ```text
//! oniro-tune check --space spaces/ppo_cartpole.toml
//! oniro-tune tune --space spaces/ppo_cartpole.toml --out tuning/ppo --trials 32
//! oniro-tune resume tuning/ppo --trials 48
//! ```
//!
//! Exit status: 0 when at least one trial completed and the study ended normally, 3 when the
//! study ended without a completed trial or with a study error, 4 when final checks for
//! `--gate-seeds` failed or could not run, 130 when cancelled by Ctrl-C, SIGTERM or SIGHUP
//! (the report is still written), and 1 for any refused or failed invocation. `population` exits 0
//! once its arm wrote `outcome.json`, 130 when cancelled and 1 otherwise. A second signal ends
//! either at once, without a report: it kills the workers, then on Unix the process itself with
//! SIGKILL (a shell reports 137), elsewhere exiting with 130.

use clap::{Args, Parser, Subcommand};
use oniro_tuning::plan::RungFloor;
use oniro_tuning::population::{Arm, ArmSpec};
use oniro_tuning::{
    AggregateKind, Cancellation, GateSpec, HeldOutKind, Invocation, ObjectiveSource, PairingKind,
    RunOptions, SamplerKind, SchedulerKind, TuneError, TuneReport, TuneSpec, population,
};
// Functions are imported by name because a `process` module import would hide `std::process`.
#[cfg(unix)]
use rustix::process::{Signal, getpid, kill_process};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;
use std::{env, fs, io, process};

#[derive(Debug, Parser)]
#[command(name = "oniro-tune", version, about = "Find Oniro training settings")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start a study in a new directory.
    Tune(Box<TuneArgs>),
    /// Validate inputs; create no files.
    Check(Box<TuneArgs>),
    /// Resume a study.
    Resume {
        /// Study directory.
        dir: PathBuf,
        /// Total trial budget, including completed trials.
        #[arg(long)]
        trials: Option<u64>,
        /// Stop starting trials after this many seconds; let running trials finish.
        #[arg(long)]
        time_budget: Option<u64>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Train one in-run population arm.
    Population(Box<PopulationArgs>),
    /// Print a study report.
    Report {
        /// Study directory.
        dir: PathBuf,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Handle one operation request on stdin (used by parallel runs).
    #[command(hide = true)]
    Worker,
}

#[derive(Debug, Args)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each bool is an independent CLI switch"
)]
struct TuneArgs {
    /// TOML `[space]` table mapping dotted config keys to distributions.
    #[arg(long)]
    space: PathBuf,
    /// Base config; use Oniro defaults if omitted.
    #[arg(long)]
    base: Option<PathBuf>,
    /// New study directory.
    #[arg(long, default_value = "tuning/oniro-tune")]
    out: PathBuf,
    /// Study name.
    #[arg(long, default_value_t = TuneSpec::default().name)]
    name: String,
    /// Study seed.
    #[arg(long, default_value_t = TuneSpec::default().seed)]
    seed: u64,
    /// Total trials.
    #[arg(long, default_value_t = TuneSpec::default().trials)]
    trials: u64,
    /// Number of concurrent trials; more than one uses worker processes.
    #[arg(long, default_value_t = TuneSpec::default().workers)]
    workers: usize,
    /// Run a single worker in a separate process.
    #[arg(long)]
    isolate: bool,
    /// How to choose trial parameters.
    #[arg(long, value_enum, default_value_t = TuneSpec::default().sampler)]
    sampler: SamplerKind,
    /// How to prune or fork trials. ASHA needs `--rung-steps` or `--segment-steps`;
    /// PBT and PB2 need `--segment-steps`.
    #[arg(long, value_enum, default_value_t = TuneSpec::default().scheduler)]
    scheduler: SchedulerKind,
    /// Score used to rank trials.
    #[arg(long, value_enum, default_value_t = TuneSpec::default().objective)]
    objective: ObjectiveSource,
    /// Number of greedy episodes for each evaluation.
    #[arg(long, default_value_t = TuneSpec::default().episodes)]
    episodes: usize,
    /// Score only the last N in-run evaluations.
    #[arg(long)]
    curve_window: Option<usize>,
    /// Tune seeds per trial (default 3; use 1 with schedulers, DEHB, or checkpoint evaluation).
    #[arg(long)]
    tune_seeds: Option<u32>,
    /// Test seeds used to rank the top trials again (0 disables).
    #[arg(long, default_value_t = TuneSpec::default().test_seeds)]
    test_seeds: u32,
    /// How to combine scores from multiple runs.
    #[arg(long, value_enum, default_value_t = TuneSpec::default().aggregate)]
    aggregate: AggregateKind,
    /// Use independent trial seeds.
    #[arg(long)]
    independent_seeds: bool,
    /// Number of top trials to rank again on test seeds.
    #[arg(long, default_value_t = TuneSpec::default().top_k)]
    top_k: usize,
    /// How to evaluate held-out trials.
    #[arg(long, value_enum, default_value_t = TuneSpec::default().held_out)]
    held_out: HeldOutKind,
    /// Export policy after checkpoint evaluation.
    #[arg(long)]
    export_policy: Option<PathBuf>,
    /// Full Oniro commit for export provenance.
    #[arg(long, requires = "export_policy")]
    oniro_commit: Option<String>,
    /// Full Gymnasium-RS commit for export provenance.
    #[arg(long, requires = "export_policy")]
    gymnasium_commit: Option<String>,
    /// Skip scoring the base config on test seeds.
    #[arg(long)]
    no_baseline: bool,
    /// Trial timeout in seconds.
    #[arg(long, default_value_t = TuneSpec::default().trial_timeout_secs)]
    trial_timeout: u64,
    /// First in-run ASHA rung; multiply by `--asha-eta` for each later rung.
    #[arg(long)]
    rung_steps: Option<u64>,
    /// Training steps per segment (ASHA rungs or PBT/PB2 forks).
    #[arg(long)]
    segment_steps: Option<u64>,
    /// Full trial steps (base `run.steps` if omitted).
    #[arg(long)]
    total_steps: Option<u64>,
    /// Start segments cold instead of resuming.
    #[arg(long)]
    no_resume_segments: bool,
    /// Minimum segment length when training from scratch: `auto`, `off`, or a step count.
    #[arg(long, default_value_t = TuneSpec::default().learn_floor.to_string())]
    learn_floor: String,
    /// ASHA reduction factor (`eta`).
    #[arg(long, default_value_t = TuneSpec::default().asha_eta)]
    asha_eta: u32,
    /// DEHB minimum training length, in steps.
    #[arg(long)]
    dehb_min_steps: Option<u64>,
    /// DEHB reduction factor (`eta`).
    #[arg(long, default_value_t = TuneSpec::default().dehb_eta)]
    dehb_eta: u32,
    /// Maximum total training steps across DEHB trials.
    #[arg(long)]
    fidelity_units: Option<u64>,
    /// Best-score minimum. Tune seeds must meet it. Final seeds must score strictly above it.
    #[arg(long, allow_negative_numbers = true)]
    gate_best: Option<f64>,
    /// Last-score minimum. Tune seeds must meet it. Final seeds must score strictly above it.
    #[arg(long, allow_negative_numbers = true)]
    gate_last: Option<f64>,
    /// Maximum policy parameter count.
    #[arg(long)]
    max_params: Option<usize>,
    /// Maximum policy multiply-add count.
    #[arg(long)]
    max_macs: Option<usize>,
    /// Seeds for final checks. Each run must score above every set target.
    /// Separate seed values with commas. Failure exits 4.
    #[arg(long, value_delimiter = ',')]
    gate_seeds: Vec<u64>,
    /// Stop starting trials after one trial meets every target on all tune seeds.
    #[arg(long)]
    stop_on_gate: bool,
    /// Journal path (`study.db` requires `sqlite`).
    #[arg(long, default_value_t = TuneSpec::default().storage)]
    storage: String,
    /// Stop starting trials after this many seconds. Set again on resume.
    #[arg(long)]
    time_budget: Option<u64>,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct PopulationArgs {
    /// TOML `[space]` of live-key float/integer specs; single values override every arm.
    #[arg(long)]
    space: PathBuf,
    /// Base config (Oniro default if omitted).
    #[arg(long)]
    base: Option<PathBuf>,
    /// New arm directory.
    #[arg(long)]
    out: PathBuf,
    /// Population arm.
    #[arg(long, value_enum)]
    arm: Arm,
    /// Members (2–16); ignored by `default`.
    #[arg(long, default_value_t = 4)]
    members: usize,
    /// Controller seed.
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Run seed (base `run.seed` if omitted).
    #[arg(long)]
    run_seed: Option<u64>,
    /// Greedy evaluation episodes (0 skips evaluation).
    #[arg(long, default_value_t = 10)]
    episodes: usize,
    /// Enable experimental Dreamer/TD-MPC2 populations.
    #[arg(long)]
    experimental: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// Input text read for a tuning invocation.
struct TuneInputs {
    /// TOML search-space definition.
    space: String,
    /// Optional base configuration TOML.
    base: Option<String>,
}

impl TuneArgs {
    fn spec(&self) -> Result<TuneSpec, TuneError> {
        let default = TuneSpec::default();
        let single_curve = self.scheduler != SchedulerKind::None
            || self.sampler == SamplerKind::Dehb
            || self.held_out == HeldOutKind::Checkpoints;
        let tune_seeds =
            self.tune_seeds
                .unwrap_or(if single_curve { 1 } else { default.tune_seeds });
        Ok(TuneSpec {
            name: self.name.clone(),
            seed: self.seed,
            trials: self.trials,
            workers: self.workers,
            isolate: self.isolate,
            sampler: self.sampler,
            scheduler: self.scheduler,
            objective: self.objective,
            episodes: self.episodes,
            curve_window: self.curve_window,
            tune_seeds,
            test_seeds: self.test_seeds,
            aggregate: self.aggregate,
            pairing: if self.independent_seeds {
                PairingKind::Independent
            } else {
                PairingKind::Paired
            },
            top_k: self.top_k,
            held_out: self.held_out,
            export_policy: self.export_policy.clone(),
            oniro_commit: self.oniro_commit.clone(),
            gymnasium_commit: self.gymnasium_commit.clone(),
            baseline: !self.no_baseline,
            trial_timeout_secs: self.trial_timeout,
            rung_steps: self.rung_steps,
            segment_steps: self.segment_steps,
            total_steps: self.total_steps,
            resume_segments: !self.no_resume_segments,
            learn_floor: self.learn_floor.parse::<RungFloor>()?,
            asha_eta: self.asha_eta,
            dehb_min_steps: self.dehb_min_steps,
            dehb_eta: self.dehb_eta,
            fidelity_units: self.fidelity_units,
            storage: self.storage.clone(),
            gate: GateSpec {
                best: self.gate_best,
                last: self.gate_last,
                seeds: self.gate_seeds.clone(),
                stop: self.stop_on_gate,
                max_params: self.max_params,
                max_macs: self.max_macs,
            },
            ..default
        })
    }

    fn inputs(&self) -> Result<TuneInputs, TuneError> {
        Ok(TuneInputs {
            space: read_input(&self.space)?,
            base: self.base.as_deref().map(read_input).transpose()?,
        })
    }
}

fn run_options(trials: Option<u64>, time_budget: Option<u64>) -> Result<RunOptions, TuneError> {
    let cancel = Cancellation::new();
    let handler = cancel.clone();
    ctrlc::set_handler(move || {
        if handler.is_cancelled() {
            eprintln!("oniro-tune: second interrupt, killing workers and exiting immediately");
            oniro_tuning::kill_live_workers();
            exit_now();
        }
        eprintln!(
            "oniro-tune: cancelling — interrupting running trials and writing the report \
             (interrupt again to exit immediately)"
        );
        handler.cancel();
    })
    .map_err(|error| {
        TuneError::Invocation(format!("cannot install the Ctrl-C handler: {error}"))
    })?;
    Ok(RunOptions {
        worker_program: Some(env::current_exe()?),
        cancel,
        trials,
        time_budget: time_budget.map(Duration::from_secs),
    })
}

/// Ends the process at once, from the signal-handling thread, while training may still be running
/// on others. `std::process::exit` would run exit-time destructors, among them a GPU driver's
/// teardown, under device threads still using the driver (a segfault on NVIDIA Vulkan), so on
/// Unix the process kills itself with SIGKILL, which runs none and cannot be caught.
fn exit_now() -> ! {
    #[cfg(unix)]
    {
        let _ = kill_process(getpid(), Signal::KILL);
    }
    process::exit(130)
}

fn read_input(path: &Path) -> Result<String, TuneError> {
    fs::read_to_string(path)
        .map_err(|error| TuneError::Invocation(format!("cannot read {}: {error}", path.display())))
}

fn population(args: &PopulationArgs) -> Result<ExitCode, TuneError> {
    let space = oniro_tuning::parse_overlay(&read_input(&args.space)?)?;
    let base = match &args.base {
        Some(path) => oniro_tuning::BaseConfig::from_toml_str(&read_input(path)?)?,
        None => oniro_tuning::BaseConfig::default_config()?,
    };
    let mut spec = ArmSpec::default();
    spec.arm = args.arm;
    spec.members = args.members;
    spec.seed = args.seed;
    spec.run_seed = args.run_seed;
    spec.episodes = args.episodes;
    spec.experimental = args.experimental;
    let cancel = Cancellation::new();
    let handler = cancel.clone();
    ctrlc::set_handler(move || {
        if handler.is_cancelled() {
            eprintln!("oniro-tune: second interrupt, exiting immediately");
            exit_now();
        }
        eprintln!(
            "oniro-tune: cancelling — the run stops at its next progress event (interrupt again \
             to exit immediately)"
        );
        handler.cancel();
    })
    .map_err(|error| {
        TuneError::Invocation(format!("cannot install the Ctrl-C handler: {error}"))
    })?;
    let outcome = match population::run_arm(&base, &space, &spec, &args.out, &cancel) {
        Err(TuneError::Cancelled(what)) => {
            eprintln!("oniro-tune: cancelled {what}");
            return Ok(ExitCode::from(130));
        }
        outcome => outcome?,
    };
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&outcome)
                .map_err(|error| TuneError::Invocation(error.to_string()))?
        );
    } else {
        let eval = outcome
            .eval_return
            .map_or_else(|| "not evaluated".to_owned(), |value| format!("{value}"));
        println!(
            "{:?} arm, {} member(s), run seed {}: {} transitions, final_metric {}, eval {} \
             ({} episode(s)), {} exploit round(s)",
            outcome.arm,
            outcome.members,
            outcome.run_seed,
            outcome
                .transitions
                .map_or_else(|| "uncounted".to_owned(), |count| count.to_string()),
            outcome.final_metric,
            eval,
            outcome.episodes,
            outcome.rounds
        );
        if let Some(schedule) = &outcome.schedule {
            println!(
                "deployed member {}, schedule of {} step(s)",
                schedule.member,
                schedule.steps.len()
            );
        }
        println!("outcome: {}", args.out.join("outcome.json").display());
    }
    Ok(ExitCode::SUCCESS)
}

fn finish(report: &TuneReport, json: bool) -> Result<ExitCode, TuneError> {
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(report)
                .map_err(|error| TuneError::Invocation(error.to_string()))?
        );
    } else {
        print!("{}", report.render());
        println!(
            "report: {}",
            report.invocation.join("report.json").display()
        );
    }
    Ok(if report.cancelled {
        ExitCode::from(130)
    } else if report.counts.complete == 0 || report.error.is_some() {
        ExitCode::from(3)
    } else if report.gate_error.is_some() || report.gate.as_ref().is_some_and(|gate| !gate.passed) {
        ExitCode::from(4)
    } else {
        ExitCode::SUCCESS
    })
}

fn run(cli: Cli) -> Result<ExitCode, TuneError> {
    match cli.command {
        Command::Tune(args) => {
            let spec = args.spec()?;
            let TuneInputs { space, base } = args.inputs()?;
            let options = run_options(None, args.time_budget)?;
            let invocation = Invocation::try_new(&args.out, spec, &space, base.as_deref())?;
            eprintln!("oniro-tune: invocation {}", invocation.dir().display());
            let report = invocation.run(&options)?;
            finish(&report, args.json)
        }
        Command::Check(args) => {
            let spec = args.spec()?;
            let TuneInputs { space, base } = args.inputs()?;
            let space = oniro_tuning::parse_overlay(&space)?;
            let base = match base {
                Some(text) => oniro_tuning::BaseConfig::from_toml_str(&text)?,
                None => oniro_tuning::BaseConfig::default_config()?,
            };
            space.validate_against(&base)?;
            spec.validate(&space, &base)?;
            println!(
                "ok: {} parameter(s) [{}], {} trial(s), {} tune seed(s), {} test seed(s)",
                space.keys().len(),
                space.keys().join(", "),
                spec.trials,
                spec.tune_seeds,
                spec.test_seeds
            );
            let gate = &spec.gate;
            if gate.best.is_some() || gate.last.is_some() {
                let floor = |value: Option<f64>| {
                    value.map_or_else(|| "unset".to_owned(), |value| format!(">= {value}"))
                };
                println!(
                    "score targets: best {}, last {}; final checks: {} seed(s), each must score above its targets{}",
                    floor(gate.best),
                    floor(gate.last),
                    gate.seeds.len(),
                    if gate.stop {
                        "; stop after a trial meets every target on all tune seeds"
                    } else {
                        ""
                    }
                );
            }
            if gate.max_params.is_some() || gate.max_macs.is_some() {
                println!(
                    "policy cost caps: max_params={:?}, max_macs={:?}",
                    gate.max_params, gate.max_macs
                );
            }
            if spec.held_out == HeldOutKind::Checkpoints {
                println!("held-out: saved checkpoints (no retraining)");
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Resume {
            dir,
            trials,
            time_budget,
            json,
        } => {
            let invocation = Invocation::open(&dir)?;
            let options = run_options(trials, time_budget)?;
            let report = invocation.run(&options)?;
            finish(&report, json)
        }
        Command::Population(args) => population(&args),
        Command::Report { dir, json } => {
            let invocation = Invocation::open(&dir)?;
            let report = TuneReport::read(&invocation.report_path())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report)
                        .map_err(|error| TuneError::Invocation(error.to_string()))?
                );
            } else {
                print!("{}", report.render());
            }
            Ok(ExitCode::SUCCESS)
        }
        Command::Worker => {
            oniro_tuning::bind_worker_to_parent()?;
            let stdin = io::stdin();
            // `Stdout` locks per write call, so each report and the reply (each ending in a newline)
            // stays whole. Holding one lock for the whole serve would deadlock any stdout write
            // from the training thread `serve_worker` spawns.
            oniro_tuning::serve_worker(&mut stdin.lock(), &mut io::stdout())?;
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn main() -> ExitCode {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .try_init();
    let cli = Cli::parse();
    match run(cli) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("oniro-tune: {error}");
            ExitCode::FAILURE
        }
    }
}
