use clap::{Parser, Subcommand};
use oniro::policy_export::ExportOptions;
use oniro::{EvalReport, RunConfig, policy_export};
use std::fmt::Display;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use super::protocol::{Envelope, EnvelopeLine, Kind, Status};
use std::{env, error, io};

#[derive(Debug, Parser)]
#[command(name = "oniro", version, about = "Train and evaluate agents")]
struct Args {
    #[command(subcommand)]
    command: Command,
    /// Write versioned JSON results and errors to stdout.
    #[arg(long, global = true)]
    json: bool,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Train from a TOML config.
    Run {
        /// Run config (TOML).
        #[arg(long)]
        config: PathBuf,
        /// Resume from this run directory; the environment restarts from its seed.
        #[arg(long)]
        resume: Option<PathBuf>,
    },
    /// Evaluate a run and print greedy episode returns.
    Eval {
        /// Run directory to evaluate.
        #[arg(long)]
        run_dir: PathBuf,
        /// Number of greedy episodes.
        #[arg(long, default_value_t = 10)]
        episodes: usize,
        /// Evaluation environment seed. Defaults to the seed the run recorded.
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Export a trained actor policy.
    ///
    /// Published policies need --held-out-return and --eval-seeds. Taxi exports require
    /// --solve-bar, --held-out-return and --eval-seeds.
    ExportPolicy {
        /// Run directory to export.
        #[arg(long)]
        run_dir: PathBuf,
        /// Output directory for policy files.
        #[arg(long)]
        out: PathBuf,
        /// Exported policy name.
        #[arg(long)]
        name: Option<String>,
        /// Mean or interquartile mean (average of the middle half) on held-out seeds.
        #[arg(long)]
        held_out_return: Option<f64>,
        /// Held-out evaluation seeds, comma-separated.
        #[arg(long, value_delimiter = ',')]
        eval_seeds: Option<Vec<u64>>,
        /// Solve threshold. Required for environments without one.
        #[arg(long)]
        solve_bar: Option<f64>,
        /// Oniro commit used for this export.
        #[arg(long)]
        oniro_commit: Option<String>,
        /// Gymnasium commit used for this export.
        #[arg(long)]
        gymnasium_commit: Option<String>,
        /// SHA-256 of the supporting report.
        #[arg(long)]
        report_sha256: Option<String>,
    },
    /// Print the default TOML config.
    DefaultConfig,
    /// Estimate replay data and episode buffer sizes in bytes.
    Estimate {
        /// Run config (TOML).
        #[arg(long)]
        config: PathBuf,
    },
}

/// Parse the arguments and run one command.
///
/// A failed `--json` command reports its error in the envelope and returns
/// [`ExitCode::FAILURE`]; every other failure returns the error for `main` to print.
pub(super) fn run() -> Result<ExitCode, Box<dyn error::Error>> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("oniro=info")),
        )
        .with_writer(io::stderr)
        .init();

    if args.json {
        return emit_machine_result(&args.command);
    }

    match args.command {
        Command::Run { config, resume } => {
            let config = RunConfig::load(config)?;
            let result = match resume {
                Some(dir) => oniro::run_training_resume(&config, &dir)?,
                None => oniro::run_training(&config)?,
            };
            println!("run_dir: {}", result.run_dir().display());
            println!("metrics: {}", result.metrics_path().display());
            println!("checkpoints: {}", result.checkpoint_set_dir().display());
        }
        Command::Eval {
            run_dir,
            episodes,
            seed,
        } => {
            let report = evaluate(&run_dir, episodes, seed)?;
            println!("algo: {}   env: {}", report.algo(), report.env());
            println!("episodes: {}", report.episodes());
            println!("returns: {:?}", report.returns());
            println!("mean_return: {:.2}", report.mean_return());
            println!("train_final_metric: {:.2}", report.train_final_metric());
        }
        Command::ExportPolicy {
            run_dir,
            out,
            name,
            held_out_return,
            eval_seeds,
            solve_bar,
            oniro_commit,
            gymnasium_commit,
            report_sha256,
        } => {
            let exported = policy_export::export_policy(
                &run_dir,
                &out,
                ExportOptions {
                    name,
                    note: None,
                    held_out_return,
                    eval_seeds,
                    solve_bar,
                    oniro_commit,
                    gymnasium_commit,
                    report_sha256,
                },
            )?;
            println!("manifest: {}", exported.manifest_path().display());
            println!("weights: {}", exported.weights_path().display());
        }
        Command::DefaultConfig => {
            print!("{}", RunConfig::default().to_toml_string()?);
        }
        Command::Estimate { config } => {
            let estimate = oniro::estimate_resources(&RunConfig::load(config)?)?;
            println!(
                "replay_episodes: {}",
                human_value(estimate.replay_episodes())
            );
            println!("replay_bytes: {}", human_value(estimate.replay_bytes()));
            println!(
                "lane_buffer_bytes: {}",
                human_value(estimate.lane_buffer_bytes())
            );
            println!(
                "episodic_data_bytes: {}",
                human_value(estimate.episodic_data_bytes())
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Evaluate `run_dir` with the seed the run recorded, or with `seed` when given.
fn evaluate(run_dir: &Path, episodes: usize, seed: Option<u64>) -> oniro::Result<EvalReport> {
    match seed {
        Some(seed) => oniro::evaluate_run_with_seed(run_dir, episodes, seed),
        None => oniro::evaluate_run(run_dir, episodes),
    }
}

/// A human `estimate` value: the number, or `none` for a family without episodic replay.
#[must_use]
fn human_value(value: Option<impl Display>) -> String {
    value.map_or_else(|| "none".to_string(), |value| value.to_string())
}

/// `--json`: run the same operation, then put ONE versioned envelope on stdout instead of the
/// human lines. Success and failure both produce one, so a consumer branches on the envelope's
/// `status` rather than on labels, stderr, or the exit code alone.
///
/// The working directory is required — it is what the protocol's path rule is stated against — so
/// a process without one cannot be served an envelope at all and falls back to the ordinary
/// failure path (exit 1, stderr, empty stdout), which is also what a consumer must treat any
/// unparsable stdout as. Argument-parsing failures never reach here: clap has already exited 2.
fn emit_machine_result(command: &Command) -> Result<ExitCode, Box<dyn error::Error>> {
    let working_directory = env::current_dir()?;
    let envelope = match execute(command, &working_directory) {
        Ok(envelope) => envelope,
        // `Display`, not `Debug`: the message is human-facing diagnostics, and the protocol
        // deliberately gives a consumer nothing to branch on but `status`.
        Err(error) => Envelope::error(&working_directory, result_kind(command), error.to_string()),
    };

    let EnvelopeLine { line, status } = envelope.into_line();
    print!("{line}");
    io::stdout().flush()?;
    // A failed operation exits 1, as in human mode; the envelope carries the detail.
    Ok(match status {
        Status::Ok => ExitCode::SUCCESS,
        Status::Error => ExitCode::FAILURE,
    })
}

/// Releases the GPU devices when dropped: `main` holds one across `run`, so the release happens
/// both when `run` returns and while a panic unwinds out of it.
pub(super) struct GpuRelease;

impl Drop for GpuRelease {
    fn drop(&mut self) {
        release_gpu();
    }
}

/// Release every GPU device the process acquired, so the wgpu device is not torn down inside
/// `exit()`, racing the driver. [`GpuRelease`] calls it when `run` returns or a panic unwinds out
/// of it, before `main` reports an error or returns its exit code.
#[cfg(any(feature = "gpu", feature = "wedge"))]
fn release_gpu() {
    let released = oniro::release_gpu_devices();
    // An explicit target: the binary crate is named `oniro`, so the default `oniro::cli` would
    // read as the library's.
    tracing::debug!(target: "oniro_cli", released, "gpu devices released");
}

/// A CPU build acquires no GPU device, so it has nothing to release.
#[cfg(not(any(feature = "gpu", feature = "wedge")))]
const fn release_gpu() {}

/// Run the requested operation and build its JSON response from the same library calls.
fn execute(command: &Command, working_directory: &Path) -> Result<Envelope, Box<dyn error::Error>> {
    Ok(match command {
        Command::Run { config, resume } => {
            let config = RunConfig::load(config)?;
            let result = match resume {
                Some(dir) => oniro::run_training_resume(&config, dir)?,
                None => oniro::run_training(&config)?,
            };
            Envelope::run(working_directory, &result)
        }
        Command::Eval {
            run_dir,
            episodes,
            seed,
        } => Envelope::eval(
            working_directory,
            run_dir,
            evaluate(run_dir, *episodes, *seed)?,
        ),
        Command::ExportPolicy {
            run_dir,
            out,
            name,
            held_out_return,
            eval_seeds,
            solve_bar,
            oniro_commit,
            gymnasium_commit,
            report_sha256,
        } => {
            let exported = policy_export::export_policy(
                run_dir,
                out,
                ExportOptions {
                    name: name.clone(),
                    note: None,
                    held_out_return: *held_out_return,
                    eval_seeds: eval_seeds.clone(),
                    solve_bar: *solve_bar,
                    oniro_commit: oniro_commit.clone(),
                    gymnasium_commit: gymnasium_commit.clone(),
                    report_sha256: report_sha256.clone(),
                },
            )?;
            Envelope::policy_export(working_directory, &exported)
        }
        Command::DefaultConfig => {
            Envelope::default_config(working_directory, RunConfig::default().to_toml_string()?)
        }
        Command::Estimate { config } => Envelope::estimate(
            working_directory,
            &oniro::estimate_resources(&RunConfig::load(config)?)?,
        ),
    })
}

/// The envelope names the operation even when it failed, so a consumer always knows what it was
/// waiting on.
#[must_use]
const fn result_kind(command: &Command) -> Kind {
    match command {
        Command::Run { .. } => Kind::Run,
        Command::Eval { .. } => Kind::Eval,
        Command::ExportPolicy { .. } => Kind::PolicyExport,
        Command::DefaultConfig => Kind::DefaultConfig,
        Command::Estimate { .. } => Kind::Estimate,
    }
}
