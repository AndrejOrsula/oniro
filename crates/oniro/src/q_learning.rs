//! Managed, raw Taxi tabular Q-learning.
//!
//! It follows the managed `Algo` lifecycle. Resume restores the table and schedule counters,
//! resets Taxi with the next unique seed, and starts a fresh exploration stream; it does not
//! reproduce the uninterrupted environment or RNG trajectory.

use std::path::Path;

use rand::RngExt;
use rand::rngs::StdRng;
use serde::{Deserialize, Serialize};

use crate::config::Q_LEARNING_MAX_EPISODE_STEPS as MAX_EPISODE_STEPS;
use crate::registry::{Algo, Caps, DISCRETE, EnvKind, Normalizes, TrainOutcome};
use crate::run_metadata::WriteDirectory;
use crate::toolkit::progress;
use crate::{MetricEvent, OniroError, QLearningSection, RunConfig, Tier, validation};
use gymnasium::envs;
use gymnasium::envs::{TaxiConfig, TaxiEnv};
use std::fs;

pub(crate) const STATE_COUNT: usize = 500;
pub(crate) const ACTION_COUNT: usize = 6;
const TABLE_VALUES: usize = STATE_COUNT * ACTION_COUNT;
const TRAINING_DOMAIN_BIT: u64 = 1_u64 << 63;
const EXPLORATION_SEED_XOR: u64 = 0x5458_5154_5241_494e;
const EVAL_SEED_OFFSET: u64 = validation::EVALUATION_SEED_OFFSET;
const TRAINER_STATE_FILE: &str = "q_learning_state.json";
const TRAINER_STATE_VERSION: u32 = 1;
const RECIPE_VERSION: u32 = 1;
const PROGRESS_INTERVAL: u64 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaxiRecipe {
    alpha: f32,
    gamma: f32,
    epsilon_start: f32,
    epsilon_floor: f32,
    epsilon_decay_transitions: u64,
    max_episode_steps: usize,
    seed: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct TaxiTrainerState {
    schema_version: u32,
    recipe_version: u32,
    recipe: TaxiRecipe,
    cumulative_transitions: u64,
    next_reset_index: u64,
}

impl TaxiRecipe {
    fn from_config(config: &RunConfig) -> crate::Result<Self> {
        let section = config.q_learning.clone().unwrap_or_default();
        section.validate()?;
        let recipe = Self {
            alpha: config.train.learning_rate as f32,
            gamma: config.train.gamma,
            epsilon_start: section.epsilon_start,
            epsilon_floor: section.epsilon_floor,
            epsilon_decay_transitions: section.epsilon_decay_transitions,
            max_episode_steps: MAX_EPISODE_STEPS,
            seed: config.run.seed,
        };
        if !recipe.alpha.is_finite() || !recipe.gamma.is_finite() {
            return Err(OniroError::InvalidConfig(
                "q_learning requires a finite alpha and gamma".into(),
            ));
        }
        Ok(recipe)
    }

    #[must_use]
    fn epsilon(self, transition: u64) -> f32 {
        if transition >= self.epsilon_decay_transitions {
            return self.epsilon_floor;
        }
        self.epsilon_start
            + (self.epsilon_floor - self.epsilon_start)
                * (transition as f32 / self.epsilon_decay_transitions as f32)
    }
}

/// Fixed row-major F32 table; its flat layout defines the exported safetensors shape.
#[derive(Clone, Debug, PartialEq)]
struct QTable {
    values: [f32; TABLE_VALUES],
}

impl Default for QTable {
    fn default() -> Self {
        Self {
            values: [0.0; TABLE_VALUES],
        }
    }
}

impl QTable {
    fn row(&self, state: usize) -> crate::Result<&[f32]> {
        if state >= STATE_COUNT {
            return Err(OniroError::Component(format!(
                "Taxi state index out of range: {state}"
            )));
        }
        let start = state * ACTION_COUNT;
        Ok(&self.values[start..start + ACTION_COUNT])
    }

    fn greedy_action(&self, state: usize) -> crate::Result<usize> {
        let row = self.row(state)?;
        let mut best = 0;
        for action in 1..ACTION_COUNT {
            if row[action] > row[best] {
                best = action;
            }
        }
        Ok(best)
    }

    fn update(
        &mut self,
        state: usize,
        action: usize,
        reward: f32,
        next_state: usize,
        terminated: bool,
        recipe: &TaxiRecipe,
    ) -> crate::Result<f32> {
        if action >= ACTION_COUNT {
            return Err(OniroError::Component(format!(
                "Taxi action out of range: {action}"
            )));
        }
        let bootstrap = if terminated {
            0.0
        } else {
            self.row(next_state)?
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
        };
        let target = reward + recipe.gamma * bootstrap;
        let index = state
            .checked_mul(ACTION_COUNT)
            .and_then(|start| start.checked_add(action))
            .filter(|_| state < STATE_COUNT)
            .ok_or_else(|| OniroError::Component("Taxi table index overflow".into()))?;
        let delta = target - self.values[index];
        self.values[index] += recipe.alpha * delta;
        if !self.values[index].is_finite() {
            return Err(OniroError::Component(
                "Taxi Q update produced a non-finite table value".into(),
            ));
        }
        Ok(delta)
    }
}

pub(crate) struct QLearningAlgo;

impl Algo for QLearningAlgo {
    fn name(&self) -> &'static str {
        "q_learning"
    }

    fn caps(&self) -> Caps {
        Caps {
            supports: &[(DISCRETE, Tier::Cpu)],
            pixel_supports: &[],
            normalizes: Normalizes::No("tabular Q-learning requires raw Taxi state"),
            measures: &[],
        }
    }

    fn config_schema(&self) -> Vec<(&'static str, serde_json::Value)> {
        vec![("q_learning", QLearningSection::json_schema())]
    }

    fn config_section_for(&self, _kind: EnvKind) -> Option<&'static str> {
        Some("q_learning")
    }

    fn allowed_environments(&self) -> Option<&'static [&'static str]> {
        Some(&["taxi"])
    }

    fn requires_single_env(&self) -> bool {
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "runs taxi q learning collection updates and checkpointing"
    )]
    fn train(
        &self,
        config: &RunConfig,
        write_directory: &WriteDirectory,
        resume: Option<&Path>,
    ) -> crate::Result<TrainOutcome> {
        use gymnasium::Env as _;
        use rand::SeedableRng;

        validate_context(config)?;
        let recipe = TaxiRecipe::from_config(config)?;
        let mut table = QTable::default();
        let (mut cumulative, mut next_reset_index) = match resume {
            Some(snapshot) => {
                let checkpoint_dir = snapshot.join("checkpoints");
                let state = read_trainer_state(&checkpoint_dir.join(TRAINER_STATE_FILE))?;
                validate_resume_state(&state, recipe)?;
                table.values =
                    decode_taxi_q_table(&fs::read(checkpoint_dir.join("policy.safetensors"))?)?;
                (state.cumulative_transitions, state.next_reset_index)
            }
            None => (0, 0),
        };
        let target_transitions = cumulative
            .checked_add(config.run.steps)
            .ok_or_else(|| OniroError::InvalidConfig("Taxi transition count overflow".into()))?;
        validate_training_seed_span(config.run.seed, next_reset_index, config.run.steps)?;

        // Resume restores the table and counters, then restarts exploration from the run seed.
        let mut rng = StdRng::seed_from_u64(exploration_seed(config.run.seed));
        let mut env = new_taxi_env(training_seed(config.run.seed, next_reset_index)?)?;
        let mut state = taxi_state(&reset_taxi(&mut env)?)?;
        next_reset_index = next_reset_index
            .checked_add(1)
            .ok_or_else(|| OniroError::InvalidConfig("Taxi reset index overflow".into()))?;

        let mut episode_steps = 0usize;
        let mut episode_return = 0.0f32;
        let mut events = Vec::new();
        let mut td_error = 0.0f64;
        let mut td_count = 0u64;
        let mut last_episode_return = 0.0f64;

        while cumulative < target_transitions {
            let epsilon = recipe.epsilon(cumulative);
            let action = if rng.random::<f32>() < epsilon {
                rng.random_range(0..ACTION_COUNT)
            } else {
                table.greedy_action(state)?
            };
            let step = env
                .step(TaxiEnv::action(action).map_err(|error| {
                    OniroError::Component(format!("Taxi action construction failed: {error}"))
                })?)
                .map_err(|error| {
                    OniroError::Component(format!("Taxi environment step failed: {error}"))
                })?;
            if step.truncated {
                return Err(OniroError::Component(
                    "native Taxi unexpectedly reported truncation".into(),
                ));
            }
            let next_observation = step.observation.as_slice().ok_or_else(|| {
                OniroError::Component("Taxi observation is not contiguous".into())
            })?;
            let next_state = taxi_state(next_observation)?;
            episode_steps += 1;
            let collector_cutoff = episode_steps >= MAX_EPISODE_STEPS;
            let delta = table.update(
                state,
                action,
                step.reward,
                next_state,
                step.terminated,
                &recipe,
            )?;
            td_error += f64::from(delta * delta);
            td_count += 1;
            episode_return += step.reward;
            cumulative += 1;

            let boundary = step.terminated || collector_cutoff;
            if boundary {
                last_episode_return = f64::from(episode_return);
                events.push(
                    MetricEvent::new(cumulative, "q_learning", "q_learning.episode")
                        .with_value("return", f64::from(episode_return))
                        .with_value("length", episode_steps as f64)
                        .with_value("terminated", if step.terminated { 1.0 } else { 0.0 }),
                );
                episode_steps = 0;
                episode_return = 0.0;
            }
            if boundary && cumulative < target_transitions {
                env = new_taxi_env(training_seed(config.run.seed, next_reset_index)?)?;
                state = taxi_state(&reset_taxi(&mut env)?)?;
                next_reset_index = next_reset_index
                    .checked_add(1)
                    .ok_or_else(|| OniroError::InvalidConfig("Taxi reset index overflow".into()))?;
            } else {
                state = next_state;
            }

            if cumulative % PROGRESS_INTERVAL == 0 || cumulative == target_transitions {
                let mean_squared_td = if td_count == 0 {
                    0.0
                } else {
                    (td_error / td_count as f64) as f32
                };
                progress::iteration_tick(cumulative, mean_squared_td, None)?;
                td_error = 0.0;
                td_count = 0;
            }
        }

        let state = TaxiTrainerState {
            schema_version: TRAINER_STATE_VERSION,
            recipe_version: RECIPE_VERSION,
            recipe,
            cumulative_transitions: cumulative,
            next_reset_index,
        };
        progress::checkpoint_after_events(&events, || {
            save_checkpoint(write_directory, &table, &state)
        })?;
        Ok(TrainOutcome {
            events,
            checkpoints: vec!["policy.safetensors".into(), TRAINER_STATE_FILE.into()],
            final_metric: last_episode_return,
        })
    }

    fn eval(
        &self,
        config: &RunConfig,
        ckpt_dir: &Path,
        episodes: usize,
        _measurement_events: Option<&mut Vec<MetricEvent>>,
    ) -> crate::Result<Vec<f32>> {
        use gymnasium::Env as _;

        validate_context(config)?;
        validation::validate_episode_count(episodes)?;
        let table = decode_taxi_q_table(&fs::read(ckpt_dir.join("policy.safetensors"))?)?;
        let table_view = QTable { values: table };
        let mut returns = Vec::with_capacity(episodes);
        for episode in 0..episodes {
            let index = u64::try_from(episode)
                .map_err(|_| OniroError::InvalidConfig("Taxi eval episode overflow".into()))?;
            let seed = config
                .run
                .seed
                .checked_add(EVAL_SEED_OFFSET)
                .and_then(|seed| seed.checked_add(index))
                .ok_or_else(|| OniroError::InvalidConfig("Taxi eval seed overflow".into()))?;
            let mut env = new_taxi_env(seed)?;
            let mut state = taxi_state(&reset_taxi(&mut env)?)?;
            let mut total = 0.0f32;
            for _ in 0..MAX_EPISODE_STEPS {
                let action = table_view.greedy_action(state)?;
                let step = env
                    .step(TaxiEnv::action(action).map_err(|error| {
                        OniroError::Component(format!("Taxi action construction failed: {error}"))
                    })?)
                    .map_err(|error| {
                        OniroError::Component(format!("Taxi evaluation step failed: {error}"))
                    })?;
                if step.truncated {
                    return Err(OniroError::Component(
                        "native Taxi unexpectedly reported truncation during evaluation".into(),
                    ));
                }
                total += step.reward;
                if step.terminated {
                    break;
                }
                state = taxi_state(step.observation.as_slice().ok_or_else(|| {
                    OniroError::Component("Taxi observation is not contiguous".into())
                })?)?;
            }
            returns.push(total);
        }
        Ok(returns)
    }
}

fn validate_context(config: &RunConfig) -> crate::Result<()> {
    if config.train.env != "taxi"
        || config.train.pixel.is_some()
        || config.train.normalize_obs
        || config.train.normalize_reward
        || config.smoothing.measure
        || config.run.num_envs != 1
        || config.run.tier == Tier::Gpu
    {
        return Err(OniroError::InvalidConfig(
            "q_learning supports raw Taxi vector observations on one CPU lane only".into(),
        ));
    }
    Ok(())
}

fn training_seed(run_seed: u64, reset_index: u64) -> crate::Result<u64> {
    let low = run_seed
        .checked_add(reset_index)
        .filter(|value| *value < TRAINING_DOMAIN_BIT)
        .ok_or_else(|| OniroError::InvalidConfig("Taxi training reset seed overflow".into()))?;
    Ok(TRAINING_DOMAIN_BIT | low)
}

fn validate_training_seed_span(
    run_seed: u64,
    first_reset_index: u64,
    transitions: u64,
) -> crate::Result<()> {
    let last_offset = transitions.checked_sub(1).ok_or_else(|| {
        OniroError::InvalidConfig("Taxi transition count must be positive".into())
    })?;
    run_seed
        .checked_add(first_reset_index)
        .and_then(|seed| seed.checked_add(last_offset))
        .filter(|seed| *seed < TRAINING_DOMAIN_BIT)
        .ok_or_else(|| {
            OniroError::InvalidConfig(
                "Taxi training reset seed span reaches the high-bit boundary".into(),
            )
        })?;
    Ok(())
}

#[must_use]
const fn exploration_seed(run_seed: u64) -> u64 {
    run_seed ^ EXPLORATION_SEED_XOR
}

fn new_taxi_env(seed: u64) -> crate::Result<TaxiEnv> {
    use gymnasium::Env as _;

    TaxiEnv::new(TaxiConfig::default().with_seed(seed)).map_err(|error| {
        OniroError::Component(format!("Taxi environment construction failed: {error}"))
    })
}

fn reset_taxi(env: &mut TaxiEnv) -> crate::Result<Vec<f32>> {
    use gymnasium::Env as _;
    let reset = env.reset().map_err(|error| {
        OniroError::Component(format!("Taxi environment reset failed: {error}"))
    })?;
    let observation = reset
        .observation
        .as_slice()
        .ok_or_else(|| OniroError::Component("Taxi observation is not contiguous".into()))?
        .to_vec();
    Ok(observation)
}

fn taxi_state(observation: &[f32]) -> crate::Result<usize> {
    envs::taxi_state_index(observation)
        .map_err(|error| OniroError::Component(format!("invalid Taxi observation: {error}")))
}

fn validate_resume_state(state: &TaxiTrainerState, recipe: TaxiRecipe) -> crate::Result<()> {
    if state.schema_version != TRAINER_STATE_VERSION || state.recipe_version != RECIPE_VERSION {
        return Err(OniroError::InvalidConfig(
            "unsupported q_learning trainer checkpoint version".into(),
        ));
    }
    if state.recipe != recipe {
        return Err(OniroError::InvalidConfig(
            "q_learning resume recipe does not match the checkpoint".into(),
        ));
    }
    if state.next_reset_index == 0
        || state.next_reset_index > state.cumulative_transitions.saturating_add(1)
    {
        return Err(OniroError::InvalidConfig(
            "q_learning checkpoint reset index is inconsistent with its transitions".into(),
        ));
    }
    training_seed(recipe.seed, state.next_reset_index)?;
    Ok(())
}

/// The version field alone. [`read_trainer_state`] reads it before the full layout, so a state file
/// written under another schema is refused by version instead of by its first unknown field.
#[derive(Deserialize)]
struct TrainerStateVersion {
    schema_version: u32,
}

fn read_trainer_state(path: &Path) -> crate::Result<TaxiTrainerState> {
    let bytes = fs::read(path)?;
    let malformed = |error: serde_json::Error| {
        OniroError::Component(format!("q_learning trainer state is malformed: {error}"))
    };
    let version: TrainerStateVersion = serde_json::from_slice(&bytes).map_err(malformed)?;
    if version.schema_version != TRAINER_STATE_VERSION {
        return Err(OniroError::InvalidConfig(
            "unsupported q_learning trainer checkpoint version".into(),
        ));
    }
    let state: TaxiTrainerState = serde_json::from_slice(&bytes).map_err(malformed)?;
    Ok(state)
}

fn save_checkpoint(
    directory: &WriteDirectory,
    table: &QTable,
    state: &TaxiTrainerState,
) -> crate::Result<()> {
    let policy = encode_taxi_q_table(&table.values)?;
    directory
        .file("policy.safetensors")?
        .atomic_write(&policy, "q_learning checkpoint")?;
    let state = serde_json::to_vec(state)?;
    directory
        .file(TRAINER_STATE_FILE)?
        .atomic_write(&state, "q_learning checkpoint")
}

fn encode_taxi_q_table(values: &[f32; TABLE_VALUES]) -> crate::Result<Vec<u8>> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OniroError::Component(
            "q_learning checkpoint table contains a non-finite value".into(),
        ));
    }
    let mut header =
        br#"{"q_table":{"dtype":"F32","shape":[500,6],"data_offsets":[0,12000]}}"#.to_vec();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let header_len = u64::try_from(header.len())
        .map_err(|_| OniroError::Component("q_learning safetensors header too large".into()))?;
    let mut bytes = Vec::with_capacity(8 + header.len() + TABLE_VALUES * 4);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(&header);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// Decode the fixed managed Taxi tensor. The exporter calls this only on bytes obtained from the
/// verified managed checkpoint snapshot; strict shape and finite checks are shared here.
pub(crate) fn decode_taxi_q_table(bytes: &[u8]) -> crate::Result<[f32; TABLE_VALUES]> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct TensorHeader {
        dtype: String,
        shape: Vec<usize>,
        data_offsets: [usize; 2],
    }

    let header_len = usize::try_from(u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or_else(|| OniroError::Component("truncated Taxi safetensors file".into()))?
            .try_into()
            .expect("eight bytes"),
    ))
    .map_err(|_| OniroError::Component("Taxi safetensors header is too large".into()))?;
    if header_len > 64 * 1024 {
        return Err(OniroError::Component(
            "Taxi safetensors header exceeds the size limit".into(),
        ));
    }
    let data_start = 8usize
        .checked_add(header_len)
        .ok_or_else(|| OniroError::Component("Taxi safetensors header overflow".into()))?;
    let header_bytes = bytes
        .get(8..data_start)
        .ok_or_else(|| OniroError::Component("truncated Taxi safetensors header".into()))?;
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header_bytes)
        .map_err(|error| {
        OniroError::Component(format!("invalid Taxi safetensors header: {error}"))
    })?;
    let tensor: TensorHeader = serde_json::from_value(
        header
            .get("q_table")
            .cloned()
            .ok_or_else(|| OniroError::Component("Taxi safetensors lacks q_table".into()))?,
    )
    .map_err(|error| OniroError::Component(format!("invalid Taxi q_table header: {error}")))?;
    if header.len() != 1
        || tensor.dtype != "F32"
        || tensor.shape != [STATE_COUNT, ACTION_COUNT]
        || tensor.data_offsets != [0, TABLE_VALUES * 4]
    {
        return Err(OniroError::Component(
            "Taxi q_table must be the sole F32[500,6] tensor".into(),
        ));
    }
    let payload_end = data_start
        .checked_add(TABLE_VALUES * 4)
        .ok_or_else(|| OniroError::Component("Taxi safetensors payload overflow".into()))?;
    let payload = bytes
        .get(data_start..payload_end)
        .filter(|_| payload_end == bytes.len())
        .ok_or_else(|| OniroError::Component("Taxi safetensors payload has wrong length".into()))?;
    let mut values = [0.0; TABLE_VALUES];
    for (index, chunk) in payload.chunks_exact(4).enumerate() {
        values[index] = f32::from_le_bytes(chunk.try_into().expect("four-byte chunk"));
        if !values[index].is_finite() {
            return Err(OniroError::Component(
                "Taxi q_table contains a non-finite value".into(),
            ));
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_500_public_taxi_states_have_unique_rows() {
        for row in 0..5 {
            for col in 0..5 {
                for passenger in 0..5 {
                    for destination in 0..4 {
                        let observation =
                            [row as f32, col as f32, passenger as f32, destination as f32];
                        let expected = ((row * 5 + col) * 5 + passenger) * 4 + destination;
                        assert_eq!(
                            taxi_state(&observation).expect("taxi_state succeeds"),
                            expected
                        );
                    }
                }
            }
        }
        for invalid in [
            &[][..],
            &[0.0, 0.0, 0.0][..],
            &[f32::NAN, 0.0, 0.0, 0.0][..],
            &[0.5, 0.0, 0.0, 0.0][..],
            &[5.0, 0.0, 0.0, 0.0][..],
            &[0.0, 0.0, 0.0, 4.0][..],
        ] {
            assert!(taxi_state(invalid).is_err(), "accepted {invalid:?}");
        }
    }

    #[test]
    fn terminal_target_zero_bootstraps_and_cutoff_uses_final_state() {
        let mut table = QTable::default();
        table.values[6..12].copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let recipe = TaxiRecipe {
            alpha: 0.1,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_floor: 0.05,
            epsilon_decay_transitions: 1_600_000,
            max_episode_steps: MAX_EPISODE_STEPS,
            seed: 0,
        };
        table
            .update(0, 0, 20.0, 1, true, &recipe)
            .expect("update succeeds");
        assert_eq!(table.values[0], 2.0);
        table
            .update(0, 1, -1.0, 1, false, &recipe)
            .expect("update succeeds");
        assert!((table.values[1] - 0.494).abs() < 1e-6);
    }

    #[test]
    fn greedy_ties_seed_domains_and_schedule_are_pinned() {
        let table = QTable::default();
        assert_eq!(table.greedy_action(0).expect("greedy_action succeeds"), 0);
        let run_seed: u64 = 2_026_101_503;
        let seed = training_seed(run_seed, 4).expect("training_seed succeeds");
        assert_eq!(seed, (1_u64 << 63) | (run_seed + 4));
        training_seed(TRAINING_DOMAIN_BIT, 0).expect_err("training_seed is refused");
        assert_eq!(exploration_seed(run_seed), run_seed ^ EXPLORATION_SEED_XOR);
        let recipe = TaxiRecipe {
            alpha: 0.1,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_floor: 0.05,
            epsilon_decay_transitions: 1_600_000,
            max_episode_steps: MAX_EPISODE_STEPS,
            seed: 7,
        };
        assert_eq!(recipe.epsilon(0), 1.0);
        assert!((recipe.epsilon(800_000) - 0.525).abs() < 1e-6);
        assert_eq!(recipe.epsilon(1_600_000), 0.05);
    }

    #[test]
    fn training_seed_span_rejects_late_overflow_before_collection() {
        validate_training_seed_span(TRAINING_DOMAIN_BIT - 201, 0, 201)
            .expect("validate_training_seed_span succeeds");
        assert!(validate_training_seed_span(TRAINING_DOMAIN_BIT - 201, 0, 202).is_err());
        validate_training_seed_span(TRAINING_DOMAIN_BIT - 1, 0, 1)
            .expect("validate_training_seed_span succeeds");
        assert!(validate_training_seed_span(TRAINING_DOMAIN_BIT - 1, 0, 201).is_err());
        assert!(validate_training_seed_span(0, 0, 0).is_err());
    }

    #[test]
    fn resume_state_rejects_an_inconsistent_reset_counter() {
        let recipe = TaxiRecipe {
            alpha: 0.1,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_floor: 0.05,
            epsilon_decay_transitions: 1_600_000,
            max_episode_steps: MAX_EPISODE_STEPS,
            seed: 7,
        };
        let state = TaxiTrainerState {
            schema_version: TRAINER_STATE_VERSION,
            recipe_version: RECIPE_VERSION,
            recipe,
            cumulative_transitions: 10,
            next_reset_index: 11,
        };
        validate_resume_state(&state, recipe).expect("validate_resume_state succeeds");

        let mut bad_reset = state;
        bad_reset.next_reset_index = 12;
        assert!(validate_resume_state(&bad_reset, recipe).is_err());
    }

    #[test]
    fn trainer_state_reader_checks_the_version_before_the_layout() {
        let dir = tempfile::tempdir().expect("tempdir succeeds");
        let path = dir.path().join(TRAINER_STATE_FILE);
        let recipe = TaxiRecipe {
            alpha: 0.1,
            gamma: 0.99,
            epsilon_start: 1.0,
            epsilon_floor: 0.05,
            epsilon_decay_transitions: 1_600_000,
            max_episode_steps: MAX_EPISODE_STEPS,
            seed: 7,
        };
        let state = TaxiTrainerState {
            schema_version: TRAINER_STATE_VERSION,
            recipe_version: RECIPE_VERSION,
            recipe,
            cumulative_transitions: 10,
            next_reset_index: 11,
        };
        fs::write(&path, serde_json::to_vec(&state).expect("to_vec succeeds"))
            .expect("write succeeds");
        assert_eq!(
            read_trainer_state(&path).expect("read_trainer_state succeeds"),
            state
        );

        // Another schema version with a field this layout does not know: refused by version.
        let mut future = serde_json::to_value(&state).expect("to_value succeeds");
        future["schema_version"] = (TRAINER_STATE_VERSION + 1).into();
        future["added_field"] = true.into();
        fs::write(&path, serde_json::to_vec(&future).expect("to_vec succeeds"))
            .expect("write succeeds");
        let error = read_trainer_state(&path).expect_err("read_trainer_state is refused");
        assert!(
            matches!(&error, OniroError::InvalidConfig(message)
                if message == "unsupported q_learning trainer checkpoint version"),
            "a different schema version must be refused by version: {error:?}"
        );

        // The current version with an unknown field is still malformed.
        future["schema_version"] = TRAINER_STATE_VERSION.into();
        fs::write(&path, serde_json::to_vec(&future).expect("to_vec succeeds"))
            .expect("write succeeds");
        let error = read_trainer_state(&path).expect_err("read_trainer_state is refused");
        assert!(
            matches!(&error, OniroError::Component(message) if message.contains("malformed")),
            "an unknown field at the current version is malformed: {error:?}"
        );
    }

    #[test]
    fn safetensors_round_trip_and_rejects_bad_shape_and_nonfinite_values() {
        let mut values = [0.0; TABLE_VALUES];
        values[0] = -2.5;
        values[TABLE_VALUES - 1] = 7.25;
        assert_eq!(
            decode_taxi_q_table(
                &encode_taxi_q_table(&values).expect("encode_taxi_q_table succeeds")
            )
            .expect("decode_taxi_q_table succeeds"),
            values
        );

        let mut nonfinite = values;
        nonfinite[14] = f32::NAN;
        encode_taxi_q_table(&nonfinite).expect_err("encode_taxi_q_table is refused");
        let mut malformed = encode_taxi_q_table(&values).expect("encode_taxi_q_table succeeds");
        let header_len =
            u64::from_le_bytes(malformed[..8].try_into().expect("the conversion fits")) as usize;
        let header = serde_json::json!({
            "q_table": {"dtype":"F32", "shape":[499,6], "data_offsets":[0,12000]}
        });
        let mut encoded = serde_json::to_vec(&header).expect("to_vec succeeds");
        while !encoded.len().is_multiple_of(8) {
            encoded.push(b' ');
        }
        malformed.splice(
            0..8 + header_len,
            [&(encoded.len() as u64).to_le_bytes()[..], &encoded].concat(),
        );
        decode_taxi_q_table(&malformed).expect_err("decode_taxi_q_table is refused");
    }

    #[test]
    fn the_recipe_refuses_the_schedule_exactly_as_its_section_does() {
        let mut config = RunConfig::default();
        config.train.learning_rate = 0.1;
        for broken in [
            QLearningSection {
                epsilon_start: f32::NAN,
                ..QLearningSection::default()
            },
            QLearningSection {
                epsilon_start: 0.25,
                epsilon_floor: 0.5,
                ..QLearningSection::default()
            },
            QLearningSection {
                epsilon_decay_transitions: 0,
                ..QLearningSection::default()
            },
        ] {
            config.q_learning = Some(broken.clone());
            let expected = broken
                .validate()
                .expect_err("validate is refused")
                .to_string();
            let error = TaxiRecipe::from_config(&config)
                .expect_err("TaxiRecipe::from_config is refused")
                .to_string();
            assert_eq!(error, expected);
        }
        config.q_learning = None;
        TaxiRecipe::from_config(&config).expect("the default schedule is valid");
    }
}
