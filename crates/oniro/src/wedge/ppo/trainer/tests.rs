use super::super::super::exec::{ExecMode, IterationHooks, ResidentDiscreteExt};
use super::super::discrete;
use crate::ppo::PpoConfig;
use crate::run_metadata::WriteDirectory;
use crate::space::ActorCritic;
use crate::toolkit::backend;
use crate::toolkit::smoothness::ActionMeasurements;
use crate::wedge;
use burn::module::{ModuleVisitor, Param, ParamId};
use burn::optim::{AdamConfig, OptimizerRecord};
use burn::store::burn_pack::{Reader, Scalar};
use burn::tensor::{Tensor, TensorData};
use cubecl::future;
use cubecl::wgpu::WgpuDevice;
use gymnasium::CubeClWgpuBuffer;
use gymnasium::envs::{DeviceStep, ResidentDiscreteEnv, WgpuResidentCartPole};
use std::f64::consts;
use std::fs;
use std::path::Path;

#[test]
fn an_entered_resident_ppo_body_discards_owner_on_config_validation_error() {
    let config = PpoConfig {
        minibatches: 0,
        ..Default::default()
    };
    let mut owner =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    owner
        .as_mut()
        .expect("the value is present")
        .record(0, &[1.0], true)
        .expect("record succeeds");

    let err = pollster::block_on(discrete::ppo_resident_body::<WgpuResidentCartPole>(
        &config,
        4,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut owner,
    ))
    .expect_err("invalid PPO configuration must fail before any device work");

    assert!(
        matches!(&err, crate::OniroError::InvalidConfig(message) if message.contains("minibatches")),
        "expected typed minibatches validation error, got {err:?}"
    );
    assert!(owner.is_none(), "entered-body error must discard its owner");
}

#[test]
fn an_unpolled_resident_ppo_body_leaves_the_measurement_owner_in_its_slot() {
    let config = PpoConfig::default();
    let mut owner =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    owner
        .as_mut()
        .expect("the value is present")
        .record(0, &[1.0], true)
        .expect("record succeeds");

    let future = discrete::ppo_resident_body::<WgpuResidentCartPole>(
        &config,
        4,
        None,
        None,
        ExecMode::Native,
        IterationHooks::native(),
        &mut owner,
    );
    drop(future);

    let retained = owner
        .take()
        .expect("dropping an unpolled body must preserve its owner");
    let event = retained.finish(0).expect("finish succeeds");
    assert_eq!(
        event.values()["windows"],
        1.0,
        "retained owner reports one window"
    );
    assert_eq!(
        event.values()["decisions"],
        1.0,
        "retained owner reports one decision"
    );
}

use gymnasium::GymnasiumError;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
struct ObservedPpoStep {
    actions: Vec<u32>,
    firsts: Vec<u32>,
    terminated: Vec<u32>,
}

struct ObservedPpoCartPole {
    inner: WgpuResidentCartPole,
    steps: Arc<Mutex<Vec<ObservedPpoStep>>>,
}

thread_local! {
    static PPO_OBSERVED_STEPS: RefCell<Option<Arc<Mutex<Vec<ObservedPpoStep>>>>> =
        const { RefCell::new(None) };
}

struct PpoObservedScope;

impl Drop for PpoObservedScope {
    fn drop(&mut self) {
        PPO_OBSERVED_STEPS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ObservedPpoCartPole {
    #[must_use]
    fn read_u32(lease: CubeClWgpuBuffer) -> Vec<u32> {
        use cubecl::CubeElement;
        let client = wedge::wgpu_client(lease.device());
        u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
    }

    fn capture(&self, actions: Vec<u32>, step: &DeviceStep) {
        let firsts = Self::read_u32(step.first_buffer().expect("resident first buffer"));
        let terminated = Self::read_u32(
            step.terminated_buffer()
                .expect("resident termination buffer"),
        );
        self.steps
            .lock()
            .expect("PPO captured-step mutex")
            .push(ObservedPpoStep {
                actions,
                firsts,
                terminated,
            });
    }
}

impl ResidentDiscreteEnv for ObservedPpoCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        Ok(Self {
            inner: <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(
                num_envs, seed, device,
            )?,
            steps: PPO_OBSERVED_STEPS.with(|slot| {
                slot.borrow_mut()
                    .take()
                    .expect("test installs actual CartPole step capture")
            }),
        })
    }

    fn num_envs(&self) -> usize {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::num_envs(&self.inner)
    }

    fn device(&self) -> &WgpuDevice {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::device(&self.inner)
    }

    fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::try_reset_device(&mut self.inner)
    }

    fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::obs_packed_buffer(&self.inner)
    }

    fn step_device(&mut self, action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
        let actions = Self::read_u32(action.clone());
        let step =
            <WgpuResidentCartPole as ResidentDiscreteEnv>::step_device(&mut self.inner, action)?;
        self.capture(actions, &step);
        Ok(step)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        let actions = Self::read_u32(action.clone());
        let step = <WgpuResidentCartPole as ResidentDiscreteEnv>::step_device_async(
            &mut self.inner,
            action,
        )
        .await?;
        self.capture(actions, &step);
        Ok(step)
    }
}

impl ResidentDiscreteExt for ObservedPpoCartPole {}

/// Every PPO rollout step goes through `step_device_unchecked`, so the
/// checked doors (and their per-step validation readback) panic here.
struct UncheckedOnlyPpoCartPole {
    inner: WgpuResidentCartPole,
    unchecked: Arc<AtomicUsize>,
}

thread_local! {
    static PPO_UNCHECKED_STEPS: RefCell<Option<Arc<AtomicUsize>>> = const {
        RefCell::new(None)
    };
}

struct PpoUncheckedStepScope;

impl Drop for PpoUncheckedStepScope {
    fn drop(&mut self) {
        PPO_UNCHECKED_STEPS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ResidentDiscreteEnv for UncheckedOnlyPpoCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        let unchecked = PPO_UNCHECKED_STEPS.with(|slot| {
            slot.borrow_mut()
                .take()
                .expect("test installs the PPO unchecked-step counter")
        });
        Ok(Self {
            inner: <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(
                num_envs, seed, device,
            )?,
            unchecked,
        })
    }

    fn num_envs(&self) -> usize {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::num_envs(&self.inner)
    }

    fn device(&self) -> &WgpuDevice {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::device(&self.inner)
    }

    fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::try_reset_device(&mut self.inner)
    }

    fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::obs_packed_buffer(&self.inner)
    }

    fn step_device(&mut self, _action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
        panic!("PPO collection took the checked step door")
    }

    async fn step_device_async(
        &mut self,
        _action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        panic!("PPO collection took the checked async step door")
    }
}

impl ResidentDiscreteExt for UncheckedOnlyPpoCartPole {
    unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        self.unchecked.fetch_add(1, Ordering::SeqCst);
        // SAFETY: forwarded to this method's caller contract.
        unsafe {
            <WgpuResidentCartPole as ResidentDiscreteExt>::step_device_unchecked(
                &mut self.inner,
                action,
            )
        }
    }
}

struct FailingStepPpoCartPole {
    inner: WgpuResidentCartPole,
    calls: Arc<AtomicUsize>,
    completed: Arc<AtomicUsize>,
}

thread_local! {
    static PPO_STEP_FAILURE_MARKERS: RefCell<
        Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)>
    > = const { RefCell::new(None) };
}

struct PpoStepFailureScope;

impl Drop for PpoStepFailureScope {
    fn drop(&mut self) {
        PPO_STEP_FAILURE_MARKERS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ResidentDiscreteEnv for FailingStepPpoCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        let (calls, completed) = PPO_STEP_FAILURE_MARKERS.with(|slot| {
            slot.borrow_mut()
                .take()
                .expect("test installs PPO typed-step failure markers")
        });
        Ok(Self {
            inner: <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(
                num_envs, seed, device,
            )?,
            calls,
            completed,
        })
    }

    fn num_envs(&self) -> usize {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::num_envs(&self.inner)
    }

    fn device(&self) -> &WgpuDevice {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::device(&self.inner)
    }

    fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::try_reset_device(&mut self.inner)
    }

    fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::obs_packed_buffer(&self.inner)
    }

    fn step_device(&mut self, action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        if call == 2 {
            return Err(GymnasiumError::ValueError(
                "PPO typed resident step failure sentinel".to_owned(),
            ));
        }
        let step =
            <WgpuResidentCartPole as ResidentDiscreteEnv>::step_device(&mut self.inner, action)?;
        self.completed.fetch_add(1, Ordering::SeqCst);
        Ok(step)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        self.step_device(action)
    }
}

impl ResidentDiscreteExt for FailingStepPpoCartPole {}

struct PpoSnapshotFailureState {
    reads: AtomicUsize,
    completed_steps: AtomicUsize,
    fail_on_read: usize,
}

struct PpoSnapshotFailCartPole {
    inner: WgpuResidentCartPole,
    state: Arc<PpoSnapshotFailureState>,
}

thread_local! {
    static PPO_SNAPSHOT_FAILURE_STATE: RefCell<Option<Arc<PpoSnapshotFailureState>>> = const {
        RefCell::new(None)
    };
}

struct PpoSnapshotFailureScope;

impl Drop for PpoSnapshotFailureScope {
    fn drop(&mut self) {
        PPO_SNAPSHOT_FAILURE_STATE.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ResidentDiscreteEnv for PpoSnapshotFailCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        let state = PPO_SNAPSHOT_FAILURE_STATE.with(|slot| {
            slot.borrow_mut()
                .take()
                .expect("test installs PPO snapshot failure state")
        });
        Ok(Self {
            inner: <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(
                num_envs, seed, device,
            )?,
            state,
        })
    }

    fn num_envs(&self) -> usize {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::num_envs(&self.inner)
    }

    fn device(&self) -> &WgpuDevice {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::device(&self.inner)
    }

    fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
        <WgpuResidentCartPole as ResidentDiscreteEnv>::try_reset_device(&mut self.inner)
    }

    fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
        let read = self.state.reads.fetch_add(1, Ordering::SeqCst) + 1;
        if read >= self.state.fail_on_read {
            return Err(GymnasiumError::ValueError(
                "PPO snapshot observation failure sentinel".to_owned(),
            ));
        }
        <WgpuResidentCartPole as ResidentDiscreteEnv>::obs_packed_buffer(&self.inner)
    }

    fn step_device(&mut self, action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
        let step =
            <WgpuResidentCartPole as ResidentDiscreteEnv>::step_device(&mut self.inner, action)?;
        self.state.completed_steps.fetch_add(1, Ordering::SeqCst);
        Ok(step)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClWgpuBuffer,
    ) -> Result<DeviceStep, GymnasiumError> {
        let step = <WgpuResidentCartPole as ResidentDiscreteEnv>::step_device_async(
            &mut self.inner,
            action,
        )
        .await?;
        self.state.completed_steps.fetch_add(1, Ordering::SeqCst);
        Ok(step)
    }
}

impl ResidentDiscreteExt for PpoSnapshotFailCartPole {}

type PpoObservedRun = (Vec<f32>, Vec<String>, Arc<Mutex<Vec<ObservedPpoStep>>>);

fn train_observed_ppo_cartpole(
    config: &PpoConfig,
    run_root: &Path,
    resume: Option<&Path>,
    owner: &mut Option<ActionMeasurements>,
) -> crate::Result<PpoObservedRun> {
    train_observed_ppo_cartpole_with_hooks(
        config,
        run_root,
        resume,
        owner,
        IterationHooks::native(),
    )
}

fn train_observed_ppo_cartpole_with_hooks(
    config: &PpoConfig,
    run_root: &Path,
    resume: Option<&Path>,
    owner: &mut Option<ActionMeasurements>,
    hooks: IterationHooks<'_, '_>,
) -> crate::Result<PpoObservedRun> {
    let checkpoint_path = run_root.join("checkpoints");
    fs::create_dir_all(&checkpoint_path)?;
    let checkpoint_dir =
        WriteDirectory::open(&checkpoint_path, "observed resident PPO checkpoint")?;
    let steps = Arc::new(Mutex::new(Vec::new()));
    PPO_OBSERVED_STEPS.with(|slot| {
        assert!(
            slot.borrow_mut().replace(steps.clone()).is_none(),
            "observed PPO step capture slot must be empty before installation"
        );
    });
    let _scope = PpoObservedScope;
    let result = future::block_on(discrete::ppo_resident_body::<ObservedPpoCartPole>(
        config,
        4,
        Some(&checkpoint_dir),
        resume,
        ExecMode::Native,
        hooks,
        owner,
    ))?;
    Ok((result.curve, result.checkpoints, steps))
}

#[derive(Default)]
struct PpoOracleTotals {
    windows: usize,
    decisions: usize,
    spectral_decisions: usize,
    first_differences: usize,
    third_differences: usize,
    spectral_sum: f64,
    first_sum: f64,
    third_sum: f64,
}

fn oracle_window(window: &mut Vec<u32>, totals: &mut PpoOracleTotals) {
    if window.is_empty() {
        return;
    }
    let n = window.len();
    totals.windows += 1;
    totals.decisions += n;
    if n >= 2 {
        totals.spectral_decisions += n;
        totals.first_differences += n - 1;
        totals.first_sum += (1..n)
            .map(|i| f64::from(window[i].abs_diff(window[i - 1])))
            .sum::<f64>();
        let bins = n / 2 + 1;
        let sm = (1..bins)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (t, &action) in window.iter().enumerate() {
                    let angle = consts::TAU * (k * t) as f64 / n as f64;
                    let centered = f64::from(action) - f64::from(window[0]);
                    re += centered * angle.cos();
                    im -= centered * angle.sin();
                }
                let factor = if n.is_multiple_of(2) && k == n / 2 {
                    1.0
                } else {
                    2.0
                };
                let amplitude = factor * re.hypot(im) / n as f64;
                amplitude * (2.0 * k as f64 / n as f64)
            })
            .sum::<f64>()
            / bins as f64;
        totals.spectral_sum += sm * n as f64;
    }
    if n >= 4 {
        totals.third_differences += n - 3;
        totals.third_sum += (3..n)
            .map(|i| {
                (f64::from(window[i]) - 3.0 * f64::from(window[i - 1])
                    + 3.0 * f64::from(window[i - 2])
                    - f64::from(window[i - 3]))
                .abs()
            })
            .sum::<f64>();
    }
    window.clear();
}

#[must_use]
fn ppo_observed_oracle(steps: &[ObservedPpoStep]) -> PpoOracleTotals {
    let mut totals = PpoOracleTotals::default();
    let mut lanes = vec![Vec::new(); 4];
    for step in steps {
        assert_eq!(
            step.actions.len(),
            4,
            "captured action trace has one entry per lane"
        );
        assert_eq!(
            step.firsts.len(),
            4,
            "captured first flags have one entry per lane"
        );
        assert_eq!(
            step.terminated.len(),
            4,
            "captured termination flags have one entry per lane"
        );
        for (lane, window) in lanes.iter_mut().enumerate() {
            if step.firsts[lane] == 1 {
                oracle_window(window, &mut totals);
            } else {
                assert_eq!(
                    step.firsts[lane], 0,
                    "non-reset trace row has a zero first flag"
                );
                window.push(step.actions[lane]);
            }
        }
    }
    for lane in &mut lanes {
        oracle_window(lane, &mut totals);
    }
    totals
}

#[expect(
    clippy::too_many_lines,
    reason = "checks policy measurement events against recorded environment steps"
)]
fn assert_ppo_event_matches_steps(
    event: &crate::MetricEvent,
    steps: &[ObservedPpoStep],
    context: &str,
    require_initial_coverage: bool,
) {
    let expected = ppo_observed_oracle(steps);
    let live = steps
        .iter()
        .flat_map(|step| &step.firsts)
        .filter(|&&first| first == 0)
        .count();
    let resets = steps
        .iter()
        .flat_map(|step| &step.firsts)
        .filter(|&&first| first == 1)
        .count();
    let live_terminal = steps
        .iter()
        .flat_map(|step| step.firsts.iter().zip(&step.terminated))
        .filter(|(first, terminated)| **first == 0 && **terminated == 1)
        .count();
    let distinct_lanes = (0..4)
        .map(|lane| {
            steps
                .iter()
                .filter(|step| step.firsts[lane] == 0)
                .map(|step| step.actions[lane])
                .collect::<Vec<_>>()
        })
        .collect::<BTreeSet<_>>()
        .len();
    eprintln!(
        "ONIRO_PPO_ORACLE_TRACE_V1 context={context} live={live} reset={resets} live_terminal={live_terminal} distinct_lanes={distinct_lanes} decisions={} action_change_sum={}",
        expected.decisions, expected.first_sum
    );
    assert!(
        live > 0,
        "oracle requires live executed actions ({context})"
    );
    assert!(
        expected.decisions > 0,
        "oracle requires executed decisions ({context})"
    );
    if require_initial_coverage {
        assert!(
            resets > 0,
            "initial CartPole trace requires reset-only rows"
        );
        assert!(
            live_terminal > 0,
            "initial CartPole trace requires a live terminal action"
        );
        assert!(
            distinct_lanes > 1,
            "initial CartPole trace requires distinct lane histories"
        );
        assert!(
            expected.first_sum > 0.0,
            "initial oracle action sequence must actually change"
        );
        assert!(
            expected.spectral_decisions > 0,
            "initial CartPole trace requires spectral samples"
        );
    }

    let values = event.values();
    assert_eq!(
        event.name(),
        "action.smoothness",
        "PPO emits the action smoothness event"
    );
    let measured_decisions = values.get("decisions").copied().unwrap_or_default();
    assert_eq!(
        measured_decisions, expected.decisions as f64,
        "PPO measurement must count actual executed actions ({context})"
    );
    assert_eq!(
        values["windows"], expected.windows as f64,
        "PPO measurement must count action windows ({context})"
    );
    assert_eq!(
        values["spectral_decisions"], expected.spectral_decisions as f64,
        "PPO measurement must count spectral decisions ({context})"
    );
    assert_eq!(
        values["first_differences"], expected.first_differences as f64,
        "PPO measurement must count first differences ({context})"
    );
    assert_eq!(
        values["third_differences"], expected.third_differences as f64,
        "PPO measurement must count third differences ({context})"
    );

    if expected.spectral_decisions > 0 {
        let actual = values
            .get("spectral_sm")
            .expect("Sm is present when the oracle has spectral samples");
        assert!(
            (actual - expected.spectral_sum / expected.spectral_decisions as f64).abs() < 1e-12,
            "spectral smoothness matches the executed-action oracle ({context})"
        );
    } else {
        assert!(
            !values.contains_key("spectral_sm"),
            "Sm is omitted without spectral samples"
        );
    }
    if expected.first_differences > 0 {
        let actual = values
            .get("mean_abs_first_difference")
            .expect("first difference is present when the oracle has pairs");
        assert!(
            (actual - expected.first_sum / expected.first_differences as f64).abs() < 1e-12,
            "mean first difference matches the executed-action oracle ({context})"
        );
    } else {
        assert!(
            !values.contains_key("mean_abs_first_difference"),
            "first difference is omitted without pairs"
        );
    }
    if expected.third_differences > 0 {
        let actual = values
            .get("mean_abs_third_difference")
            .expect("third difference is present when the oracle has triples");
        assert!(
            (actual - expected.third_sum / expected.third_differences as f64).abs() < 1e-12,
            "mean third difference matches the executed-action oracle ({context})"
        );
    } else {
        assert!(
            !values.contains_key("mean_abs_third_difference"),
            "third difference is omitted without triples"
        );
    }
}

#[derive(Clone, Debug, PartialEq)]
struct NamedAdamParameter {
    shape: Vec<usize>,
    values: Vec<f32>,
    time: usize,
    moment_1: Vec<f32>,
    moment_2: Vec<f32>,
    max_moment_2: Option<Vec<f32>>,
}

type NamedAdamMap = BTreeMap<String, NamedAdamParameter>;

/// Burn 0.22's `OptimizerRecord` is an opaque burnpack keyed `"{param_id}.{field}"`; the test
/// reads that container back so each Adam slot can still be matched to its named parameter.
struct PpoAdamRecords {
    tensors: BTreeMap<String, TensorData>,
    scalars: BTreeMap<String, Scalar>,
}

impl PpoAdamRecords {
    fn new(record: OptimizerRecord) -> Self {
        let bytes = record
            .into_bytes()
            .expect("PPO optimizer record serializes");
        let reader = Reader::from_bytes(bytes).expect("PPO optimizer burnpack");
        let scalars = reader.scalars().clone();
        let tensors = reader
            .into_tensors()
            .expect("PPO optimizer tensors")
            .into_iter()
            .map(|tensor| {
                let (name, dtype, shape, _, bytes) =
                    tensor.into_parts().expect("PPO optimizer tensor bytes");
                (name, TensorData::from_bytes(bytes, shape, dtype))
            })
            .collect();
        Self { tensors, scalars }
    }

    #[must_use]
    fn is_empty(&self) -> bool {
        self.tensors.is_empty() && self.scalars.is_empty()
    }

    fn take_moment(&mut self, id: ParamId, leaf: &str) -> Option<TensorData> {
        self.tensors
            .remove(&format!("{}.momentum.{leaf}", id.val()))
    }

    fn take_time(&mut self, id: ParamId) -> usize {
        self.scalars.remove(&format!("{}.__rank", id.val()));
        let time = self
            .scalars
            .remove(&format!("{}.momentum.time", id.val()))
            .expect("Adam step count for named PPO parameter");
        usize::try_from(time).expect("Adam step count is an unsigned integer")
    }
}

struct NamedPpoAdamVisitor {
    path: Vec<String>,
    records: PpoAdamRecords,
    values: NamedAdamMap,
}

impl ModuleVisitor for NamedPpoAdamVisitor {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let name = self.path.join(".");
        let id: ParamId = param.id;
        let tensor = param.val();
        let shape = tensor.dims().to_vec();
        let values = tensor
            .into_data()
            .try_to_vec::<f32>()
            .expect("PPO parameter f32");
        assert!(
            values.iter().all(|value| value.is_finite()),
            "named PPO tensor must be finite"
        );
        let moment_1_data = self
            .records
            .take_moment(id, "moment_1")
            .expect("Adam state for named PPO parameter");
        let moment_2_data = self
            .records
            .take_moment(id, "moment_2")
            .expect("Adam second moment for named PPO parameter");
        let time = self.records.take_time(id);
        assert_eq!(
            moment_1_data.shape().to_vec(),
            shape,
            "Adam first moment shape matches parameter"
        );
        assert_eq!(
            moment_2_data.shape().to_vec(),
            shape,
            "Adam second moment shape matches parameter"
        );
        let max_moment_2 = self.records.take_moment(id, "max_moment_2").map(|data| {
            assert_eq!(
                data.shape().to_vec(),
                shape,
                "AMSGrad moment shape matches parameter"
            );
            data.try_to_vec::<f32>().expect("Adam AMSGrad moment f32")
        });
        let moment_1 = moment_1_data
            .try_to_vec::<f32>()
            .expect("Adam first moment f32");
        let moment_2 = moment_2_data
            .try_to_vec::<f32>()
            .expect("Adam second moment f32");
        assert!(
            moment_1
                .iter()
                .chain(&moment_2)
                .chain(max_moment_2.iter().flatten())
                .all(|value| value.is_finite()),
            "Adam moments for each named PPO parameter must be finite"
        );
        assert_eq!(
            shape.iter().product::<usize>(),
            moment_1.len(),
            "Adam first moment element count matches parameter shape"
        );
        assert_eq!(
            moment_1.len(),
            moment_2.len(),
            "Adam moments have equal element counts"
        );
        if let Some(maximum) = &max_moment_2 {
            assert_eq!(
                moment_2.len(),
                maximum.len(),
                "AMSGrad and Adam second moments have equal element counts"
            );
        }
        assert!(time > 0, "every PPO parameter was updated");
        self.values.insert(
            name,
            NamedAdamParameter {
                shape,
                values,
                time,
                moment_1,
                moment_2,
                max_moment_2,
            },
        );
    }
}

fn named_ppo_adam_state(checkpoint_dir: &Path, config: &PpoConfig) -> crate::Result<NamedAdamMap> {
    use burn::module::Module;
    let dev = backend::device();
    let net = ActorCritic::new(
        WgpuResidentCartPole::OBS_DIM,
        config.hidden,
        WgpuResidentCartPole::N_ACTIONS,
        &dev,
    );
    let optim = AdamConfig::new().init();
    let (net, optim) = wedge::load_full_state(net, optim, checkpoint_dir)?;
    let mut visitor = NamedPpoAdamVisitor {
        path: Vec::new(),
        records: PpoAdamRecords::new(optim.to_record()),
        values: BTreeMap::new(),
    };
    net.visit(&mut visitor);
    assert!(
        visitor.records.is_empty(),
        "optimizer map has no unnamed slots"
    );
    assert_eq!(
        visitor.values.len(),
        8,
        "checkpoint restores all eight named actor and critic tensors"
    );
    let names = visitor
        .values
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "actor.fc1.bias",
            "actor.fc1.weight",
            "actor.fc2.bias",
            "actor.fc2.weight",
            "critic.net.fc1.bias",
            "critic.net.fc1.weight",
            "critic.net.fc2.bias",
            "critic.net.fc2.weight",
        ],
        "checkpoint restores all expected named actor and critic parameters"
    );
    assert!(
        visitor
            .values
            .values()
            .flat_map(|state| state.moment_1.iter().chain(&state.moment_2))
            .any(|value| *value != 0.0),
        "Adam state must contain nonzero updates"
    );
    Ok(visitor.values)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks policy step measurements and checkpoint resume behavior"
)]
fn resident_ppo_measurement_tracks_actual_cartpole_steps_and_resumes() {
    let _guard = crate::test_rng_guard();
    let config = PpoConfig {
        seed: 913,
        hidden: 16,
        iterations: 30,
        rollout_steps: 3,
        epochs: 2,
        minibatches: 3,
        ..Default::default()
    };
    assert!(
        config.iterations * config.rollout_steps < 256,
        "first PPO oracle stays below the full-window boundary"
    );
    let temp = tempfile::tempdir().expect("tempdir succeeds");
    let off_root = temp.path().join("off");
    let on_root = temp.path().join("on");
    let mut disabled = None;
    let (off_curve, off_saved, off_steps) =
        train_observed_ppo_cartpole(&config, &off_root, None, &mut disabled)
            .expect("train_observed_ppo_cartpole succeeds");
    assert!(
        disabled.is_none(),
        "disabled measurements leave the owner slot empty"
    );
    let mut enabled =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    let (on_curve, on_saved, on_steps) =
        train_observed_ppo_cartpole(&config, &on_root, None, &mut enabled)
            .expect("train_observed_ppo_cartpole succeeds");
    assert_eq!(
        off_curve.len(),
        config.iterations,
        "unmeasured PPO run completes every configured iteration"
    );
    assert_eq!(
        on_curve.len(),
        config.iterations,
        "measured PPO run completes every configured iteration"
    );
    assert_eq!(
        off_curve, on_curve,
        "measurement preserves the PPO reward curve"
    );
    assert_eq!(
        off_saved, on_saved,
        "measurement preserves saved checkpoint names"
    );
    assert!(
        enabled.is_some(),
        "successful checkpoint completion restores owner"
    );
    let off_steps = off_steps.lock().expect("the lock is not poisoned").clone();
    let on_steps = on_steps.lock().expect("the lock is not poisoned").clone();
    assert_eq!(
        on_steps.len(),
        config.iterations * config.rollout_steps,
        "initial capture records every rollout step"
    );
    assert_eq!(
        off_steps, on_steps,
        "measurement preserves actual action and flag traces"
    );
    let event = enabled
        .take()
        .expect("the value is present")
        .finish(0)
        .expect("finish succeeds");
    assert_ppo_event_matches_steps(&event, &on_steps, "initial", true);

    let off_state = named_ppo_adam_state(&off_root.join("checkpoints"), &config)
        .expect("named_ppo_adam_state succeeds");
    let on_state = named_ppo_adam_state(&on_root.join("checkpoints"), &config)
        .expect("named_ppo_adam_state succeeds");
    assert_eq!(
        off_state, on_state,
        "all named actor/critic tensors and Adam slots must match"
    );

    let resumed_config = PpoConfig {
        iterations: 4,
        ..config
    };
    assert!(
        resumed_config.iterations * resumed_config.rollout_steps < 256,
        "resumed PPO oracle stays below the full-window boundary"
    );
    let off_resumed_root = temp.path().join("off-resumed");
    let on_resumed_root = temp.path().join("on-resumed");
    let mut disabled_resume = None;
    let (off_resumed_curve, off_resumed_saved, off_resumed_steps) = train_observed_ppo_cartpole(
        &resumed_config,
        &off_resumed_root,
        Some(&off_root),
        &mut disabled_resume,
    )
    .expect("train_observed_ppo_cartpole succeeds");
    let mut enabled_resume =
        Some(ActionMeasurements::try_new(4, None).expect("ActionMeasurements::try_new succeeds"));
    let (on_resumed_curve, on_resumed_saved, on_resumed_steps) = train_observed_ppo_cartpole(
        &resumed_config,
        &on_resumed_root,
        Some(&on_root),
        &mut enabled_resume,
    )
    .expect("train_observed_ppo_cartpole succeeds");
    assert_eq!(
        off_resumed_curve.len(),
        resumed_config.iterations,
        "unmeasured resumed run completes every configured iteration"
    );
    assert_eq!(
        on_resumed_curve.len(),
        resumed_config.iterations,
        "measured resumed run completes every configured iteration"
    );
    assert_eq!(
        off_resumed_curve, on_resumed_curve,
        "measurement preserves the resumed PPO reward curve"
    );
    assert_eq!(
        off_resumed_saved, on_resumed_saved,
        "measurement preserves resumed checkpoint names"
    );
    assert!(
        disabled_resume.is_none(),
        "disabled measurements leave the resumed owner slot empty"
    );
    let off_resumed_steps = off_resumed_steps
        .lock()
        .expect("the lock is not poisoned")
        .clone();
    let on_resumed_steps = on_resumed_steps
        .lock()
        .expect("the lock is not poisoned")
        .clone();
    assert_eq!(
        on_resumed_steps.len(),
        resumed_config.iterations * resumed_config.rollout_steps,
        "resumed capture records every rollout step"
    );
    assert_eq!(
        off_resumed_steps, on_resumed_steps,
        "resume preserves actual action and flag traces"
    );
    assert!(
        enabled_resume.is_some(),
        "successful resumed checkpoint completion restores owner"
    );
    let resumed_event = enabled_resume
        .take()
        .expect("the value is present")
        .finish(0)
        .expect("finish succeeds");
    assert_ppo_event_matches_steps(&resumed_event, &on_resumed_steps, "resumed", false);
    let off_resumed_state =
        named_ppo_adam_state(&off_resumed_root.join("checkpoints"), &resumed_config)
            .expect("named_ppo_adam_state succeeds");
    let on_resumed_state =
        named_ppo_adam_state(&on_resumed_root.join("checkpoints"), &resumed_config)
            .expect("named_ppo_adam_state succeeds");
    assert_eq!(
        off_resumed_state, on_resumed_state,
        "resumed named PPO and Adam state must match"
    );
}

/// Everything in `relative` BEFORE its unit-test module — the same production/test split
/// `crate::ppo::tests::ppo_production_section` uses, so a marker that only a TEST mentions
/// cannot satisfy (or break) a production-shape assertion.
#[must_use]
fn wedge_ppo_production_section(relative: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative);
    let source = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("expected {relative} to exist: {error}"));
    match source.find("\nmod tests {") {
        Some(index) => source[..index].to_string(),
        None => source,
    }
}

/// Resident PPO has exactly ONE per-iteration
/// implementation per action kind, and every surface reaches it through an ADAPTER.
///
/// Structural rather than behavioural by necessity: with the native and browser trainers already
/// elementwise-equal (`ppo_resident_browser_matches_native` and its continuous sibling), no
/// observable value distinguishes "one body" from "two bodies that happen to agree". What
/// distinguishes them is exactly this: whether a correctness fix to the per-iteration
/// algorithm has one site or several. The BEHAVIOUR half is carried by the
/// sealed resident A/B capture/compare pair (`tests/wedge_ab.rs`) plus the two parity tests.
/// The two bodies live in the `discrete` and `continuous` child modules, so each marker is
/// counted across the adapter owner and both action-kind owners, and must sit once in each
/// action-kind owner.
mod action_shapes;
