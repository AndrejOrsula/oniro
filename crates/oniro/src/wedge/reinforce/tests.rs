use super::super::exec::{ExecMode, IterationHooks, ResidentDiscreteExt};
use super::ResidentConfig;
use crate::toolkit;
use crate::toolkit::backend;
use crate::toolkit::nets::PolicyNet;
use crate::toolkit::smoothness::ActionMeasurements;
use burn::module::ModuleVisitor;
use burn::tensor::Tensor;
use gymnasium::CubeClWgpuBuffer;
use gymnasium::envs::{ResidentDiscreteEnv, WgpuResidentCartPole};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::run_metadata::WriteDirectory;
use crate::wedge;
use burn::module::Param;
use cubecl::future;
use cubecl::wgpu::WgpuDevice;
// `init_setup` by name: a `wgpu::` prefix here would hide the `wgpu` crate's `DeviceType`.
#[cfg(not(target_arch = "wasm32"))]
use cubecl::wgpu::{AutoGraphicsApi, RuntimeOptions, init_setup};
use gymnasium::GymnasiumError;
use gymnasium::envs::DeviceStep;
use std::fs;

#[derive(Clone, Debug, PartialEq, Eq)]
struct CapturedResidentStep {
    actions: Vec<u32>,
    firsts: Vec<u32>,
    terminated: Vec<u32>,
}

struct ObservedCartPole {
    inner: WgpuResidentCartPole,
    steps: Arc<Mutex<Vec<CapturedResidentStep>>>,
}

thread_local! {
    static OBSERVED_STEPS: RefCell<Option<Arc<Mutex<Vec<CapturedResidentStep>>>>> = const {
        RefCell::new(None)
    };
}

struct ObservedStepsScope;

impl Drop for ObservedStepsScope {
    fn drop(&mut self) {
        OBSERVED_STEPS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ObservedCartPole {
    #[must_use]
    fn read_u32(lease: CubeClWgpuBuffer) -> Vec<u32> {
        use cubecl::CubeElement;
        let client = wedge::wgpu_client(lease.device());
        u32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec()
    }

    fn record_step(&self, actions: Vec<u32>, step: &DeviceStep) -> Result<(), GymnasiumError> {
        let firsts = Self::read_u32(step.first_buffer()?);
        let terminated = Self::read_u32(step.terminated_buffer()?);
        self.steps
            .lock()
            .expect("captured step mutex")
            .push(CapturedResidentStep {
                actions,
                firsts,
                terminated,
            });
        Ok(())
    }
}

impl ResidentDiscreteEnv for ObservedCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        Ok(Self {
            inner: <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(
                num_envs, seed, device,
            )?,
            steps: OBSERVED_STEPS.with(|slot| {
                slot.borrow_mut()
                    .take()
                    .expect("test must install the independent step capture")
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
        self.record_step(actions, &step)?;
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
        self.record_step(actions, &step)?;
        Ok(step)
    }
}

impl ResidentDiscreteExt for ObservedCartPole {}

struct FailingStepCartPole {
    inner: WgpuResidentCartPole,
    calls: Arc<AtomicUsize>,
    completed: Arc<AtomicUsize>,
}

thread_local! {
    static STEP_FAILURE_MARKERS: RefCell<
        Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)>
    > = const { RefCell::new(None) };
}

struct StepFailureScope;

impl Drop for StepFailureScope {
    fn drop(&mut self) {
        STEP_FAILURE_MARKERS.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ResidentDiscreteEnv for FailingStepCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        let (calls, completed) = STEP_FAILURE_MARKERS.with(|slot| {
            slot.borrow_mut()
                .take()
                .expect("test must install typed-step failure markers")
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
                "typed resident step failure sentinel".to_owned(),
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

impl ResidentDiscreteExt for FailingStepCartPole {}

struct SnapshotFailureState {
    reads: AtomicUsize,
    completed_steps: AtomicUsize,
    fail_on_read: usize,
}

struct SnapshotFailCartPole {
    inner: WgpuResidentCartPole,
    state: Arc<SnapshotFailureState>,
}

thread_local! {
    static SNAPSHOT_FAILURE_STATE: RefCell<Option<Arc<SnapshotFailureState>>> = const {
        RefCell::new(None)
    };
}

struct SnapshotFailureScope;

impl Drop for SnapshotFailureScope {
    fn drop(&mut self) {
        SNAPSHOT_FAILURE_STATE.with(|slot| {
            slot.borrow_mut().take();
        });
    }
}

impl ResidentDiscreteEnv for SnapshotFailCartPole {
    const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
    const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> Result<Self, GymnasiumError> {
        let state = SNAPSHOT_FAILURE_STATE.with(|slot| {
            slot.borrow_mut()
                .take()
                .expect("test must install snapshot failure state")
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
                "snapshot observation failure sentinel".to_owned(),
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

impl ResidentDiscreteExt for SnapshotFailCartPole {}

fn train_observed_cartpole(
    config: &ResidentConfig,
    run_dir: &Path,
    resume: Option<&Path>,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<ObservedTraining> {
    let checkpoint_dir = run_dir.join("checkpoints");
    fs::create_dir_all(&checkpoint_dir)?;
    let checkpoint_dir = WriteDirectory::open(&checkpoint_dir, "observed resident checkpoint")?;
    let steps = Arc::new(Mutex::new(Vec::new()));
    OBSERVED_STEPS.with(|slot| {
        assert!(
            slot.borrow_mut().replace(steps.clone()).is_none(),
            "no observed-step capture may already be installed"
        );
    });
    let _capture_scope = ObservedStepsScope;
    let result = future::block_on(super::reinforce_resident_body::<ObservedCartPole>(
        config,
        Some(&checkpoint_dir),
        resume,
        ExecMode::Native,
        IterationHooks::native(),
        measurement_slot,
    ))?;
    Ok((result.curve, result.checkpoints, steps))
}

fn train_observed_cartpole_until_stop(
    config: &ResidentConfig,
    measurement_slot: &mut Option<ActionMeasurements>,
) -> crate::Result<StoppedObservedTraining> {
    let steps = Arc::new(Mutex::new(Vec::new()));
    OBSERVED_STEPS.with(|slot| {
        assert!(
            slot.borrow_mut().replace(steps.clone()).is_none(),
            "no observed-step capture may already be installed"
        );
    });
    let _capture_scope = ObservedStepsScope;
    let mut callbacks = Vec::new();
    let mut on_iteration = |iteration, point, snapshot: &[f32]| {
        callbacks.push((iteration, point, snapshot.len()));
    };
    let should_stop = || true;
    let hooks = IterationHooks {
        on_iteration: Some(&mut on_iteration),
        should_stop: Some(&should_stop),
        tick: false,
        measurement_events: None,
        measurement_callback: None,
        pending_measurement: None,
    };
    let result = future::block_on(super::reinforce_resident_body::<ObservedCartPole>(
        config,
        None,
        None,
        ExecMode::Browser,
        hooks,
        measurement_slot,
    ))?;
    Ok((result.curve, steps, callbacks))
}

type ObservedTraining = (Vec<f32>, Vec<String>, Arc<Mutex<Vec<CapturedResidentStep>>>);
type StoppedObservedTraining = (
    Vec<f32>,
    Arc<Mutex<Vec<CapturedResidentStep>>>,
    Vec<(usize, f32, usize)>,
);

#[derive(Default)]
struct OracleWindowTotals {
    windows: usize,
    decisions: usize,
    spectral_decisions: usize,
    first_differences: usize,
    third_differences: usize,
    first_difference_sum: f64,
    third_difference_sum: f64,
}

fn close_oracle_window(window: &mut Vec<u32>, totals: &mut OracleWindowTotals) {
    if window.is_empty() {
        return;
    }
    let n = window.len();
    totals.windows += 1;
    totals.decisions += n;
    if n >= 2 {
        totals.spectral_decisions += n;
        totals.first_differences += n - 1;
        totals.first_difference_sum += (1..n)
            .map(|i| f64::from(window[i].abs_diff(window[i - 1])))
            .sum::<f64>();
    }
    if n >= 4 {
        totals.third_differences += n - 3;
        totals.third_difference_sum += (3..n)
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
fn observed_action_oracle(steps: &[CapturedResidentStep], num_envs: usize) -> OracleWindowTotals {
    let mut totals = OracleWindowTotals::default();
    let mut lanes = vec![Vec::new(); num_envs];
    for step in steps {
        assert_eq!(step.actions.len(), num_envs, "one action per environment");
        assert_eq!(
            step.firsts.len(),
            num_envs,
            "one reset flag per environment"
        );
        assert_eq!(
            step.terminated.len(),
            num_envs,
            "one termination flag per environment"
        );
        let lane_steps = lanes.iter_mut().zip(step.firsts.iter().zip(&step.actions));
        for (window, (&first, &action)) in lane_steps {
            if first == 1 {
                close_oracle_window(window, &mut totals);
            } else {
                window.push(action);
                if window.len() == 256 {
                    close_oracle_window(window, &mut totals);
                }
            }
        }
    }
    for lane in &mut lanes {
        close_oracle_window(lane, &mut totals);
    }
    totals
}

type NamedTensorValues = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

struct NamedPolicyValues {
    values: NamedTensorValues,
    path: Vec<String>,
}

impl ModuleVisitor for NamedPolicyValues {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        let name = self.path.join(".");
        self.values.insert(
            name,
            (
                tensor.dims().to_vec(),
                tensor
                    .into_data()
                    .try_to_vec::<f32>()
                    .expect("policy parameter is f32"),
            ),
        );
    }
}

fn named_policy_values(path: &Path, config: &ResidentConfig) -> crate::Result<NamedTensorValues> {
    use burn::module::Module;
    let dev = backend::device();
    let mut policy = PolicyNet::new(
        WgpuResidentCartPole::OBS_DIM,
        config.hidden,
        WgpuResidentCartPole::N_ACTIONS,
        &dev,
    );
    toolkit::load_module::<_>(&mut policy, path)?;
    let mut values = NamedPolicyValues {
        values: BTreeMap::new(),
        path: Vec::new(),
    };
    policy.visit(&mut values);
    Ok(values.values)
}

fn assert_complete_policy_keys(values: &NamedTensorValues) {
    assert_eq!(
        values.keys().map(String::as_str).collect::<Vec<_>>(),
        ["fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight"],
        "the policy checkpoint contains every expected tensor exactly once"
    );
}

fn assert_measurements_match_observed_steps(
    event: &crate::MetricEvent,
    steps: &[CapturedResidentStep],
    num_envs: usize,
) {
    let oracle = observed_action_oracle(steps, num_envs);
    assert_measurements_match_oracle(event, &oracle);
}

fn assert_measurements_match_oracle(event: &crate::MetricEvent, oracle: &OracleWindowTotals) {
    let values = event.values();
    assert_eq!(
        values["decisions"], oracle.decisions as f64,
        "decision count must match the observed action oracle"
    );
    assert_eq!(
        values["windows"], oracle.windows as f64,
        "window count must match the observed reset and length boundaries"
    );
    assert_eq!(
        values["spectral_decisions"], oracle.spectral_decisions as f64,
        "spectral decision count must match the observed action oracle"
    );
    assert_eq!(
        values["first_differences"], oracle.first_differences as f64,
        "first-difference count must match the observed action oracle"
    );
    assert_eq!(
        values["third_differences"], oracle.third_differences as f64,
        "third-difference count must match the observed action oracle"
    );
    if oracle.first_differences == 0 {
        assert!(
            !values.contains_key("mean_abs_first_difference"),
            "mean first difference is absent when the oracle has no differences"
        );
    } else {
        let expected_first = oracle.first_difference_sum / oracle.first_differences as f64;
        let actual_first = values["mean_abs_first_difference"];
        assert!(
            (actual_first - expected_first).abs() < 1e-12,
            "mean first difference: actual={actual_first} expected={expected_first}"
        );
    }
    if oracle.third_differences == 0 {
        assert!(
            !values.contains_key("mean_abs_third_difference"),
            "mean third difference is absent when the oracle has no differences"
        );
    } else {
        let expected_third = oracle.third_difference_sum / oracle.third_differences as f64;
        let actual_third = values["mean_abs_third_difference"];
        assert!(
            (actual_third - expected_third).abs() < 1e-12,
            "mean third difference: actual={actual_third} expected={expected_third}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "checks reinforce step measurements and checkpoint resume behavior"
)]
fn resident_reinforce_measurement_tracks_actual_cartpole_steps_and_resumes() {
    let _guard = crate::test_rng_guard();
    let config = ResidentConfig {
        iterations: 30,
        num_envs: 4,
        rollout_steps: 3,
        hidden: 16,
        seed: 913,
        ..Default::default()
    };
    let tmp = tempfile::tempdir().expect("tempdir succeeds");
    let off_root = tmp.path().join("off");
    let on_root = tmp.path().join("on");
    let mut disabled = None;
    let (off_curve, off_saved, off_steps) =
        train_observed_cartpole(&config, &off_root, None, &mut disabled)
            .expect("train_observed_cartpole succeeds");
    assert!(
        disabled.is_none(),
        "disabled measurements leave the owner slot empty"
    );

    let mut enabled = Some(
        ActionMeasurements::try_new(config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let (on_curve, on_saved, on_steps) =
        train_observed_cartpole(&config, &on_root, None, &mut enabled)
            .expect("train_observed_cartpole succeeds");
    let Some(enabled) = enabled.take() else {
        panic!("successful completion restores the owner slot");
    };
    assert_eq!(
        off_curve, on_curve,
        "measurements must preserve the learning curve"
    );
    assert_eq!(
        off_saved, on_saved,
        "measurements must preserve saved files"
    );
    let off_steps = off_steps.lock().expect("the lock is not poisoned").clone();
    let on_steps = on_steps.lock().expect("the lock is not poisoned").clone();
    assert_eq!(
        off_steps, on_steps,
        "measurement must preserve actual actions, reset flags and termination flags"
    );

    let reset_rows = on_steps
        .iter()
        .flat_map(|step| step.firsts.iter())
        .filter(|&&first| first == 1)
        .count();
    let terminal_actions = on_steps
        .iter()
        .flat_map(|step| step.firsts.iter().zip(&step.terminated))
        .filter(|(first, terminated)| **first == 0 && **terminated == 1)
        .count();
    assert!(reset_rows > 0, "real CartPole must produce reset-only rows");
    assert!(
        terminal_actions > 0,
        "same-step oracle must include live terminal actions"
    );
    let mut trajectories = BTreeSet::new();
    for lane in 0..config.num_envs {
        trajectories.insert(
            on_steps
                .iter()
                .filter(|step| step.firsts[lane] == 0)
                .map(|step| step.actions[lane])
                .collect::<Vec<_>>(),
        );
    }
    assert!(
        trajectories.len() > 1,
        "lane inputs should represent distinct real trajectories"
    );

    let event = enabled
        .finish(0)
        .expect("the completed measurement owner must finish");
    assert_eq!(
        event.name(),
        "action.smoothness",
        "resident discrete action metrics use the smoothness event"
    );
    assert_measurements_match_observed_steps(&event, &on_steps, config.num_envs);

    let off_weights =
        named_policy_values(&off_root.join("checkpoints/policy.safetensors"), &config)
            .expect("named_policy_values succeeds");
    let on_weights = named_policy_values(&on_root.join("checkpoints/policy.safetensors"), &config)
        .expect("named_policy_values succeeds");
    assert_eq!(
        off_weights.keys().collect::<Vec<_>>(),
        on_weights.keys().collect::<Vec<_>>(),
        "measured and unmeasured policies must expose the same parameter names"
    );
    assert_complete_policy_keys(&off_weights);
    assert_complete_policy_keys(&on_weights);
    assert_eq!(
        off_weights, on_weights,
        "named policy tensor shapes and values must match"
    );

    let resume_config = ResidentConfig {
        iterations: 4,
        ..config
    };
    let off_resumed_root = tmp.path().join("off-resumed");
    let on_resumed_root = tmp.path().join("on-resumed");
    let mut disabled_resume = None;
    let (off_resumed_curve, _, off_resumed_steps) = train_observed_cartpole(
        &resume_config,
        &off_resumed_root,
        Some(&off_root),
        &mut disabled_resume,
    )
    .expect("train_observed_cartpole succeeds");
    let mut enabled_resume = Some(
        ActionMeasurements::try_new(resume_config.num_envs, None)
            .expect("ActionMeasurements::try_new succeeds"),
    );
    let (on_resumed_curve, _, on_resumed_steps) = train_observed_cartpole(
        &resume_config,
        &on_resumed_root,
        Some(&on_root),
        &mut enabled_resume,
    )
    .expect("train_observed_cartpole succeeds");
    assert_eq!(
        off_resumed_curve, on_resumed_curve,
        "measurement must preserve the resumed learning curve"
    );
    assert_eq!(
        *off_resumed_steps.lock().expect("the lock is not poisoned"),
        *on_resumed_steps.lock().expect("the lock is not poisoned"),
        "resumed learning must preserve actual action and flag streams"
    );
    let Some(enabled_resume) = enabled_resume.take() else {
        panic!("successful resumed training restores the measurement owner");
    };
    let resumed_event = enabled_resume
        .finish(0)
        .expect("the resumed measurement owner must finish");
    assert_measurements_match_observed_steps(
        &resumed_event,
        &on_resumed_steps.lock().expect("the lock is not poisoned"),
        resume_config.num_envs,
    );

    let off_resumed_weights = named_policy_values(
        &off_resumed_root.join("checkpoints/policy.safetensors"),
        &resume_config,
    )
    .expect("named_policy_values succeeds");
    let on_resumed_weights = named_policy_values(
        &on_resumed_root.join("checkpoints/policy.safetensors"),
        &resume_config,
    )
    .expect("named_policy_values succeeds");
    assert_eq!(
        off_resumed_weights.keys().collect::<Vec<_>>(),
        on_resumed_weights.keys().collect::<Vec<_>>(),
        "resumed measured and unmeasured policies must expose the same parameter names"
    );
    assert_complete_policy_keys(&off_resumed_weights);
    assert_complete_policy_keys(&on_resumed_weights);
    assert_eq!(
        off_resumed_weights, on_resumed_weights,
        "resumed named policy tensor shapes and values must match"
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "run alone in a fresh native process to prove physical adapter setup"]
fn fresh_process_reports_physical_adapter_then_runs_resident_measurement_proof() {
    let setup = init_setup::<AutoGraphicsApi>(
        &wedge::burn_wgpu_device().expect("the wedge Burn device is a wgpu one"),
        RuntimeOptions::default(),
    );
    let info = setup.adapter.get_info();
    let adapter_name = info.name.to_ascii_lowercase();
    let adapter_driver = info.driver.to_ascii_lowercase();
    let software = info.device_type == wgpu::DeviceType::Cpu
        || [
            "swiftshader",
            "lavapipe",
            "llvmpipe",
            "softpipe",
            "software",
            "warp",
            "microsoft basic",
        ]
        .iter()
        .any(|marker| adapter_name.contains(marker) || adapter_driver.contains(marker));
    assert!(
        !software,
        "resident adapter proof requires a physical GPU, found {info:?}"
    );
    println!(
        "ONIRO_P3_01_ADAPTER:{}",
        serde_json::json!({
            "schema": 1,
            "adapter_info": {
                "name": info.name,
                "vendor": info.vendor,
                "device": info.device,
                "device_type": format!("{:?}", info.device_type),
                "device_pci_bus_id": info.device_pci_bus_id,
                "driver": info.driver,
                "driver_info": info.driver_info,
                "backend": format!("{:?}", info.backend),
            }
        })
    );

    // The inner test owns the process-global RNG guard. The outer proof must not acquire it.
    resident_reinforce_measurement_tracks_actual_cartpole_steps_and_resumes();
}

#[test]
fn resident_reinforce_stop_flushes_prior_and_run_windows_before_owner_restore() {
    let _guard = crate::test_rng_guard();
    let config = ResidentConfig {
        iterations: 5,
        num_envs: 4,
        rollout_steps: 3,
        hidden: 16,
        seed: 913,
        update: false,
        ..Default::default()
    };
    let mut measurements = ActionMeasurements::try_new(config.num_envs, None)
        .expect("ActionMeasurements::try_new succeeds");
    let prior_actions = [vec![0; 4], vec![1; 4]];
    let prior_firsts = [vec![0; 4], vec![0; 4]];
    wedge::record_resident_discrete_action_grid(
        "REINFORCE",
        &mut measurements,
        &prior_actions,
        &prior_firsts,
        2,
        config.num_envs,
        WgpuResidentCartPole::N_ACTIONS,
    )
    .expect("record_resident_discrete_action_grid succeeds");
    let mut owner = Some(measurements);

    let (curve, steps, callbacks) = train_observed_cartpole_until_stop(&config, &mut owner)
        .expect("train_observed_cartpole_until_stop succeeds");
    assert_eq!(curve.len(), 1, "cooperative stop keeps one curve point");
    let [callback] = callbacks.as_slice() else {
        panic!("one callback precedes cooperative stop");
    };
    let [curve_point] = curve.as_slice() else {
        panic!("cooperative stop keeps one curve point");
    };
    assert_eq!(callback.0, 0, "the callback reports the first iteration");
    assert_eq!(
        callback.1, *curve_point,
        "the callback reports the curve point"
    );
    assert_eq!(
        callback.2,
        config.num_envs * WgpuResidentCartPole::OBS_DIM,
        "the callback receives one observation row per environment"
    );
    let steps = steps.lock().expect("the lock is not poisoned").clone();
    assert_eq!(
        steps.len(),
        config.rollout_steps,
        "the stopped run records every step in its one rollout"
    );
    let Some(last_step) = steps.last() else {
        panic!("the stopped run records every step in its one rollout");
    };
    let lane = (0..config.num_envs)
        .find(|&lane| last_step.firsts[lane] == 0)
        .expect("at least one lane must have a live action on the final step");
    let last_action = last_step.actions[lane];
    let sentinel = (last_action + 1) % WgpuResidentCartPole::N_ACTIONS as u32;
    let Some(owner_ref) = owner.as_mut() else {
        panic!("successful stop restores the owner");
    };
    owner_ref
        .record(lane, &[sentinel as f32], false)
        .expect("record succeeds");

    let Some(owner) = owner.take() else {
        panic!("successful stop restores the owner");
    };
    let event = owner
        .finish(0)
        .expect("the stopped measurement owner must finish");
    let mut oracle = observed_action_oracle(&steps, config.num_envs);
    oracle.windows += config.num_envs + 1;
    oracle.decisions += 2 * config.num_envs + 1;
    oracle.spectral_decisions += 2 * config.num_envs;
    oracle.first_differences += config.num_envs;
    oracle.first_difference_sum += config.num_envs as f64;
    assert_measurements_match_oracle(&event, &oracle);
}

mod action_grid;
