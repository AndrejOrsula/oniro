use super::{RESIDENT_CONTINUOUS_ENVS, RESIDENT_PIXEL_ENVS};
use crate::{environment_metadata, registry, wedge};

/// The continuous gate passes finite in-box values unchanged, maps NaN to the lower bound and
/// clamps the rest into the box. Its NaN flag covers the actions admitted since the last read
/// that carried it, and a set flag fails that read.
#[test]
fn continuous_gate_clamps_and_flags_nan_actions() {
    use super::{ContinuousGate, ExecMode, ResidentErrors};
    use crate::toolkit::backend;
    use burn::tensor::{Tensor, TensorData};
    use gymnasium::envs::WgpuResidentPendulum;

    const ERRORS: ResidentErrors = ResidentErrors::new("gate test");
    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    let tensor = |values: Vec<f32>| {
        let len = values.len();
        Tensor::<1>::from_data(TensorData::new(values, [len]), &dev)
    };
    let host = |values: Tensor<1>| {
        values
            .into_data()
            .try_to_vec::<f32>()
            .expect("try_to_vec succeeds")
    };
    let mut gate = ContinuousGate::new::<WgpuResidentPendulum>(5, &dev);
    let admitted = gate
        .admit(tensor(vec![1.25, f32::NAN, 3.0, f32::NEG_INFINITY, -2.0]))
        .expect("a full-width action is admitted");
    assert_eq!(
        host(admitted.tensor().clone()),
        [1.25, -2.0, 2.0, -2.0, -2.0]
    );
    let (folded, carried) = gate.fold(tensor(vec![7.0, 8.0]));
    assert!(carried, "an admitted action leaves a flag to carry");
    let error = ContinuousGate::unfold(&host(folded), carried, ERRORS, ExecMode::Native)
        .expect_err("a NaN action must fail the read that carries its flag");
    assert!(matches!(error, crate::OniroError::Component(_)), "{error}");
    assert!(error.to_string().contains("NaN"), "{error}");

    let (folded, carried) = gate.fold(tensor(vec![7.0, 8.0]));
    assert!(!carried, "the last read took the flag");
    assert_eq!(host(folded), [7.0, 8.0]);
    gate.admit(tensor(vec![0.5; 5]))
        .expect("a full-width action is admitted");
    let (folded, carried) = gate.fold(tensor(vec![7.0, 8.0]));
    assert!(carried, "an admitted action leaves a flag to carry");
    let read = host(folded);
    let values = ContinuousGate::unfold(&read, carried, ERRORS, ExecMode::Native)
        .expect("finite actions leave the flag clear");
    assert_eq!(values, [7.0, 8.0]);

    let error = gate
        .admit(tensor(vec![0.5; 4]))
        .err()
        .expect("an action of the wrong width is refused");
    assert!(matches!(error, crate::OniroError::Component(_)), "{error}");
}

/// A host-built continuous action is admitted only when every value is finite and inside its
/// dimension's inclusive bounds.
#[test]
fn host_continuous_actions_are_checked_against_the_box() {
    use super::AdmittedAction;
    use crate::toolkit::backend;
    use gymnasium::envs::WgpuResidentPendulum;

    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    for values in [
        vec![0.0, f32::NAN],
        vec![2.5, 0.0],
        vec![0.0, f32::INFINITY],
    ] {
        let error = AdmittedAction::from_host::<WgpuResidentPendulum>(values, &dev)
            .err()
            .expect("an invalid host action is refused");
        assert!(matches!(error, crate::OniroError::Component(_)), "{error}");
    }
    AdmittedAction::from_host::<WgpuResidentPendulum>(vec![-2.0, 2.0], &dev)
        .expect("the box bounds are admitted");
}

/// The bundled continuous envs step an admitted action in both execution modes, and a NaN the
/// gate replaced still fails the run at its flag read.
#[test]
fn admitted_continuous_steps_run_in_both_modes() {
    use super::{ContinuousGate, ExecMode, ResidentErrors, step_admitted_on};
    use crate::toolkit::backend;
    use burn::tensor::{Tensor, TensorData};
    use gymnasium::envs::{ResidentContinuousEnv, WgpuResidentPendulum};

    const ERRORS: ResidentErrors = ResidentErrors::new("gate test");
    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    for mode in [ExecMode::Native, ExecMode::Browser] {
        let mut env = wedge::build_continuous_env::<WgpuResidentPendulum>(2, 17)
            .expect("build_continuous_env succeeds");
        env.try_reset().expect("reset succeeds");
        let mut gate = ContinuousGate::new::<WgpuResidentPendulum>(2, &dev);
        let action = gate
            .admit(Tensor::from_data(
                TensorData::new(vec![0.5, f32::NAN], [2]),
                &dev,
            ))
            .expect("a full-width action is admitted");
        // SAFETY: this thread built `action` and `env`.
        let step = pollster::block_on(unsafe { step_admitted_on(&mut env, action, mode) });
        step.expect("an admitted action steps");
        let error = pollster::block_on(gate.finish(ERRORS, mode))
            .expect_err("the replaced NaN must fail the flag read");
        assert!(error.to_string().contains("NaN"), "{mode:?}: {error}");
    }
}

/// The unchecked discrete door refuses an action tensor that does not hold exactly one index per
/// lane with a component error, before it mints a lease or launches a step.
#[test]
fn unchecked_discrete_step_refuses_a_misshaped_action() {
    use super::{ResidentDiscreteExt, reset_discrete_env, step_discrete_in_range};
    use crate::toolkit::backend;
    use burn::tensor::{Int, Tensor};
    use gymnasium::envs::WgpuResidentCartPole;

    let _guard = crate::test_rng_guard();
    let dev = backend::device();
    let mut env =
        <WgpuResidentCartPole as ResidentDiscreteExt>::build(2, 17).expect("build succeeds");
    reset_discrete_env(&mut env).expect("reset succeeds");
    for dims in [[3, 1], [2, 2]] {
        let action = Tensor::<2, Int>::zeros(dims, &dev);
        // SAFETY: every value is 0, inside `[0, N_ACTIONS)`, in a fresh default-device tensor
        // built on this thread; the shape check refuses it before any lease exists.
        let error = unsafe { step_discrete_in_range(&mut env, &action) }
            .expect_err("a misshaped action must be refused");
        assert!(
            matches!(error, crate::OniroError::Component(_)),
            "{dims:?}: {error}"
        );
    }
    let action = Tensor::<1, Int>::zeros([3], &dev);
    // SAFETY: as above.
    let error = unsafe { step_discrete_in_range(&mut env, &action) }
        .expect_err("an action for the wrong lane count must be refused");
    assert!(matches!(error, crate::OniroError::Component(_)), "{error}");
}

/// Every discrete family's native run, periodic greedy evaluation included, steps its
/// environments only through the unchecked door. PPO has its own counting test.
mod unchecked_door {
    use crate::sac_continuous::SacConfig;
    use crate::toolkit::backend;
    use crate::toolkit::rssm::RssmConfig;
    use crate::wedge::exec::{ResidentDiscreteExt, ResidentRun};
    use crate::wedge::{
        DqnConfig, DreamerResidentConfig, ResidentConfig, TdMpc2ResidentConfig, dqn, dreamer,
        reinforce, sac, tdmpc2,
    };
    use crate::world_model::DreamerConfig;
    use cubecl::wgpu::WgpuDevice;
    use gymnasium::envs::{DeviceStep, ResidentDiscreteEnv, WgpuResidentCartPole};
    use gymnasium::{CubeClWgpuBuffer, GymnasiumError};
    use std::cell::Cell;

    const NUM_ENVS: usize = 16;

    thread_local! {
        /// Unchecked steps [`UncheckedOnlyCartPole`] took on this thread.
        static UNCHECKED_STEPS: Cell<usize> = const { Cell::new(0) };
    }

    /// Resident CartPole whose checked step doors panic and whose unchecked door counts its
    /// steps on this thread.
    struct UncheckedOnlyCartPole(WgpuResidentCartPole);

    impl ResidentDiscreteEnv for UncheckedOnlyCartPole {
        const OBS_DIM: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM;
        const N_ACTIONS: usize = <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS;

        fn try_new_on(
            num_envs: usize,
            seed: u64,
            device: WgpuDevice,
        ) -> Result<Self, GymnasiumError> {
            <WgpuResidentCartPole as ResidentDiscreteEnv>::try_new_on(num_envs, seed, device)
                .map(Self)
        }

        fn num_envs(&self) -> usize {
            <WgpuResidentCartPole as ResidentDiscreteEnv>::num_envs(&self.0)
        }

        fn device(&self) -> &WgpuDevice {
            <WgpuResidentCartPole as ResidentDiscreteEnv>::device(&self.0)
        }

        fn try_reset_device(&mut self) -> Result<(), GymnasiumError> {
            <WgpuResidentCartPole as ResidentDiscreteEnv>::try_reset_device(&mut self.0)
        }

        fn obs_packed_buffer(&self) -> Result<CubeClWgpuBuffer, GymnasiumError> {
            <WgpuResidentCartPole as ResidentDiscreteEnv>::obs_packed_buffer(&self.0)
        }

        fn step_device(&mut self, _action: CubeClWgpuBuffer) -> Result<DeviceStep, GymnasiumError> {
            panic!("a resident discrete run took the checked step door")
        }

        async fn step_device_async(
            &mut self,
            _action: CubeClWgpuBuffer,
        ) -> Result<DeviceStep, GymnasiumError> {
            panic!("a resident discrete run took the checked async step door")
        }
    }

    impl ResidentDiscreteExt for UncheckedOnlyCartPole {
        unsafe fn step_device_unchecked(
            &mut self,
            action: CubeClWgpuBuffer,
        ) -> Result<DeviceStep, GymnasiumError> {
            UNCHECKED_STEPS.with(|steps| steps.set(steps.get() + 1));
            // SAFETY: forwarded to this method's caller contract.
            unsafe {
                <WgpuResidentCartPole as ResidentDiscreteExt>::step_device_unchecked(
                    &mut self.0,
                    action,
                )
            }
        }
    }

    /// Run one family on [`UncheckedOnlyCartPole`] and return the unchecked steps it took.
    fn unchecked_steps(family: &str, run: impl FnOnce() -> crate::Result<ResidentRun>) -> usize {
        let _guard = crate::test_rng_guard();
        UNCHECKED_STEPS.with(|steps| steps.set(0));
        let run = run().unwrap_or_else(|error| panic!("{family} run failed: {error}"));
        assert!(
            !run.curve.is_empty(),
            "{family} run returned an empty curve"
        );
        backend::device()
            .sync()
            .expect("drain queued device work before runtime teardown");
        UNCHECKED_STEPS.with(Cell::get)
    }

    #[test]
    fn reinforce_collection() {
        let config = ResidentConfig {
            iterations: 2,
            num_envs: NUM_ENVS,
            rollout_steps: 4,
            hidden: 16,
            ..Default::default()
        };
        let steps = unchecked_steps("REINFORCE", || {
            reinforce::run_reinforce_resident_admitted_on::<UncheckedOnlyCartPole>(
                &config, None, None, None,
            )
        });
        assert_eq!(
            steps,
            config.iterations * config.rollout_steps,
            "one unchecked step per rollout step"
        );
    }

    #[test]
    fn dqn_collection_and_evaluation() {
        let config = DqnConfig {
            seed: 7,
            num_envs: NUM_ENVS,
            hidden: 32,
            iterations: 8,
            replay_cap: 512,
            collect_steps: 8,
            batch_size: 32,
            updates_per_iter: 2,
            target_update_every: 4,
            eval_every: 4,
            eval_num_envs: NUM_ENVS,
            eval_steps: 40,
            ..Default::default()
        };
        let steps = unchecked_steps("DQN", || {
            dqn::run_dqn_resident_admitted_on::<UncheckedOnlyCartPole>(&config, None, None, None)
        });
        assert!(
            steps > config.iterations * config.collect_steps,
            "DQN took {steps} unchecked steps, evaluation included"
        );
    }

    #[test]
    fn sac_collection_and_evaluation() {
        let config = SacConfig {
            seed: 7,
            hidden: 16,
            iterations: 5,
            replay_cap: 64,
            batch_size: 8,
            warmup_steps: 100_000,
            eval_every: 1,
            ..SacConfig::default()
        };
        let steps = unchecked_steps("SAC", || {
            sac::run_sac_resident_admitted_on::<UncheckedOnlyCartPole>(
                &config, NUM_ENVS, None, None, None,
            )
        });
        assert!(
            steps > config.iterations,
            "SAC took {steps} unchecked steps, evaluation included"
        );
    }

    #[test]
    fn tdmpc2_collection_and_evaluation() {
        let config = TdMpc2ResidentConfig {
            seed: 5,
            num_envs: NUM_ENVS,
            iterations: 5,
            rollout_steps: 4,
            prefill_steps: 100_000,
            latent: 16,
            hidden: 32,
            num_q: 2,
            plan_horizon: 2,
            train_horizon: 1,
            batch_size: 16,
            updates_per_iter: 1,
            replay_cap: 16 * 32,
            eval_every: 1,
            eval_steps: 16,
            ..Default::default()
        };
        let steps = unchecked_steps("TD-MPC2", || {
            tdmpc2::run_tdmpc2_resident_admitted_on::<UncheckedOnlyCartPole>(
                &config, NUM_ENVS, None, None, None,
            )
        });
        assert!(
            steps > config.iterations * config.rollout_steps,
            "TD-MPC2 took {steps} unchecked steps, evaluation included"
        );
    }

    #[test]
    fn dreamer_collection_and_evaluation() {
        let config = DreamerResidentConfig {
            iterations: 6,
            num_envs: NUM_ENVS,
            rollout_steps: 8,
            prefill_steps: 128,
            wm_steps_per_round: 3,
            ac_steps_per_round: 3,
            batch_size: 16,
            window: 10,
            warmup: 3,
            replay_cap: 16 * 64,
            rssm: RssmConfig {
                hidden: 32,
                groups: 4,
                classes: 4,
                feature: 32,
                obs_dim: <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
                n_actions: <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
                ..RssmConfig::default()
            },
            dreamer: DreamerConfig {
                imag_horizon: 4,
                ..DreamerConfig::default()
            },
            eval_every: 2,
            eval_steps: 64,
            seed: 0,
            ..Default::default()
        };
        let steps = unchecked_steps("Dreamer", || {
            dreamer::run_dreamer_resident_admitted_on::<UncheckedOnlyCartPole>(
                &config, NUM_ENVS, None, None, None,
            )
        });
        assert!(
            steps > config.iterations * config.rollout_steps,
            "Dreamer took {steps} unchecked steps, evaluation included"
        );
    }
}

/// One resident constructor (a run column with its eval column) per `(family, env, pixel)`
/// cell, as data: `table` names the dispatch table holding it.
#[derive(Debug, Clone, Copy)]
struct Constructor {
    family: &'static str,
    env: &'static str,
    pixel: bool,
    table: &'static str,
}

/// Every constructor the three dispatch tables hold. Each row is destructured WITHOUT `..`, so
/// a new family column fails to compile here until it is classified; the fn pointers are named
/// only, never called, so this needs no GPU adapter.
#[must_use]
fn table_constructors() -> Vec<Constructor> {
    use super::{
        RESIDENT_DISCRETE_ENVS, ResidentContinuousEnvEntry, ResidentDiscreteEnvEntry,
        ResidentPixelEnvEntry,
    };
    let mut out = Vec::new();
    let mut push = |table, env, pixel, families: &[&'static str]| {
        for &family in families {
            out.push(Constructor {
                family,
                env,
                pixel,
                table,
            });
        }
    };
    for row in RESIDENT_DISCRETE_ENVS {
        let ResidentDiscreteEnvEntry {
            name,
            obs_dim: _,
            n_actions: _,
            reinforce_run: _,
            reinforce_eval: _,
            ppo_run: _,
            ppo_eval: _,
            sac_run: _,
            sac_eval: _,
            // DQN's eval is the `reinforce_eval` column (see `DqnResidentRunFn`).
            dqn_run: _,
            dreamer_run: _,
            dreamer_eval: _,
            tdmpc2_run: _,
            tdmpc2_eval: _,
        } = row;
        push(
            "RESIDENT_DISCRETE_ENVS",
            *name,
            false,
            &["reinforce", "ppo", "sac", "dqn", "dreamer", "tdmpc2"],
        );
    }
    for row in RESIDENT_PIXEL_ENVS {
        // Both pixel families share the one `eval` column (see `ResidentPixelEnvEntry`).
        let ResidentPixelEnvEntry {
            name,
            reinforce_run: _,
            dqn_run: _,
            eval: _,
            obs_layout,
        } = row;
        let layout = obs_layout().expect("a resident pixel row describes its frame stack");
        assert_eq!(layout.components().len(), 1, "{name}: one stacked image");
        push("RESIDENT_PIXEL_ENVS", *name, true, &["reinforce", "dqn"]);
    }
    for row in RESIDENT_CONTINUOUS_ENVS {
        let ResidentContinuousEnvEntry {
            name,
            sac_run: _,
            sac_eval: _,
            ppo_run: _,
            ppo_eval: _,
            dreamer_run: _,
            dreamer_eval: _,
            tdmpc2_run: _,
            tdmpc2_eval: _,
        } = row;
        push(
            "RESIDENT_CONTINUOUS_ENVS",
            *name,
            false,
            &["sac", "ppo", "dreamer", "tdmpc2"],
        );
    }
    out
}

///: the registry's resident admission (`Caps::supports`/`pixel_supports` at
/// `Tier::Gpu` crossed with the `ENVS` `resident_state`/`pixel_render` flags) and the three
/// dispatch tables here are separate tables that must agree cell for cell. Every cell the
/// registry admits at `Tier::Gpu` has exactly one constructor, no constructor serves a cell
/// the registry refuses, the env-less discrete entries' fixed selector is the discrete table's
/// only row, and every resident browser cell is an admitted native cell.
#[test]
fn one_constructor_per_admitted_resident_cell() {
    use crate::Tier;
    use std::collections::BTreeMap;

    let constructors = table_constructors();
    let mut per_cell = BTreeMap::<(&str, &str, bool), Vec<Constructor>>::new();
    for constructor in &constructors {
        per_cell
            .entry((constructor.family, constructor.env, constructor.pixel))
            .or_default()
            .push(*constructor);
    }

    let families = registry::algo_names();
    let mut admitted = 0;
    for &family in &families {
        for spec in environment_metadata::ENVS {
            for pixel in [false, true] {
                let found = per_cell
                    .get(&(family, spec.name, pixel))
                    .map_or(&[][..], Vec::as_slice);
                if registry::runnable_at(family, spec.name, pixel, Tier::Gpu) {
                    admitted += 1;
                    assert_eq!(
                        found.len(),
                        1,
                        "the registry admits resident ({family}, {}, pixel {pixel}), which \
                             needs exactly one run/eval constructor in the wedge::exec tables; \
                             found {found:?}",
                        spec.name
                    );
                } else {
                    assert!(
                        found.is_empty(),
                        "the wedge::exec tables hold {found:?} for ({family}, {}, pixel \
                             {pixel}), a cell the registry does not admit at Tier::Gpu",
                        spec.name
                    );
                }
            }
        }
    }
    // Every constructor names a registered family and a registered env, so the sweep above saw
    // all of them; a cell is admitted only once, so the counts agree too.
    for constructor in &constructors {
        assert!(
            families.contains(&constructor.family) && registry::env_spec(constructor.env).is_some(),
            "{} row {} names an unregistered family {} or env",
            constructor.table,
            constructor.env,
            constructor.family
        );
    }
    assert_eq!(admitted, constructors.len());
    assert!(admitted > 0, "the sweep must reach the resident tier");

    assert_eq!(
        super::RESIDENT_DISCRETE_ENVS
            .iter()
            .map(|row| row.name)
            .collect::<Vec<_>>(),
        [super::RESIDENT_DISCRETE_ENV],
        "the env-less discrete entries ignore `[train] env`, so the discrete table must hold \
             exactly their fixed selector; a second admitted discrete state env needs \
             env-selected discrete dispatch first"
    );

    for entry in registry::resident_browser_entries() {
        for cell in &entry.cells {
            assert!(
                registry::runnable_at(entry.family, cell.env, false, Tier::Gpu),
                "resident browser cell ({}, {}) is not an admitted native resident cell",
                entry.family,
                cell.env
            );
        }
    }
}

/// Every table is a key-value map, so a duplicated selector would make dispatch depend on row
/// order. The discrete table's corresponding rule lives with the families that consume it.
#[test]
fn no_resident_env_table_has_a_duplicate_selector() {
    let tables = [
        (
            "pixel",
            RESIDENT_PIXEL_ENVS
                .iter()
                .map(|entry| entry.name)
                .collect::<Vec<_>>(),
        ),
        (
            "continuous",
            RESIDENT_CONTINUOUS_ENVS
                .iter()
                .map(|entry| entry.name)
                .collect::<Vec<_>>(),
        ),
    ];
    for (label, mut names) in tables {
        let rows = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(
            names.len(),
            rows,
            "a duplicate {label} env row would make dispatch order-dependent"
        );
    }
}

/// A selector from the wrong tier must not resolve, and the message must name that tier's whole
/// roster, rendered from the table rows.
///
/// The expected strings carry `OniroError::InvalidConfig`'s own `invalid run config: ` display
/// prefix, because what a user sees is the rendered error, not the format string.
#[test]
fn an_out_of_tier_selector_is_refused_with_the_tables_own_roster() {
    let pixel = super::resident_pixel_env("pendulum")
        .expect_err("a continuous env name must not dispatch a pixel trainer");
    assert!(matches!(pixel, crate::OniroError::InvalidConfig(_)));
    assert_eq!(
        pixel.to_string(),
        "invalid run config: env \"pendulum\" has no resident pixel env \
             (resident-pixel envs: cartpole, flappy)"
    );

    let continuous = super::resident_continuous_env("flappy")
        .expect_err("a pixel env name must not dispatch a continuous trainer");
    assert!(matches!(continuous, crate::OniroError::InvalidConfig(_)));
    assert_eq!(
        continuous.to_string(),
        "invalid run config: env \"flappy\" has no resident continuous state env \
             (resident-continuous envs: pendulum, mountaincarcontinuous, pointmass)"
    );

    // The discrete tier's refusal keeps its shape-annotated roster after being rewired onto the
    // shared constructor — the six family suites assert the prefix, this pins the whole line.
    let discrete = super::resident_discrete_env("pendulum")
        .expect_err("a continuous env name must not dispatch a discrete trainer");
    assert_eq!(
        discrete.to_string(),
        "invalid run config: env \"pendulum\" has no resident discrete state env \
             (resident-discrete envs: cartpole (obs 4, actions 2))"
    );
}
