use super::super::super::checkpoint_adapter::{
    self, CHECKPOINT_ARTEFACTS, SAC_STATE_SCHEMA_VERSION, SacScalars,
};
use super::BoundaryStubEnv;
use crate::algo_env::ContinuousEnvSelected;
use crate::driver::StepTrainer;
use crate::lanes_support::{Continuous, Lanes};
use crate::run_metadata::WriteDirectory;
use crate::runtime::RuntimeContext;
use crate::sac_continuous::sac_continuous_step_trainer::SacContinuousStepTrainer;
use crate::sac_continuous::trainer::{self, CollectionState, checkpoint};
use crate::sac_continuous::{Sac, SacConfig};
use crate::space::ContinuousHostMeta;
use crate::toolkit::env::Pendulum;
use crate::toolkit::nets::QSAEnsemble;
use crate::toolkit::replay::TransitionReplay;
use crate::toolkit::{backend, nets, objectives};
use crate::{MetricEvent, RunConfig, run_metadata, sac_continuous};
use burn::tensor::{Tensor, TensorData};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::cell::Cell;
use std::f32::consts;
use std::fs::File;
use std::path::Path;
use std::time::Duration;
use std::{fs, thread};

#[test]
fn replay_stores_the_step_cap_as_non_terminal_and_a_termination_as_terminal() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex weight-init RNG
    let device = backend::device();
    let config = SacConfig {
        max_episode_steps: 3,
        ..super::tiny_config()
    };
    // `total_steps` stays under `warmup_steps` throughout, so collection draws uniform random
    // actions and never runs the actor — the boundary bookkeeping is all this exercises.
    let meta = ContinuousHostMeta::new(1, vec![-1.0], vec![1.0]);
    let agent = Sac::<Continuous>::new(&config, 1, meta, &device);
    let mut rng = StdRng::seed_from_u64(config.seed);

    // (a) Three steps of a never-terminating lane: the third hits `max_episode_steps`. The ring
    // holds exactly those three transitions, so EVERY draw must read `done = 0`.
    let mut replay = TransitionReplay::new(16, 1, 1);
    let mut lanes = Lanes::<Continuous>::native(vec![BoundaryStubEnv::new(None)], None)
        .expect("native succeeds");
    let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
    let (mut steps, mut ep_ret, mut total) = (vec![0usize], vec![0.0f32], 0usize);
    for _ in 0..3 {
        agent
            .collect_iter(CollectionState {
                lanes: &mut lanes,
                obs_state: &mut obs_state,
                steps: &mut steps,
                ep_ret: &mut ep_ret,
                total_steps: &mut total,
                replay: &mut replay,
                rng: &mut rng,
                measurements: None,
            })
            .expect("collect_iter succeeds");
    }
    let drawn = replay.sample(32, &mut rng);
    assert!(
        drawn.done.iter().all(|d| *d == 0.0),
        "a max_episode_steps truncation must be stored as NON-terminal (it still bootstraps), \
             got {:?}",
        drawn.done
    );

    // (b) A single step that REALLY terminates: the ring holds exactly that one transition, so
    // every draw is it — and it must be terminal.
    let mut replay = TransitionReplay::new(16, 1, 1);
    let mut lanes = Lanes::<Continuous>::native(vec![BoundaryStubEnv::new(Some(1))], None)
        .expect("native succeeds");
    let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
    let (mut steps, mut ep_ret, mut total) = (vec![0usize], vec![0.0f32], 0usize);
    agent
        .collect_iter(CollectionState {
            lanes: &mut lanes,
            obs_state: &mut obs_state,
            steps: &mut steps,
            ep_ret: &mut ep_ret,
            total_steps: &mut total,
            replay: &mut replay,
            rng: &mut rng,
            measurements: None,
        })
        .expect("collect_iter succeeds");
    let drawn = replay.sample(8, &mut rng);
    assert!(
        drawn.done.iter().all(|d| *d == 1.0),
        "a real termination must be stored as terminal (no bootstrap), got {:?}",
        drawn.done
    );
}

#[test]
fn validate_resident_catches_floored_cap_below_batch() {
    // Valid: replay_cap 256 floored to a multiple of num_envs 4 is 256 >= batch_size 8.
    super::tiny_config()
        .validate_resident(4)
        .expect("validate_resident succeeds");
    // The corner the base `validate` misses: raw replay_cap 100 >= batch_size 90 (base passes),
    // but floored to a multiple of num_envs 70 it is 70 < 90 — the resident ring can never fill
    // a batch, so every update is silently skipped. `validate_resident` must reject it.
    let mut c = super::tiny_config();
    c.replay_cap = 100;
    c.batch_size = 90;
    assert!(c.validate().is_ok(), "base validate passes on the raw cap");
    assert!(
        c.validate_resident(70).is_err(),
        "resident validate must reject the floored cap (70) < batch_size (90)"
    );
}

/// Below `x ≈ -44.36`, where Burn 0.21's naive softplus overflowed, the Jacobian must stay
/// finite with the saturated gradient; every input keeps the exact bits of the plain
/// `2·(ln2 - x - softplus(-2x))` form, which Burn 0.22's thresholded softplus keeps finite
/// everywhere (`tests/sac_golden.rs` and resident A/B fixtures check those bits).
#[test]
fn tanh_jacobian_survives_softplus_overflow_and_keeps_naive_bits() {
    use burn::tensor::activation;
    let device = backend::device();
    let xs = vec![-1.0e4f32, -100.0, -44.5, -44.3, -10.0, 0.0, 3.0, 50.0];
    let n = xs.len();
    let naive = (Tensor::<2>::from_data(TensorData::new(xs.clone(), [n, 1]), &device)
        .neg()
        .add_scalar(consts::LN_2)
        - activation::softplus(
            Tensor::<2>::from_data(TensorData::new(xs.clone(), [n, 1]), &device).mul_scalar(-2.0),
            1.0,
        ))
    .mul_scalar(2.0)
    .into_data()
    .try_to_vec::<f32>()
    .expect("try_to_vec succeeds");
    assert!(
        naive.iter().all(|v| v.is_finite()),
        "Burn 0.22's softplus saturates instead of overflowing: {naive:?}"
    );

    let pre = Tensor::<2>::from_data(TensorData::new(xs.clone(), [n, 1]), &device).require_grad();
    let value = objectives::log_one_minus_tanh_sq(pre.clone());
    let got = value
        .clone()
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    let grads = value.sum().backward();
    let grad = pre
        .grad(&grads)
        .expect("grad succeeds")
        .into_data()
        .try_to_vec::<f32>()
        .expect("try_to_vec succeeds");
    for (i, x) in xs.iter().enumerate() {
        assert!(got[i].is_finite(), "x={x}: {}", got[i]);
        // d/dx log(1 - tanh²x) = -2 tanh x, which saturates at ±2.
        assert!(
            grad[i].is_finite() && grad[i].abs() <= 2.0 + 1e-5,
            "x={x}: grad {}",
            grad[i]
        );
        assert_eq!(got[i].to_bits(), naive[i].to_bits(), "x={x}");
        if *x < -44.36 {
            let asymptote = 2.0 * consts::LN_2 + 2.0 * x;
            assert!(
                (got[i] - asymptote).abs() <= asymptote.abs() * 1e-6,
                "x={x}"
            );
            assert_eq!(grad[i], 2.0, "x={x}");
        }
    }
}

/// The tanh change-of-variables Jacobian ([`log_one_minus_tanh_sq`]) is this module's most
/// error-prone expression and the one the module header calls load-bearing, yet a sign or factor
/// slip in it does not crash — it just shifts `logπ` smoothly and mis-tunes the auto-α. Pin it
/// three ways: against the NAIVE `ln(1 - tanh²x)` on the band where the naive form is still
/// accurate, against the saturated asymptote `2ln2 - 2|x|` where the naive form underflows to
/// `-inf` (exactly the collapse the stable form exists to avoid), and on the reduction AXIS —
/// `sac_c_sample` sums it over the ACTION dim, one correction per batch row.
#[test]
fn tanh_jacobian_matches_the_naive_form_and_survives_saturation() {
    let device = backend::device();

    // |x| <= 3: the naive form is an independent oracle here (it only loses precision as
    // `1 - tanh²x` cancels, which is why the tolerance is 1e-4 rather than 1e-6 at the edges).
    let xs: Vec<f32> = (-30..=30).map(|i| i as f32 / 10.0).collect();
    let rows = xs.len();
    let pre = Tensor::<2>::from_data(TensorData::new(xs.clone(), [rows, 1]), &device);
    let stable = objectives::log_one_minus_tanh_sq(pre)
        .into_data()
        .try_to_vec::<f32>()
        .expect("jacobian export");
    for (x, got) in xs.iter().zip(&stable) {
        let naive = (1.0 - x.tanh().powi(2)).ln();
        assert!(
            (naive - got).abs() < 1e-4,
            "stable log(1 - tanh²) at x={x}: {got} vs naive {naive}"
        );
    }

    // Saturation: the naive form really does blow up, and the stable form must not.
    assert!(
        (1.0f32 - 20.0f32.tanh().powi(2)).ln().is_infinite(),
        "premise of the stable form: the naive Jacobian underflows to -inf once tanh saturates"
    );
    let sat = vec![-20.0f32, -10.0, 10.0, 20.0];
    let pre = Tensor::<2>::from_data(TensorData::new(sat.clone(), [4, 1]), &device);
    let stable = objectives::log_one_minus_tanh_sq(pre)
        .into_data()
        .try_to_vec::<f32>()
        .expect("jacobian export");
    for (x, got) in sat.iter().zip(&stable) {
        assert!(
            got.is_finite(),
            "stable Jacobian must stay finite at x={x}: {got}"
        );
        let asymptote = 2.0 * consts::LN_2 - 2.0 * x.abs();
        assert!(
            (asymptote - got).abs() < 1e-3,
            "saturated Jacobian at x={x}: {got} vs asymptote {asymptote}"
        );
    }

    // Reduction axis + sign: `sum_dim(1)` leaves ONE term per batch row, and it is negative
    // (a squash only shrinks density), so SUBTRACTING it raises `logπ` — the sign the α update
    // rides on.
    let pre = Tensor::<2>::from_data(
        TensorData::new(vec![0.5f32, -0.5, 1.0, 2.0], [2, 2]),
        &device,
    );
    let per_row = objectives::log_one_minus_tanh_sq(pre)
        .sum_dim(1)
        .into_data()
        .try_to_vec::<f32>()
        .expect("jacobian export");
    assert_eq!(
        per_row.len(),
        2,
        "the Jacobian must be summed over act_dim, leaving one term per batch row"
    );
    for (i, row) in [[0.5f32, -0.5], [1.0f32, 2.0]].iter().enumerate() {
        let want: f32 = row.iter().map(|x| (1.0 - x.tanh().powi(2)).ln()).sum();
        assert!(
            (want - per_row[i]).abs() < 1e-4,
            "row {i} summed Jacobian: {} vs {want}",
            per_row[i]
        );
        assert!(
            per_row[i] < 0.0,
            "log(1 - tanh²) <= 0 everywhere: {}",
            per_row[i]
        );
    }
}

/// The normalized tanh log-probability is independent of a non-unit, asymmetric environment
/// action interval. The pre-tanh value and standardized noise are fixed, so changing the
/// affine can only change the executed action; the sampled entropy estimate `-log π_u(u)` must
/// remain identical.
#[test]
fn normalized_log_prob_ignores_non_unit_asymmetric_bounds() {
    let device = backend::device();
    let pre_values = vec![0.75f32];
    let pre_tanh = Tensor::<2>::from_data(TensorData::new(pre_values.clone(), [1, 1]), &device);
    let standardized_noise = Tensor::<2>::from_data(TensorData::new(pre_values, [1, 1]), &device);
    let log_std = Tensor::<2>::zeros([1, 1], &device);
    let (mid_a, half_a) = super::affine_tensors(&[-2.5], &[4.25], &device);
    let (mid_b, half_b) = super::affine_tensors(&[7.0], &[11.0], &device);

    let objectives::ContinuousSacSample {
        action: action_a,
        normalized_log_prob: log_prob_a,
    } = objectives::sac_c_from_pre_tanh(
        pre_tanh.clone(),
        standardized_noise.clone(),
        log_std.clone(),
        &mid_a,
        &half_a,
    );
    let objectives::ContinuousSacSample {
        action: action_b,
        normalized_log_prob: log_prob_b,
    } = objectives::sac_c_from_pre_tanh(pre_tanh, standardized_noise, log_std, &mid_b, &half_b);
    let action_a = action_a
        .into_data()
        .try_to_vec::<f32>()
        .expect("first executed action");
    let action_b = action_b
        .into_data()
        .try_to_vec::<f32>()
        .expect("second executed action");
    let log_prob_a = log_prob_a
        .into_data()
        .try_to_vec::<f32>()
        .expect("first normalized log-probability");
    let log_prob_b = log_prob_b
        .into_data()
        .try_to_vec::<f32>()
        .expect("second normalized log-probability");

    assert_ne!(
        action_a[0].to_bits(),
        action_b[0].to_bits(),
        "different environment bounds must change the executed action"
    );
    assert_eq!(
        log_prob_a[0].to_bits(),
        log_prob_b[0].to_bits(),
        "normalized log π_u(u) must not acquire an environment-affine Jacobian"
    );
    assert_eq!(
        (-log_prob_a[0]).to_bits(),
        (-log_prob_b[0]).to_bits(),
        "the sampled normalized entropy estimate must be bound-independent"
    );
}

/// The same invariant holds after summing over a multidimensional action vector and averaging
/// the sampled entropy estimate over rows. Bounds are non-unit and asymmetric in every case;
/// only the executed environment actions are allowed to move.
#[test]
fn normalized_multidimensional_entropy_ignores_affine_bound_changes() {
    let device = backend::device();
    let pre_values = vec![0.25f32, -0.75, 1.1, -1.2, 0.4, -0.2];
    let pre_tanh = Tensor::<2>::from_data(TensorData::new(pre_values.clone(), [2, 3]), &device);
    let standardized_noise = Tensor::<2>::from_data(TensorData::new(pre_values, [2, 3]), &device);
    let log_std = Tensor::<2>::zeros([2, 3], &device);
    let (mid_a, half_a) = super::affine_tensors(&[-2.0, -1.0, -3.0], &[4.0, 3.0, 5.0], &device);
    let (mid_b, half_b) = super::affine_tensors(&[10.0, -7.0, 2.0], &[12.0, 5.0, 10.0], &device);

    let objectives::ContinuousSacSample {
        action: action_a,
        normalized_log_prob: log_prob_a,
    } = objectives::sac_c_from_pre_tanh(
        pre_tanh.clone(),
        standardized_noise.clone(),
        log_std.clone(),
        &mid_a,
        &half_a,
    );
    let objectives::ContinuousSacSample {
        action: action_b,
        normalized_log_prob: log_prob_b,
    } = objectives::sac_c_from_pre_tanh(pre_tanh, standardized_noise, log_std, &mid_b, &half_b);
    let action_a = action_a
        .into_data()
        .try_to_vec::<f32>()
        .expect("first multidimensional action");
    let action_b = action_b
        .into_data()
        .try_to_vec::<f32>()
        .expect("second multidimensional action");
    let log_prob_a = log_prob_a
        .into_data()
        .try_to_vec::<f32>()
        .expect("first multidimensional normalized log-probability");
    let log_prob_b = log_prob_b
        .into_data()
        .try_to_vec::<f32>()
        .expect("second multidimensional normalized log-probability");

    assert_ne!(
        action_a, action_b,
        "environment affine bounds must change executed actions"
    );
    assert_eq!(
        log_prob_a
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        log_prob_b
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        "multidimensional normalized log π_u(u) must be bound-independent"
    );
    let entropy_a = -log_prob_a.iter().sum::<f32>() / log_prob_a.len() as f32;
    let entropy_b = -log_prob_b.iter().sum::<f32>() / log_prob_b.len() as f32;
    assert_eq!(
        entropy_a.to_bits(),
        entropy_b.to_bits(),
        "multidimensional sampled entropy must remain in normalized coordinates"
    );
}

/// The default continuous SAC temperature target is explicitly `-act_dim` in normalized
/// coordinates, regardless of non-unit/asymmetric environment bounds.
#[test]
fn continuous_target_entropy_is_normalized_minus_act_dim() {
    let _guard = crate::test_rng_guard();
    let config = super::tiny_config();
    let act_dim = 3;
    let meta = ContinuousHostMeta::new(act_dim, vec![-2.0, -1.0, -3.0], vec![4.0, 3.0, 5.0]);
    let agent = Sac::<Continuous>::new(&config, 2, meta, &backend::device());
    assert_eq!(
        agent.learner.target_entropy().to_bits(),
        (-(act_dim as f32)).to_bits(),
        "continuous target entropy is -act_dim for normalized u coordinates"
    );
}

/// SAC's resume must restore the whole LEARNER. The actor loss is backprop through Q, so an
/// actor restored against a randomly-initialised critic is optimised toward a random value
/// function — which is what a checkpoint holding only `policy.*` produced. Train, save, then
/// resume into a run whose warmup condition blocks every update (so the loaded state is untouched) and
/// assert the critics, the Polyak TARGET (a lag of the critic, not a copy) and the tuned
/// temperature all came back — with a cold run as the contrast, so the test cannot pass by
/// accident: cold and resumed share a seed, so they are byte-identical unless the load did work.
#[test]
fn sac_resume_restores_the_critics_target_and_temperature() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let make_env = |seed: u64| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let ck = dir.path().join("checkpoints");
    fs::create_dir_all(&ck).expect("create_dir_all succeeds");

    // A trained agent (20 iterations of tiny_config is plenty to move Q, its target and α off
    // their initial values), saved through the real save path.
    let (_, trained, _) = sac_continuous::sac_run::<Continuous, _, _>(
        &super::tiny_config(),
        &make_env,
        None,
        None,
        1,
    )
    .expect("sac_run succeeds");
    let write_directory =
        WriteDirectory::open(&ck, "SAC checkpoint").expect("WriteDirectory::open succeeds");
    let saved = trained
        .learner
        .save_state(&write_directory)
        .expect("save_state succeeds");
    for f in [
        "critic_state.bpk",
        "critic_optim.bpk",
        "target_q.safetensors",
        "sac_state.json",
    ] {
        assert!(
            saved.contains(&f.to_string()) && ck.join(f).is_file(),
            "the SAC checkpoint must carry {f} — without it a resume cold-starts the learner"
        );
    }
    assert_ne!(
        critic_probe(trained.learner.live_critic()),
        critic_probe(trained.learner.target_critic()),
        "premise: after training the Polyak target LAGS the live critic, so restoring it by \
             re-cloning Q would be wrong"
    );

    // Resume into a run that collects one step and updates ZERO times (warmup 8 > total_steps 1),
    // so what we read back is exactly what was loaded.
    let frozen = SacConfig {
        iterations: 1,
        ..super::tiny_config()
    };
    let (_, resumed, _) =
        sac_continuous::sac_run::<Continuous, _, _>(&frozen, &make_env, None, Some(dir.path()), 1)
            .expect("sac_run succeeds");
    let (_, cold, _) =
        sac_continuous::sac_run::<Continuous, _, _>(&frozen, &make_env, None, None, 1)
            .expect("sac_run succeeds");

    assert_ne!(
        critic_probe(cold.learner.live_critic()),
        critic_probe(trained.learner.live_critic()),
        "premise: a cold start's critic differs from the trained one"
    );
    assert_eq!(
        critic_probe(resumed.learner.live_critic()),
        critic_probe(trained.learner.live_critic()),
        "resume must restore the twin critics (it restored only the actor before)"
    );
    assert_eq!(
        critic_probe(resumed.learner.target_critic()),
        critic_probe(trained.learner.target_critic()),
        "resume must restore the Polyak target, not re-clone it from the live critic"
    );
    assert_eq!(
        resumed.learner.log_alpha(),
        trained.learner.log_alpha(),
        "resume must continue from the TUNED temperature, not snap back to init_alpha"
    );
    assert_ne!(
        cold.learner.log_alpha(),
        trained.learner.log_alpha(),
        "premise: the temperature moved during training"
    );
}

/// A checkpoint carrying `replay.json` resumes past warmup with the saved ring and step
/// count, so the first resumed iteration already learns; without it warmup holds
/// updates off while the empty ring refills.
#[test]
fn sac_resume_restores_the_replay_and_skips_the_refill() {
    let _guard = crate::test_rng_guard();
    let make_env = |seed: u64| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let ck = dir.path().join("checkpoints");
    fs::create_dir_all(&ck).expect("create_dir_all succeeds");
    let (_, trained, _, replay, _, _) = trainer::sac_run_measured::<Continuous, _, _>(
        &super::tiny_config(),
        &make_env,
        None,
        None,
        1,
        None,
    )
    .expect("sac_run_measured succeeds");
    assert_eq!((replay.collected_steps, replay.replay.len()), (20, 20));
    let write_directory =
        WriteDirectory::open(&ck, "SAC checkpoint").expect("WriteDirectory::open succeeds");
    trained
        .learner
        .save_state(&write_directory)
        .expect("save_state succeeds");

    let frozen = SacConfig {
        iterations: 1,
        ..super::tiny_config()
    };
    let (refilled, ..) =
        sac_continuous::sac_run::<Continuous, _, _>(&frozen, &make_env, None, Some(dir.path()), 1)
            .expect("sac_run succeeds");
    assert_eq!(
        refilled.losses,
        [0.0],
        "premise: without replay.json warmup keeps updates off"
    );

    assert!(
        checkpoint::save_transition_replay_if_within_limit(
            &replay.replay.snapshot(20),
            &write_directory.file("replay.json").expect("file succeeds"),
        )
        .expect("save_transition_replay_if_within_limit succeeds")
    );
    let (resumed, _, _, resumed_replay, _, _) = trainer::sac_run_measured::<Continuous, _, _>(
        &frozen,
        &make_env,
        None,
        Some(dir.path()),
        1,
        None,
    )
    .expect("sac_run_measured succeeds");
    assert_ne!(
        resumed.losses[0], 0.0,
        "restoring the ring and step count starts learning immediately"
    );
    assert_eq!(
        (resumed_replay.collected_steps, resumed_replay.replay.len()),
        (21, 21)
    );
}

/// A population member that copies another's learning state acts and learns exactly as
/// its donor from then on: same greedy action, same update loss, same action after it. The
/// update's reparameterization noise comes from Burn's process-global RNG, so both updates
/// start from the same backend seed, as they do from the same host RNG.
#[test]
fn a_member_copy_acts_and_learns_exactly_as_its_donor() {
    let _guard = crate::test_rng_guard();
    let make_env = |seed: u64| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let run = |seed: u64| {
        trainer::sac_run_measured::<Continuous, _, _>(
            &SacConfig {
                seed,
                ..super::tiny_config()
            },
            &make_env,
            None,
            None,
            1,
            None,
        )
        .expect("sac_run_measured succeeds")
    };
    let (_, mut donor, _, replay, _, _) = run(3);
    let (_, mut recipient, ..) = run(4);
    let observation = [0.3f32, -0.4, 0.5];
    assert_ne!(
        recipient
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds"),
        donor
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds"),
        "premise: two seeds train two different policies"
    );

    recipient.learner.copy_learning_state_from(&donor.learner);
    assert_eq!(
        recipient
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds"),
        donor
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds")
    );
    assert_eq!(recipient.learner.log_alpha(), donor.learner.log_alpha());
    let update = |sac: &mut Sac<Continuous>| {
        backend::device().seed(9);
        sac.learner
            .try_update(&replay.replay, &mut StdRng::seed_from_u64(9))
            .expect("try_update succeeds");
        let (loss, _) = sac.learner.take_health().expect("take_health succeeds");
        loss.expect("one update ran")
    };
    let donor_loss = update(&mut donor);
    let recipient_loss = update(&mut recipient);
    assert_eq!(recipient_loss.to_bits(), donor_loss.to_bits());
    assert_eq!(
        recipient
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds"),
        donor
            .learner
            .greedy_action(&observation)
            .expect("greedy_action succeeds")
    );
}

/// The clipped double-Q at one fixed `(s, a)` — a cheap fingerprint of a twin critic's weights.
#[must_use]
fn critic_probe(critic: &QSAEnsemble) -> Vec<f32> {
    let device = backend::device();
    let s = Tensor::<2>::from_data(TensorData::new(vec![0.3f32, -0.4, 0.5], [1, 3]), &device);
    let a = Tensor::<2>::from_data(TensorData::new(vec![0.25f32], [1, 1]), &device);
    nets::ensemble_min(&critic.forward_all(s, a))
        .into_data()
        .try_to_vec::<f32>()
        .expect("critic probe export")
}

/// `sac_state.json` is a REQUIRED resume artefact, so it earns the same crash-safety as every
/// other one: staged to a `-tmp` sibling, then renamed into place. The crash is simulated the way
/// [`crate::toolkit::checkpoint`]'s own test simulates it — a directory squatting on the staging
/// path makes the write fail — and the PREVIOUS temperature must survive. A bare
/// `fs::write(path, ..)` would instead succeed here, and on a real kill / ENOSPC would leave a
/// truncated `sac_state.json` that permanently breaks `--resume` for that run dir.
#[test]
fn saving_the_sac_scalars_cannot_clobber_the_previous_checkpoint() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("sac_state.json");
    checkpoint_adapter::save_scalars(
        SacScalars {
            schema_version: SAC_STATE_SCHEMA_VERSION,
            log_alpha: -1.5,
        },
        &path,
    )
    .expect("seed the previous checkpoint");
    fs::create_dir(checkpoint::staging_path(&path)).expect("block the staging write");

    let result = checkpoint_adapter::save_scalars(
        SacScalars {
            schema_version: SAC_STATE_SCHEMA_VERSION,
            log_alpha: 0.25,
        },
        &path,
    );
    assert!(result.is_err(), "a blocked write must surface as an error");
    assert_eq!(
        checkpoint_adapter::load_scalars(&path)
            .expect("previous scalars still decodable")
            .log_alpha,
        -1.5,
        "an interrupted save must leave the PREVIOUS sac_state.json, not a truncated one"
    );
}

/// `exp(log_alpha)` is the live temperature, so a finite log value above `f32`'s range would train
/// on an infinite entropy weight.
#[test]
fn loading_sac_scalars_rejects_a_log_alpha_whose_temperature_overflows() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("sac_state.json");
    checkpoint_adapter::save_scalars(
        SacScalars {
            schema_version: SAC_STATE_SCHEMA_VERSION,
            log_alpha: 100.0,
        },
        &path,
    )
    .expect("save_scalars succeeds");
    let error = checkpoint_adapter::load_scalars(&path).expect_err("load_scalars is refused");
    assert!(
        matches!(&error, crate::OniroError::ArtifactCompatibility(message) if message.contains("log_alpha")),
        "{error:?}"
    );
}

#[test]
fn loading_sac_scalars_rejects_oversized_json() {
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let path = dir.path().join("sac_state.json");
    File::create(&path)
        .expect("File::create succeeds")
        .set_len(run_metadata::MAX_SMALL_JSON_ARTIFACT_BYTES + 1)
        .expect("set_len succeeds");
    let error = checkpoint_adapter::load_scalars(&path).expect_err("load_scalars is refused");
    assert!(error.to_string().contains("read limit"));
}

/// `--resume` on a checkpoint holding only the three `policy*` artefacts must name the missing
/// artefact instead of reaching Burn's record loader, which reports only
/// `record load failed: FileNotFound(..)` with no path or artefact name. [`require_artefacts`] runs
/// before the first loader, which is also why placeholder files suffice here: nothing is decoded,
/// so this pins the pre-flight AND its wiring into [`sac_run`]'s resume branch rather than the
/// helper alone.
#[test]
fn resuming_an_actor_only_checkpoint_names_the_missing_artefact() {
    let _guard = crate::test_rng_guard(); // `sac_run` builds the agent (global Flex seed RNG)
    let dir = tempfile::tempdir().expect("tempdir succeeds");
    let ck = dir.path().join("checkpoints");
    fs::create_dir_all(&ck).expect("create_dir_all succeeds");
    for name in &CHECKPOINT_ARTEFACTS[..3] {
        fs::write(ck.join(name), b"").expect("write succeeds");
    }

    let make_env = |seed: u64| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let Err(err) = sac_continuous::sac_run::<Continuous, _, _>(
        &super::tiny_config(),
        &make_env,
        None,
        Some(dir.path()),
        1,
    ) else {
        panic!("an actor-only checkpoint must be refused, not half-restored");
    };
    let crate::OniroError::InvalidConfig(message) = &err else {
        panic!("expected an InvalidConfig naming the missing artefact, got {err:?}");
    };
    assert!(
        message.contains("critic_state.bpk"),
        "the error must NAME the artefact that is missing: {message}"
    );
    assert!(
        message.contains("resume needs all 7 artefacts"),
        "the error must list the full artefact set: {message}"
    );

    // The guard rejects INCOMPLETE sets, not every set: fill the rest and it passes.
    for rest in &CHECKPOINT_ARTEFACTS[3..] {
        fs::write(ck.join(rest), b"").expect("write succeeds");
    }
    checkpoint_adapter::require_artefacts(&ck)
        .expect("a complete artefact set must clear the pre-flight");
}

/// The step-at-a-time [`SacContinuousStepTrainer`] is byte-for-byte equivalent to driving
/// [`sac_run`] to completion: same backend seed, same env-generic factory, same
/// training RNG seed => identical per-`iter` loop body, same RNG order (warmup randoms → replay
/// pushes → `updates_per_iter` `SacLearner::update` sample draws), same collection curve. This is the
/// behaviour-preservation LOCK for the SAC web step API — if `step`'s body diverges from
/// `sac_run`'s while-body (a reordered RNG draw, a different boundary/warmup rule, a
/// dropped update) the `mean_returns` curves diverge and this fails. Mirrors
/// `reinforce/reinforce_step_trainer.rs`'s `reinforce_stepper_matches_run`.
#[test]
fn sac_continuous_stepper_matches_run() {
    // Burn's Flex backend keeps a PROCESS-GLOBAL seed RNG that BOTH the weight init and the
    // training/optimiser path consume, so a concurrent lib-test thread would desync the two
    // paths — hold the crate-wide guard for the whole comparison. Both paths re-seed the
    // backend to `config.seed` at the top of their setup (`sac_run` and
    // `SacContinuousStepTrainer::try_new` both call `TmBackend::seed` first), and both build the
    // SAME env-generic factory, so their global-RNG streams and env RNG streams are identical
    // by construction.
    let _guard = crate::test_rng_guard();
    let config = super::tiny_config();
    let make_env = |seed: u64| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum);
    let num_envs = 2;

    // Path 1: the native bespoke loop (its own `TmBackend::seed` + RNG seed at setup).
    let reference = sac_continuous::train_sac_continuous(&config, &make_env, num_envs)
        .expect("train_sac_continuous succeeds");

    // Path 2: the same run driven one iteration at a time by the stepper (same factory, wrapped
    // in the `Box` the stepper now owns for its display fleet).
    let make_env_box: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> = Box::new(make_env);
    let mut stepper = SacContinuousStepTrainer::try_new(&config, make_env_box, num_envs, false)
        .expect("SacContinuousStepTrainer::try_new succeeds");
    while !stepper.finished() {
        stepper.step().expect("step succeeds");
    }

    assert_eq!(
        reference.mean_returns.len(),
        stepper.mean_returns().len(),
        "stepper produced a different number of iterations than sac_run \
             ({} vs {})",
        stepper.mean_returns().len(),
        reference.mean_returns.len(),
    );
    assert_eq!(
        reference.mean_returns.as_slice(),
        stepper.mean_returns(),
        "SacContinuousStepTrainer::step mean-return curve diverged from sac_run's \
             (its body must match the native per-iter loop exactly — same RNG order, same warmup \
             warmup condition, same autoreset, same update count)"
    );
    assert_eq!(
        stepper.updates(),
        config.iterations,
        "stepper should report one update per iteration"
    );
    // The 20-step cap ends each lane's only episode in the last of the 20 iterations, so the
    // browser's score curve holds that one completed return, not the 19 running partials before it.
    assert_eq!(
        stepper.episode_returns(),
        &stepper.mean_returns()[config.iterations - 1..],
        "episode_returns must hold only iterations in which an episode ended"
    );
}

#[test]
fn sac_browser_measurement_preserves_updates_and_eval_interval_cadence() {
    use rand::RngExt;
    let _guard = crate::test_rng_guard();
    let mut config = super::tiny_config();
    config.iterations = 3;
    config.eval_every = 2;
    let run = |measure: bool| {
        let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> =
            Box::new(|seed| Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum));
        let mut stepper = SacContinuousStepTrainer::try_new(&config, make_env, 2, measure)
            .expect("SacContinuousStepTrainer::try_new succeeds");
        let mut updates = Vec::new();
        let mut events = Vec::new();
        while !stepper.finished() {
            let update = stepper
                .step()
                .expect("step succeeds")
                .expect("the inner value is present");
            updates.push((update.mean_return, update.loss, update.aux.clone()));
            if measure {
                let is_boundary =
                    stepper.updates().is_multiple_of(config.eval_every) || stepper.finished();
                if is_boundary {
                    let count = stepper.updates();
                    stepper.step().expect_err("step is refused");
                    assert_eq!(stepper.updates(), count);
                    events.push(
                        stepper
                            .take_smoothness_event()
                            .expect("take_smoothness_event succeeds"),
                    );
                } else {
                    assert!(stepper.take_smoothness_event().is_none());
                }
            } else {
                assert!(stepper.take_smoothness_event().is_none());
            }
        }
        (updates, events, stepper.rng.random::<u64>())
    };
    let plain = run(false);
    let measured = run(true);
    assert_eq!(measured.0, plain.0);
    assert_eq!(measured.2, plain.2);
    assert_eq!(
        measured.1.iter().map(MetricEvent::step).collect::<Vec<_>>(),
        [1, 2]
    );
}

/// The decoupled real-time DISPLAY view for SAC-continuous: after a few training iterations (so
/// the policy isn't pure init), `display_step(m, steps)` returns exactly `m` observation rows,
/// each a finite Pendulum obs vector — and it does NOT advance training (the update count is
/// unchanged around the call). Built through the same `build_step_trainer` path the browser uses,
/// so it exercises the real `Box<make_env>` wiring end-to-end (display envs lazily built from the
/// owned factory). Mirrors `ppo.rs`'s `ppo_display_step_yields_greedy_envs`.
#[test]
fn sac_continuous_display_step_yields_greedy_envs() {
    let _guard = crate::test_rng_guard(); // serialise on the global Flex seed RNG
    let mut cfg = RunConfig::default();
    cfg.train.algo = "sac".to_string(); // the `sac` family dispatches to continuous SAC on a continuous env
    cfg.train.env = "pendulum".to_string();
    cfg.run.seed = 7;
    cfg.run.steps = 20; // plenty of head-room for the ~3 warm-up iterations below
    cfg.sac.hidden = 32;
    cfg.sac.replay_cap = 1_000;
    cfg.sac.batch_size = 8;
    cfg.sac.warmup_steps = 8;
    cfg.sac.max_episode_steps = 20;
    cfg.sac.eval_max_steps = 20;
    cfg.sac.eval_every = 1000; // no periodic eval within the warm-up

    // `build_step_trainer` returns `Box<dyn StepTrainer>`, so `display_step` goes through the trait.
    let mut trainer = crate::build_step_trainer(&cfg).expect("build_step_trainer succeeds");

    // Step a few iterations so the policy has moved off its random init (not required for the
    // shape/finiteness assertions, but exercises the "improving policy" intent of the API).
    for _ in 0..3 {
        trainer.step().expect("step succeeds");
    }

    // display_step must NOT advance training — capture the update count around the call.
    let updates_before = trainer.updates();
    let obs = trainer.display_step(4, 1).expect("display step").to_vec();
    let updates_after = trainer.updates();

    assert_eq!(
        obs.len(),
        4,
        "display_step(4, _) must return one row per requested env"
    );
    for o in &obs {
        assert_eq!(o.len(), 3, "pendulum obs_dim is 3");
        assert!(
            o.iter().all(|x| x.is_finite()),
            "display observations must be finite"
        );
    }
    assert_eq!(
        updates_before, updates_after,
        "display_step must be decoupled from training — the update count must not change"
    );

    // A second call at the same `m` reuses the fleet (no growth) and still returns 4 finite rows.
    let obs2 = trainer.display_step(4, 2).expect("display step").to_vec();
    assert_eq!(obs2.len(), 4);
    for o in &obs2 {
        assert_eq!(o.len(), 3);
        assert!(o.iter().all(|x| x.is_finite()));
    }
}

#[test]
#[cfg(not(feature = "wedge"))]
fn sac_display_factory_failure_returns_the_factory_error() {
    let _guard = crate::test_rng_guard();
    let config = super::tiny_config();
    let make_env: Box<dyn Fn(u64) -> crate::Result<ContinuousEnvSelected>> = Box::new(|seed| {
        if seed == 10_000 {
            Err(crate::OniroError::Component(
                "synthetic display factory failure".to_string(),
            ))
        } else {
            Pendulum::try_new(seed).map(ContinuousEnvSelected::Pendulum)
        }
    });
    let mut stepper = SacContinuousStepTrainer::try_new(&config, make_env, 1, false)
        .expect("SacContinuousStepTrainer::try_new succeeds");

    let error = stepper
        .display_step(1, 1)
        .expect_err("a display setup failure is an error");
    assert!(
        error
            .to_string()
            .contains("synthetic display factory failure"),
        "display setup failures surface the factory error: {error}"
    );
}

/// The continuous half of
/// `crate::sac::tests::sac_direct_entries_enter_through_the_runtime_context` — every direct
/// continuous-SAC entry point enters through the private [`crate::runtime::RuntimeContext`],
/// which adopts the runtime lease (one guard), so a held family context refuses all three with
/// the exact same `Busy` before any env work.
#[test]
fn continuous_direct_entries_enter_through_the_runtime_context() {
    let _guard = crate::test_rng_guard(); // serialise on the process-wide runtime lease
    let config = SacConfig::default();
    let context = loop {
        match RuntimeContext::for_family_training(config.seed) {
            Ok(context) => break context,
            Err(crate::OniroError::Busy) => {
                // Tolerate a transient hold by a fail-fast lib test that does not take
                // `test_rng_guard` (see `crate::runtime::context::tests`).
                thread::sleep(Duration::from_millis(1));
            }
            Err(other) => panic!("context acquisition must only fail Busy, got: {other}"),
        }
    };

    let constructed = Cell::new(0usize);
    let make_env = |seed: u64| {
        constructed.set(constructed.get() + 1);
        Pendulum::try_new(seed)
    };

    let busy = sac_continuous::train_sac_continuous(&config, &make_env, 2)
        .expect_err("a held context must refuse a second direct run");
    assert!(matches!(busy, crate::OniroError::Busy));
    assert_eq!(
        busy.to_string(),
        "oniro runtime is busy",
        "busy semantics (including the message) must not change"
    );
    assert!(matches!(
        sac_continuous::run_sac_continuous(
            &config,
            &make_env,
            Path::new("no-such-ckpt-dir"),
            None,
            2
        ),
        Err(crate::OniroError::Busy)
    ));
    assert!(matches!(
        sac_continuous::eval_sac_continuous(&config, &make_env, Path::new("no-such-ckpt-dir"), 1),
        Err(crate::OniroError::Busy)
    ));
    assert_eq!(constructed.get(), 0, "Busy must precede env construction");
    drop(context);
}

/// Under reward normalization the replay stores the normalized training reward, while the
/// reported collection return (completed and running) stays in raw env units.
#[test]
fn collect_iter_reports_raw_returns_under_reward_normalization() {
    use crate::algo_env::ContinuousGymEnvs;
    use crate::toolkit::lanes::NormLayers;
    use gymnasium::Env;
    use gymnasium::envs::{PendulumConfig, PendulumEnv};

    let _guard = crate::test_rng_guard();
    let config = SacConfig {
        max_episode_steps: 4,
        ..super::tiny_config()
    };
    let meta = ContinuousHostMeta::new(1, vec![-2.0], vec![2.0]);
    let agent = Sac::<Continuous>::new(&config, 3, meta, &backend::device());
    let collect = |norm: Option<NormLayers>| {
        let envs = (0..2)
            .map(|seed| {
                PendulumEnv::new(PendulumConfig::default().with_seed(seed))
                    .expect("PendulumEnv::new succeeds")
            })
            .collect();
        let mut lanes = Lanes::gym_continuous(ContinuousGymEnvs::Pendulum(envs), norm)
            .expect("Lanes::gym_continuous succeeds");
        let mut obs_state = lanes.reset_all().expect("reset_all succeeds");
        let (mut steps, mut ep_ret, mut total) = (vec![0usize; 2], vec![0.0f32; 2], 0usize);
        let mut replay = TransitionReplay::new(64, 3, 1);
        let mut rng = StdRng::seed_from_u64(9);
        let means: Vec<f32> = (0..10)
            .map(|_| {
                agent
                    .collect_iter(CollectionState {
                        lanes: &mut lanes,
                        obs_state: &mut obs_state,
                        steps: &mut steps,
                        ep_ret: &mut ep_ret,
                        total_steps: &mut total,
                        replay: &mut replay,
                        rng: &mut rng,
                        measurements: None,
                    })
                    .expect("collect_iter succeeds")
            })
            .collect();
        (replay.sample(16, &mut rng).rew, means)
    };
    let (raw_replay, raw_means) = collect(None);
    let (normalized_replay, normalized_means) = collect(Some(NormLayers {
        obs: false,
        reward: true,
        epsilon: 1e-8,
        reward_gamma: 0.99,
    }));
    assert_ne!(raw_replay, normalized_replay);
    assert_eq!(normalized_means, raw_means);
}
