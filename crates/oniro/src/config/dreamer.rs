use oniro_derive::ConfigSchema;
use serde::{Deserialize, Serialize};

/// Dreamer settings for `[dreamer]`, used when `train.algo = "dreamer"`. World-model and RSSM
/// options are in [`WorldModelSection`](crate::WorldModelSection).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, ConfigSchema)]
// Strict serde: this section's `ConfigSchema` publishes `"additionalProperties": false`, so a
// typo'd key must ERROR here rather than silently train at the default.
#[serde(default, deny_unknown_fields)]
pub struct DreamerSection {
    /// Imagination horizon; the critic bootstraps beyond it.
    #[param(range(1..=30))]
    pub imag_horizon: usize,
    /// Replay up to this many steps before each imagination root to recover the deployed policy’s
    /// recurrent depth. `0` (default) starts from one replayed observation at depth zero; positive
    /// values replay earlier observations through encoder → posterior → GRU. Both CPU and resident
    /// tiers read it; the resident tier uses seam-masked windows from its device ring. Experimental:
    /// actor and critic rates were tuned for `0`. In the continuous Pendulum solve, 5 of 11 late evals
    /// fell below -300 at prefix 19, versus 0 of 11 at prefix 0. Each depth adds one batched RSSM
    /// step. Run validation rejects values above `[world_model] window` on both tiers.
    #[param(range(0..=200))]
    pub imag_root_prefix: usize,
    /// Imagined trajectories per actor-critic update. CPU only. Resident Dreamer uses the same device
    /// minibatch as its world-model update, so `[world_model] batch_size` controls the batch.
    #[param(range(1..=1024))]
    pub imag_batch: usize,
    /// Actor Adam learning rate.
    #[param(range(0.000001..=0.01), step = 0.00001)]
    pub actor_lr: f64,
    /// Critic Adam learning rate.
    #[param(range(0.000001..=0.01), step = 0.00001)]
    pub critic_lr: f64,
    /// λ in the bootstrapped λ-returns.
    #[param(range(0.0..=1.0), step = 0.01)]
    pub lambda: f32,
    /// Initial actor entropy bonus; see `entropy_coef_end`.
    #[param(range(0.0..=0.1), step = 0.001)]
    pub entropy_coef: f32,
    /// Episodes collected and added to replay per round. CPU only. Resident collection uses a fixed
    /// on-device `rollout_steps` schedule.
    #[param(range(1..=100))]
    pub episodes_per_round: usize,
    /// World-model gradient steps per round. Both tiers read this. A resident iteration is one round.
    #[param(range(0..=500))]
    pub wm_steps_per_round: usize,
    /// Actor-critic updates per round, read by both tiers. Zero is rejected because it disables
    /// actor-critic training.
    #[param(range(1..=500))]
    pub ac_steps_per_round: usize,
    /// World-model gradient steps on the prefill buffer before online training. CPU only. Resident
    /// training prefills with random-action steps and has no separate pretrain phase.
    #[param(range(0..=2000), step = 10)]
    pub pretrain_wm_steps: usize,
    /// Evaluate the actor in the real environment after round 0, every later round whose
    /// zero-based index is a multiple of this value, and the last round; both tiers read this, and
    /// the resident tier counts iterations as rounds.
    #[param(range(1..=100))]
    pub eval_every: usize,
    /// Real-environment greedy episodes averaged per evaluation. CPU only. Resident evaluation runs one
    /// fixed-horizon rollout across all `num_envs` lanes.
    #[param(range(1..=100))]
    pub eval_episodes_real: usize,
    // --- stabilization toggles (see `crate::world_model`) ---
    /// EMA target-critic rate (`0.0` disables EMA; default `0.98` was the swept winner).
    #[param(range(0.0..=0.999), step = 0.005)]
    pub critic_ema_tau: f32,
    /// `0` or `1` selects a scalar critic. `>= 2` selects the DreamerV3 two-hot categorical critic. CPU
    /// only. Resident Dreamers force `value_bins = 0`.
    #[param(range(0..=255))]
    pub value_bins: usize,
    /// Symlog half-range for two-hot bins. Ignored by the scalar critic. CPU only. Resident trainers
    /// use a scalar head.
    #[param(range(1.0..=20.0), step = 0.5)]
    pub value_symlog_range: f32,
    /// Final entropy coefficient for linear decay from `entropy_coef`. Omit to keep it constant. CPU
    /// only. Resident trainers refuse training unless it matches `entropy_coef`.
    #[param(range(0.0..=0.1), step = 0.001)]
    pub entropy_coef_end: Option<f32>,
    /// Use return-EMA advantage scaling instead of per-batch z-normalization. CPU only. Resident
    /// imagination forces this off and keeps z-normalization.
    pub adv_return_ema: bool,
    /// Decay for the return-spread EMA, used only when `adv_return_ema` is enabled. CPU only. Resident
    /// trainers force that toggle off.
    #[param(range(0.0..=0.9999), step = 0.001)]
    pub return_ema_decay: f32,
    /// Continuous CPU Dreamer only. `false` uses score-function (REINFORCE-in-imagination); `true`
    /// uses dynamics-backprop (reparameterized/pathwise). Discrete Dreamer ignores this setting and
    /// uses score-function. Resident continuous Dreamer also ignores it and uses score-function.
    pub pathwise: bool,
    /// Continuous CPU Dreamer only. `false` uses soft expected prior latents; `true` uses
    /// straight-through hard samples matching world-model training. Discrete Dreamer ignores this
    /// setting and uses soft latents. Resident continuous Dreamer ignores the TOML field and uses
    /// soft latents by default; Rust `DreamerResidentConfig` can enable hard latents.
    pub imagine_hard_latent: bool,
    /// L2-norm clip applied to each continuous pathwise actor parameter's gradient separately. Omit
    /// for no clipping. Continuous CPU Dreamer only. Resident continuous actor uses bare Adam
    /// without clipping.
    #[param(range(0.1..=100.0), step = 0.1)]
    pub actor_grad_clip: Option<f32>,
    /// FIFO replay cap in episodes. Each new episode evicts the oldest when full. Omit to retain all
    /// episodes; preflight rejects an uncapped replay estimate over budget. On resume, a cap trims
    /// larger persisted replay to the newest episodes. CPU only. Resident training uses a
    /// fixed-capacity device ring and ignores this field.
    #[param(range(1..=100_000))]
    pub replay_capacity_episodes: Option<usize>,
}

impl DreamerSection {
    /// Validate the replay-prefix depth against the world-model training window it indexes.
    pub(crate) fn validate_world_model_window(&self, window: usize) -> crate::Result<()> {
        if self.imag_root_prefix > window {
            return Err(crate::OniroError::InvalidConfig(format!(
                "dreamer.imag_root_prefix ({}) must not exceed world_model.window ({window})",
                self.imag_root_prefix
            )));
        }
        Ok(())
    }
}

impl Default for DreamerSection {
    // MUST mirror `DreamerConfig::default()` (minus run-derived rounds/gamma/steps) so
    // a config without a `[dreamer]` section behaves identically to the defaults.
    fn default() -> Self {
        Self {
            imag_horizon: 5,
            imag_root_prefix: 0,
            imag_batch: 64,
            actor_lr: 4e-4,
            critic_lr: 4e-4,
            lambda: 0.95,
            entropy_coef: 1e-2,
            episodes_per_round: 6,
            wm_steps_per_round: 10,
            ac_steps_per_round: 12,
            pretrain_wm_steps: 150,
            eval_every: 4,
            eval_episodes_real: 8,
            critic_ema_tau: 0.98,
            value_bins: 0,
            value_symlog_range: 6.0,
            entropy_coef_end: None,
            adv_return_ema: false,
            return_ema_decay: 0.99,
            pathwise: false,
            imagine_hard_latent: false,
            actor_grad_clip: None,
            replay_capacity_episodes: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DreamerSection;

    #[test]
    fn replay_prefix_must_fit_world_model_window() {
        DreamerSection::default()
            .validate_world_model_window(1)
            .expect("default zero prefix fits the window");

        let section = DreamerSection {
            imag_root_prefix: 2,
            ..DreamerSection::default()
        };
        let error = section
            .validate_world_model_window(1)
            .expect_err("prefix cannot exceed its training window");
        assert!(matches!(error, crate::OniroError::InvalidConfig(_)));
        assert!(error.to_string().contains("world_model.window"));
    }
}
