//! Validate environment action dimensions and bounds before model allocation.

/// Validated action metadata crossing from an environment into a model
/// constructor.  This stays crate-private because it is a validation seam, not
/// a new public wire/API type.
#[derive(Debug, Clone)]
pub(crate) enum ActionSpec {
    Discrete {
        obs_dim: usize,
        hidden: usize,
        n_actions: usize,
    },
    Continuous {
        obs_dim: usize,
        hidden: usize,
        act_dim: usize,
        action_low: Vec<f32>,
        action_high: Vec<f32>,
    },
}

/// Validated model dimensions and bounds for a continuous action space.
pub(crate) struct ContinuousActionSpecParts {
    /// Number of observation values.
    pub(crate) obs_dim: usize,
    /// Width of the model's hidden layer.
    pub(crate) hidden: usize,
    /// Number of action coordinates.
    pub(crate) act_dim: usize,
    /// Lower bound for each action coordinate.
    pub(crate) action_low: Vec<f32>,
    /// Upper bound for each action coordinate.
    pub(crate) action_high: Vec<f32>,
}

impl ActionSpec {
    pub(crate) fn discrete(obs_dim: usize, hidden: usize, n_actions: usize) -> crate::Result<Self> {
        checked_dimension("observation", obs_dim)?;
        checked_dimension("hidden", hidden)?;
        checked_dimension("action count", n_actions)?;
        checked_product("observation × hidden", obs_dim, hidden)?;
        checked_product("hidden × action count", hidden, n_actions)?;
        Ok(Self::Discrete {
            obs_dim,
            hidden,
            n_actions,
        })
    }

    pub(crate) fn continuous(
        obs_dim: usize,
        hidden: usize,
        act_dim: usize,
        action_low: &[f32],
        action_high: &[f32],
    ) -> crate::Result<Self> {
        checked_dimension("observation", obs_dim)?;
        checked_dimension("hidden", hidden)?;
        checked_dimension("action", act_dim)?;
        checked_product("observation × hidden", obs_dim, hidden)?;
        checked_product("hidden × action", hidden, act_dim)?;
        checked_product("action × 2", act_dim, 2)?;
        if action_low.len() != act_dim || action_high.len() != act_dim {
            return Err(crate::OniroError::InvalidConfig(format!(
                "continuous action metadata has act_dim {act_dim}, low length {}, high length {}",
                action_low.len(),
                action_high.len()
            )));
        }
        let bounds = action_low.iter().zip(action_high).enumerate();
        for (index, (&low, &high)) in bounds {
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "continuous action bound {index} must be finite with low < high; got [{low}, {high}]"
                )));
            }
            if !(0.5 * (low + high)).is_finite() || !(0.5 * (high - low)).is_finite() {
                return Err(crate::OniroError::InvalidConfig(format!(
                    "continuous action bound {index} overflows its affine transform; got [{low}, {high}]"
                )));
            }
        }
        Ok(Self::Continuous {
            obs_dim,
            hidden,
            act_dim,
            action_low: action_low.to_vec(),
            action_high: action_high.to_vec(),
        })
    }

    pub(crate) fn into_discrete(self) -> crate::Result<(usize, usize, usize)> {
        match self {
            Self::Discrete {
                obs_dim,
                hidden,
                n_actions,
            } => Ok((obs_dim, hidden, n_actions)),
            Self::Continuous { .. } => Err(crate::OniroError::Component(
                "continuous action specification used as discrete".to_string(),
            )),
        }
    }

    pub(crate) fn into_continuous(self) -> crate::Result<ContinuousActionSpecParts> {
        match self {
            Self::Continuous {
                obs_dim,
                hidden,
                act_dim,
                action_low,
                action_high,
            } => Ok(ContinuousActionSpecParts {
                obs_dim,
                hidden,
                act_dim,
                action_low,
                action_high,
            }),
            Self::Discrete { .. } => Err(crate::OniroError::Component(
                "discrete action specification used as continuous".to_string(),
            )),
        }
    }
}

fn checked_dimension(name: &str, value: usize) -> crate::Result<()> {
    if value == 0 {
        return Err(crate::OniroError::InvalidConfig(format!(
            "{name} dimension must be greater than zero"
        )));
    }
    Ok(())
}

fn checked_product(name: &str, lhs: usize, rhs: usize) -> crate::Result<usize> {
    lhs.checked_mul(rhs).ok_or_else(|| {
        crate::OniroError::InvalidConfig(format!("{name} dimensions overflow: {lhs} × {rhs}"))
    })
}
