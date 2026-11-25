//! THE structured-observation data contract.
//!
//! The flat `Vec<f32>` payload stays the ONLY wire/storage format: an observation with
//! structure is its components' flat encodings CONCATENATED IN DECLARATION ORDER into
//! one `[len × flat_dim]` f32 row — the `DictSpace` flat+offsets pattern. [`ObsLayout`] is an
//! out-of-band ORDERED DESCRIPTOR over that payload; it never changes a byte of it. Replay
//! (`validate_replay`, `TransitionReplay`), the device ring (slot-index-only), the
//! checkpoint schema, and the browser bridge therefore need NO migration: a structured
//! observation is just a flat observation whose width happens to be `flat_dim()`.
//!
//! The descriptor is ENV-DERIVED, never configuration: like `obs_dim` / `n_actions` /
//! `pixel` (the `dreamer_semantics` pin — no TOML key may set env-derived runtime
//! shapes), a layout is produced by the env adapter that knows its observation, not by
//! a config file. The single-`State` layout is the degenerate case: it is EXACTLY
//! the `obs_dim` world (`ObsLayout::state(d).flat_dim() == d`), so every flat env has a
//! layout without knowing it.
//!
//! DECLARED LIMITS (out of scope by design, not omission):
//! - The browser display bridge stays env-name-keyed (`scene_from_obs`) and does not
//!   consume layouts.
//! - The resident tier's two env surfaces stay disjoint (gymnasium's `ResidentDiscreteEnv`,
//!   which `wedge/exec.rs` extends as `ResidentDiscreteExt`, vs gymnasium's
//!   `ResidentPixelEnv`); neither is unified under a layout.
//! - Per-component normalization policy is future work — the frozen eval
//!   normalization (`EvalNormalizedEnv`) stays whole-vector.
//! - dtype is f32 across ALL components; pixel components are cast to f32 on ingest,
//!   exactly as `PixelCartPole` renders f32 grayscale frames.

use crate::OniroError;

/// One component of a structured observation: a flat state vector, or a stacked image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ObsComponent {
    /// A flat state vector of `dim` f32 features.
    State { dim: usize },
    /// A stacked image, flattened row-major as `channels × height × width` f32.
    Pixels {
        channels: usize,
        height: usize,
        width: usize,
    },
}

impl ObsComponent {
    /// Flat f32 length this component contributes to the payload. Checked multiply for
    /// `Pixels` (the `pixel_dims` overflow discipline); zero dims are refused because a
    /// zero-width component is invisible in the flat payload and can only hide a bug.
    pub fn flat_len(&self) -> crate::Result<usize> {
        match *self {
            Self::State { dim } => {
                if dim == 0 {
                    return Err(OniroError::Component(
                        "obs layout: State component dimension must be greater than zero"
                            .to_string(),
                    ));
                }
                Ok(dim)
            }
            Self::Pixels {
                channels,
                height,
                width,
            } => {
                if channels == 0 || height == 0 || width == 0 {
                    return Err(OniroError::Component(
                        "obs layout: Pixels component dimensions must all be greater than zero"
                            .to_string(),
                    ));
                }
                channels
                    .checked_mul(height)
                    .and_then(|pixels| pixels.checked_mul(width))
                    .ok_or_else(|| {
                        OniroError::Component(format!(
                            "obs layout: Pixels component {channels}×{height}×{width} overflows"
                        ))
                    })
            }
        }
    }
}

/// An ordered descriptor over the flat observation payload — see the module doc for
/// the full contract. Constructed once per env; the field is private so every layout
/// in existence has passed validation (non-empty, all component lengths nonzero, total
/// checked sum).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObsLayout {
    components: Vec<ObsComponent>,
}

impl ObsLayout {
    /// The degenerate single-`State` layout: a flat `obs_dim` observation.
    pub fn state(dim: usize) -> crate::Result<Self> {
        Self::try_new(vec![ObsComponent::State { dim }])
    }

    /// A single stacked-image layout (a `pixel = Some((c, h, w))` observation).
    pub fn pixels(channels: usize, height: usize, width: usize) -> crate::Result<Self> {
        Self::try_new(vec![ObsComponent::Pixels {
            channels,
            height,
            width,
        }])
    }

    /// Validating constructor: at least one component, every component length nonzero
    /// (via [`ObsComponent::flat_len`]), and a checked total.
    pub fn try_new(components: Vec<ObsComponent>) -> crate::Result<Self> {
        if components.is_empty() {
            return Err(OniroError::Component(
                "obs layout: a layout needs at least one component".to_string(),
            ));
        }
        let mut flat_dim = 0usize;
        for component in &components {
            let len = component.flat_len()?;
            flat_dim = flat_dim.checked_add(len).ok_or_else(|| {
                OniroError::Component("obs layout: total flat dimension overflows".to_string())
            })?;
        }
        Ok(Self { components })
    }

    /// Total flat f32 width of one observation — the width every host format
    /// (`validate_replay`, `TransitionReplay`, ring slots) already carries as `obs_dim`.
    #[cfg(test)]
    #[must_use]
    pub fn flat_dim(&self) -> usize {
        self.components
            .iter()
            .map(|component| component.flat_len().expect("validated layout"))
            .sum()
    }

    /// The components in declaration (= concatenation) order.
    #[cfg(test)]
    #[must_use]
    pub fn components(&self) -> &[ObsComponent] {
        &self.components
    }

    /// Start offset of each component within the flat payload, in component order.
    #[cfg(test)]
    #[must_use]
    pub fn offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.components.len());
        let mut offset = 0usize;
        for component in &self.components {
            offsets.push(offset);
            // Validated at construction; the sum cannot overflow.
            offset += component
                .flat_len()
                .expect("layout components are validated at construction");
        }
        offsets
    }

    /// Borrow component `i`'s slice of one flat observation row. The refusal NAMES the
    /// component index and expected/actual lengths. A silent short slice would smear one
    /// component into the next.
    #[cfg(test)]
    pub fn slice<'a>(&self, i: usize, flat: &'a [f32]) -> crate::Result<&'a [f32]> {
        let Some(component) = self.components.get(i) else {
            return Err(OniroError::Component(format!(
                "obs layout: component index {i} out of range (layout has {} components)",
                self.components.len()
            )));
        };
        if flat.len() != self.flat_dim() {
            return Err(OniroError::Component(format!(
                "obs layout: cannot slice component {i}: flat payload has {} values, layout expects {}",
                flat.len(),
                self.flat_dim()
            )));
        }
        let flat_len = |component: &ObsComponent| {
            component
                .flat_len()
                .expect("layout components are validated at construction")
        };
        let offset: usize = self.components[..i].iter().map(flat_len).sum();
        let len = flat_len(component);
        Ok(&flat[offset..offset + len])
    }

    /// `true` for the degenerate layout equal to a flat `obs_dim` observation.
    #[cfg(test)]
    #[must_use]
    pub fn is_single_state(&self) -> bool {
        matches!(self.components.as_slice(), [ObsComponent::State { .. }])
    }

    /// Version of the [`Self::canonical_json`] encoding. Bump it only with a change of that
    /// encoding: every persisted layout fingerprint is a digest of these exact bytes.
    pub const CANONICAL_SCHEMA_VERSION: u32 = 1;

    /// The layout's canonical JSON: compact, fixed key order, components in declaration order,
    /// for example `{"schema_version":1,"components":[{"kind":"state","dim":4}]}`.
    ///
    /// This is the persisted fingerprint's input (`meta.json` `obs_layout_fingerprint`,
    /// `docs/api_policy.md`), so it is written by hand rather than through a serializer whose
    /// map ordering could change with a dependency feature.
    #[must_use]
    pub fn canonical_json(&self) -> String {
        let components: Vec<String> = self
            .components
            .iter()
            .map(|component| match *component {
                ObsComponent::State { dim } => format!(r#"{{"kind":"state","dim":{dim}}}"#),
                ObsComponent::Pixels {
                    channels,
                    height,
                    width,
                } => format!(
                    r#"{{"kind":"pixels","channels":{channels},"height":{height},"width":{width}}}"#
                ),
            })
            .collect();
        format!(
            r#"{{"schema_version":{},"components":[{}]}}"#,
            Self::CANONICAL_SCHEMA_VERSION,
            components.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[must_use]
    fn mixed() -> ObsLayout {
        ObsLayout::try_new(vec![
            ObsComponent::State { dim: 4 },
            ObsComponent::Pixels {
                channels: 2,
                height: 16,
                width: 16,
            },
        ])
        .expect("valid mixed layout")
    }

    #[test]
    fn constructor_refuses_empty_zero_and_overflowing_layouts() {
        assert!(ObsLayout::try_new(vec![]).is_err(), "empty layout refused");
        assert!(ObsLayout::state(0).is_err(), "zero state dim refused");
        assert!(
            ObsLayout::pixels(2, 0, 16).is_err(),
            "zero pixel dim refused"
        );
        assert!(
            ObsLayout::pixels(usize::MAX, 2, 2).is_err(),
            "overflowing pixel product refused"
        );
        assert!(
            ObsLayout::try_new(vec![
                ObsComponent::State { dim: usize::MAX },
                ObsComponent::State { dim: 2 },
            ])
            .is_err(),
            "overflowing total refused"
        );
    }

    #[test]
    fn mixed_layout_flat_dim_offsets_and_slices_are_exact() {
        let layout = mixed();
        assert_eq!(layout.flat_dim(), 4 + 2 * 16 * 16);
        assert_eq!(layout.offsets(), vec![0, 4]);
        assert_eq!(layout.components().len(), 2);
        assert!(!layout.is_single_state());

        let flat: Vec<f32> = (0..layout.flat_dim()).map(|v| v as f32).collect();
        let state = layout.slice(0, &flat).expect("state slice");
        assert_eq!(state, &flat[0..4]);
        let pixels = layout.slice(1, &flat).expect("pixel slice");
        assert_eq!(pixels.len(), 512);
        assert_eq!(pixels[0], 4.0, "pixel slice starts right after the state");
    }

    /// The refusal names the component and the expected/actual lengths.
    #[test]
    fn slice_refusals_name_the_component_and_lengths() {
        let layout = mixed();
        let short = vec![0.0f32; 8];
        let error = layout.slice(1, &short).expect_err("short payload refused");
        let message = error.to_string();
        assert!(
            message.contains("component 1"),
            "names the component: {message}"
        );
        assert!(message.contains('8'), "names the actual length: {message}");
        assert!(
            message.contains("516"),
            "names the expected length: {message}"
        );

        let error = layout
            .slice(2, &vec![0.0f32; layout.flat_dim()])
            .expect_err("out-of-range component refused");
        assert!(error.to_string().contains("component index 2"));
    }

    /// Degenerate parity: the single-component layouts reproduce the flat widths
    /// exactly — `state(4)` is CartPole's `obs_dim`, `pixels(2, 16, 16)` is
    /// `PixelCartPole`'s stacked 2×16×16 = 512 observation.
    #[test]
    fn degenerate_layouts_match_the_flat_obs_dim_world() {
        let state = ObsLayout::state(4).expect("state layout");
        assert_eq!(state.flat_dim(), 4);
        assert!(state.is_single_state());
        assert_eq!(state.offsets(), vec![0]);

        let pixels = ObsLayout::pixels(2, 16, 16).expect("pixel layout");
        assert_eq!(pixels.flat_dim(), 512);
        assert!(!pixels.is_single_state());
    }

    /// The canonical encoding is a persisted fingerprint input: these bytes are frozen, and
    /// component order is part of them.
    #[test]
    fn canonical_json_is_frozen_and_order_sensitive() {
        assert_eq!(
            ObsLayout::state(4).expect("state layout").canonical_json(),
            r#"{"schema_version":1,"components":[{"kind":"state","dim":4}]}"#
        );
        assert_eq!(
            mixed().canonical_json(),
            r#"{"schema_version":1,"components":[{"kind":"state","dim":4},{"kind":"pixels","channels":2,"height":16,"width":16}]}"#
        );
        let reversed = ObsLayout::try_new(vec![
            ObsComponent::Pixels {
                channels: 2,
                height: 16,
                width: 16,
            },
            ObsComponent::State { dim: 4 },
        ])
        .expect("valid reversed layout");
        assert_ne!(reversed.canonical_json(), mixed().canonical_json());
        let value: serde_json::Value =
            serde_json::from_str(&mixed().canonical_json()).expect("canonical form is JSON");
        assert_eq!(value["components"][1]["channels"], 2);
    }
}
