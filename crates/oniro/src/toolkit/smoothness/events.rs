//! Evaluation event alignment and interval event ordering.

use super::{EPISODE_COUNT_EVENT, EPISODE_EVENT, EVENT};
use std::collections::BTreeMap;

/// One evaluation episode's lane identity and summary values.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EpisodeRecord {
    pub(crate) lane: u32,
    pub(crate) episode: u32,
    pub(crate) values: BTreeMap<String, f64>,
}

/// An evaluation's pooled summary and its per-episode records, aligned with its returns.
#[derive(Debug, PartialEq)]
#[cfg_attr(
    not(any(feature = "gymnasium", test)),
    expect(
        dead_code,
        reason = "only the `gymnasium` feature and tests read these fields"
    )
)]
pub(crate) struct EvaluationSmoothness {
    /// Pooled metrics, when measurement produced a summary.
    pub(crate) pooled: Option<BTreeMap<String, f64>>,
    /// Lane-major episode records, when measurement tracked individual episodes.
    pub(crate) episodes: Option<Vec<EpisodeRecord>>,
}

/// Split an evaluation's measurement events into its pooled summary and its per-episode records,
/// refusing any stream not exactly aligned with its `returns` episodes: at most one pooled
/// [`EVENT`]; per-episode [`EPISODE_EVENT`]s only beside it, one per return, in the lane-major
/// order the returns use (`(0, 0)` first, then the next episode of the same lane or episode 0 of
/// the next lane); and at most one [`EPISODE_COUNT_EVENT`], equal to the return count. A stream
/// with neither records nor a count (a cell without episode accounting) yields no records.
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
#[expect(
    clippy::cast_sign_loss,
    reason = "Identity fields are finite integral f64 values in [0, u32::MAX] before conversion."
)]
pub(crate) fn split_evaluation_events(
    measured: Vec<crate::MetricEvent>,
    returns: usize,
) -> crate::Result<EvaluationSmoothness> {
    let refuse =
        |detail: String| crate::OniroError::Component(format!("evaluation smoothness {detail}"));
    let mut pooled = None;
    let mut count = None;
    let mut episodes: Vec<EpisodeRecord> = Vec::new();
    for event in measured {
        match event.name() {
            EVENT if pooled.is_none() => pooled = Some(event.values().clone()),
            EVENT => return Err(refuse("carries more than one summary".to_string())),
            EPISODE_COUNT_EVENT if count.is_none() => {
                count = Some(event.values().get("count").copied());
            }
            EPISODE_COUNT_EVENT => return Err(refuse("carries more than one count".to_string())),
            EPISODE_EVENT => {
                let mut values = event.values().clone();
                let mut identity = |key: &str| {
                    values
                        .remove(key)
                        .filter(|value| {
                            value.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(value)
                        })
                        .map(|value| value as u32)
                        .ok_or_else(|| refuse(format!("has an episode record without a {key}")))
                };
                let (lane, episode) = (identity("lane")?, identity("episode")?);
                episodes.push(EpisodeRecord {
                    lane,
                    episode,
                    values,
                });
            }
            other => return Err(refuse(format!("carries an unexpected event {other:?}"))),
        }
    }
    if count.is_some_and(|count| count != Some(returns as f64)) {
        return Err(refuse(format!(
            "counted {count:?} episodes for {returns} returns"
        )));
    }
    if episodes.is_empty() && count.is_none() {
        return Ok(EvaluationSmoothness {
            pooled,
            episodes: None,
        });
    }
    if pooled.is_none() || episodes.len() != returns {
        return Err(refuse(format!(
            "has {} episode records for {returns} returns",
            episodes.len()
        )));
    }
    let mut previous: Option<(u32, u32)> = None;
    for record in &episodes {
        let at = (record.lane, record.episode);
        let follows = match previous {
            None => at == (0, 0),
            Some((lane, episode)) => {
                episode.checked_add(1).map(|next| (lane, next)) == Some(at)
                    || lane.checked_add(1).map(|next| (next, 0)) == Some(at)
            }
        };
        if !follows {
            return Err(refuse(format!(
                "orders episode record {at:?} after {previous:?}, not lane-major"
            )));
        }
        previous = Some(at);
    }
    Ok(EvaluationSmoothness {
        pooled,
        episodes: Some(episodes),
    })
}

/// Place each interval's `action.smoothness` event directly after the family events of the same
/// step. Both inputs are step-ordered; family events win ties, so with no measurements the family
/// stream is returned unchanged.
#[cfg_attr(
    not(feature = "gymnasium"),
    expect(dead_code, reason = "only the `gymnasium` feature uses this item")
)]
#[must_use]
pub(crate) fn merge_interval_events(
    family: Vec<crate::MetricEvent>,
    measured: Vec<crate::MetricEvent>,
) -> Vec<crate::MetricEvent> {
    if measured.is_empty() {
        return family;
    }
    let mut merged = Vec::with_capacity(family.len() + measured.len());
    let mut measured = measured.into_iter().peekable();
    for event in family {
        while measured
            .peek()
            .is_some_and(|next| next.step() < event.step())
        {
            merged.extend(measured.next());
        }
        merged.push(event);
    }
    merged.extend(measured);
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toolkit::smoothness::ActionMeasurements;

    #[test]
    fn interval_events_follow_every_same_step_family_event() {
        let event = |step, name: &str| crate::MetricEvent::new(step, "train", name);
        let family = vec![
            event(0, "reward"),
            event(1, "reward"),
            event(1, "eval"),
            event(3, "reward"),
        ];
        let measured = vec![
            event(0, "action.smoothness"),
            event(1, "action.smoothness"),
            event(3, "action.smoothness"),
            event(4, "action.smoothness"),
        ];
        let merged = merge_interval_events(family.clone(), measured);
        let order: Vec<_> = merged.iter().map(|e| (e.step(), e.name())).collect();
        assert_eq!(
            order,
            [
                (0, "reward"),
                (0, "action.smoothness"),
                (1, "reward"),
                (1, "eval"),
                (1, "action.smoothness"),
                (3, "reward"),
                (3, "action.smoothness"),
                (4, "action.smoothness"),
            ]
        );
        assert_eq!(merge_interval_events(family.clone(), Vec::new()), family);
    }

    /// A collector's evaluation stream over `lanes`, each lane closing `episodes[lane]` episodes.
    #[must_use]
    fn evaluation_stream(episodes: &[usize]) -> Vec<crate::MetricEvent> {
        let mut measurements = ActionMeasurements::try_new(episodes.len(), None)
            .expect("ActionMeasurements::try_new succeeds")
            .with_episodes(64);
        for (lane, &count) in episodes.iter().enumerate() {
            for _ in 0..count {
                measurements
                    .record(lane, &[1.0], false)
                    .expect("record succeeds");
                measurements
                    .end_episode(lane)
                    .expect("end_episode succeeds");
            }
        }
        let mut events = Vec::new();
        measurements
            .finish_into(0, &mut events)
            .expect("finish_into succeeds");
        events
    }

    #[test]
    fn evaluation_streams_split_into_aligned_lane_major_records() {
        let EvaluationSmoothness {
            pooled,
            episodes: records,
        } = split_evaluation_events(evaluation_stream(&[2, 1]), 3)
            .expect("split_evaluation_events succeeds");
        assert_eq!(pooled.expect("pooled is present")["decisions"], 3.0);
        let records = records.expect("records is present");
        let identity: Vec<(u32, u32)> = records
            .iter()
            .map(|record| (record.lane, record.episode))
            .collect();
        assert_eq!(identity, [(0, 0), (0, 1), (1, 0)]);
        assert!(
            records
                .iter()
                .all(|record| !record.values.contains_key("lane"))
        );
        assert_eq!(records[0].values["decisions"], 1.0);

        // An unmeasured or untapped evaluation, and a pooled-only cell, carry no records.
        assert_eq!(
            split_evaluation_events(Vec::new(), 3).expect("split_evaluation_events succeeds"),
            EvaluationSmoothness {
                pooled: None,
                episodes: None
            }
        );
        let pooled_only = vec![
            ActionMeasurements::try_new(1, None)
                .expect("ActionMeasurements::try_new succeeds")
                .finish(0)
                .expect("finish succeeds"),
        ];
        assert!(
            split_evaluation_events(pooled_only, 3)
                .expect("split_evaluation_events succeeds")
                .episodes
                .is_none()
        );
    }

    #[test]
    fn misaligned_evaluation_streams_are_refused() {
        // Count and record total must equal the return count.
        split_evaluation_events(evaluation_stream(&[2, 1]), 2)
            .expect_err("split_evaluation_events is refused");
        split_evaluation_events(evaluation_stream(&[2, 1]), 4)
            .expect_err("split_evaluation_events is refused");
        let mut stream = evaluation_stream(&[2, 1]);
        stream.remove(1);
        stream.pop();
        assert!(
            split_evaluation_events(stream, 3).is_err(),
            "records must match returns"
        );
        // Records must be lane-major and contiguous.
        let mut stream = evaluation_stream(&[2, 1]);
        stream.swap(2, 4);
        split_evaluation_events(stream, 3).expect_err("split_evaluation_events is refused");
        let mut stream = evaluation_stream(&[1, 1, 1]);
        stream.remove(3);
        stream.remove(1);
        assert!(
            split_evaluation_events(stream, 2).is_err(),
            "a skipped lane is refused"
        );
        // Records without the pooled summary, a second summary, or a foreign event.
        let mut stream = evaluation_stream(&[1]);
        stream.remove(0);
        split_evaluation_events(stream, 1).expect_err("split_evaluation_events is refused");
        let mut stream = evaluation_stream(&[1]);
        stream.push(stream[0].clone());
        split_evaluation_events(stream, 1).expect_err("split_evaluation_events is refused");
        let mut stream = evaluation_stream(&[1]);
        stream.push(crate::MetricEvent::new(0, "train", "reward"));
        split_evaluation_events(stream, 1).expect_err("split_evaluation_events is refused");
    }
}
