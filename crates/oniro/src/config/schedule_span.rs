/// Position and length of a run's slice in a schedule spanning resumed runs (`[run] schedule_steps`
/// and `schedule_offset`).
///
/// Local iteration `i` uses position `offset + i` in the `horizon`-iteration schedule. Each family
/// opts in through its typed config; `None` there keeps the run's own schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduleSpan {
    /// Schedule position of the run's first iteration.
    pub offset: usize,
    /// Schedule length in iterations or rounds.
    pub horizon: usize,
}

#[cfg(feature = "gymnasium")]
impl ScheduleSpan {
    /// The schedule position and horizon of local iteration `local`.
    #[must_use]
    pub(crate) const fn at(self, local: usize) -> SchedulePoint {
        SchedulePoint {
            position: self.offset.saturating_add(local),
            horizon: self.horizon,
        }
    }
}

/// Where one iteration sits on a schedule: its position and the schedule's length.
#[cfg(feature = "gymnasium")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SchedulePoint {
    /// Zero-based position on the schedule.
    pub position: usize,
    /// Schedule length in iterations or rounds.
    pub horizon: usize,
}

#[cfg(feature = "gymnasium")]
impl SchedulePoint {
    /// The point at `position` of a `horizon`-long schedule.
    #[must_use]
    pub(crate) const fn new(position: usize, horizon: usize) -> Self {
        Self { position, horizon }
    }
}
