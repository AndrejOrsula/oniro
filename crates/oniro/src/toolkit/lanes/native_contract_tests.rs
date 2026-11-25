use super::Lanes;
use crate::space::{Continuous, Discrete};
use crate::toolkit::env::{ContinuousEnv, DiscreteEnv, EnvStep};
use std::cell::Cell;
use std::collections::VecDeque;
use std::rc::Rc;

#[derive(Clone)]
struct RowEnv {
    reset_widths: VecDeque<usize>,
    step_width: usize,
    terminated: bool,
    truncated: bool,
    actions: usize,
    continuous: (usize, Vec<f32>, Vec<f32>),
    steps: Rc<Cell<usize>>,
    resets: Rc<Cell<usize>>,
}

impl Default for RowEnv {
    fn default() -> Self {
        Self {
            reset_widths: VecDeque::new(),
            step_width: 2,
            terminated: false,
            truncated: false,
            actions: 2,
            continuous: (1, vec![-1.0], vec![1.0]),
            steps: Rc::new(Cell::new(0)),
            resets: Rc::new(Cell::new(0)),
        }
    }
}

impl RowEnv {
    fn reset_row(&mut self) -> Vec<f32> {
        self.resets.set(self.resets.get() + 1);
        vec![0.0; self.reset_widths.pop_front().unwrap_or(2)]
    }
    #[must_use]
    fn step_row(&self) -> EnvStep {
        self.steps.set(self.steps.get() + 1);
        EnvStep {
            observation: vec![1.0; self.step_width],
            reward: 1.0,
            terminated: self.terminated,
            truncated: self.truncated,
        }
    }
}

impl DiscreteEnv for RowEnv {
    fn obs_dim(&self) -> usize {
        2
    }
    fn n_actions(&self) -> usize {
        self.actions
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(self.reset_row())
    }
    fn step(&mut self, _action: usize) -> crate::Result<EnvStep> {
        Ok(self.step_row())
    }
}
impl ContinuousEnv for RowEnv {
    fn obs_dim(&self) -> usize {
        2
    }
    fn act_dim(&self) -> usize {
        self.continuous.0
    }
    fn action_low(&self) -> Vec<f32> {
        self.continuous.1.clone()
    }
    fn action_high(&self) -> Vec<f32> {
        self.continuous.2.clone()
    }
    fn reset(&mut self) -> crate::Result<Vec<f32>> {
        Ok(self.reset_row())
    }
    fn step(&mut self, _action: &[f32]) -> crate::Result<EnvStep> {
        Ok(self.step_row())
    }
}

fn assert_bad_lane<T>(result: crate::Result<T>, lane: usize, operation: &str) {
    let error = result.err().expect("malformed lane must be refused");
    assert!(matches!(
        error,
        crate::OniroError::InvalidConfig(_) | crate::OniroError::Component(_)
    ));
    let message = error.to_string();
    assert!(message.contains(&format!("lane {lane}")), "{message}");
    assert!(message.contains(operation), "{message}");
}

#[test]
fn native_reset_checks_each_row_even_when_the_total_width_matches() {
    let envs = [1, 3].map(|width| RowEnv {
        reset_widths: VecDeque::from([width]),
        ..RowEnv::default()
    });
    let mut lanes = Lanes::<Discrete>::native(envs.into(), None).expect("native succeeds");
    assert_bad_lane(lanes.reset_all(), 0, "reset");
}

#[test]
fn native_step_checks_each_row_and_does_not_claim_rollback() {
    for widths in [[1, 3], [2, 3]] {
        let envs = widths.map(|width| RowEnv {
            step_width: width,
            ..RowEnv::default()
        });
        let steps = [envs[0].steps.clone(), envs[1].steps.clone()];
        let mut lanes = Lanes::<Discrete>::native(envs.into(), None).expect("native succeeds");
        lanes.reset_all().expect("reset_all succeeds");
        let bad_lane = usize::from(widths[0] == 2);
        assert_bad_lane(lanes.step_all(&[0, 0]), bad_lane, "step");
        assert_eq!(steps[0].get(), 1);
        assert_eq!(steps[1].get(), bad_lane);
    }
}

#[test]
fn native_terminal_rows_are_checked_before_autoreset() {
    for truncated in [false, true] {
        let env = RowEnv {
            step_width: 1,
            terminated: !truncated,
            truncated,
            ..RowEnv::default()
        };
        let resets = env.resets.clone();
        let mut lanes = Lanes::<Discrete>::native(vec![env], None).expect("native succeeds");
        lanes.reset_all().expect("reset_all succeeds");
        assert_bad_lane(lanes.step_all(&[0]), 0, "step");
        assert_eq!(resets.get(), 1);
    }
}

#[test]
fn native_autoreset_and_masked_reset_validate_the_returned_row() {
    let env = RowEnv {
        reset_widths: VecDeque::from([2, 1]),
        terminated: true,
        ..RowEnv::default()
    };
    let mut lanes = Lanes::<Discrete>::native(vec![env], None).expect("native succeeds");
    lanes.reset_all().expect("reset_all succeeds");
    assert_bad_lane(lanes.step_all(&[0]), 0, "autoreset");

    let env = RowEnv {
        reset_widths: VecDeque::from([3]),
        ..RowEnv::default()
    };
    let mut lanes =
        Lanes::<Discrete>::native(vec![RowEnv::default(), env], None).expect("native succeeds");
    assert_bad_lane(lanes.reset_masked(&[false, true]), 1, "masked reset");
}

#[test]
fn native_discrete_lanes_reject_invalid_or_unequal_action_counts() {
    for count in [0, 3] {
        let env = RowEnv {
            actions: count,
            ..RowEnv::default()
        };
        assert_bad_lane(
            Lanes::<Discrete>::native(vec![RowEnv::default(), env], None),
            1,
            "action",
        );
    }
    assert_bad_lane(
        Lanes::<Discrete>::native(
            vec![RowEnv {
                actions: 0,
                ..RowEnv::default()
            }],
            None,
        ),
        0,
        "action",
    );
}

#[test]
fn native_continuous_lanes_validate_dimensions_and_each_bound() {
    for metadata in [
        (2, vec![-1.0; 2], vec![1.0; 2]),
        (1, vec![-2.0], vec![1.0]),
        (1, vec![-1.0], vec![2.0]),
        (1, vec![f32::NAN], vec![1.0]),
        (2, vec![-1.0], vec![1.0]),
    ] {
        let env = RowEnv {
            continuous: metadata,
            ..RowEnv::default()
        };
        assert_bad_lane(
            Lanes::<Continuous>::native(vec![RowEnv::default(), env], None),
            1,
            "action",
        );
    }
    let mut valid =
        Lanes::<Continuous>::native(vec![RowEnv::default(); 2], None).expect("native succeeds");
    assert_eq!(
        valid.reset_all().expect("reset_all succeeds"),
        vec![vec![0.0; 2]; 2]
    );
    let rows = valid
        .step_all(&[vec![0.0], vec![0.0]])
        .expect("step_all succeeds");
    assert!(rows.iter().all(|row| row.step_observation == vec![1.0; 2]));
}
