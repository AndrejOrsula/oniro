use super::EvaluationSpec;
use crate::Tier;

#[test]
fn q_learning_evaluation_provenance_keeps_the_taxi_episode_cap() {
    let mut config = crate::RunConfig::default();
    config.train.algo = "q_learning".to_string();

    assert_eq!(
        super::evaluation_step_limit(&config).expect("evaluation_step_limit succeeds"),
        200
    );
    assert_eq!(
        EvaluationSpec::from_config(&config, Tier::Cpu)
            .expect("EvaluationSpec::from_config succeeds")
            .max_episode_steps,
        200
    );
}
