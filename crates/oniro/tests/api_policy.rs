//! Browser selector diagnostics and the WebGPU probe feature boundary.
#![cfg(feature = "gymnasium")]

use std::fs;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn webgpu_probe_feature_stays_free_of_burns_wgpu_backend() {
    let root = repo_root();
    let manifest = fs::read_to_string(root.join("crates/oniro/Cargo.toml"))
        .expect("crates/oniro/Cargo.toml is readable");
    let feature = |name: &str| {
        manifest
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("{name} =")))
            .unwrap_or_else(|| panic!("feature {name} must stay declared"))
            .to_owned()
    };
    let probe = feature("webgpu-probe");
    assert!(
        probe.contains("\"dep:wgpu\"") && !probe.contains("burn/"),
        "webgpu-probe must enable raw wgpu and no Burn backend: {probe:?}"
    );
    let lifecycle = feature("wedge");
    assert!(
        lifecycle.contains("\"webgpu-probe\"") && lifecycle.contains("\"gpu\""),
        "wedge must carry the probe plus the gpu backend for browser device setup: {lifecycle:?}"
    );

    let web = fs::read_to_string(root.join("crates/oniro_web/Cargo.toml"))
        .expect("crates/oniro_web/Cargo.toml is readable");
    let dependency = web
        .lines()
        .find(|l| l.trim_start().starts_with("oniro = {"))
        .expect("oniro_web depends on oniro");
    assert!(
        dependency.contains("\"webgpu-probe\"")
            && !["\"gpu\"", "\"wedge\""]
                .iter()
                .any(|f| dependency.contains(f)),
        "the CPU browser page must take only webgpu-probe from oniro's WebGPU features: \
         {dependency:?}"
    );
}

#[test]
fn the_selector_only_helper_matches_the_selector_level_diagnosis() {
    // Unknown selector: identical wording to the combination helper's selector-level reason.
    assert_eq!(
        oniro::resident_browser_selector_error("nonesuch"),
        Some("unknown browser algorithm \"nonesuch\"".to_string()),
        "the selector-only helper must produce the unified unknown-selector reason"
    );
    // Every roster family is selector-valid.
    for entry in oniro::resident_browser_entries() {
        assert_eq!(
            oniro::resident_browser_selector_error(entry.family),
            None,
            "{}: a roster family must produce no selector-level reason",
            entry.family
        );
    }
    // For every registered family the helper is exactly the combination helper's selector
    // prefix: a selector-level refusal is identical through both, and a valid selector reaches
    // env parsing in the combination helper (refusing the empty env) while the selector-only
    // helper stays silent.
    for algo in oniro::list_algos() {
        let selector = oniro::resident_browser_selector_error(algo.name);
        let combination = oniro::resident_browser_combination_error(algo.name, "");
        match selector {
            Some(reason) => assert_eq!(
                combination,
                Some(reason),
                "{}: a selector-level refusal must be identical through both helpers",
                algo.name
            ),
            None => assert_eq!(
                combination,
                Some("unknown browser environment \"\"".to_string()),
                "{}: a valid selector must reach env parsing in the combination helper",
                algo.name
            ),
        }
    }
}

#[test]
fn selector_level_reasons_precede_env_parsing() {
    assert_eq!(
        oniro::resident_browser_combination_error("nonesuch", ""),
        Some("unknown browser algorithm \"nonesuch\"".to_string()),
        "unknown selectors must be diagnosed before the env is parsed (resident)"
    );
    assert_eq!(
        oniro::cpu_browser_combination_error("nonesuch", ""),
        Some("unknown browser algorithm \"nonesuch\"".to_string()),
        "unknown selectors must be diagnosed before the env is parsed (CPU)"
    );
    // Tier unavailability is likewise selector-level: dqn is resident-only, so the CPU boundary
    // refuses it without ever parsing the env.
    assert_eq!(
        oniro::cpu_browser_combination_error("dqn", ""),
        Some("algorithm \"dqn\" is not available in the CPU browser tier".to_string()),
        "tier unavailability must be diagnosed before the env is parsed"
    );
    // The convention's boundary: a KNOWN selector with an empty env reaches env parsing — the
    // probe idiom is valid only where the selector itself is the question.
    assert_eq!(
        oniro::resident_browser_combination_error("ppo", ""),
        Some("unknown browser environment \"\"".to_string()),
        "for a known selector the empty env must be refused as an unknown env"
    );
}
