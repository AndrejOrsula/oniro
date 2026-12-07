//! Public installation and browser usage documentation contract.

#[test]
fn public_usage_docs_retain_install_and_browser_contracts() {
    let readme = super::read_repo_file("README.md");
    let python_readme = super::read_repo_file("crates/oniro_py/README.md");
    let python_smoke = super::read_repo_file("crates/oniro_py/tests/test_oniro.py");

    assert!(
        ![
            readme.as_str(),
            python_readme.as_str(),
            python_smoke.as_str()
        ]
        .iter()
        .any(|doc| doc.contains("--system-site-packages"))
    );
    let smoke_install = python_smoke
        .lines()
        .find(|line| line.contains("pip install"))
        .expect("installed Python tests must document their dependency install command")
        .trim();
    assert!(
        python_readme.contains(smoke_install),
        "Python guide and test install commands differ"
    );
    for python_doc in [&python_readme, &python_smoke] {
        assert!(python_doc.contains("maturin==1.16.0"));
        assert!(python_doc.contains("pydantic==2.14.4"));
    }
}

/// Link and image targets of a Markdown document outside fenced code: inline `[text](target)`
/// and reference definitions `[label]: target`.
fn markdown_targets(document: &str) -> Vec<&str> {
    let mut targets = Vec::new();
    let mut fenced = false;
    for line in document.lines() {
        if line.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let definition = line
            .strip_prefix('[')
            .and_then(|rest| rest.split_once("]: "));
        if let Some((_, target)) = definition {
            targets.push(target.trim());
        } else {
            targets.extend(
                line.split("](")
                    .skip(1)
                    .map(|rest| rest.split_once(')').map_or(rest, |(target, _)| target)),
            );
        }
    }
    targets
}

/// crates.io shows the root README for `oniro`, `oniro_cli` and `oniro_derive` and resolves a
/// relative link or image against the crate's directory, where the target does not exist.
#[test]
fn readme_links_and_images_are_absolute() {
    let readme = super::read_repo_file("README.md");
    let targets = markdown_targets(&readme);

    for target in &targets {
        assert!(
            target.starts_with("https://"),
            "README target `{target}` is relative"
        );
    }
    assert!(
        targets
            .iter()
            .any(|target| target.ends_with("/docs/banner.svg")),
        "the banner is missing from the README targets {targets:?}"
    );
}
