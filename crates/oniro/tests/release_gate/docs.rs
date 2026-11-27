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
