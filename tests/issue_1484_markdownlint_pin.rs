//! Issue #1484: the `markdown-lint` workflow installed `markdownlint-cli2`
//! with an unpinned `npm install -g markdownlint-cli2`, resolving the
//! latest release (and its full transitive tree) fresh on every PR. That
//! made it the only tool install in the repository that was neither
//! version-pinned nor integrity-checked — the weakest link in an
//! otherwise fully-pinned supply chain (class A03, Software Supply Chain
//! Failures).
//!
//! NEAT-AI-core#1079 moved the install into NEAT-AI-core's family Markdown
//! lint composite action, which pins an exact `markdownlint-cli2@<x.y.z>`
//! and installs it with `--ignore-scripts`, so a bump is one change in core.
//! This test enforces the configuration-level contract that remains here:
//!
//!   1. `.github/workflows/markdown-lint.yml` runs
//!      `stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint` exactly once,
//!      pinned to a 40-character core commit SHA (the organisation requires
//!      SHA-pinned actions; any SHA, so Dependabot's moves of the pin to each
//!      new core release still pass, NEAT-AI-core#1081).
//!   2. It does not install markdownlint-cli2 itself, so no second,
//!      unmanaged copy of the pin can drift from core's.

use std::fs;
use std::path::{Path, PathBuf};

const CORE_ACTION: &str = "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint";

fn workflow_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/markdown-lint.yml")
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The `uses:` references in `workflow`, without comments or list markers.
fn uses_references(workflow: &str) -> Vec<&str> {
    workflow
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.strip_prefix("- ").unwrap_or(line).trim_start())
        .filter_map(|line| line.strip_prefix("uses:"))
        .map(|rest| rest.split('#').next().unwrap_or(rest).trim())
        .collect()
}

/// True when `reference` is core's Markdown lint action pinned to a
/// 40-character lowercase hex commit SHA.
fn is_sha_pinned_core_action(reference: &str) -> bool {
    match reference.split_once('@') {
        Some((action, revision)) => {
            action == CORE_ACTION
                && revision.len() == 40
                && revision
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        }
        None => false,
    }
}

/// True when a non-comment line of `workflow` installs markdownlint-cli2.
fn installs_markdownlint(workflow: &str) -> bool {
    workflow
        .lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'))
        .any(|line| line.contains("install") && line.contains("markdownlint-cli2"))
}

#[test]
fn markdown_lint_runs_cores_action_at_a_commit_sha() {
    let workflow = read(&workflow_path());
    let calls = uses_references(&workflow)
        .into_iter()
        .filter(|reference| reference.split('@').next() == Some(CORE_ACTION))
        .collect::<Vec<_>>();
    assert_eq!(
        calls.len(),
        1,
        "markdown-lint.yml must run `{CORE_ACTION}` exactly once \
         (NEAT-AI-core#1079, Issue #1484) — found: {calls:?}"
    );
    assert!(
        is_sha_pinned_core_action(calls[0]),
        "markdown-lint.yml must pin `{CORE_ACTION}` to a 40-character commit \
         SHA (NEAT-AI-core#1079) — found: {}",
        calls[0]
    );
}

#[test]
fn markdown_lint_does_not_install_markdownlint_itself() {
    let workflow = read(&workflow_path());
    assert!(
        !installs_markdownlint(&workflow),
        "markdown-lint.yml must leave the pinned markdownlint-cli2 install to \
         NEAT-AI-core's action (NEAT-AI-core#1079, Issue #1484)"
    );
}

#[test]
fn detectors_reject_the_wrong_input() {
    let sha = "ed07dd6049a9a8a080e7cbf712a879c1082f6478";
    let yaml = concat!(
        "      - name: Run NEAT-AI-core's Markdown lint\n",
        "        uses: stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@ed07dd6049a9a8a080e7cbf712a879c1082f6478  # note\n",
        "      # - uses: stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@main\n",
        "      - uses: stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@main\n",
    );
    let pinned = format!("{CORE_ACTION}@{sha}");
    assert_eq!(
        uses_references(yaml),
        vec![
            pinned.as_str(),
            "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@main"
        ]
    );
    assert!(is_sha_pinned_core_action(&pinned));
    for reference in [
        "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@Develop",
        "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@main",
        "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint",
        "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@ed07dd6",
        "stSoftwareAU/NEAT-AI-core/.github/actions/markdown-lint@ED07DD6049A9A8A080E7CBF712A879C1082F6478",
        "stSoftwareAU/NEAT-AI-other/.github/actions/markdown-lint@ed07dd6049a9a8a080e7cbf712a879c1082f6478",
        "stSoftwareAU/NEAT-AI-core/.github/actions/other@ed07dd6049a9a8a080e7cbf712a879c1082f6478",
    ] {
        assert!(
            !is_sha_pinned_core_action(reference),
            "`{reference}` must not count as core's SHA-pinned action"
        );
    }
    assert!(installs_markdownlint(
        "        run: npm install -g --ignore-scripts markdownlint-cli2@0.23.0\n"
    ));
    assert!(!installs_markdownlint(
        "      # npm install -g markdownlint-cli2@0.23.0\n"
    ));
}
