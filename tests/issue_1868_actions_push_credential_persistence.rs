//! Issue #1868: no push credential may be persisted in `.git/config`.
//!
//! `actions/checkout` defaults `persist-credentials` to `true`, which writes the
//! supplied token into `.git/config` as an auth extraheader that every later
//! step in the job can read. The `version-increment` job ran third-party
//! `build.rs` code with filesystem access, turning a poisoned crate into
//! persistent repository write access via the long-lived `ACTIONS_PUSH` PAT.
//!
//! Current state: every checkout in `ci.yml` sets `persist-credentials: false`,
//! and core's shared `bot-push` action does every commit and push
//! (NEAT-AI-core#1105). Only that action is given the push App's secrets, and
//! it pushes with the short-lived token it mints from them; the PAT is no longer
//! used (Issue #2677).
//!
//! This test reads `ci.yml` as plain text (no YAML parser is in the dependency
//! tree).

use std::fs;
use std::path::Path;

fn load_ci_yml() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows/ci.yml");
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Split a workflow body into step blocks, keyed on the `- name:` line that
/// starts each step. Returns `(step name, step body)` pairs.
fn steps(body: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("- name:") && line.len() > trimmed.len() {
            let name = trimmed.trim_start_matches("- name:").trim().to_string();
            out.push((name, String::new()));
        } else if let Some(last) = out.last_mut() {
            last.1.push_str(line);
            last.1.push('\n');
        }
    }
    out
}

#[test]
fn every_checkout_disables_credential_persistence() {
    let body = load_ci_yml();
    let checkouts: Vec<(String, String)> = steps(&body)
        .into_iter()
        .filter(|(_, block)| block.contains("uses: actions/checkout@"))
        .collect();

    assert!(
        checkouts.len() >= 5,
        "expected ci.yml to still contain its checkout steps, found {} (Issue #1868)",
        checkouts.len(),
    );

    for (name, block) in checkouts {
        assert!(
            block.contains("persist-credentials: false"),
            "checkout step `{name}` in ci.yml must set `persist-credentials: false` \
             so no token is written to `.git/config` (Issue #1868)",
        );
    }
}

#[test]
fn push_credentials_are_never_handed_to_checkout() {
    let body = load_ci_yml();
    for (lineno, line) in body.lines().enumerate() {
        let trimmed = line.trim();
        // The prefix covers the PAT and the push App's secrets alike.
        assert!(
            !(trimmed.starts_with("token:") && trimmed.contains("secrets.ACTIONS_PUSH")),
            "ci.yml:{} passes a push credential to a checkout step; only core's \
             bot-push action may be given one (Issue #1868)",
            lineno + 1,
        );
    }
}

#[test]
fn push_app_secrets_reach_only_the_shared_bot_push_action() {
    let body = load_ci_yml();
    let mut pushes = Vec::new();
    for (name, block) in steps(&body) {
        if !block.contains("secrets.ACTIONS_PUSH") {
            continue;
        }
        assert!(
            block.contains("uses: stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@"),
            "step `{name}` is given a push credential but is not core's bot-push \
             action (Issue #1868, NEAT-AI-core#1105)",
        );
        for input in [
            "app-client-id: ${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
            "app-private-key: ${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}",
        ] {
            assert!(
                block.contains(input),
                "step `{name}` must pass `{input}`, so bot-push can mint the token \
                 it pushes with (Issue #2677)",
            );
        }
        pushes.push(name);
    }
    assert_eq!(
        pushes,
        [
            "Commit and push the version bump",
            "Commit and push the formatting fixes",
        ],
    );
}

/// A step's own push could report success when nothing reached the branch, and
/// would put the credential in git's arguments (NEAT-AI-core#1105).
#[test]
fn no_workflow_has_its_own_push() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/workflows");
    let mut read = 0_usize;
    for entry in fs::read_dir(&dir).expect("read .github/workflows") {
        let path = entry.expect("read a workflow entry").path();
        let body =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        read += 1;
        for (lineno, line) in body.lines().enumerate() {
            let code = line.trim_start();
            assert!(
                code.starts_with('#')
                    || !(code.contains("git push") || code.contains("x-access-token")),
                "{}:{} must leave the push to core's bot-push action",
                path.display(),
                lineno + 1,
            );
        }
    }
    assert!(read > 0, "no workflow was read from {}", dir.display());
}
