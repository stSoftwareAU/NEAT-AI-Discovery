//! Issue #1234: Dependency-update quarantine declared but never enforced.
//!
//! `bump-deps.sh` documents a `VIBE_BUMP_QUARANTINE_HOURS` window (default
//! 24h) intended to "dodge fast-flagged supply-chain attacks". Previously
//! neither tool actually filtered upgrades by publish age — a poisoned
//! version published shortly before the bump ran would land in
//! `Cargo.toml` immediately.
//!
//! This test enforces the configuration-level contract for the fix:
//!
//!   1. `.github/dependabot.yml` covers every dependency class it is
//!      responsible for and holds each external release for at least seven
//!      days, the floor of Semgrep's `dependabot-missing-cooldown` rule.
//!      Only stSoftwareAU's own modules skip the wait. Dependabot never
//!      applies it to a security update.
//!   2. The weekly scheduled upgrade workflow has been removed
//!      (Issue #1282). `bump-deps.sh` still runs on the per-PR path and
//!      is the single place where crates move, so Dependabot's own crate
//!      version updates stay off.
//!   3. `bump-deps.sh` has wiring that fetches publish times from
//!      crates.io and reverts in-quarantine bumps — the helper is no
//!      longer dead code.
//!
//! Like the sibling workflow tests, this reads the YAML as plain text: no
//! YAML parser is in the dependency tree. GitHub validates the file's schema
//! on every pull request that changes it.

use std::fs;
use std::path::Path;

/// The shortest wait an external release may have, in days.
const MIN_COOLDOWN_DAYS: u32 = 7;

/// Every dependency class the policy covers, and a directory it must read.
const COVERED: [(&str, &str); 4] = [
    ("cargo", "/"),
    ("cargo", "/fuzz"),
    ("github-actions", "/"),
    ("pip", "/.github/requirements"),
];

/// The configuration without comments, blank lines or quotes.
fn config_lines(config: &str) -> Vec<String> {
    config
        .lines()
        .map(|line| match line.find('#') {
            Some(index) => &line[..index],
            None => line,
        })
        .map(|line| line.trim_end().replace('"', ""))
        .filter(|line| !line.is_empty())
        .collect()
}

/// One `updates:` entry: its ecosystem and its lines.
struct Entry {
    ecosystem: String,
    lines: Vec<String>,
}

impl Entry {
    /// The value of the first `key: value` line.
    fn value(&self, key: &str) -> Option<&str> {
        self.lines
            .iter()
            .find_map(|line| line.trim_start_matches([' ', '-']).strip_prefix(key))
            .and_then(|rest| rest.strip_prefix(':'))
            .map(str::trim)
    }

    /// Does any line hold exactly `key`, with or without a value?
    fn has_key(&self, key: &str) -> bool {
        self.value(key).is_some()
    }

    /// The `- item` lines directly below `key:`.
    fn list(&self, key: &str) -> Vec<&str> {
        let heading = format!("{key}:");
        self.lines
            .iter()
            .skip_while(|line| line.trim() != heading)
            .skip(1)
            .map_while(|line| line.trim_start().strip_prefix("- "))
            .collect()
    }

    fn reads(&self, directory: &str) -> bool {
        self.value("directory") == Some(directory) || self.list("directories").contains(&directory)
    }
}

fn entries(config: &str) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    for line in config_lines(config) {
        if let Some(ecosystem) = line.trim_start().strip_prefix("- package-ecosystem:") {
            entries.push(Entry {
                ecosystem: ecosystem.trim().to_string(),
                lines: Vec::new(),
            });
        } else if let Some(entry) = entries.last_mut() {
            entry.lines.push(line);
        }
    }
    entries
}

/// Audit a Dependabot configuration against the quarantine policy.
///
/// Returns one message per violation; an empty vector means compliant.
fn audit_quarantine_policy(config: &str) -> Vec<String> {
    let entries = entries(config);
    let mut violations = Vec::new();

    for (ecosystem, directory) in COVERED {
        if !entries
            .iter()
            .any(|entry| entry.ecosystem == ecosystem && entry.reads(directory))
        {
            violations.push(format!("no `{ecosystem}` entry reads `{directory}`"));
        }
    }

    for entry in &entries {
        let name = &entry.ecosystem;
        // Crates move through `bump-deps.sh` alone; the rest only through here.
        let switched_off = entry.value("open-pull-requests-limit") == Some("0");
        if name == "cargo" && !switched_off {
            violations.push(format!(
                "`{name}` version updates would race `bump-deps.sh`"
            ));
        } else if name != "cargo" && switched_off {
            violations.push(format!("`{name}` version updates are switched off"));
        }

        let wait = entry.value("default-days").unwrap_or("no wait");
        if !wait
            .parse::<u32>()
            .is_ok_and(|days| days >= MIN_COOLDOWN_DAYS)
        {
            violations.push(format!(
                "`{name}` waits `{wait}`, below {MIN_COOLDOWN_DAYS} days"
            ));
        }
        // Each of these narrows the wait or the updates to part of the entry.
        for key in [
            "semver-major-days",
            "semver-minor-days",
            "semver-patch-days",
            "include",
            "allow",
            "ignore",
        ] {
            if entry.has_key(key) {
                violations.push(format!("`{name}` sets `{key}`"));
            }
        }

        let exempt = entry.list("exclude");
        for dependency in &exempt {
            if !dependency.starts_with("stSoftwareAU/") {
                violations.push(format!(
                    "`{name}` lets external `{dependency}` skip the wait"
                ));
            }
        }
        if name == "github-actions" && !exempt.contains(&"stSoftwareAU/*") {
            violations.push("our own actions are held back".to_string());
        }
    }

    violations
}

fn load_dependabot_config() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(".github/dependabot.yml");
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The committed configuration with `from` replaced by `to`, which must occur.
fn edited(from: &str, to: &str) -> String {
    let config = load_dependabot_config();
    assert!(config.contains(from), "fixture text `{from}` is gone");
    config.replace(from, to)
}

fn assert_reported(config: &str, needle: &str) {
    let violations = audit_quarantine_policy(config);
    assert!(
        violations
            .iter()
            .any(|violation| violation.contains(needle)),
        "`{needle}` must be reported: {violations:#?}"
    );
}

#[test]
fn dependabot_holds_every_external_release() {
    let violations = audit_quarantine_policy(&load_dependabot_config());
    assert!(
        violations.is_empty(),
        ".github/dependabot.yml violates the quarantine policy (Issue #1234): {violations:#?}"
    );
}

#[test]
fn removing_a_wait_is_detected() {
    assert_reported(&edited("default-days: 7", ""), "no wait");
}

#[test]
fn commenting_out_a_wait_is_detected() {
    assert_reported(&edited("default-days: 7", "# default-days: 7"), "no wait");
}

#[test]
fn shortening_a_wait_is_detected() {
    for shortened in ["0", "1", "6", "soon"] {
        assert_reported(
            &edited("default-days: 7", &format!("default-days: {shortened}")),
            "below 7 days",
        );
    }
}

#[test]
fn shortening_the_wait_for_one_kind_of_release_is_detected() {
    assert_reported(
        &edited(
            "default-days: 7",
            "default-days: 7\n      semver-patch-days: 1",
        ),
        "semver-patch-days",
    );
}

#[test]
fn an_external_dependency_exempt_from_the_wait_is_detected() {
    assert_reported(
        &edited(
            "- \"stSoftwareAU/*\"",
            "- \"stSoftwareAU/*\"\n        - \"attacker/*\"",
        ),
        "attacker/*",
    );
}

#[test]
fn holding_back_our_own_actions_is_detected() {
    assert_reported(&edited("- \"stSoftwareAU/*\"", ""), "our own actions");
}

#[test]
fn dropping_a_covered_dependency_class_is_detected() {
    for (ecosystem, _) in COVERED {
        assert_reported(
            &edited(
                &format!("package-ecosystem: \"{ecosystem}\""),
                "package-ecosystem: \"npm\"",
            ),
            &format!("no `{ecosystem}` entry"),
        );
    }
    assert_reported(&edited("- \"/fuzz\"", ""), "`/fuzz`");
}

#[test]
fn narrowing_an_entry_is_detected() {
    for key in ["allow", "ignore"] {
        assert_reported(
            &edited(
                "    groups:",
                &format!("    {key}:\n      - dependency-name: \"actions/checkout\"\n    groups:"),
            ),
            key,
        );
    }
}

#[test]
fn a_second_mover_for_crates_is_detected() {
    assert_reported(
        &edited("open-pull-requests-limit: 0", "open-pull-requests-limit: 5"),
        "race `bump-deps.sh`",
    );
}

#[test]
fn scheduled_upgrade_workflow_has_been_removed() {
    // Business logic change (Issue #1282): the weekly Cargo dependency
    // upgrade workflow has been removed entirely. Dependency bumps now
    // happen on the per-PR path via `bump-deps.sh`, which continues to
    // enforce the quarantine gate. This test previously asserted that
    // the workflow invoked `bump-deps.sh`; it now asserts the workflow
    // file is absent so the cron path cannot be reintroduced silently.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workflow = root.join(".github/workflows/upgrade-dependencies.yml");
    assert!(
        !workflow.exists(),
        ".github/workflows/upgrade-dependencies.yml must not exist \
         (Issue #1282) — the weekly scheduled upgrade workflow has \
         been removed in favour of per-PR bumps via bump-deps.sh"
    );
}

#[test]
fn bump_deps_script_enforces_quarantine() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("bump-deps.sh");
    let contents = fs::read_to_string(&script).expect("read bump-deps.sh");
    // The helper must be invoked from the bump phase (not only defined
    // in the header). We require an actual crates.io API lookup helper
    // plus a use site that reverts an in-quarantine bump.
    assert!(
        contents.contains("crates.io/api/v1/crates"),
        "bump-deps.sh must query crates.io for publish time \
         (Issue #1234) — the existing quarantine plumbing currently \
         never reaches the API"
    );
    assert!(
        contents.contains("fetch_publish_epoch")
            || contents.contains("publish_epoch")
            || contents.contains("published_epoch"),
        "bump-deps.sh must define and call a publish-time fetch helper \
         (Issue #1234)"
    );
    assert!(
        contents.contains("revert") || contents.contains("rollback"),
        "bump-deps.sh must revert in-quarantine bumps rather than just \
         logging them (Issue #1234)"
    );
}
