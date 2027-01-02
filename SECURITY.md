# Security Policy

## Reporting a vulnerability

If you discover a security vulnerability in this repository, please report it
**privately** so we can address it before public disclosure. Do **not** open a
public GitHub issue for a suspected vulnerability.

- **Email:** [security@stsoftware.com.au](mailto:security@stsoftware.com.au)
- **GitHub:** alternatively, use
  [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
  via the repository's **Security** tab.

Please include enough detail to reproduce the issue (affected version or
commit, steps, and impact). We aim to acknowledge reports promptly and will
keep you informed as we work through triage and remediation.

## Supported versions

This crate is released as a rolling line — security fixes land on the default
branch and are picked up by the next patch release. Always run the latest
published version.

## Supply-chain machinery

Routine supply-chain defence runs automatically; you do not need to invoke it
to report a vulnerability. It is summarised here so responders know what is
already in place:

- **Per-PR audit** — `cargo audit` and
  `actions/dependency-review-action` run on every pull request via
  `.github/workflows/security.yml` (invoked from `.github/workflows/ci.yml`).
- **Advisory tracking** — each week `.github/workflows/cargo-advisory-tracking.yml`
  keeps one open issue per RustSec advisory and crate in the committed lockfiles
  (`fuzz/Cargo.lock` included), and closes it once the advisory no longer applies.
- **Bot pushes** — bot jobs push only with a short-lived GitHub App token,
  limited to this repository and `contents: write`, with no fallback credential
  (see [Bot Push Credential](CONTRIBUTING.md#bot-push-credential)).
- **Runner packages** — the `ci.yml` jobs that push, and the jobs that can write
  issues, first run `.github/scripts/ensure-ubuntu-security-floors.sh`, which
  brings the Ubuntu runner's packages up to their security fixes. It is
  stSoftwareAU/VibeCoder's script, copied unchanged, and runs without a
  credential.
- **Quarantine window** — `bump-deps.sh` moves the crates, and holds a new
  crates.io release for 24h after publish (`VIBE_BUMP_QUARANTINE_HOURS`, default
  `24`). Dependabot moves GitHub Actions and the hash-pinned codespell, and holds
  a new release for seven days (`.github/dependabot.yml`). The `bump-deps.sh`
  gate covers the resolved `Cargo.lock` and every dependency table of every
  tracked manifest — `[build-dependencies]`, `[target.<spec>.*]` and
  `fuzz/Cargo.toml` included (Issue #1908).
- **Internal deps** — first-party `stSoftwareAU/*` releases bypass the
  quarantine window.
- **Sweep-coverage ledger** — `docs/audits/README.md` records which parts of the
  crate have been read for security defects, when, and against which commit.
- **Expiring suppressions** — `deny.toml` sets
  `[advisories] unused-ignored-advisory = "deny"`, so an ignore that no longer
  matches any crate in the graph fails `cargo deny check` (Issue #1917). A
  suppression may not outlive the dependency it was written for: left in place
  it would silently re-suppress the advisory if that crate ever returned. For
  the same reason the `dependency-review-action` step carries no `allow-ghsas`
  list — add one only alongside a matching, live `deny.toml` ignore.

## Emergency dependency-bump runbook

When an actively-exploited CVE requires an immediate dependency bump, use the
existing fast-lane rather than waiting out the quarantine window:

1. **Dependabot security update (preferred).** Dependabot raises one as soon as
   the advisory is in GitHub's database, for crates as well as actions, and its
   `cooldown` never holds it. Review and merge the PR once CI is green. These
   need **Settings → Advanced Security → Dependabot security updates** to stay
   enabled.
2. **Manual emergency bump.** If you must bump locally without waiting, run:

   ```bash
   VIBE_BUMP_QUARANTINE_HOURS=0 ./bump-deps.sh
   ```

   Setting `VIBE_BUMP_QUARANTINE_HOURS=0` disables the quarantine wait for this
   run. The audit gate (`cargo deny check`) still runs and will reject a tree
   that introduces a new advisory.
3. **Verify before merging.** Whichever path you take, the standing
   verification remains:

   ```bash
   cargo audit
   cargo deny check
   ```

   `cargo deny check` uses the policy in `deny.toml`. Both must pass before the
   bump is merged.

This runbook documents the human-facing procedure only; the configuration it
references (`.github/dependabot.yml`, `bump-deps.sh`, `deny.toml`,
`.github/workflows/security.yml`) is the source of truth.
