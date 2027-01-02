## Summary

The three jobs that push to pull request branches now use only the short-lived
GitHub App token that NEAT-AI-core's `bot-push` action mints. They are
`version-increment` and `auto-format` in `ci.yml`, and `commit` in
`family-sync.yml`. None of them is given the shared `ACTIONS_PUSH` token any
more, so nothing in this repository's workflows reads it.

A new check, `scripts/check-push-credentials.py`, holds every workflow to this in
`./quality.sh` and in the required `Project Validation` job.

Closes #2677

> [!WARNING]
> **The push App is not set up for this repository yet.** The names
> `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY` are in neither
> the repository's secrets nor the organisation secrets it can see.
>
> Until they are, a pull request that needs a version bump or a formatting commit
> fails `Auto-increment Versions` or `Auto-format Code`. Both are required
> checks, so it cannot merge until its author pushes that change. This branch
> carries its own version bump, so it has nothing to push.
>
> Owner step, before merging if possible: install the push App on this repository
> and add the two secrets, as `CONTRIBUTING.md` → "Bot Push Credential" describes.

## Spec

### Intent and Rationale

- The shared token is long-lived and not limited to this repository. The App
  token covers this repository alone, can only write contents and expires within
  the hour.
- `GITHUB_TOKEN` cannot replace it: a push made with it does not start the pull
  request's checks.
- `bot-push` already mints the App token for each push. The callers only had to
  stop offering it another credential, so no shared logic is copied here.

### Essential Design Decisions

- There is no fallback. A change that cannot be pushed fails the job with "No
  push credential". A job with nothing to push still passes.
- Runs Dependabot started keep their existing behaviour: GitHub withholds the
  secrets there, so `bot-push` warns and leaves the change out.
- Triggers, job order, required check names, action pins and job permissions are
  unchanged. The pushing jobs already had `contents: read` only.
- The check is adapted from the one merged for the same issue in
  NEAT-AI-Backpropagation (#283). It parses the YAML, and it fails unless a
  `ci.yml` step runs exactly the check and its tests. Any extra shell line there
  is refused, because it could skip the check.

### Undiscoverable Facts

- Intent revalidation: review — reviewed Develop@1e53ad4d09de — since 2027-01-01T07:26:30Z (issue opened) — 4 overlapping, 0 cited by an owner, 0 delivered by this issue.
  Classification: **actionable**. #2676, #2678, #2680 and #2682 change these
  workflows but leave the shared token in place.
- VibeCoder#6566 and VibeCoder#6567 are both closed, and this follows them.
- Only secret names were listed. No secret value was read.

## Evidence

CI configuration only, so there is no screenshot.

```mermaid
flowchart LR
    A["Pushing job<br/>contents: read"] --> B{"Anything to push?"}
    B -- no --> P["Job passes"]
    B -- yes --> C{"bot-push mints<br/>an App token"}
    C -- "minted: this repository,<br/>contents: write" --> D["Push starts<br/>the PR's checks"]
    C -- "missing or refused" --> E["Job fails,<br/>nothing pushed"]
```

- On `Develop`'s workflows the new check reports the shared token and `push-pat`
  on all three pushing jobs. On this branch it reports nothing.
- From the earlier run on this branch: VibeCoder's own scanner lists `ci.yml` and `family-sync.yml` as reading the
  shared credential on `Develop`, and nothing on this branch. Its file-scoped
  workflow checks report no finding on either. Only
  comments in the workflows have changed since.
- Also from that run: NEAT-AI-core's tests of `bot-push`, at the commit pinned here
  (`6cecdd36`), all pass (16). They cover a successful push, a failure when there
  is no credential, and the Dependabot case.
- `./quality.sh` passed in full on the final code, in 27 minutes. `actionlint`
  reports nothing on either workflow.

Not checked: a live push with the App token, because the App is not set up yet.

## Acceptance Criteria

<!-- vibe-spec-review inputs="diff+issue-body" -->

- **met** — Automated tests/static workflow validation demonstrate preserved routine trigger and downstream check semantics, minimum job rights, successful scoped credential handling, and a visible failure without ambient fallback when credentials are unavailable. — evidence: `scripts/test-check-push-credentials.py`, `tests/issue_1286_workflow_permissions.rs`, `tests/issue_1868_actions_push_credential_persistence.rs` — reviewer: met
- **met** — The default-branch workflow definitions no longer depend on shared-credential paths for routine operation; obsolete legacy wiring is removed. — evidence: `.github/workflows/ci.yml`, `.github/workflows/family-sync.yml` — reviewer: met
- **met** — Normal checks continue to run automatically. — evidence: `scripts/test-check-push-credentials.py::test_rejects_a_writer_that_misses_a_pull_request_event`; no trigger or job condition changes in the diff — reviewer: met
- **met** — Add focused documentation if necessary and close on merged implementation. — evidence: `CONTRIBUTING.md` ("Bot Push Credential") — reviewer: met
- **unrequested** — `.github/CODEOWNERS` covers the new check — reviewer: unrequested — reason: that file's own rule is to list scripts that enforce a supply-chain control
- **unrequested** — crate version 0.74.421 → 0.74.422 — reviewer: unrequested — reason: every pull request needs a bump, and the job that adds it cannot push until the App is set up
- **unrequested** — the "Runner packages" entry in `SECURITY.md` now names which jobs run the package script — reviewer: unrequested — reason: it said "jobs that hold a write token", and the pushing jobs are granted none

## Standards Review

<!-- vibe-standards-review inputs="diff+CODING-STANDARDS.md" -->

- **violation** — the check accepted a `ci.yml` step whose command could never run, for example inside `if false; then … fi` — evidence: `scripts/check-push-credentials.py:231` — reason: fixed in this diff
- **clean** — changed expectations in existing tests still fail without the code they are named for, every checkout keeps credentials off disk, no secret is passed on unnamed, no fallback is left, unreadable files fail, named tests exist, insertion points, Australian English, version bumped in all three files

The fix was not sent back to the reviewer. Four new test cases failed before it
and pass after it.

## Test Plan

- Added `scripts/test-check-push-credentials.py` (35 tests, passing). Nearly
  every case changes one thing in a copy of the committed workflows and asserts
  the exact rule reported, and look-alikes that must pass are included. The
  rules cover:
  - the shared token in several spellings, and secrets passed on unnamed;
  - a fallback credential, or missing or swapped App inputs;
  - a push that can be skipped, hidden or held for approval;
  - excess job rights, lost pull request events and unreadable files;
  - `ci.yml` no longer running the check, including when the command is wrapped in
    a condition or follows an early exit.
- `tests/issue_1868_actions_push_credential_persistence.rs`: the test that
  required `push-pat` now requires the two App secrets, because the issue says
  workflows must "no longer depend on shared-credential paths". It still checks
  that only the two `bot-push` steps are given a push credential.
- `tests/issue_1286_workflow_permissions.rs` and
  `tests/issue_2072_canonical_runlib.rs`: the same change, plus an assertion that
  `push-pat` is absent. The write-scope, `allow-github-token`, off-disk and
  fork-skip assertions remain.
- `tests/issue_1992_ci_doc_accuracy.rs`: now counts a `python3 scripts/check-*`
  line in `quality.sh` as a step that `CONTRIBUTING.md` must list.
- `tests/issue_1914_codeowners_enforcement_scripts.rs`: the new check joins the
  scripts that must have the same owners as the supply-chain policy files.
- `tests/issue_1865_quality_gate_no_dep_mutation.rs`,
  `tests/issue_2506_fuzz_lockfile_sync.rs` and `scripts/test_cargo_cleanup.py`:
  their fixtures run `quality.sh`, so they gain stand-ins for the two new
  scripts. No assertion changed.
- `tests/issue_1486_codeowners.rs` and
  `tests/issue_1878_ci_version_increment_no_reresolve.rs`: wording only.
