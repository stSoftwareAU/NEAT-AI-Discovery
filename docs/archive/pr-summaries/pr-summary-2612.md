## Summary

Turns the fleet quality gate green on `Develop` again. The red `source targets` check
was a false positive: it reads any shell line that starts with `source` or `.` as a
`source` directive. In `bump-deps.sh` an awk program had a line starting with the awk
variable `source !~ /…/`, and the check took the regex as a missing file
(`bump-deps.sh:261`). The awk variable is renamed to `pkg_source`, which changes nothing
about how the program behaves. The same branch also fixes two other things that stopped
`./quality.sh` passing on this host. It also lets the worker's pre-push run of the
`family-sync.yml` pins step finish outside Actions. Closes #2612.

## Spec

### Intent and Rationale

- Renaming the awk variable is the smallest fix: the worker's check is in another repository, and a `# skip` or `shellcheck` marker would hide the line rather than fix the wording that misled the check
- `./quality.sh` failed on the untouched tree here in two other places, so the gate could not go green until those were fixed too: an unresolved rustdoc link (`cargo doc` runs with `-D warnings`) and two gate tests whose restricted `PATH` (`<stubs>:/usr/bin:/bin`) could not find `jq` installed in `/usr/local/bin`

### Essential Design Decisions

- `link_host_jq` links the host's real `jq` into the stub directory and leaves real `cargo` off `PATH`, so the tests still prove the gate never calls a real dependency upgrade. When the host has no `jq`, nothing is linked and the gate fails loudly, naming `jq`
- The helper is in `tests/common/runlib_support.rs` so both gate tests call one copy
- The `family-sync.yml` "Refresh family pins" step prints `changed=<bool>` and appends it to `$GITHUB_OUTPUT` only when that variable is set, the same guard as `quality/lint_scope.sh`. Actions always sets it, so the job's output and the push decision are unchanged there

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@6f419f2 — 0 overlapping commits. Classification: **actionable**
- The `source targets` check is `runSourceTargetCheck` in VibeCoder `worker/deno/lib/quality_gate.ts`. Its pattern is `/^\s*(source|\.) +(.+)/` over every `.sh` file, and only targets with no `$` or backtick are checked

## Evidence

- Ran a copy of the worker's `runSourceTargetCheck` logic over the base tree (`6f419f2`). It reported `bump-deps.sh:261 sources '!~ /^git[+]https:\/\/github[.]com\/stSoftwareAU\/…' missing` (1 checked). Over the head it reported no missing target (0 checked)
- The worker's pre-push gate runs the family-sync pins step locally. Bump-deps and the whole test suite passed, then it stopped at `line 9: GITHUB_OUTPUT: unbound variable`. I pulled the edited step out of the YAML, stubbed `bump-deps.sh`, `git diff` and `cargo`, and ran it with `bash -eo pipefail` for both lockfile states. With `GITHUB_OUTPUT` unset it exits 0 and prints `changed=false` or `changed=true`. With it set, it exits 0 and writes the same line to the file
- `./quality.sh < /dev/null` on the head passed: `✅ All quality checks passed!`

## Acceptance Criteria

- The issue has no acceptance-criteria list. Nothing it asks is left undone.

## Test Plan

- Edited `tests/issue_1865_quality_gate_no_dep_mutation.rs` and `tests/issue_2506_fuzz_lockfile_sync.rs`: each adds one `link_host_jq(&bin)` call. No assertion was removed or changed. They still prove the gate makes no dependency-mutating `cargo` call and syncs the fuzz lockfile.
- Added `link_host_jq` to `tests/common/runlib_support.rs`. It is a test fixture helper and has no test of its own.
- `bump-deps.sh` is covered by its existing tests, which run in the gate. The rename touches only a variable that is local to the awk program.
- `.github/workflows/family-sync.yml` is covered by the existing `tests/issue_2072_canonical_runlib.rs` (12 passed) and `tests/issue_1286_workflow_permissions.rs` (3 passed) on the head. No test was added for the `GITHUB_OUTPUT` guard. The gate's own re-run of the step is its check
- Full `./quality.sh < /dev/null` on the head: passed. It covers fmt, clippy, all test targets, `cargo doc -D warnings` and the release build.
