# PR summary: Issue #2625

## Summary

Before:
The `markdownlint` job in `markdown-lint.yml` set up Node with
`node-version: "22"`, a floating selector. Run 50941675846 (2026-12-22) got
Node 22.24.0, a patched release, but only by chance. The
`renovate-config-validator` job in `renovate-validate.yml` set up Node with
`node-version: "22"`, a floating selector. Run 42260452562 (2026-11-06) got
Node 22.23.4, which is below the patched floor 22.24.0.

After:
Each setup-node step pins the exact release `22.24.0`, and the step after it
runs `test "$(node --version)" = "v22.24.0"`, so the job fails before anything
is installed if the runner serves another Node. The action SHA pins,
permissions, install pins, gates and check names are unchanged.

Node 26 up to 26.15.0 has a critical V8 `JSON.parse` vulnerability, fixed in
26.15.1, and the 9 December 2026 security releases set the patched floors
24.24.0 and 22.24.0.

The workflow change also needs `gated_steps: 4` in the `markdownlint` entry of
`tests/issue_2560_lint_gating_workflows.rs` (setup-node, the new assert, the
install and the lint), committed together with it. This branch does not carry
the workflow change, so it keeps the test at three gated steps.

Closes #2625.
