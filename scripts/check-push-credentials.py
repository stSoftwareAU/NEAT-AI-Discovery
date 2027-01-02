#!/usr/bin/env python3
"""Validate the credential this repository's bot jobs push with (Issue #2677).

ci.yml's `version-increment` and `auto-format` jobs and family-sync.yml's
`commit` job commit to a pull request's branch through NEAT-AI-core's
`bot-push` action. It mints a GitHub App token for this repository alone, which
GitHub expires within the hour, and a push made with it starts the branch's
checks. Given the shared ACTIONS_PUSH token, or left to fall back to
GITHUB_TOKEN, the action would quietly push with that instead when it has no
App token.

Every workflow, and every composite action under .github/actions:
  1. Reads no ACTIONS_PUSH, and passes on no secret it does not name
     (`secrets: inherit`, `toJSON(secrets)`, a computed `secrets[...]`).
Every bot-push step:
  2. Is given the push App's client id and private key, no `push-pat`, and
     `allow-github-token: "false"`, leaving no fallback: with no token, a change
     to push fails the job, except on a run Dependabot started, which GitHub
     gives no secrets (CONTRIBUTING.md, Bot Push Credential).
  3. Has no `if:`, and neither it nor its job sets `continue-on-error`, which
     would hide that failure. Its job names no `environment:`, which can hold
     the push for manual approval.
Every job of every workflow:
  4. Has permissions, its own or else the workflow's, that are a mapping of
     scopes, not `write-all`, `read-all` or the repository's default.
  5. Is not granted `contents: write`, and if it has a bot-push step is granted
     no write scope at all: the App's token does the push.
Each of ci.yml and family-sync.yml:
  6. Runs on pull requests as they are opened, updated, reopened and marked
     ready for review (their jobs skip drafts), and each job named above has a
     bot-push step.
ci.yml:
  7. Runs this script: a step's `run` is exactly `set -euo pipefail`,
     `python3 scripts/test-check-push-credentials.py` and
     `python3 scripts/check-push-credentials.py`, with no `if:`, and neither it
     nor its job sets `continue-on-error`.

A job's own `if:` and `needs:`, and a trigger's `branches:` and `paths:`
filters, are not inspected.

Usage: check-push-credentials.py [GITHUB_DIR]

Exit codes: 0 rules satisfied, 1 a rule is broken, 2 no workflow is found.
"""
from pathlib import Path
import re
import sys

try:
    import yaml
except ImportError:
    sys.exit("FAIL: PyYAML is required (python3 -m pip install pyyaml)")

DEFAULT_DIR = Path(__file__).resolve().parent.parent / ".github"
# Each workflow that pushes, and the jobs in it that must hold a bot-push step.
WRITERS = {
    "ci.yml": ("version-increment", "auto-format"),
    "family-sync.yml": ("commit",),
}
BOT_PUSH = re.compile(
    r"^stSoftwareAU/NEAT-AI-core/\.github/actions/bot-push@", re.IGNORECASE
)
# The whole script a ci.yml step must run, so that CI keeps holding these rules.
# Matched exactly: anything else in it (a condition, an early exit) could skip
# the check.
CHECK_SCRIPT = (
    "set -euo pipefail",
    "python3 scripts/test-check-push-credentials.py",
    "python3 scripts/check-push-credentials.py",
)
APP_INPUTS = {
    "app-client-id": "ACTIONS_PUSH_APP_CLIENT_ID",
    "app-private-key": "ACTIONS_PUSH_APP_PRIVATE_KEY",
}
SHARED = re.compile(
    r"\bsecrets\s*(?:\.\s*ACTIONS_PUSH(?!\w)|\[\s*'ACTIONS_PUSH'\s*\])",
    re.IGNORECASE,
)
UNNAMED = re.compile(
    r"toJSON\s*\(\s*secrets\s*\)"
    r"|\bsecrets\s*\.\s*\*"
    r"|\bsecrets\s*\[(?!\s*'[^']*'\s*\])",
    re.IGNORECASE,
)
# What GitHub runs on when `types` is omitted.
DEFAULT_TYPES = ("opened", "synchronize", "reopened")
PULL_REQUEST_TYPES = DEFAULT_TYPES + ("ready_for_review",)


def strings(node):
    """Yield every string in parsed YAML, keys included."""
    stack, seen = [node], set()
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, (dict, list)) and id(node) not in seen:
            seen.add(id(node))
            if isinstance(node, dict):
                stack.extend(node.keys())
                stack.extend(node.values())
            else:
                stack.extend(node)


def secret_problems(where, node):
    """Rule 1, on every expression under `node`."""
    for text in strings(node):
        # Everything after the first `${{`: fail-closed, and linear.
        _, found, expression = text.partition("${{")
        if not found:
            continue
        if SHARED.search(expression):
            yield f"{where}: reads the shared ACTIONS_PUSH token"
        if UNNAMED.search(expression):
            yield f"{where}: passes on secrets it does not name"


def bot_push_steps(holder):
    """The bot-push steps of a job, or of a composite action's `runs`."""
    steps = holder.get("steps") if isinstance(holder, dict) else None
    return [
        step
        for step in (steps if isinstance(steps, list) else [])
        if isinstance(step, dict) and BOT_PUSH.match(str(step.get("uses")))
    ]


def step_problems(where, step):
    """Rules 2 and 3, on one bot-push step."""
    inputs = step.get("with")
    inputs = inputs if isinstance(inputs, dict) else {}
    # GitHub matches input names case-insensitively, so `Push-Pat` counts too.
    inputs = {str(name).lower(): value for name, value in inputs.items()}
    for name, secret in APP_INPUTS.items():
        value = inputs.get(name)
        if not re.fullmatch(rf"\$\{{\{{\s*secrets\.{secret}\s*\}}\}}", str(value).strip()):
            yield f"{where}: {name} must be ${{{{ secrets.{secret} }}}}, not {value!r}"
    if "push-pat" in inputs:
        yield f"{where}: push-pat gives bot-push another token to push with"
    allow = inputs.get("allow-github-token")
    if allow is not False and allow != "false":
        yield f'{where}: allow-github-token must be "false", not {allow!r}'
    if "if" in step:
        yield f"{where}: an if: on the bot-push step can skip the push"
    if step.get("continue-on-error", False) is not False:
        yield f"{where}: continue-on-error on the bot-push step hides its failure"


def permission_problems(workflow):
    """Rules 4 and 5, on every job of a workflow."""
    for name, job in workflow["jobs"].items():
        if not isinstance(job, dict):
            continue
        scopes = job.get("permissions", workflow.get("permissions"))
        if not isinstance(scopes, dict):
            yield f"job {name}: permissions must list its scopes, not {scopes!r}"
            continue
        written = [str(scope) for scope, level in scopes.items() if level == "write"]
        if written and bot_push_steps(job):
            yield (
                f"job {name}: has a bot-push step and is granted write on "
                f"{', '.join(written)}"
            )
        elif "contents" in written:
            yield f"job {name}: is granted contents: write"


def trigger_problems(workflow):
    """Rule 6's triggers. PyYAML reads the key `on` as True."""
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        on = [on]
    if isinstance(on, list):
        on = dict.fromkeys(str(event) for event in on)
    if not isinstance(on, dict) or "pull_request" not in on:
        yield "must run on pull_request"
        return
    event = on["pull_request"] if on["pull_request"] is not None else {}
    types = event.get("types", DEFAULT_TYPES) if isinstance(event, dict) else []
    types = [types] if isinstance(types, str) else types
    types = types if isinstance(types, (list, tuple)) else []
    for kind in PULL_REQUEST_TYPES:
        if kind not in types:
            yield f"pull_request types must include {kind}"


def workflow_problems(workflow, writers):
    """All rules, on a workflow whose `writers` jobs must push."""
    jobs = workflow.get("jobs")
    if not isinstance(jobs, dict):
        yield "has no jobs mapping"
        return
    rest = {key: value for key, value in workflow.items() if key != "jobs"}
    yield from secret_problems("workflow", rest)
    for name, job in jobs.items():
        if not isinstance(job, dict):
            yield f"job {name}: must be a mapping"
            continue
        yield from secret_problems(f"job {name}", job)
        if job.get("secrets") == "inherit":
            yield f"job {name}: `secrets: inherit` passes on secrets it does not name"
        steps = bot_push_steps(job)
        for step in steps:
            yield from step_problems(f"job {name}", step)
        if steps and job.get("continue-on-error", False) is not False:
            yield f"job {name}: continue-on-error on the job hides a failed push"
        if steps and "environment" in job:
            yield f"job {name}: environment: can hold the push for manual approval"
    yield from permission_problems(workflow)
    if writers:
        yield from trigger_problems(workflow)
        for name in writers:
            if not bot_push_steps(jobs.get(name)):
                yield f"job {name}: has no bot-push step"


def runs_checker(workflow):
    """Rule 7: a step runs just CHECK_SCRIPT, and neither it nor its job can
    hide a failure. The step has no `if:`; the job's is not inspected."""
    jobs = workflow.get("jobs")
    for job in jobs.values() if isinstance(jobs, dict) else []:
        if not isinstance(job, dict) or job.get("continue-on-error", False) is not False:
            continue
        steps = job.get("steps")
        for step in steps if isinstance(steps, list) else []:
            if (
                isinstance(step, dict)
                and "if" not in step
                and step.get("continue-on-error", False) is False
                and tuple(
                    line.strip()
                    for line in str(step.get("run", "")).splitlines()
                    if line.strip()
                )
                == CHECK_SCRIPT
            ):
                return True
    return False


def action_problems(action):
    yield from secret_problems("action", action)
    for step in bot_push_steps(action.get("runs")):
        yield from step_problems("composite action", step)


def file_problems(path, is_workflow):
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as error:  # PyYAML raises more than YAMLError.
        yield f"not valid YAML or UTF-8: {error}"
        return
    if not isinstance(document, dict):
        yield "the file must be a mapping"
    elif is_workflow:
        yield from workflow_problems(document, WRITERS.get(path.name, ()))
        if path.name == "ci.yml" and not runs_checker(document):
            yield "no job runs scripts/check-push-credentials.py"
    else:
        yield from action_problems(document)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    workflows = sorted(
        path for pattern in ("*.yml", "*.yaml") for path in root.glob(f"workflows/{pattern}")
    )
    if not workflows:
        print(f"FAIL: no workflow found in {root / 'workflows'}", file=sys.stderr)
        return 2
    actions = sorted(
        path
        for pattern in ("action.yml", "action.yaml")
        for path in root.glob(f"actions/**/{pattern}")
    )
    broken = [
        (path, problem)
        for paths, is_workflow in ((workflows, True), (actions, False))
        for path in paths
        for problem in file_problems(path, is_workflow)
    ]
    names = {path.name for path in workflows}
    broken += [
        (root / "workflows" / name, "this bot-push workflow is missing")
        for name in WRITERS
        if name not in names
    ]
    for path, problem in broken:
        print(f"FAIL {path}: {problem}", file=sys.stderr)
    if broken:
        return 1
    print(f"OK   {root}: bot pushes use only the push App's token")
    return 0


if __name__ == "__main__":
    sys.exit(main())
