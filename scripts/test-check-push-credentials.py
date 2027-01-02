#!/usr/bin/env python3
"""Tests for scripts/check-push-credentials.py.

Each case changes one thing in a copy of the repository's own workflows and
composite actions, runs the real checker on it and asserts which rule it names.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import yaml
except ImportError:
    sys.exit("FAIL: PyYAML is required (python3 -m pip install pyyaml)")

ROOT = Path(__file__).resolve().parent.parent
CHECKER = ROOT / "scripts/check-push-credentials.py"
# Every job that pushes, as (workflow, job).
PUSHERS = (
    ("ci.yml", "version-increment"),
    ("ci.yml", "auto-format"),
    ("family-sync.yml", "commit"),
)
WRITERS = ("ci.yml", "family-sync.yml")
ACTION = "actions/setup-rust/action.yml"
SHARED = "reads the shared ACTIONS_PUSH token"
UNNAMED = "passes on secrets it does not name"
RUN_CHECKER = "python3 scripts/check-push-credentials.py"
NOT_RUN = "ci.yml: no job runs scripts/check-push-credentials.py"


class PushCredentialTests(unittest.TestCase):
    def setUp(self):
        """A fresh copy; each subTest calls it again to start clean."""
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.github = Path(work.name)
        for part in ("workflows", "actions"):
            shutil.copytree(ROOT / ".github" / part, self.github / part)

    def load(self, name):
        path = self.github / "workflows" / name
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    def dump(self, name, document):
        path = self.github / "workflows" / name
        path.write_text(yaml.safe_dump(document), encoding="utf-8")

    @staticmethod
    def push(workflow, job_name):
        """The named job and its bot-push step."""
        job = workflow["jobs"][job_name]
        step = next(s for s in job["steps"] if "/bot-push@" in s.get("uses", ""))
        return job, step

    def change(self, name, job_name, mutate):
        """Apply `mutate(workflow, job, step)` to the copy's `name`."""
        workflow = self.load(name)
        mutate(workflow, *self.push(workflow, job_name))
        self.dump(name, workflow)

    def edit(self, name, mutate):
        """Apply `mutate(workflow)` to the copy's `name`."""
        workflow = self.load(name)
        mutate(workflow)
        self.dump(name, workflow)

    def run_checker(self):
        return subprocess.run(
            [sys.executable, str(CHECKER), str(self.github)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def assert_rejected(self, *needles):
        """Every needle is reported, and nothing else is."""
        result = self.run_checker()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        for needle in needles:
            self.assertIn(needle, result.stderr)
        for line in result.stderr.splitlines():
            if line.startswith("FAIL "):
                self.assertTrue(any(needle in line for needle in needles), line)

    def assert_accepted(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def set_env(self, value):
        def mutate(workflow):
            workflow["jobs"]["quality"]["env"]["TOKEN"] = value

        self.edit("ci.yml", mutate)

    def test_accepts_the_committed_workflows(self):
        self.assert_accepted()

    def test_rejects_a_writer_given_the_shared_token_back(self):
        for name, job in PUSHERS:
            with self.subTest(name=name, job=job):
                self.setUp()
                self.change(name, job, lambda w, j, s: s["with"].update(
                    {"push-pat": "${{ secrets.ACTIONS_PUSH }}"}))
                self.assert_rejected(f"job {job}: push-pat", f"job {job}: {SHARED}")

    def test_rejects_any_push_pat(self):
        for key in ("push-pat", "Push-Pat"):
            with self.subTest(key=key):
                self.setUp()
                self.change("family-sync.yml", "commit", lambda w, j, s: s["with"].update(
                    {key: "${{ github.token }}"}))
                self.assert_rejected("job commit: push-pat")

    def test_rejects_every_spelling_of_the_shared_token(self):
        for value in (
            "${{secrets.actions_push}}",
            "${{ secrets['ACTIONS_PUSH'] }}",
            "${{ steps.app.outputs.token || secrets.ACTIONS_PUSH }}",
            "${{ github.token ||\n  secrets[\n  'ACTIONS_PUSH'\n  ] }}",
        ):
            with self.subTest(value=value):
                self.setUp()
                self.set_env(value)
                self.assert_rejected(f"job quality: {SHARED}")

    def test_rejects_the_shared_token_in_a_script(self):
        self.edit("ci.yml", lambda w: w["jobs"]["quality"]["steps"].append(
            {"run": "echo '${{ secrets.ACTIONS_PUSH }}'"}))
        self.assert_rejected(f"job quality: {SHARED}")

    def test_rejects_the_shared_token_in_a_composite_action(self):
        path = self.github / ACTION
        action = yaml.safe_load(path.read_text(encoding="utf-8"))
        action["runs"]["steps"][0]["env"] = {"TOKEN": "${{ secrets.ACTIONS_PUSH }}"}
        path.write_text(yaml.safe_dump(action), encoding="utf-8")
        self.assert_rejected(f"action.yml: action: {SHARED}")

    def add_action_push(self, extra, drop=()):
        """Give a composite action a copy of a committed bot-push step."""
        _, step = self.push(self.load("ci.yml"), "auto-format")
        step["with"].update(extra)
        for key in drop:
            del step["with"][key]
        path = self.github / ACTION
        action = yaml.safe_load(path.read_text(encoding="utf-8"))
        action["runs"]["steps"].append(step)
        path.write_text(yaml.safe_dump(action), encoding="utf-8")

    def test_accepts_a_correct_bot_push_in_a_composite_action(self):
        self.add_action_push({})
        self.assert_accepted()

    def test_rejects_a_bad_bot_push_in_a_composite_action(self):
        cases = {
            "push-pat": ({"push-pat": "${{ github.token }}"}, ()),
            "allow-github-token": ({}, ("allow-github-token",)),
        }
        for needle, (extra, drop) in cases.items():
            with self.subTest(needle=needle):
                self.setUp()
                self.add_action_push(extra, drop)
                self.assert_rejected(f"action.yml: composite action: {needle}")

    def test_rejects_secrets_it_does_not_name(self):
        for value in (
            "${{ toJSON(secrets) }}",
            "${{ toJSON(secrets.*) }}",
            "${{ join(secrets.*, ',') }}",
            "${{ secrets[format('ACTIONS_{0}', 'PUSH')] }}",
        ):
            with self.subTest(value=value):
                self.setUp()
                self.set_env(value)
                self.assert_rejected(f"job quality: {UNNAMED}")

    def test_rejects_inherited_secrets(self):
        self.edit("ci.yml", lambda w: w["jobs"]["security"].update({"secrets": "inherit"}))
        self.assert_rejected("job security: `secrets: inherit`")

    def test_accepts_look_alikes(self):
        for value in (
            "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
            "${{ secrets['CODECOV_TOKEN'] }}",
            "ACTIONS_PUSH",
        ):
            with self.subTest(value=value):
                self.setUp()
                self.set_env(value)
                self.assert_accepted()

    def test_accepts_a_comment_naming_the_shared_token(self):
        with (self.github / "workflows/ci.yml").open("a", encoding="utf-8") as file:
            file.write("# ${{ secrets.ACTIONS_PUSH }}\n")
        self.assert_accepted()

    def test_rejects_allowing_the_github_token(self):
        for name, job in PUSHERS:
            for value in (None, "true", True):
                with self.subTest(job=job, value=value):
                    def mutate(w, j, s):
                        del s["with"]["allow-github-token"]
                        if value is not None:
                            s["with"]["allow-github-token"] = value

                    self.setUp()
                    self.change(name, job, mutate)
                    self.assert_rejected(f"job {job}: allow-github-token")

    def test_accepts_a_yaml_false(self):
        self.change("ci.yml", "auto-format", lambda w, j, s: s["with"].update(
            {"allow-github-token": False}))
        self.assert_accepted()

    def test_rejects_a_wrong_or_empty_app_input(self):
        swapped = {
            "app-client-id": "${{ secrets.ACTIONS_PUSH_APP_PRIVATE_KEY }}",
            "app-private-key": "${{ secrets.ACTIONS_PUSH_APP_CLIENT_ID }}",
        }
        for name, job in PUSHERS:
            for key, other in swapped.items():
                # Missing, blank, a secret that does not exist, and the other's.
                for value in (None, "", "${{ secrets.ACTIONS_PUSH_APP }}", other):
                    with self.subTest(job=job, key=key, value=value):
                        def mutate(w, j, s):
                            del s["with"][key]
                            if value is not None:
                                s["with"][key] = value

                        self.setUp()
                        self.change(name, job, mutate)
                        self.assert_rejected(f"job {job}: {key} must be")

    def test_rejects_a_hidden_skipped_or_held_push(self):
        cases = {
            "an if:": lambda w, j, s: s.update({"if": "always()"}),
            "on the bot-push step": lambda w, j, s: s.update({"continue-on-error": True}),
            "on the job": lambda w, j, s: j.update({"continue-on-error": True}),
            "environment: can hold the push for manual approval": lambda w, j, s: j.update(
                {"environment": "production"}),
        }
        for name, job in PUSHERS:
            for needle, mutate in cases.items():
                with self.subTest(job=job, needle=needle):
                    self.setUp()
                    self.change(name, job, mutate)
                    self.assert_rejected(needle)

    def test_accepts_continue_on_error_false(self):
        def mutate(w, j, s):
            j["continue-on-error"] = s["continue-on-error"] = False

        self.change("family-sync.yml", "commit", mutate)
        self.assert_accepted()

    def test_accepts_an_environment_or_if_on_other_jobs(self):
        def mutate(w):
            w["jobs"]["quality"]["environment"] = "production"
            w["jobs"]["quality"]["continue-on-error"] = True
            w["jobs"]["auto-format"]["if"] = "always()"

        self.edit("ci.yml", mutate)
        self.assert_accepted()

    def test_rejects_any_write_scope_on_a_pushing_job(self):
        for name, job in PUSHERS:
            for scope in ("contents", "issues"):
                with self.subTest(job=job, scope=scope):
                    self.setUp()
                    self.change(name, job, lambda w, j, s: j.update(
                        {"permissions": {scope: "write"}}))
                    self.assert_rejected(
                        f"job {job}: has a bot-push step and is granted write on {scope}")

    def test_rejects_a_workflow_level_write_scope_a_pushing_job_inherits(self):
        def mutate(w, j, s):
            del j["permissions"]
            w["permissions"] = {"issues": "write"}

        self.change("family-sync.yml", "commit", mutate)
        self.assert_rejected("job commit: has a bot-push step and is granted write on issues")

    def test_rejects_contents_write_on_any_job(self):
        cases = (("ci.yml", "security"), ("msrv.yml", "msrv"))
        for name, job in cases:
            with self.subTest(job=job):
                self.setUp()
                self.edit(name, lambda w: w["jobs"][job].update(
                    {"permissions": {"contents": "write"}}))
                self.assert_rejected(f"{name}: job {job}: is granted contents: write")

    def test_accepts_other_write_scopes_on_jobs_that_do_not_push(self):
        # The committed `security` job, whose reusable workflow comments on PRs.
        security = self.load("ci.yml")["jobs"]["security"]
        self.assertEqual(security["permissions"]["issues"], "write")
        self.edit("msrv.yml", lambda w: w["jobs"]["msrv"].update(
            {"permissions": {"contents": "read", "issues": "write"}}))
        self.assert_accepted()

    def test_rejects_permissions_that_do_not_list_scopes(self):
        for value in ("write-all", "read-all", None):
            for level in ("job", "workflow"):
                with self.subTest(value=value, level=level):
                    def mutate(w):
                        holder = w["jobs"]["msrv"] if level == "job" else w
                        holder["permissions"] = value

                    self.setUp()
                    self.edit("msrv.yml", mutate)
                    self.assert_rejected(
                        f"job msrv: permissions must list its scopes, not {value!r}")

    def test_rejects_permissions_declared_nowhere(self):
        self.edit("msrv.yml", lambda w: w.pop("permissions"))
        self.assert_rejected("job msrv: permissions must list its scopes, not None")

    def test_accepts_an_empty_permissions_mapping(self):
        self.edit("msrv.yml", lambda w: w.update({"permissions": {}}))
        self.assert_accepted()

    def test_rejects_a_writer_that_misses_a_pull_request_event(self):
        for name in WRITERS:
            for kind in ("opened", "synchronize", "reopened", "ready_for_review"):
                with self.subTest(name=name, kind=kind):
                    self.setUp()
                    self.edit(name, lambda w: w[True]["pull_request"]["types"].remove(kind))
                    self.assert_rejected(f"{name}: pull_request types must include {kind}")

    def test_rejects_default_types_which_miss_ready_for_review(self):
        cases = {
            "omitted": lambda w: w[True]["pull_request"].pop("types"),
            "string trigger": lambda w: w.update({True: "pull_request"}),
            "list trigger": lambda w: w.update({True: ["pull_request"]}),
        }
        for label, mutate in cases.items():
            with self.subTest(label=label):
                self.setUp()
                self.edit("ci.yml", mutate)
                self.assert_rejected("types must include ready_for_review")

    def test_rejects_a_string_of_types_naming_one_event(self):
        self.edit("ci.yml", lambda w: w[True]["pull_request"].update({"types": "opened"}))
        self.assert_rejected(*(
            f"ci.yml: pull_request types must include {kind}"
            for kind in ("synchronize", "reopened", "ready_for_review")
        ))

    def test_rejects_ci_no_longer_running_the_checker(self):
        def replace(new):
            def mutate(job, step):
                self.assertIn(RUN_CHECKER, step["run"])
                step["run"] = step["run"].replace(RUN_CHECKER, new)

            return mutate

        cases = {
            "step removed": lambda j, s: j["steps"].remove(s),
            "commented out": replace(f"# {RUN_CHECKER}"),
            "failure ignored": replace(f"{RUN_CHECKER} || true"),
            "shell conditional": replace(f"if false; then\n  {RUN_CHECKER}\nfi"),
            "early exit": replace(f"exit 0\n{RUN_CHECKER}"),
            "set +e and a later command": replace(f"set +e\n{RUN_CHECKER}\ntrue"),
            "never-called function": replace(f"check() {{\n  {RUN_CHECKER}\n}}"),
            "step if:": lambda j, s: s.update({"if": "always()"}),
            "step continue-on-error": lambda j, s: s.update({"continue-on-error": True}),
            "job continue-on-error": lambda j, s: j.update({"continue-on-error": True}),
        }
        for label, change in cases.items():
            with self.subTest(label=label):
                def mutate(workflow):
                    job = workflow["jobs"]["validation"]
                    step = next(
                        s for s in job["steps"] if RUN_CHECKER in s.get("run", ""))
                    change(job, step)

                self.setUp()
                self.edit("ci.yml", mutate)
                self.assert_rejected(NOT_RUN)

    def test_rejects_a_writer_not_run_on_pull_requests(self):
        self.edit("ci.yml", lambda w: w.update({True: "workflow_dispatch"}))
        self.assert_rejected("ci.yml: must run on pull_request")

    def test_accepts_other_triggers(self):
        self.edit("family-sync.yml", lambda w: w[True].update({"workflow_dispatch": None}))
        self.assert_accepted()

    def test_rejects_a_writer_job_with_no_bot_push_step(self):
        for name, job in PUSHERS:
            cases = {
                "step removed": lambda w, j, s: j["steps"].remove(s),
                "job removed": lambda w, j, s: w["jobs"].pop(job),
                "another action": lambda w, j, s: s.update({"uses": "./bot-push"}),
            }
            for label, mutate in cases.items():
                with self.subTest(job=job, label=label):
                    self.setUp()
                    self.change(name, job, mutate)
                    self.assert_rejected(f"{name}: job {job}: has no bot-push step")

    def test_rejects_a_deleted_writer(self):
        for name in WRITERS:
            with self.subTest(name=name):
                self.setUp()
                (self.github / "workflows" / name).unlink()
                self.assert_rejected(f"{name}: this bot-push workflow is missing")

    def test_rejects_an_unreadable_workflow(self):
        cases = {
            b"jobs: [\n": "not valid YAML",
            b"\xff\n": "not valid YAML or UTF-8",
            b"- jobs\n": "the file must be a mapping",
            b"name: x\n": "has no jobs mapping",
            b"permissions: {}\njobs:\n  a: b\n": "job a: must be a mapping",
        }
        for content, needle in cases.items():
            with self.subTest(content=content):
                (self.github / "workflows/msrv.yml").write_bytes(content)
                self.assert_rejected(f"msrv.yml: {needle}")

    def test_reports_no_workflows_with_exit_2(self):
        shutil.rmtree(self.github / "workflows")
        result = self.run_checker()
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("no workflow found", result.stderr)


if __name__ == "__main__":
    unittest.main()
