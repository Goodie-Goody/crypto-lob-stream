"""The CI workflows give each token no more than it needs (what Scorecard's Token-Permissions checks)."""
from pathlib import Path

import pytest
import yaml

FOLDER = Path(__file__).resolve().parent.parent / ".github" / "workflows"


def _workflows(folder):
    """Every file GitHub runs as a workflow: .yml and .yaml alike."""
    return sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")])


WORKFLOWS = _workflows(FOLDER)


def _triggers(doc):
    """The on: section. YAML reads on: as True, but "on": (in quotes) as the string."""
    return doc.get(True, doc.get("on")) or {}


def _uses_pr_target(folder):
    return [w.name for w in _workflows(folder) if "pull_request_target" in str(_triggers(yaml.safe_load(w.read_text())))]


def _write(perms):
    if perms in ("write-all",):
        return ["all"]
    return [k for k, v in (perms or {}).items() if v == "write"] if isinstance(perms, dict) else []


def _can_write_repo(perms):
    w = _write(perms)
    return "contents" in w or "all" in w                     # write-all includes the repository


@pytest.mark.parametrize("perms,can", [({"contents": "write"}, True), ("write-all", True),
                                       ({"contents": "read", "actions": "write"}, False), ("read-all", False),
                                       ({}, False), (None, False)])
def test_repository_write_is_seen_however_it_is_written(perms, can):
    assert _can_write_repo(perms) is can


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_no_workflow_gives_write_access_to_all_its_jobs(wf):
    assert _write(yaml.safe_load(wf.read_text()).get("permissions")) == []


@pytest.mark.parametrize("wf", WORKFLOWS, ids=lambda p: p.name)
def test_a_job_that_can_write_the_repo_runs_no_code_of_ours(wf):
    """contents: write only in a job that neither checks the repo out nor runs commands."""
    for name, job in yaml.safe_load(wf.read_text())["jobs"].items():
        if _can_write_repo(job.get("permissions")):
            steps = job.get("steps", [])
            assert not any("run" in s or "actions/checkout" in s.get("uses", "") for s in steps), (wf.name, name)


def _workflow(name):
    return yaml.safe_load((WORKFLOWS[0].parent / name).read_text())


def test_publishing_and_the_release_happen_for_a_tag_only():
    """publish.yml also runs, as a dry run, on pull requests that change it."""
    jobs = _workflow("publish.yml")["jobs"]
    for name in ("publish", "release"):
        assert jobs[name]["if"] == "startsWith(github.ref, 'refs/tags/v')", name
    assert "if" not in jobs["build"]                                       # the dry run builds and signs


def test_nothing_reaches_pypi_until_it_is_signed():
    """A signing failure must stop the release before PyPI, not after it."""
    needs = _workflow("publish.yml")["jobs"]["publish"]["needs"]
    assert {"build", "sign"} <= set([needs] if isinstance(needs, str) else needs)


def test_a_pull_request_from_a_fork_is_not_signed():
    """A fork's pull request gets no identity token, and Sigstore would wait for a browser."""
    cond = _workflow("publish.yml")["jobs"]["sign"]["if"]
    assert "github.event_name != 'pull_request'" in cond
    assert "github.event.pull_request.head.repo.full_name == github.repository" in cond


def test_the_release_carries_each_file_and_its_signature():
    """What Scorecard's Signed-Releases looks for: a signature beside each file of a release."""
    jobs = _workflow("publish.yml")["jobs"]
    files = next(s for s in jobs["release"]["steps"] if "action-gh-release" in s.get("uses", ""))["with"]["files"]
    assert {"dist/*.tar.gz", "dist/*.whl", "dist/*.sigstore.json"} <= set(files.split())
    sign = next(s for s in jobs["sign"]["steps"] if "sigstore/gh-action-sigstore-python" in s.get("uses", ""))
    assert {"./dist/*.tar.gz", "./dist/*.whl"} <= set(sign["with"]["inputs"].split())   # both, not one
    assert not _can_write_repo(jobs["sign"].get("permissions"))           # signing can't write the repo


def test_a_release_pr_is_tested_on_macos():
    wf = _workflow("macos-weekly.yml")
    paths = wf[True]["pull_request"]["paths"]                              # yaml reads "on:" as True
    assert {"pyproject.toml", "CITATION.cff"} <= set(paths)
    assert not any(p.startswith("!") for p in paths), paths               # nothing taken back out
    runners = [j["runs-on"] for j in wf["jobs"].values()
               if any("pytest" in str(s.get("run", "")) for s in j.get("steps", []))]
    assert runners and all(str(r).startswith("macos") for r in runners), runners


def test_scorecard_can_be_run_by_hand():
    """A release is a tag, not a push to main, so Scorecard wouldn't see it until the next merge or Monday."""
    assert "workflow_dispatch" in _workflow("scorecard.yml")[True]           # yaml reads "on:" as True


def test_dependabot_never_raises_a_minimum_version():
    """With its default, Dependabot raised tests.in's minimums to the newest versions (#101), which put
    numpy 2.5 in the Python 3.11 lock, where it does not install. The locks change; the ranges don't."""
    cfg = yaml.safe_load((WORKFLOWS[0].parent.parent / "dependabot.yml").read_text())
    pip = {u["directory"]: u.get("versioning-strategy") for u in cfg["updates"] if u["package-ecosystem"] == "pip"}
    assert pip == {"/": "lockfile-only", "/.github/requirements": "lockfile-only"}


def test_dependabot_uses_only_values_it_accepts_for_pip():
    """"widen" is not one of them: Dependabot refused the whole file, so no update ran (#122)."""
    cfg = yaml.safe_load((WORKFLOWS[0].parent.parent / "dependabot.yml").read_text())
    accepted = {"auto", "increase", "increase-if-necessary", "lockfile-only"}
    assert all(u.get("versioning-strategy", "auto") in accepted for u in cfg["updates"] if u["package-ecosystem"] == "pip")


CHECK = "python3 .github/scripts/check_pr_description.py"


def _description_check_problems(wf: dict, folder=FOLDER) -> list[str]:
    """Every way this workflow could stop enforcing the description rules; empty when it enforces them."""
    found = []
    if set(_triggers(wf)) != {"pull_request"}:
        found.append(f"triggers are {sorted(map(str, _triggers(wf)))}, not pull_request only")
    elif "edited" not in (_triggers(wf)["pull_request"] or {}).get("types", []):
        found.append("not run again when the description is edited")
    if _uses_pr_target(folder):
        found.append("a workflow uses pull_request_target")
    if "defaults" in wf:
        found.append("workflow defaults can change how the check's command runs")
    runs = []
    for name, job in wf["jobs"].items():
        if job.get("permissions", wf.get("permissions")) != {"contents": "read"}:
            found.append(f"job {name}: permissions are not contents: read")
        for key in ("if", "continue-on-error", "defaults"):
            if key in job:
                found.append(f"job {name}: has {key}, so the check can be skipped or its failure ignored")
        checkouts = 0
        for step in job["steps"]:
            for key in ("if", "continue-on-error", "shell"):
                if key in step:
                    found.append(f"job {name}: a step has {key}, so it can be skipped or its failure ignored")
            if "actions/checkout" in step.get("uses", ""):
                checkouts += 1
                if step.get("with", {}).get("ref") != "${{ github.event.pull_request.base.sha }}":
                    found.append(f"job {name}: a checkout does not take main's commit")
            if "run" in step:
                runs.append(step["run"])
        if not checkouts:
            found.append(f"job {name}: no checkout of main's commit")
    if runs != [CHECK]:
        found.append(f"commands are {runs}, not the check alone")
    # Above, the ways found so far. Below, what is allowed, so no other way can be missed: the
    # workflow is exactly a checkout of main's commit and the check, with nothing added anywhere
    # (path or branch filters, a working directory, env, another action that could change the
    # script in the workspace before it runs).
    extra = set(wf) - {"name", True, "on", "permissions", "jobs"}
    if extra:
        found.append(f"workflow has {sorted(map(str, extra))}")
    pr = _triggers(wf).get("pull_request") or {}
    if set(pr) != {"types"}:
        found.append(f"pull_request has {sorted(set(pr) - {'types'})}: some pull requests could go unchecked")
    for name, job in wf["jobs"].items():
        if set(job) - {"runs-on", "steps", "permissions"}:
            found.append(f"job {name}: has {sorted(set(job) - {'runs-on', 'steps', 'permissions'})}")
        steps = job["steps"]
        checkout_ok = (len(steps) == 2 and set(steps[0]) == {"uses", "with"}
                       and steps[0]["uses"].startswith("actions/checkout@")
                       and steps[0]["with"] == {"ref": "${{ github.event.pull_request.base.sha }}",
                                                "persist-credentials": False})
        if not (checkout_ok and steps[1] == {"run": CHECK}):
            found.append(f"job {name}: steps are not exactly the checkout of main's commit, then the check")
    return found


def test_the_description_check_runs_mains_rules_and_only_them():
    """pull_request_target is blocked in public repositories since 2 December 2026 (the run ends in
    startup_failure, before any job), so the check uses pull_request. Every checkout in it takes
    main's commit, so the script and template are never the pull request's own; nothing can skip
    the check or ignore its failure; and this test, run on every pull request, is what a pull
    request would have to change to weaken the check."""
    wf = yaml.safe_load((FOLDER / "pr-description.yml").read_text())
    assert _description_check_problems(wf) == []


def _job(wf):
    return next(iter(wf["jobs"].values()))


def _check_step(wf):
    return next(st for st in _job(wf)["steps"] if st.get("run") == CHECK)


@pytest.mark.parametrize("weaken", [
    lambda wf: _check_step(wf).update({"if": "false"}),                     # the check never runs
    lambda wf: _check_step(wf).update({"continue-on-error": True}),         # its failure is ignored
    lambda wf: _job(wf).update({"if": "false"}),
    lambda wf: _job(wf).update({"continue-on-error": True}),
    lambda wf: _check_step(wf).update({"shell": "bash {0} || true"}),       # the shell swallows the failure
    lambda wf: wf.update({"defaults": {"run": {"shell": "bash {0} || true"}}}),
    lambda wf: _check_step(wf).update({"run": CHECK + " || true"}),
    lambda wf: _job(wf)["steps"][0]["with"].pop("ref"),                     # the pull request's own script
    lambda wf: _triggers(wf).update({"pull_request_target": None}),
    lambda wf: _triggers(wf)["pull_request"].update({"types": ["opened"]}),  # an edit is never checked again
    lambda wf: _job(wf).update({"permissions": {"contents": "write"}}),
    lambda wf: _triggers(wf)["pull_request"].update({"paths-ignore": ["**"]}),   # no pull request is checked
    lambda wf: _triggers(wf)["pull_request"].update({"branches": ["nowhere"]}),
    lambda wf: _check_step(wf).update({"working-directory": "/tmp"}),           # the script isn't there
    lambda wf: _check_step(wf).update({"env": {"PYTHONPATH": "/tmp/other"}}),   # other code could load first
    lambda wf: _job(wf)["steps"].insert(1, {"uses": "some/action@0123456789abcdef0123456789abcdef01234567"}),
    lambda wf: _job(wf)["steps"][0]["with"].update({"repository": "someone/else"}),
    lambda wf: wf.update({"env": {"X": "1"}}),
], ids=["step if", "step continue-on-error", "job if", "job continue-on-error", "step shell", "defaults shell",
        "command || true", "checkout of the PR", "pull_request_target", "edits not checked", "write access",
        "paths-ignore", "branches", "working directory", "step env", "another action first", "another repository",
        "workflow env"])
def test_every_way_of_weakening_the_check_is_caught(weaken, tmp_path):
    wf = yaml.safe_load((FOLDER / "pr-description.yml").read_text())
    weaken(wf)
    assert _description_check_problems(wf, tmp_path) != []


def test_pull_request_target_is_found_however_it_is_written(tmp_path):
    (tmp_path / "plain.yml").write_text("on:\n  pull_request:\njobs: {}\n")
    assert _uses_pr_target(tmp_path) == []
    (tmp_path / "quoted.yml").write_text('"on":\n  pull_request_target:\njobs: {}\n')
    (tmp_path / "long.yaml").write_text("on: [push, pull_request_target]\njobs: {}\n")
    assert _uses_pr_target(tmp_path) == ["long.yaml", "quoted.yml"]
