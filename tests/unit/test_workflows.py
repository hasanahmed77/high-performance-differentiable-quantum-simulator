"""The benchmark workflows do what ADR-0008 D7 and the GPU rule say (QS-1105).

They're read as YAML: a test can't run a scheduled workflow, but it can check its triggers,
permissions and threshold.
"""

import re
from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _load(name: str) -> dict[str, Any]:
    data: dict[Any, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def test_the_nightly_runs_only_on_schedule_and_by_hand() -> None:
    nightly = _load("nightly-benchmarks.yml")
    assert set(nightly["on"]) == {"schedule", "workflow_dispatch"}


def test_the_nightly_uses_the_approved_threshold_and_reruns() -> None:
    """ADR-0008 D7: 10%, and a regression is rerun once before it counts."""
    nightly = _load("nightly-benchmarks.yml")
    assert nightly["env"]["FACTOR"] == "1.1"
    steps = nightly["jobs"]["regressions"]["steps"]
    compare = next(s for s in steps if s.get("name") == "Compare")["run"]
    assert "for attempt in 1 2" in compare
    assert '--factor "$FACTOR"' in compare


def test_the_nightly_can_write_only_what_it_needs() -> None:
    nightly = _load("nightly-benchmarks.yml")
    assert nightly["permissions"] == {"contents": "read"}
    assert nightly["jobs"]["regressions"]["permissions"] == {
        "contents": "write",
        "issues": "write",
    }


@pytest.mark.parametrize("name", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_no_workflow_runs_on_a_self_hosted_runner(name: str) -> None:
    """The GPU workstation is never reachable from GitHub Actions (ADR-0007 D5, amended)."""
    for job in _load(name)["jobs"].values():
        assert "self-hosted" not in str(job.get("runs-on", ""))


def test_every_pull_request_runs_the_asv_benchmarks_once() -> None:
    ci = _load("ci.yml")
    steps = ci["jobs"]["comparisons"]["steps"]
    assert any("asv run --python=same --quick" in s.get("run", "") for s in steps)
    assert "comparisons" in ci["jobs"]["ci-success"]["needs"]


def test_the_nightly_builds_only_ketjet_and_never_calls_a_build_failure_a_regression() -> None:
    """Found by the QS-1105 acceptance run: asv's default build left every dependency's wheel
    beside ketjet's, failed with "multiple wheels", and exited with 1 as for a regression."""
    import json  # noqa: PLC0415

    conf = json.loads((WORKFLOWS.parents[1] / "asv.conf.json").read_text(encoding="utf-8"))
    assert conf["build_command"] == [
        "python -m pip wheel --no-deps -w {build_cache_dir} {build_dir}"
    ]
    compare = next(
        s
        for s in _load("nightly-benchmarks.yml")["jobs"]["regressions"]["steps"]
        if s.get("id") == "compare"
    )
    assert "set -o pipefail" in compare["run"]
    assert 'grep -q "Failed to build the project"' in compare["run"]


def test_only_unstarted_ci_jobs_are_retried_and_at_most_twice() -> None:
    """The PO's decision of 2026-11-30: retry jobs GitHub never started, never real failures."""
    retry = _load("retry-unstarted.yml")
    assert retry["on"] == {"workflow_run": {"workflows": ["CI"], "types": ["completed"]}}
    assert retry["permissions"] == {"contents": "read"}
    job = retry["jobs"]["retry"]
    assert job["permissions"] == {"actions": "write"}
    assert "run_attempt < 3" in job["if"]
    step = job["steps"][0]
    assert "(.steps // []) | length > 0" in step["env"]["FILTER"]
    assert '[ "$started" -ne 0 ]' in step["run"]


def test_the_cpp_tests_run_under_both_sanitizers_on_linux() -> None:
    # ADR-0009 D6, QS-708: every change to the C++ runs its tests under ASan and UBSan.
    native = _load("native.yml")
    assert "src/native/**" in native["on"]["pull_request"]["paths"]
    linux = [
        entry
        for entry in native["jobs"]["cpp-tests"]["strategy"]["matrix"]["include"]
        if entry["os"] == "ubuntu-latest"
    ]
    assert [entry["sanitize"] for entry in linux] == ["ON"]
    cmake = (WORKFLOWS.parents[1] / "src" / "native" / "tests" / "CMakeLists.txt").read_text()
    assert "-fsanitize=address,undefined" in cmake
    assert "-fno-sanitize-recover=all" in cmake


def test_wheels_are_built_and_checked_for_every_platform() -> None:
    # QS-709: one wheel per platform, each checked in a clean environment before release.
    wheels = _load("wheels.yml")
    assert {"pull_request", "workflow_dispatch", "workflow_call"} <= set(wheels["on"])
    assert "src/native/**" in wheels["on"]["pull_request"]["paths"]
    platforms = {e["os"] for e in wheels["jobs"]["wheel"]["strategy"]["matrix"]["include"]}
    assert platforms == {
        "ubuntu-latest",
        "ubuntu-24.04-arm",
        "macos-latest",
        "macos-15-intel",
        "windows-latest",
    }
    pyproject = (WORKFLOWS.parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'build = "cp312-*"' in pyproject  # stable ABI: one build per platform (ADR-0009 D2)
    assert "environment/check_wheel.py" in pyproject


def test_the_macos_wheels_bundle_a_pinned_libomp_not_homebrews() -> None:
    # Homebrew has no prebuilt Intel packages, so `brew install libomp` compiled LLVM and the
    # v0.3.0 release's Intel wheel overran its time limit. libomp is built from a pinned commit.
    root = WORKFLOWS.parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "brew install" not in pyproject
    assert 'before-all = "bash environment/build_libomp.sh"' in pyproject
    assert 'MACOSX_DEPLOYMENT_TARGET = "11.0"' in pyproject  # fixed, not the runner's own version
    script = (root / "environment" / "build_libomp.sh").read_text(encoding="utf-8")
    commit = re.search(r"^llvm_commit=([0-9a-f]{40})\b", script, re.MULTILINE)
    assert commit is not None
    assert "rev-parse HEAD" in script
    assert '!= "$llvm_commit"' in script
    assert "environment/build_libomp.sh" in _load("wheels.yml")["on"]["pull_request"]["paths"]


def test_the_release_publishes_the_checked_wheels_and_never_builds_from_source() -> None:
    release = _load("release.yml")
    assert release["jobs"]["wheels"]["uses"] == "./.github/workflows/wheels.yml"
    assert release["jobs"]["build"]["needs"] == "wheels"
    smoke = release["jobs"]["smoke-testpypi"]
    install = next(s for s in smoke["steps"] if s.get("name", "").startswith("Install"))
    assert "--only-binary ketjet" in install["run"]
    assert any("check_wheel.py" in s.get("run", "") for s in smoke["steps"])
    assert release["jobs"]["publish-pypi"]["environment"]["name"] == "pypi"  # the PO's approval
