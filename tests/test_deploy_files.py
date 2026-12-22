"""The files that run on the server and in CI: one keep-time rule for jobs, tests
on both branches, and nothing private in the public deploy log."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"


def test_the_tests_run_on_development_and_only_main_is_deployed():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8"))
    triggers = workflow.get("on", workflow.get(True))  # YAML reads a bare "on" as true
    assert set(triggers["push"]["branches"]) == {"main", "development"}
    assert "if" not in workflow["jobs"]["test"]
    assert workflow["jobs"]["deploy"]["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/main'"


def test_a_failed_update_prints_the_reason_and_no_app_log():
    script = (DEPLOY / "auto-update.sh").read_text(encoding="utf-8")
    logs = [line.strip() for line in script.splitlines() if "docker compose logs" in line]
    assert logs and all('> "$repo_dir/auto-update.app.log"' in line for line in logs)
    assert "$(exit_reason)" in script and "{{.State.ExitCode}}" in script


@pytest.mark.skipif(os.name != "posix", reason="runs on the server's system")
def test_the_daily_cleanup_leaves_the_jobs_to_the_app(tmp_path):
    old = 1_600_000_000
    for name in ("jobs/held/job.json", "videos/loose.mp4", "transcripts/loose.vtt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        os.utime(path, (old, old))
        os.utime(path.parent, (old, old))
    subprocess.run(["bash", str(DEPLOY / "cleanup.sh")], check=True, env={**os.environ, "DATA_DIR": str(tmp_path)})
    assert (tmp_path / "jobs/held/job.json").exists()
    assert not (tmp_path / "videos/loose.mp4").exists() and not (tmp_path / "transcripts/loose.vtt").exists()


def test_the_daily_cleanup_names_no_job_folder():
    lines = (DEPLOY / "cleanup.sh").read_text(encoding="utf-8").splitlines()
    assert not [line for line in lines if "jobs" in line and not line.lstrip().startswith("#")]
