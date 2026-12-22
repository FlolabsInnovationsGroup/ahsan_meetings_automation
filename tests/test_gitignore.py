"""Credentials and server data must never be committable. A merge once
dropped these .gitignore rules silently; this keeps them from going again."""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

MUST_BE_IGNORED = [
    ".env",
    ".env.bak",
    "secrets/highlight-cutter.env",
    "secrets/highlight-cutter.pem",
    "any-key.pem",
    "deploy/caddy.env",
    "data/youtube_token.json",
    # a local run keeps its files under storage/
    "storage/youtube_token.json",
    "storage/reels/job-1/short_01.mp4",
    "storage/state/archive.sqlite",
    "storage/buddy/service_key.pem",
    "storage/buddy/file_link.key",
    "storage/buddy/outbox/event.json",
    "auto-update.log",
    "auto-update.app.log",
]


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_secret_paths_are_ignored(path):
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, check=False)
    assert result.returncode == 0, f"{path} is not in .gitignore"


def test_env_example_stays_tracked():
    result = subprocess.run(["git", "check-ignore", "-q", ".env.example"], cwd=ROOT, check=False)
    assert result.returncode == 1
