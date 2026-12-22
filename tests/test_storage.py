"""The side panel's "Clear old jobs": deletes every finished job, never one
that runs, uploads, is kept with .keep, waits at the AI's picks, or that the
autopilot is still posting; what is on YouTube stays in the posted list."""

from fastapi.testclient import TestClient

import api.main as api_main
from autopilot.store import Meeting
from core.config import get_settings
from core.models import JobRecord, JobStatus
from ledger import uploads
from ledger.uploads import get_ledger
from tests.test_publish import _finished_job


def _job(job_id: str, status: JobStatus, **fields) -> JobRecord:
    job = JobRecord(job_id=job_id, status=status, **fields)
    api_main.job_store.create(job)
    return job


def test_clear_old_jobs_deletes_only_finished_jobs_nobody_needs(monkeypatch):
    jobs_dir = get_settings().jobs_dir
    done = _finished_job("done1")
    _finished_job("failed1").status = JobStatus.FAILED
    api_main.job_store.update(api_main.job_store.get("failed1"))
    _job("running1", JobStatus.RENDERING_SHORTS)
    _job("picks1", JobStatus.DECIDED)
    _job("uploading1", JobStatus.DONE, youtube_status="uploading")
    _job("kept1", JobStatus.DONE)
    (jobs_dir / "kept1" / ".keep").write_text("")
    _job("autopilot1", JobStatus.DONE)
    with api_main.autopilot_store.editing() as state:
        state.meetings["m1"] = Meeting(uuid="m1", state="posting", job_id="autopilot1")
    # a video it posted stays on the list after its job is gone
    get_ledger().record_existing(uploads.full_item(done), title="Weekly", url="https://youtu.be/dQw4w9WgXcQ")

    client = TestClient(api_main.app)
    before = client.get("/storage").json()
    assert before["old_jobs"] == 2 and before["old_jobs_bytes"] > 0 and before["disk_free_bytes"] > 0

    body = client.post("/storage/clear-jobs").json()
    assert body["deleted"] == 2 and body["freed_bytes"] == before["old_jobs_bytes"]
    assert body["old_jobs"] == 0
    assert not (jobs_dir / "done1").exists() and not (jobs_dir / "failed1").exists()
    for kept in ("running1", "picks1", "uploading1", "kept1", "autopilot1"):
        assert (jobs_dir / kept / "job.json").exists(), kept
    assert client.get("/posted").json()["meetings"][0]["full"]["url"] == "https://youtu.be/dQw4w9WgXcQ"


def test_a_job_in_the_queue_is_never_cleared(monkeypatch):
    _finished_job("queued-rerun")
    monkeypatch.setattr(api_main.job_queue, "contains", lambda job_id: job_id == "queued-rerun")
    body = TestClient(api_main.app).post("/storage/clear-jobs").json()
    assert body["deleted"] == 0
    assert (get_settings().jobs_dir / "queued-rerun" / "job.json").exists()


# ------------------------------------------------------------------ automatic deletion


def _aged(job: JobRecord, hours: float, now) -> None:
    from datetime import timedelta

    job.updated_at = now - timedelta(hours=hours)  # the cached record, as the sweep reads it


def test_finished_jobs_untouched_for_the_chosen_hours_are_deleted():
    from datetime import UTC, datetime, timedelta

    from ledger import prefs

    prefs.set_retention_hours(30)
    now = datetime(2026, 11, 2, 12, 0, tzinfo=UTC)
    jobs_dir = get_settings().jobs_dir
    old, fresh = _finished_job("old1"), _finished_job("fresh1")
    busy = _job("busy1", JobStatus.DONE, youtube_status="uploading")
    running = _job("running2", JobStatus.SLICING)
    for job, hours in ((old, 31), (fresh, 29), (busy, 40), (running, 40)):
        _aged(job, hours, now)
    assert api_main.sweep_old_jobs(now) == 1
    assert not (jobs_dir / "old1").exists()
    for kept in ("fresh1", "busy1", "running2"):
        assert (jobs_dir / kept / "job.json").exists(), kept
    prefs.set_retention_hours(0)  # never
    assert api_main.sweep_old_jobs(now + timedelta(days=30)) == 0


def test_the_hours_are_chosen_on_the_page_saved_and_applied_at_once(monkeypatch):
    from datetime import UTC, datetime

    client = TestClient(api_main.app)
    assert client.get("/storage").json()["retention_hours"] == 0  # tests run with JOB_RETENTION_HOURS=0
    _aged(_finished_job("week-old"), 24 * 7, datetime.now(UTC))
    body = client.post("/storage/retention", json={"hours": 48}).json()
    assert body["retention_hours"] == 48 and body["old_jobs"] == 0  # the week-old job went at once
    assert not (get_settings().jobs_dir / "week-old").exists()
    saved = (get_settings().storage_dir / "state" / "prefs.json").read_text(encoding="utf-8")
    assert '"job_retention_hours": 48' in saved
    assert client.post("/storage/retention", json={"hours": -1}).status_code == 422


def test_the_page_choice_wins_over_env_and_env_is_the_default(monkeypatch):
    from ledger import prefs

    monkeypatch.setenv("JOB_RETENTION_HOURS", "30")
    get_settings.cache_clear()
    assert prefs.retention_hours() == 30
    prefs.set_retention_hours(12.5)
    assert prefs.retention_hours() == 12.5


def test_below_4_gb_free_the_oldest_finished_jobs_go_first_until_there_is_room(monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    gb = 1024**3
    disk = {"free": 3.0 * gb}
    monkeypatch.setattr(api_main.shutil, "disk_usage", lambda path: SimpleNamespace(free=disk["free"]))
    real_delete = api_main.delete_job_files

    def delete_and_free(store, job_id):
        real_delete(store, job_id)
        disk["free"] += 0.6 * gb  # each deleted job frees 0.6 GB

    monkeypatch.setattr(api_main, "delete_job_files", delete_and_free)
    now = datetime.now(UTC)
    for name, hours in (("newest", 1), ("oldest", 50), ("middle", 20)):
        _aged(_finished_job(name), hours, now)
    busy = _job("uploading2", JobStatus.DONE, youtube_status="uploading")
    _aged(busy, 99, now)
    assert api_main.free_space_if_low() == 2  # 3.0 -> 3.6 -> 4.2 GB: stops there
    jobs_dir = get_settings().jobs_dir
    assert not (jobs_dir / "oldest").exists() and not (jobs_dir / "middle").exists()
    assert (jobs_dir / "newest" / "job.json").exists() and (jobs_dir / "uploading2" / "job.json").exists()
    assert api_main.free_space_if_low() == 0  # enough room now


def test_startup_uses_the_hours_chosen_on_the_page():
    import json
    from datetime import UTC, datetime, timedelta

    from api.jobs import JobStore
    from api.queue import reconcile_on_startup

    _finished_job("startup-old")
    path = get_settings().jobs_dir / "startup-old" / "job.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["updated_at"] = (datetime.now(UTC) - timedelta(hours=10)).isoformat()  # last touched 10 h ago
    path.write_text(json.dumps(record), encoding="utf-8")
    assert reconcile_on_startup(JobStore(), retention_hours=12)["deleted"] == 0
    assert reconcile_on_startup(JobStore(), retention_hours=8)["deleted"] == 1


def test_a_job_short_of_disk_space_deletes_old_finished_jobs_before_giving_up(monkeypatch):
    """The Ethics & Legal meeting failed "needs 1.9 GiB but only 6.5 GiB is
    free (keeping 6.0 GiB spare)" while finished jobs still held space: the
    low-disk cleanup only starts below 4 GB."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import pytest

    from core.errors import InsufficientDisk
    from ingest import zoom

    gb = 1024**3
    monkeypatch.setenv("MIN_FREE_DISK_BYTES", str(6 * gb))
    get_settings.cache_clear()
    disk = {"free": 6.8 * gb}
    monkeypatch.setattr(api_main.shutil, "disk_usage", lambda path: SimpleNamespace(free=disk["free"]))
    real_delete = api_main.delete_job_files

    def delete_and_free(store, job_id):
        real_delete(store, job_id)
        disk["free"] += 0.6 * gb

    monkeypatch.setattr(api_main, "delete_job_files", delete_and_free)
    now = datetime.now(UTC)
    for name, hours in (("old", 50), ("older", 90), ("newest", 1)):
        _aged(_finished_job(name), hours, now)
    folder = get_settings().jobs_dir / "new"
    zoom._ensure_disk(folder, int(1.9 * gb))  # needs 7.9 GB: two old jobs go, 6.8 -> 7.4 -> 8.0 GB
    jobs_dir = get_settings().jobs_dir
    assert not (jobs_dir / "older").exists() and not (jobs_dir / "old").exists()
    assert (jobs_dir / "newest" / "job.json").exists()

    with pytest.raises(InsufficientDisk):  # nothing left to delete that would be enough
        zoom._ensure_disk(folder, int(4 * gb))


# ------------------------------------------------------------------ what waits for a person


def _follow(state: str, job_id: str, touched) -> None:
    with api_main.autopilot_store.editing() as s:
        s.meetings[job_id] = Meeting(uuid=job_id, state=state, job_id=job_id, updated_at=touched.isoformat())


def test_what_waits_for_a_person_is_kept_for_the_chosen_days():
    """A held meeting, a Short with no free slot and a job stopped at the AI's picks
    outlive the 30 hours of any other finished job, for held_keep_days."""
    from datetime import UTC, datetime, timedelta

    from core.models import YoutubeUpload
    from ledger import prefs
    from publish import settings as publishing

    prefs.set_retention_hours(30)
    now = datetime.now(UTC)
    held, short, plain = _finished_job("held1"), _finished_job("short1"), _finished_job("plain1")
    picks = _job("picks2", JobStatus.DECIDED)
    short.youtube_shorts = {1: YoutubeUpload(status="skipped", error="no free release slot")}
    for job in (held, short, plain, picks):
        _aged(job, 13 * 24, now)
    _follow("needs_attention", "held1", now - timedelta(days=13))
    jobs_dir = get_settings().jobs_dir
    assert api_main.sweep_old_jobs(now) == 1 and not (jobs_dir / "plain1").exists()
    assert TestClient(api_main.app).post("/storage/clear-jobs").json()["deleted"] == 0
    for kept in ("held1", "short1", "picks2"):
        assert (jobs_dir / kept / "job.json").exists(), kept
    assert api_main.sweep_old_jobs(now + timedelta(days=2)) == 3  # past the 14 days
    # the days are a setting; 0 = like any other finished job
    _finished_job("held2")
    _aged(api_main.job_store.get("held2"), 31, now)
    _follow("needs_attention", "held2", now - timedelta(hours=31))
    assert api_main.sweep_old_jobs(now) == 0
    publishing.save({"held_keep_days": 0})
    assert api_main.sweep_old_jobs(now) == 1


def test_a_restart_keeps_what_waits_for_a_person_too():
    import json
    from datetime import UTC, datetime, timedelta

    from api.jobs import JobStore
    from api.queue import reconcile_on_startup

    long_ago = datetime.now(UTC) - timedelta(days=3)
    for name in ("held3", "posting3", "plain3"):
        _finished_job(name)
        path = get_settings().jobs_dir / name / "job.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        record["updated_at"] = long_ago.isoformat()
        path.write_text(json.dumps(record), encoding="utf-8")
    _follow("needs_attention", "held3", long_ago)
    _follow("posting", "posting3", long_ago)
    assert reconcile_on_startup(JobStore(), 30, keep=api_main._kept_jobs())["deleted"] == 1
    assert not (get_settings().jobs_dir / "plain3").exists()


def test_a_full_disk_takes_what_waits_for_a_person_last(monkeypatch):
    """A full disk would stop every meeting, so they do go, but only when nothing else is left."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    now, gone = datetime.now(UTC), []
    monkeypatch.setattr(api_main.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
    real = api_main.delete_job_files
    monkeypatch.setattr(api_main, "delete_job_files", lambda store, job_id: (gone.append(job_id), real(store, job_id)))
    for name, hours in (("held4", 99), ("plain4", 1), ("posting4", 99)):
        _aged(_finished_job(name), hours, now)
    _follow("needs_attention", "held4", now)
    _follow("posting", "posting4", now)
    assert api_main.free_space_if_low() == 2 and gone == ["plain4", "held4"]


def test_a_folder_that_is_no_job_any_more_is_swept_by_the_same_rule():
    """The daily cron used to do this; now the app has the one rule."""
    import os
    from datetime import UTC, datetime, timedelta

    from ledger import prefs

    now = datetime.now(UTC)
    jobs_dir = get_settings().jobs_dir
    for name, days in (("broken-old", 10), ("broken-new", 1), ("broken-kept", 10)):
        (jobs_dir / name).mkdir(parents=True)
        (jobs_dir / name / "job.json").write_text("{ cut", encoding="utf-8")
        stamp = (now - timedelta(days=days)).timestamp()
        if name == "broken-kept":
            (jobs_dir / name / ".keep").write_text("")
        os.utime(jobs_dir / name / "job.json", (stamp, stamp))
        os.utime(jobs_dir / name, (stamp, stamp))
    prefs.set_retention_hours(0)  # never
    api_main.sweep_old_jobs(now)
    assert (jobs_dir / "broken-old").exists()
    prefs.set_retention_hours(2)
    api_main.sweep_old_jobs(now)
    assert not (jobs_dir / "broken-old").exists()
    assert (jobs_dir / "broken-new").exists() and (jobs_dir / "broken-kept").exists()
