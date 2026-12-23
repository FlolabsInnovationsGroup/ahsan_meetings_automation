"""The scripts that run on the server, on a stand-in for it (tests/server_stand_in.py)."""

import json
import os
import sqlite3
import threading
import time

import pytest

from core.models import TERMINAL_STATUSES, JobRecord, JobStatus, YoutubeUpload
from tests.server_stand_in import ROOT, Server


@pytest.fixture
def server(tmp_path):
    return Server(tmp_path)


def live(server) -> None:
    """The release on the server runs and is healthy."""
    server.docker(container="image-old", tag_latest="image-old", running="1")


def job(server, name: str, **fields) -> None:
    folder = server.data / "jobs" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "job.json").write_text(json.dumps(fields), encoding="utf-8")


# ------------------------------------------------------------------ an update


def test_a_good_release_goes_live_and_the_one_before_is_kept(server):
    live(server)
    old, new = server.commit(), server.release("two")
    server.other_services(report_result="")
    done = server.run("auto-update.sh")
    assert done.returncode == 0, done.stdout + done.stderr
    assert server.commit() == new
    assert server.docker_has("container") == "image-new" and server.docker_has("tag-previous") == "image-old"
    assert (server.dir / ".last-good").read_text().strip() == old
    told = [c for c in server.calls() if c.startswith("report-result")]
    assert len(told) == 1 and told[0].startswith(f"report-result deploy-editor ok version={new[:12]} seconds=")
    assert not (server.data / "state" / ".deploying").exists()


def test_a_release_that_cannot_start_goes_back_without_building(server):
    live(server)
    old, new = server.commit(), server.release("two")
    server.docker(sick="image-new")
    server.other_services(report_result="")
    done = server.run("auto-update.sh")
    assert done.returncode == 1
    assert server.commit() == old  # the compose file and the Caddyfile of the image that runs
    assert server.docker_has("container") == "image-old" == server.docker_has("tag-latest")
    calls = server.calls()
    assert sum(c.startswith("docker compose build") for c in calls) == 1  # the new one; going back builds nothing
    assert f"report-result deploy-editor rolled_back reason=not healthy version={new[:12]}" in "\n".join(calls)
    assert "Back on" in done.stdout and "restarting, exit code 1" in done.stdout


def test_after_a_failed_release_the_good_image_stays_the_one_to_go_back_to(server):
    """The container is unhealthy when the next update starts (someone started a bad
    image by hand): it must not become the image to go back to."""
    live(server)
    server.docker(tag_previous="image-good", container="image-bad", tag_latest="image-bad", sick="image-bad image-new")
    good = server.commit()
    (server.dir / ".last-good").write_text(good)
    server.release("two")
    done = server.run("auto-update.sh")
    assert done.returncode == 1 and server.docker_has("container") == "image-good" and server.commit() == good


def test_a_release_that_does_not_build_changes_nothing(server):
    live(server)
    old = server.commit()
    server.release("two")
    server.docker(build_fails="1")
    done = server.run("auto-update.sh")
    assert done.returncode == 1 and server.commit() == old and server.docker_has("container") == "image-old"
    assert not any(c.startswith("docker compose up") for c in server.calls())


def test_a_front_door_that_is_not_valid_never_replaces_the_running_one(server):
    live(server)
    old = server.commit()
    new = server.release("two", deploy__Caddyfile="BROKEN {\n")
    server.other_services(report_result="")
    done = server.run("auto-update.sh")
    assert done.returncode == 1 and server.commit() == old
    assert "Caddyfile) are not valid" in done.stdout
    assert f"report-result deploy-editor rolled_back reason=caddyfile not valid version={new[:12]}" in "\n".join(server.calls())
    recreated = [i for i, c in enumerate(server.calls()) if "--force-recreate" in c]
    back = [i for i, c in enumerate(server.calls()) if c == "docker tag image-old highlight-cutter:latest"]
    assert back and all(i > back[0] for i in recreated)  # only with the old file in place again


def test_only_its_own_images_are_cleared(server):
    live(server)
    server.docker(tag_previous="image-older")
    server.release("two")
    assert server.run("auto-update.sh").returncode == 0
    calls = server.calls()
    assert "docker image rm image-older" in calls
    prunes = [c for c in calls if c.startswith("docker image prune")]
    assert prunes == ["docker image prune -f --filter label=com.flolabs.highlight-cutter=true"]
    assert 'LABEL com.flolabs.highlight-cutter="true"' in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_it_waits_for_a_topic_cut_that_is_uploading(server):
    live(server)
    old = server.commit()
    server.release("two")
    job(server, "a", status="done", youtube_topics={"1": {"status": "uploading"}})
    done = server.run("auto-update.sh", WAIT_MINUTES="2")
    assert done.returncode == 1 and "Still uploading after 2 min" in done.stdout
    assert server.commit() == old and not (server.data / "state" / ".deploying").exists()


def test_a_deploy_of_another_service_is_waited_for_and_its_flag_left_alone(server):
    live(server)
    old = server.commit()
    server.release("two")
    server.other_services(report_result="")
    flag = server.data / "state" / ".deploying"
    flag.write_text("the hub's deploy")
    if os.name == "nt":
        (server.bin / "locked").touch()
        done = server.run("auto-update.sh")
    else:
        import fcntl

        with (server.lock_dir / "lock").open("a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            done = server.run("auto-update.sh")
    assert done.returncode == 1 and "Another service is still being deployed" in done.stdout
    assert server.commit() == old and flag.read_text() == "the hub's deploy"
    assert "report-result deploy-editor waiting reason=another deploy" in server.calls()


def test_nothing_is_deployed_while_deploys_are_on_hold(server):
    live(server)
    old = server.commit()
    server.release("two")
    server.other_services()
    (server.lock_dir / "hold").write_text("restoring from the backup, a private reason")
    done = server.run("auto-update.sh")
    assert done.returncode == 1 and server.commit() == old
    assert "on hold" in done.stdout and "private reason" not in done.stdout  # the output is public


@pytest.mark.parametrize("shut", ["the lock", "the folder"])
def test_a_lock_that_cannot_be_used_stops_the_update(server, shut):
    live(server)
    old = server.commit()
    server.release("two")
    server.other_services(report_result="")
    if shut == "the lock":
        (server.lock_dir / "lock").mkdir()  # nobody can write to it, on any computer
    elif os.name == "nt" or os.geteuid() == 0:
        pytest.skip("a folder can't be shut to this user")
    else:
        (server.lock_dir / "hold").write_text("restoring")
        server.lock_dir.chmod(0)
    try:
        done = server.run("auto-update.sh")
    finally:
        server.lock_dir.chmod(0o755)
    assert done.returncode == 1 and server.commit() == old
    assert "cannot be used by" in done.stdout and "Nothing was changed" in done.stdout
    assert "report-result deploy-editor failed reason=deploy lock cannot be used" in server.calls()
    assert not any(c.startswith("docker compose build") for c in server.calls())


# ------------------------------------------------------------------ busy.sh


def test_busy_says_what_the_app_is_doing(server):
    def said() -> str:
        done = server.run("busy.sh")
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    assert said() == "idle"
    job(server, "a", status="waiting_transcript")
    assert said() == "idle"
    job(server, "b", status="slicing")
    assert said() == "rendering"
    job(server, "c", status="done", youtube_shorts={"1": {"status": "queued"}})
    assert said() == "rendering uploading"
    long_ago = time.time() - 2 * 3600
    for name in "bc":  # stuck: must not hold up an update for ever
        os.utime(server.data / "jobs" / name / "job.json", (long_ago, long_ago))
    assert said() == "idle"


def test_busy_agrees_with_the_app_about_uploads(server):
    """busy.sh reads job.json itself; JobRecord.youtube_busy is the app's own answer."""
    uploads = {
        "full": {"youtube_status": "uploading"},
        "full-done": {"youtube_status": "published"},
        "short": {"youtube_shorts": {1: YoutubeUpload(status="published"), 2: YoutubeUpload(status="uploading")}},
        "topic": {"youtube_topics": {1: YoutubeUpload(status="queued")}},
        "topic-failed": {"youtube_topics": {1: YoutubeUpload(status="failed")}},
    }
    for name, fields in uploads.items():
        record = JobRecord(job_id=name, status=JobStatus.DONE, **fields)
        folder = server.data / "jobs" / name
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(record.model_dump_json(), encoding="utf-8")
        assert (server.run("busy.sh").stdout.strip() == "uploading") == record.youtube_busy, name
        (folder / "job.json").unlink()


def test_busy_waits_for_every_status_that_is_not_the_end(server):
    for status in JobStatus:
        job(server, "a", status=status.value)
        expected = "idle" if status in TERMINAL_STATUSES or status is JobStatus.WAITING_TRANSCRIPT else "rendering"
        assert server.run("busy.sh").stdout.strip() == expected, status


# ------------------------------------------------------------------ the backup


def noted(server) -> dict:
    return json.loads((server.data / "state" / "backup.json").read_text(encoding="utf-8"))


def test_the_backup_is_the_other_services_one_when_it_is_there(server):
    server.other_services(backup="exit 0")
    done = server.run("backup-state.sh")
    assert done.returncode == 0, done.stderr
    assert "backup --reason daily copy of the Editor editor" in server.calls()
    assert noted(server).keys() == {"away_at"} and not any(c.startswith("aws") for c in server.calls())


def test_a_backup_that_stayed_on_the_server_counts_as_failed(server):
    server.other_services(backup="exit 3")
    done = server.run("backup-state.sh")
    assert done.returncode == 1 and "BACKUP FAILED" in done.stderr
    assert noted(server)["reason"] == "the copy exists only on this server"


def test_no_place_for_the_backup_is_a_loud_failure(server):
    done = server.run("backup-state.sh")
    assert done.returncode == 1 and "BACKUP FAILED: no place to copy to" in done.stderr
    assert "failed_at" in noted(server) and "away_at" not in noted(server)


def test_a_server_of_its_own_sends_whole_databases_to_the_bucket(server):
    with sqlite3.connect(server.data / "state" / "costs.sqlite") as con:
        con.execute("CREATE TABLE t (x)")
    con.close()
    (server.dir / ".env").write_text('STATE_BACKUP_S3_URI="s3://example/editor/"\n')
    done = server.run("backup-state.sh")
    assert done.returncode == 0, done.stderr
    sent = [c for c in server.calls() if c.startswith("aws s3 cp")]
    assert len(sent) == 2 and "--exclude *.sqlite*" in sent[0] and "backup-tmp" in sent[1]
    assert all(" s3://example/editor/2" in c for c in sent)
    assert noted(server).keys() == {"copied_at", "away_at"} and not (server.data / "backup-tmp").exists()


# ------------------------------------------------------------------ ledger/safe_copy.py


def test_the_safe_copy_opens_while_writes_go_on(tmp_path):
    from ledger import safe_copy

    state, out = tmp_path / "state", tmp_path / "out"
    state.mkdir()
    con = sqlite3.connect(state / "views.sqlite")
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE a (n INTEGER)")
    con.execute("CREATE TABLE b (n INTEGER)")
    con.commit()
    con.close()
    stop, wrote = threading.Event(), []

    def write() -> None:
        mine = sqlite3.connect(state / "views.sqlite", timeout=30)
        n = 0
        while not stop.is_set():
            with mine:  # each transaction puts the same number in both tables
                mine.execute("INSERT INTO a VALUES (?)", (n,))
                mine.execute("INSERT INTO b VALUES (?)", (n,))
            n += 1
        wrote.append(n)
        mine.close()

    writer = threading.Thread(target=write)
    writer.start()
    try:
        seen = []
        for _ in range(8):
            copied, failed = safe_copy.copy_all(out, state)
            assert copied == ["views.sqlite"] and failed == {}
            assert [p.name for p in out.iterdir()] == ["views.sqlite"]
            copy = sqlite3.connect(out / "views.sqlite")
            assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            rows = [copy.execute(f"SELECT count(*), coalesce(max(n), -1) FROM {t}").fetchone() for t in "ab"]
            copy.close()
            assert rows[0] == rows[1]  # never half of a transaction
            seen.append(rows[0][0])
            time.sleep(0.02)
    finally:
        stop.set()
        writer.join()
    assert seen == sorted(seen) and seen[-1] > seen[0] and wrote[0] >= seen[-1]


def test_a_database_that_cannot_be_copied_is_an_error_but_one_set_aside_is_not(tmp_path, monkeypatch, capsys):
    from ledger import safe_copy

    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    (state / "archive.damaged-20261201-101010.sqlite").write_bytes(b"not a database, kept for a person")
    assert safe_copy.main([str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "archive.damaged-20261201-101010.sqlite").read_bytes().startswith(b"not a database")
    assert "copied_at" in json.loads((state / "backup.json").read_text())
    (state / "costs.sqlite").write_bytes(b"this is no database either" * 100)
    assert safe_copy.main([str(tmp_path / "out")]) == 1
    assert "costs.sqlite" in capsys.readouterr().err and not (tmp_path / "out" / "costs.sqlite").exists()


def test_the_copy_never_goes_over_the_databases_themselves(tmp_path, monkeypatch, capsys):
    from ledger import safe_copy

    state = tmp_path / "state"
    state.mkdir()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    con = sqlite3.connect(state / "costs.sqlite")
    con.execute("CREATE TABLE t (x)")
    con.close()
    before = (state / "costs.sqlite").stat()
    for same in (state, tmp_path / "state" / ".." / "state"):
        assert safe_copy.main([str(same)]) == 2
    assert "another folder" in capsys.readouterr().err
    after = (state / "costs.sqlite").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert [f.name for f in state.iterdir()] == ["costs.sqlite"]
