# ruff: noqa: F811  (the fixtures come from test_buddy)
"""Nothing disappears: with the job folder gone, the archive and the shelf still answer.

Invented teams and titles only. Every answer of a tool is checked against contracts/ by `_call`."""

import json
import os
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta

import pytest

import api.main as api_main
from api.jobs import job_store
from api.queue import delete_job_files
from archive import allowed, db, keep, upkeep
from core.config import get_settings
from core.models import JobStatus, YoutubeUpload
from ledger import files
from publish import series
from publish import settings as pub_settings
from reels import shelf
from tests.never_post_list import list_only
from tests.test_buddy import _call, _job, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_buddy_stats import _seed, _shorts_on_channel
from tests.test_end_card import HAVE_FFMPEG


def _team(name="Gadget Lab", tier="public"):
    return series.set_row(name, label=name, tier=tier)


def _reel(reel_id="pub-1:short_01"):
    with db.connect() as con:
        return db.get(con, "reel", reel_id)


def _get(client, link):
    return client.get(link.removeprefix("http://app:8000"))


# ------------------------------------------------------------------ the job is deleted


def test_after_the_job_folder_is_deleted_every_tool_still_answers(client, hub):
    _team()
    job = _job("pub-1", title="Gadget Lab Meeting", zoom_meeting={"topic": "Gadget Lab Meeting", "duration_min": 45,
                                                                   "meeting_id": "81234567890"})
    _shorts_on_channel(job)
    _seed("vs1", "pub-1")
    _seed("vfull", "pub-1", kind="full", views=900)

    def ask():
        return {name: _call(client, hub, name, given).json()["result"] for name, given in (
            ("list_video_stats", {}), ("list_meetings", {}), ("list_reels", {}),
            ("check_reel", {"reel_id": "pub-1:short_01"}))}

    before = ask()
    delete_job_files(job_store, "pub-1")
    assert not (get_settings().jobs_dir / "pub-1").exists()
    after = ask()
    assert len(after["list_video_stats"]["videos"]) == 2 and len(after["list_meetings"]["meetings"]) == 1
    assert after["check_reel"] == {"reel_id": "pub-1:short_01", "allowed": True, "available": True, "reason_code": "ok",
                                   "youtube_public": False}
    assert after["list_video_stats"] == before["list_video_stats"] and after["list_meetings"] == before["list_meetings"]
    changing = ("updated_at",)  # it moves when a reel is put on the shelf
    assert ([{k: v for k, v in r.items() if k not in changing} for r in after["list_reels"]["reels"]]
            == [{k: v for k, v in r.items() if k not in changing} for r in before["list_reels"]["reels"]])
    reel = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert _get(client, reel["download_url"]).content == b"short-1"
    assert reel["team"] == "Gadget Lab" and reel["meeting_id"] == "81234567890"


def test_a_video_is_still_in_the_stats_three_months_later(client, hub):
    job = _job("pub-1")
    _shorts_on_channel(job)
    keep.catch_up()
    delete_job_files(job_store, "pub-1")
    _seed("vs1", "pub-1", days_ago=95)
    (video,) = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    assert video["video_id"] == "vs1" and video["reel_id"] == "pub-1:short_01"


def test_a_job_deleted_before_anyone_asked_is_kept(client, hub):
    """No catch-up ran between the end of the job and its deletion."""
    _job("pub-1")
    delete_job_files(job_store, "pub-1")
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3


def test_files_removed_after_publishing_leave_the_shelf_alone(client, hub):
    from publish import delete_job_files as delete_files_only
    job = _job("pub-1")
    delete_files_only(job)
    job_store.update(job)
    assert job.files_deleted
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3
    (meeting,) = _call(client, hub, "list_meetings").json()["result"]["meetings"]
    assert meeting["topics"] == ["The plan", "Questions"]  # what was known stays known


def test_shorts_go_on_the_shelf_out_of_the_zip(client, hub):
    """SERVE_INDIVIDUAL_ARTIFACTS=false: the folder holds only the zip."""
    from tests.test_publish import _finished_job
    _finished_job("pub-1", in_zip=True)
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3
    upkeep.run()
    assert shelf.path_of(_reel()).read_bytes() == b"short-1"
    delete_job_files(job_store, "pub-1")
    reel = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_02"}).json()["result"]
    assert _get(client, reel["download_url"]).content == b"short-2"


# ------------------------------------------------------------------ taken back


def test_a_team_put_on_never_takes_its_reels_back_at_once(client, hub, rt):
    _team()
    _job("pub-1", title="Gadget Lab Meeting")
    upkeep.run()
    link = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["download_url"]
    assert _get(client, link).status_code == 200
    delete_job_files(job_store, "pub-1")
    _team(tier="never")

    said = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert said == {"reel_id": "pub-1:short_01", "allowed": False, "available": False, "reason_code": "team_off",
                    "youtube_public": False}
    assert _get(client, link).status_code == 404
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).status_code == 404
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []
    assert _call(client, hub, "list_meetings").json()["result"]["meetings"] == []
    for _ in range(3):
        upkeep.run()
    gone = [e["event"] for e in rt.outbox.pending() if e["event"]["type"] == "media.reel.withdrawn.v1"]
    assert sorted(e["data"]["reel_id"] for e in gone) == ["pub-1:short_01", "pub-1:short_02", "pub-1:short_03"]
    assert {e["data"]["reason_code"] for e in gone} == {"team_off"}


@pytest.mark.parametrize(("topic", "title"), [("Harvest Budget Sync", "Gadget Lab Meeting"),
                                              ("Gadget Lab Meeting", "Harvest Budget Sync")])
def test_the_never_post_list_wins_whichever_name_has_the_word(client, hub, topic, title):
    _team()
    _job("pub-1", title=title, zoom_meeting={"topic": topic})
    keep.catch_up()
    delete_job_files(job_store, "pub-1")
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["allowed"] is True
    list_only(["harvest budget"])
    said = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert said["allowed"] is False and said["reason_code"] == "never_post"


def test_check_reel_says_why_and_never_a_title(client, hub):
    _job("pub-1", title="Gadget Lab Meeting")
    pub_settings.save({"series_mode": "allow_list"})
    series.set_row("gadget lab", tier="unknown")
    r = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"})
    assert r.json()["result"]["reason_code"] == "undecided" and "Gadget" not in r.text
    for unknown in ("pub-1:short_09", "no-such-job:short_01", "nonsense"):
        assert _call(client, hub, "check_reel", {"reel_id": unknown}).json()["result"]["reason_code"] == "unknown"
    assert _call(client, hub, "check_reel", {}).status_code == 400


def test_when_the_check_itself_fails_the_answer_is_no_and_nothing_is_withdrawn(client, hub, rt, monkeypatch):
    _job("pub-1")
    upkeep.run()

    def broken(*_a, **_k):
        raise RuntimeError("the list can't be read")
    monkeypatch.setattr("autopilot.never_post.entries", broken)
    verdict = allowed("Gadget Lab Meeting")
    assert not verdict.ok and not verdict.certain
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["allowed"] is False
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []
    upkeep.run()
    monkeypatch.undo()
    assert rt.outbox.pending() == [] and _reel()["withdrawn_at"] is None


def test_an_archive_team_is_only_handed_to_programs_that_post_when_the_owner_says_so(client, hub):
    _team(tier="archive")
    _job("pub-1", title="Gadget Lab Meeting")
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["reason_code"] == "team_off"
    assert len(_call(client, hub, "list_meetings").json()["result"]["meetings"]) == 1  # its numbers may be read
    pub_settings.save({"buddy_share_archive_reels": True})
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3


def test_a_team_that_was_never_stays_off_when_the_team_list_is_lost():
    _team(tier="never")
    (files.state_dir() / series.FILE).unlink()
    (files.backup_dir() / series.FILE).unlink(missing_ok=True)
    pub_settings.save({"series_mode": "allow_all"})
    assert allowed("Gadget Lab Meeting").reason == "team_off"


def test_a_meeting_edited_again_takes_the_old_edit_out(client, hub, rt):
    _job("pub-1", zoom_meeting_uuid="u-1")
    upkeep.run()
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3
    api_main._retire_job("pub-1")
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []
    assert _call(client, hub, "list_meetings").json()["result"]["meetings"] == []
    said = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert said["allowed"] is False and said["reason_code"] == "withdrawn"
    upkeep.run()
    assert {e["event"]["data"]["reason_code"] for e in rt.outbox.pending()} == {"owner"}


def test_deleting_a_job_by_hand_withdraws_only_what_is_not_on_youtube(client, hub):
    _shorts_on_channel(_job("pub-1"))
    assert client.delete("/jobs/pub-1").status_code == 200
    ids = [r["reel_id"] for r in _call(client, hub, "list_reels").json()["result"]["reels"]]
    assert ids == ["pub-1:short_01"]


def test_a_running_job_that_is_force_deleted_leaves_no_usable_short(client, hub):
    """It was past its last checkpoint, so it finished all the same."""
    import threading

    job, running, go_on = _job("pub-1", status=JobStatus.BUNDLING), threading.Event(), threading.Event()

    def finish():
        running.set()
        go_on.wait(10)
        job.status = JobStatus.DONE
        job_store.update(job)
        keep.finishing(job)

    api_main.job_queue.submit("pub-1", finish)
    assert running.wait(10)
    try:
        assert client.delete("/jobs/pub-1?force=true").status_code == 202
    finally:
        go_on.set()
    assert api_main.job_queue.wait_idle(20) and job_store.get("pub-1") is None
    said = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert said["allowed"] is False and said["reason_code"] == "withdrawn"
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []


def test_a_new_edit_with_fewer_shorts_withdraws_the_rest_and_changes_the_file(client, hub):
    job = _job("pub-1")
    upkeep.run()
    first = _reel()
    folder = get_settings().jobs_dir / "pub-1"
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"] = manifest["shorts"][:1]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "shorts" / "short_01.mp4").write_bytes(b"another cut")
    job.artifacts = {name: a for name, a in job.artifacts.items() if name not in ("shorts/short_02.mp4", "shorts/short_03.mp4")}
    job_store.update(job)
    upkeep.run()
    assert [r["reel_id"] for r in _call(client, hub, "list_reels").json()["result"]["reels"]] == ["pub-1:short_01"]
    assert shelf.path_of(_reel()).read_bytes() == b"another cut"
    assert _reel()["sha256"] != first["sha256"] and _reel()["updated_at"] > first["updated_at"]


# ------------------------------------------------------------------ the shelf


def _sized(monkeypatch, gigabytes):
    monkeypatch.setattr(shelf, "_size", lambda reel: gigabytes * 1024**3)


def test_over_its_limit_the_shelf_lets_the_oldest_used_reel_go(client, hub, monkeypatch):
    for n in (1, 2, 3):
        _job(f"pub-{n}")
        upkeep.run()
    with db.connect() as con:
        con.execute("UPDATE reel SET withdrawn_at='x', withdrawn_reason='owner', file=NULL WHERE idx > 1")  # one Short each
    for n in (3, 2):  # 2 and 3 were taken; 2 is the older one
        link = _call(client, hub, "get_reel", {"reel_id": f"pub-{n}:short_01"}).json()["result"]["download_url"]
        assert _get(client, link).status_code == 200
    _sized(monkeypatch, 1)
    pub_settings.save({"reel_shelf_gb": 2})
    assert shelf.tidy() == 1
    assert [n for n in (1, 2, 3) if shelf.path_of(_reel(f"pub-{n}:short_01"))] == [1, 3]
    said = _call(client, hub, "check_reel", {"reel_id": "pub-2:short_01"}).json()["result"]
    assert said["allowed"] is True and said["available"] is False and said["reason_code"] == "expired"
    upkeep.run()  # its job is still there, but it is not put back
    assert shelf.path_of(_reel("pub-2:short_01")) is None
    pub_settings.save({"reel_shelf_gb": 1})
    shelf.tidy()
    assert [n for n in (1, 2, 3) if shelf.path_of(_reel(f"pub-{n}:short_01"))] == [1]  # nobody took it yet


def _small_disk(monkeypatch, free_gb):
    """A disk on which every Short on the shelf takes 1 GB and a job's folder nothing."""
    from types import SimpleNamespace
    dropped, real = [], shelf._drop

    def drop(reel):
        dropped.append(reel["reel_id"])
        return real(reel)
    monkeypatch.setattr(shelf, "_drop", drop)
    monkeypatch.setattr(shelf.shutil, "disk_usage", lambda _p: SimpleNamespace(free=(free_gb + len(dropped)) * 1024**3))
    return dropped


def test_on_a_full_disk_the_whole_shelf_goes_before_a_meeting_that_waits(client, hub, monkeypatch):
    from tests.test_storage import _follow
    _job("pub-1")
    upkeep.run()
    link = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_03"}).json()["result"]["download_url"]
    assert _get(client, link).status_code == 200
    delete_job_files(job_store, "pub-1")
    _job("held-1", title="Harvest Sync")
    _follow("needs_attention", "held-1", datetime.now(UTC))
    dropped = _small_disk(monkeypatch, 3)
    assert api_main.free_space_if_low(5 * 1024**3) == 0
    assert dropped == ["pub-1:short_03", "pub-1:short_01"]  # the fetched one first, then the oldest, and no more than needed
    assert job_store.get("held-1") is not None


def test_a_reel_stays_as_many_days_as_the_setting_says(client, hub):
    _job("pub-1")
    upkeep.run()
    now = datetime.now(UTC)
    assert shelf.tidy(now + timedelta(days=29)) == 0
    pub_settings.save({"reel_keep_days": 60})
    assert shelf.tidy(now + timedelta(days=31)) == 0
    assert shelf.tidy(now + timedelta(days=61)) == 3
    assert not (shelf.root() / "pub-1").exists()
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["reason_code"] == "expired"
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).status_code == 404


def test_a_meeting_that_must_not_be_posted_never_reaches_the_shelf():
    _job("pub-ops", title="Operations team meeting")
    upkeep.run()
    assert _reel("pub-ops:short_01") is not None and not (shelf.root() / "pub-ops").exists()


def test_the_hash_is_worked_out_once(client, hub, monkeypatch):
    _job("pub-1")
    first = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["sha256"]
    monkeypatch.setattr(shelf, "_copy", lambda *_: pytest.fail("the file was read again"))
    monkeypatch.setattr(shelf, "_hash", lambda *_: pytest.fail("the file was read again"))
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["sha256"] == first


def test_a_full_disk_puts_nothing_on_the_shelf_and_says_so(client, hub, monkeypatch):
    from types import SimpleNamespace
    _job("pub-1")
    monkeypatch.setenv("MIN_FREE_DISK_BYTES", str(10**9))
    get_settings.cache_clear()
    monkeypatch.setattr(shelf.shutil, "disk_usage", lambda _p: SimpleNamespace(free=10**6))
    r = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"})
    assert r.status_code == 503 and r.json()["error_code"] == "UNAVAILABLE"
    upkeep.run()
    assert _reel()["file"] is None


def test_a_crash_leaves_no_stray_files(client, hub):
    _job("pub-1")
    upkeep.run()
    stray = shelf.root() / "pub-1" / "short_01.mp4.tmp"
    stray.write_bytes(b"half")
    shelf.tidy()
    assert stray.exists()  # it may be a copy going on right now
    old = (datetime.now(UTC) - timedelta(days=2)).timestamp()
    os.utime(stray, (old, old))
    shelf.tidy()
    assert not stray.exists() and shelf.path_of(_reel()) is not None


# ------------------------------------------------------------------ the clean version


def _film(path, speech_s=3.0, card_s=2.0):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc2=size=108x192:rate=25:duration={speech_s}",
         "-f", "lavfi", "-i", f"color=magenta:size=108x192:rate=25:duration={card_s}",
         "-f", "lavfi", "-i", f"sine=duration={speech_s + card_s}:sample_rate=48000",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1,format=yuv420p[v]", "-map", "[v]", "-map", "2:a", "-c:v", "libx264",
         "-c:a", "aac", str(path)], check=True)


def _with_film(row, look=None, warnings=()):
    """pub-1's first Short as a real file: 3 s of picture, then a 2 s magenta card."""
    job = _job("pub-1", warnings=list(warnings))
    folder = get_settings().jobs_dir / "pub-1"
    _film(folder / "shorts" / "short_01.mp4")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"][0].update(row)
    manifest["render_look"] = {"shorts": look or {}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return job


CARD = {"end_card": True, "end_card_seconds": 2.0, "end_line": "Full meeting on our channel"}


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg/ffprobe on PATH")
@pytest.mark.parametrize(("row", "look"), [
    ({"style": "reel", "speech_s": 3.0, "clean_file": None, "clean_problem": ""}, None),
    ({"style": "reel"}, CARD),  # rendered before the end of the speech was stored: worked out from the look
])
def test_the_clean_file_has_no_card_and_its_own_length(client, hub, tmp_path, row, look):
    from tests.test_reel_clean import _reddest_minus_green
    _with_film(row, look)
    whole = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    clean = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01", "variant": "clean"}).json()["result"]
    assert whole["variant"] == "youtube" and whole["duration_s"] == pytest.approx(5.0, abs=0.05)
    assert (whole["width"], whole["height"]) == (108, 192)
    assert clean["variant"] == "clean" and clean["duration_s"] == pytest.approx(3.0, abs=0.2)
    assert clean["sha256"] != whole["sha256"] and clean["size_bytes"] != whole["size_bytes"]
    data = _get(client, clean["download_url"]).content
    assert len(data) == clean["size_bytes"]
    (tmp_path / "got.mp4").write_bytes(data)
    assert max(_reddest_minus_green(tmp_path / "got.mp4")) < 100
    listed = _call(client, hub, "list_reels").json()["result"]["reels"]
    assert next(r for r in listed if r["reel_id"] == "pub-1:short_01")["duration_s"] == whole["duration_s"]


def _failing_cut(monkeypatch, *errors):
    """The first cuts fail with `errors`, the others work. Returns the list of cuts."""
    from reels import clean
    left, cuts = list(errors), []

    def cut(_source, dest, speech_s):
        cuts.append(speech_s)
        if left:
            raise left.pop(0)
        dest.write_bytes(b"no card")
        return speech_s
    monkeypatch.setattr(clean, "cut_card", cut)
    return cuts


def _with_card():
    _job("pub-1")
    path = get_settings().jobs_dir / "pub-1" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["shorts"] = manifest["shorts"][:1]
    manifest["shorts"][0].update(style="reel", speech_s=3.0, clean_file=None, clean_problem="")
    path.write_text(json.dumps(manifest))


CLEAN = {"reel_id": "pub-1:short_01", "variant": "clean"}


def test_a_cut_that_failed_for_a_passing_reason_is_made_in_the_next_round(client, hub, monkeypatch):
    cuts = _failing_cut(monkeypatch, TimeoutError("a busy server"))
    _with_card()
    upkeep.run()
    r = _call(client, hub, "get_reel", CLEAN)
    assert r.status_code == 503 and r.json()["error_code"] == "UNAVAILABLE" and cuts == [3.0]
    delete_job_files(job_store, "pub-1")  # the Short on the shelf is enough
    upkeep.run()
    clean = _call(client, hub, "get_reel", CLEAN).json()["result"]
    assert _get(client, clean["download_url"]).content == b"no card" and clean["duration_s"] == 3.0
    upkeep.run()
    assert cuts == [3.0, 3.0]


def test_a_cut_is_not_tried_for_ever(client, hub, monkeypatch):
    from core.errors import RenderAssertError
    cuts = _failing_cut(monkeypatch, *[TimeoutError("busy")] * 99)
    _with_card()
    for _ in range(shelf.MOST_CUTS + 3):
        upkeep.run()
    assert len(cuts) == shelf.MOST_CUTS
    assert _call(client, hub, "get_reel", CLEAN).json()["error_code"] == "UNSUPPORTED_OPERATION"
    cuts = _failing_cut(monkeypatch, RenderAssertError("a wrong file"))
    (get_settings().jobs_dir / "pub-1" / "shorts" / "short_01.mp4").write_bytes(b"another cut")
    for _ in range(3):
        upkeep.run()
    assert len(cuts) == 1  # what is wrong with the file stays wrong


@pytest.mark.parametrize(("row", "look", "warnings", "says"), [
    ({"style": "new", "speech_s": None, "clean_file": None, "clean_problem": "the version without the end line could not be made"},
     None, (), "could not be made"),
    ({"style": "new"}, {**CARD, "end_card": False}, (), "before other apps"),  # an older one with the line over the speech
    ({"style": "reel"}, CARD, ("short 1: end card failed (OSError): left out",), "before other apps"),
])
def test_when_there_is_no_clean_version_the_answer_says_why(client, hub, row, look, warnings, says):
    if HAVE_FFMPEG:
        _with_film(row, look, warnings)
    else:
        pytest.skip("needs ffmpeg/ffprobe on PATH")
    r = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01", "variant": "clean"})
    assert r.status_code == 400 and r.json()["error_code"] == "UNSUPPORTED_OPERATION" and says in r.json()["message"]
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).status_code == 200


def test_a_short_without_card_and_line_is_clean_as_it_is(client, hub):
    _job("pub-1")  # no "style" in its manifest: from before the new look, which had neither
    folder = get_settings().jobs_dir / "pub-1"
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"][0]["style"] = "classic"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    clean = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01", "variant": "clean"}).json()["result"]
    assert _get(client, clean["download_url"]).content == b"short-1"
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01", "variant": "blurry"}).status_code == 400


# ------------------------------------------------------------------ the first start


def test_the_first_start_fills_the_archive_from_what_is_left(client, hub, rt):
    """Two meetings from before the archive: one still has its folder, of the other only the upload list
    and the views database know."""
    from analytics import db as views
    from ledger.uploads import Item, get_ledger
    _shorts_on_channel(_job("pub-1"))
    ledger = get_ledger()
    for kind, index, vid in (("full", None, "AAAAAAAAAAA"), ("short", 1, "BBBBBBBBBBB")):
        item = Item(f"zoom:old|{kind}", "zoom:old", kind, "old-job", "Gadget Lab Meeting", "2026-09-01", index, None,
                    "Gadget Lab Meeting", "81234567890")
        ledger.begin(item, title=f"A made up {kind}", privacy="public", by="autopilot")
        ledger.published(item.key, vid)
    with views.connect() as con:
        views.upsert_video(con, "BBBBBBBBBBB", ours=1, kind="short", job_id="old-job", title_style="topic_first",
                           short_style="reel", screen_hook="A made up hook", thumb_arm="B")
    _seed("BBBBBBBBBBB", "old-job")
    _team()

    meetings = {m["job_id"]: m for m in _call(client, hub, "list_meetings").json()["result"]["meetings"]}
    assert set(meetings) == {"pub-1", "old-job"}
    assert meetings["old-job"]["video_ids"] == ["AAAAAAAAAAA", "BBBBBBBBBBB"] and meetings["old-job"]["team"] == "Gadget Lab"
    (video,) = [v for v in _call(client, hub, "list_video_stats").json()["result"]["videos"] if v["job_id"] == "old-job"]
    assert video["reel_id"] == "old-job:short_01" and video["hook"] == "A made up hook" and video["thumb_arm"] == "B"
    said = _call(client, hub, "check_reel", {"reel_id": "old-job:short_01"}).json()["result"]
    assert said["allowed"] is True and said["available"] is False and said["reason_code"] == "expired"
    with db.connect() as con:  # YouTube says they are public: nobody is told about videos that went up long ago
        con.execute("UPDATE video SET public=1")
    upkeep.run()
    assert rt.outbox.pending() == []


def test_a_damaged_archive_comes_back_from_its_daily_copy(client, hub):
    _job("pub-1")
    upkeep.run()
    delete_job_files(job_store, "pub-1")
    db.back_up()
    for leftover in ("-wal", "-shm"):
        db.db_path().with_name(db.FILE + leftover).unlink(missing_ok=True)
    db.db_path().write_bytes(b"this is no database" * 500)
    db._ready.clear()
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3
    assert list(files.state_dir().glob("archive.damaged-*.sqlite"))


def test_a_database_from_an_older_version_gains_the_new_columns(tmp_path):
    db.db_path().parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db.db_path())
    con.execute("CREATE TABLE meeting (job_id TEXT NOT NULL, title TEXT, PRIMARY KEY (job_id))")
    con.execute("INSERT INTO meeting VALUES ('old', 'Gadget Lab Meeting')")
    con.commit()
    con.close()
    with db.connect() as con:
        assert db.get(con, "meeting", "old")["title"] == "Gadget Lab Meeting"
        assert db.get(con, "meeting", "old")["speakers"] is None


# ------------------------------------------------------------------ lists: pages, changes


def test_pages_hold_every_reel_once(client, hub):
    for n in range(1, 4):
        _job(f"pub-{n}")
    seen, cursor = [], ""
    while cursor is not None:
        answer = _call(client, hub, "list_reels", {"limit": 4, "cursor": cursor}).json()["result"]
        seen += [r["reel_id"] for r in answer["reels"]]
        cursor = answer["next_cursor"]
    assert len(seen) == 9 == len(set(seen))
    assert seen == [r["reel_id"] for r in _call(client, hub, "list_reels", {"limit": 100}).json()["result"]["reels"]]
    for bad in ("nonsense", "x" * 201, 5):
        assert _call(client, hub, "list_reels", {"cursor": bad}).status_code == 400


def test_a_cursor_limits_a_page_to_100_rows(client, hub):
    keep.catch_up()
    now = db.now_iso()
    with db.connect() as con:
        for n in range(130):
            db.save(con, "meeting", (f"job-{n}",), title=f"Weekly {n}", date="2026-10-05", created_at=now)
    ask = {"limit": 200}
    assert len(_call(client, hub, "list_meetings", ask).json()["result"]["meetings"]) == 130
    first = _call(client, hub, "list_meetings", {**ask, "cursor": ""}).json()["result"]
    rest = _call(client, hub, "list_meetings", {**ask, "cursor": first["next_cursor"]}).json()["result"]
    assert (len(first["meetings"]), len(rest["meetings"]), rest["next_cursor"]) == (100, 30, None)


def test_changed_since_gives_what_changed_later_oldest_change_first(client, hub):
    for n in (1, 2):
        _job(f"pub-{n}")
    upkeep.run()
    everything = _call(client, hub, "list_reels", {"changed_since": "2020-01-01T00:00:00Z"}).json()["result"]["reels"]
    assert len(everything) == 6 and everything == sorted(everything, key=lambda r: r["updated_at"])
    last = everything[-1]["updated_at"]
    assert _call(client, hub, "list_reels", {"changed_since": last}).json()["result"]["reels"] == []
    job = job_store.get("pub-1")
    job.youtube_shorts[2] = YoutubeUpload(status="published", video_id="vs2", url="https://youtu.be/vs2")
    job_store.update(job)
    changed = _call(client, hub, "list_reels", {"changed_since": last}).json()["result"]["reels"]
    assert [r["reel_id"] for r in changed] == ["pub-1:short_02"]


def test_a_team_that_is_decided_later_is_news_for_a_caller_that_asks_what_changed(client, hub):
    pub_settings.save({"series_mode": "allow_list"})
    _team("Harvest Crew")
    _job("pub-1", title="Gadget Lab Meeting")  # its team is not decided yet
    upkeep.run()
    _job("pub-2", title="Harvest Crew Meeting")
    upkeep.run()
    seen = _call(client, hub, "list_reels", {"changed_since": "2020-01-01T00:00:00Z"}).json()["result"]["reels"]
    assert {r["job_id"] for r in seen} == {"pub-2"}
    _team("Gadget Lab")
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 6  # another caller looked first
    for _ in range(2):
        upkeep.run()
    last = seen[-1]["updated_at"]
    news = _call(client, hub, "list_reels", {"changed_since": last}).json()["result"]["reels"]
    assert {r["job_id"] for r in news} == {"pub-1"} and len(news) == 3
    upkeep.run()
    assert _call(client, hub, "list_reels", {"changed_since": news[-1]["updated_at"]}).json()["result"]["reels"] == []


# ------------------------------------------------------------------ what was said in a private meeting


def _text(job_id="pub-1"):
    with db.connect() as con:
        meeting = db.get(con, "meeting", job_id)
        return ([meeting["topics"], meeting["chapters"]]
                + [r["excerpt"] for r in db.rows(con, "SELECT excerpt FROM reel WHERE job_id=?", job_id)]
                + [v["description"] for v in db.rows(con, "SELECT description FROM video WHERE job_id=?", job_id)]
                + [v["edit_map"] for v in db.rows(con, "SELECT edit_map FROM video WHERE job_id=?", job_id)])


def _with_words(job_id="pub-1", **changes):
    """A word every second, so that every Short has some."""
    job = _job(job_id, **changes)
    folder = get_settings().jobs_dir / job_id
    (folder / "transcript.json").write_text(json.dumps(
        [{"word": f"w{at}", "start": at, "end": at + 0.5} for at in range(3600)]))
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"][0]["edit_map"] = [{"kind": "chapter", "start_s": 0, "end_s": 9, "label": "What was said"}]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return job


def test_nothing_said_in_a_private_meeting_is_written_down():
    _team("Harvest Crew", tier="never")
    for job_id, title in (("pub-1", "Operations team meeting"), ("pub-2", "Harvest Crew Meeting")):
        job = _with_words(job_id, title=title)
        keep.uploaded(job, "full", None, "What we talked about")
        upkeep.run()
        assert _reel(f"{job_id}:short_01")["title"] and not any(_text(job_id))


def test_a_meeting_put_on_the_never_post_list_loses_its_text_and_gets_it_back_with_its_job():
    job = _with_words("pub-1", title="Gadget Lab Meeting")
    keep.uploaded(job, "full", None, "What we talked about")
    assert _reel()["excerpt"] and "What we talked about" in _text()
    assert "What was said" in str(_text()[-3:])  # the map of the edit holds the chapters' titles
    list_only(["gadget lab"])
    upkeep.run()
    assert not any(_text())
    list_only(["something else"])
    upkeep.run()
    assert _reel()["excerpt"] and _text()[0] and "What was said" in str(_text())


def test_the_words_of_a_short_thrown_away_by_hand_go_with_it(client):
    _shorts_on_channel(_with_words("pub-1"))
    upkeep.run()
    assert _reel("pub-1:short_02")["excerpt"]
    client.delete("/jobs/pub-1")
    assert _reel("pub-1:short_02")["excerpt"] is None and _reel()["excerpt"]  # the first is on YouTube


def test_an_unfinished_job_is_not_in_the_archive():
    _job("pub-run", status=JobStatus.BUNDLING)
    keep.catch_up()
    assert _reel("pub-run:short_01") is None


# ------------------------------------------------------------------ names


def _with_speakers():
    _job("pub-1")
    (get_settings().jobs_dir / "pub-1" / "transcript.json").write_text(json.dumps([
        {"word": "hi", "start": 0, "end": 1, "speaker": "Alex"}, {"word": "yo", "start": 1, "end": 2, "speaker": "Sam"}]))


def test_speaker_names_are_only_shared_and_only_kept_while_the_owner_says_so(client, hub):
    def meeting():
        return _call(client, hub, "list_meetings").json()["result"]["meetings"][0]

    def kept():
        with db.connect() as con:
            return db.get(con, "meeting", "pub-1")["speakers"]
    _with_speakers()
    assert meeting()["speakers"] == [] and meeting()["speaker_count"] == 2 and kept() is None
    pub_settings.save({"buddy_share_speaker_names": True})
    upkeep.run()
    assert meeting()["speakers"] == ["Alex", "Sam"]
    delete_job_files(job_store, "pub-1")
    assert meeting()["speakers"] == ["Alex", "Sam"]
    pub_settings.save({"buddy_share_speaker_names": False})
    assert meeting()["speakers"] == [] and meeting()["speaker_count"] == 2
    upkeep.run()
    assert kept() is None
