"""The read-only external API (/api/v1/*), its named keys and push notices.
Synthetic team names only."""

import json
import re
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api import keys, notify
from api.jobs import job_store
from core.config import get_settings
from core.models import ArtifactInfo, JobRecord, JobStatus, YoutubeUpload
from decide import privacy
from ledger import files
from ledger.uploads import get_ledger, source_of
from publish import series
from tests.never_post_list import list_only

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _seeded():
    series.seed_once()


@pytest.fixture
def client():
    return TestClient(api_main.app)


def _team(topic, tier="public"):
    row = series.note_seen(topic)
    series.set_row(row.key, tier=tier)
    return row.key


def _job(topic="Gadget Review", status=JobStatus.DONE, files_on_disk=True, **extra):
    job_id = uuid.uuid4().hex
    job = JobRecord(job_id=job_id, status=status, title=f"{topic} Meeting (2026-11-03)", meeting_date="2026-11-03",
                    zoom_meeting={"topic": topic, "meeting_id": "81234567890"}, **extra)
    folder = get_settings().jobs_dir / job_id
    folder.mkdir(parents=True, exist_ok=True)
    if files_on_disk:
        (folder / "final.mp4").write_bytes(bytes(range(256)) * 40)
        (folder / "shorts").mkdir()
        (folder / "shorts" / "short_01.mp4").write_bytes(b"S" * 500)
        (folder / "transcript_clean.txt").write_text("[00:01] Sam: hello there\n", encoding="utf-8")
        (folder / "transcript_clean.json").write_text(json.dumps({"timeline": "final", "lines": [
            {"speaker": "Sam", "start": 1.0, "end": 2.5, "text": "hello there"}]}), encoding="utf-8")
        (folder / "secret.txt").write_text("nope", encoding="utf-8")
        job.artifacts = {
            "final.mp4": ArtifactInfo(path="final.mp4", duration_s=1800.0, bytes=10240, sha256="ab" * 32),
            "shorts/short_01.mp4": ArtifactInfo(path="shorts/short_01.mp4", duration_s=40.0, bytes=500),
        }
    job_store.create(job)
    return job


def _key(**kw):
    kw.setdefault("name", "partner")
    kw.setdefault("all_teams", False)
    made = keys.create(kw.pop("name"), kw.pop("teams", None), kw.pop("include_private", False), **kw)
    return made["key"], made["record"]["id"], made


def _auth(key):
    return {"Authorization": f"Bearer {key}"}


# ------------------------------------------------------------------ keys


def test_key_create_list_revoke_and_hashing():
    team = _team("Gadget Review")
    made = keys.create("partner", [team])
    raw = made["key"]
    assert raw.startswith("hc_") and len(raw) >= 40
    stored = (get_settings().storage_dir / "state" / "api_keys.json").read_text(encoding="utf-8")
    assert raw not in stored  # only its hash is kept
    assert re.search(r"[0-9a-f]{64}", stored)
    listed = keys.list_keys()
    assert [k["name"] for k in listed] == ["partner"] and "hash" not in listed[0]
    assert "signing_secret" not in listed[0] and listed[0]["has_secret"]
    assert keys.authenticate(raw)["id"] == made["record"]["id"]
    assert keys.authenticate("hc_wrong") is None
    assert keys.revoke(made["record"]["id"]) is True
    assert keys.authenticate(raw) is None


def test_key_needs_a_name_a_scope_and_https_notify():
    with pytest.raises(keys.KeyProblem):
        keys.create("", ["x"])
    with pytest.raises(keys.KeyProblem):
        keys.create("a", [])  # no team and no all-teams flag
    with pytest.raises(keys.KeyProblem):
        keys.create("a", ["x"], notify_url="http://example.com/hook")


def test_last_used_is_updated_at_most_once_a_minute():
    team = _team("Gadget Review")
    made = keys.create("p", [team])
    keys.authenticate(made["key"])
    first = keys.list_keys()[0]["last_used_at"]
    assert first
    keys._last_touch[made["record"]["id"]] -= 30  # still within the minute
    keys.authenticate(made["key"])
    assert keys.list_keys()[0]["last_used_at"] == first


# ------------------------------------------------------------------ auth


def test_auth_rules(client, monkeypatch):
    monkeypatch.setenv("HC_API_TOKEN", "panel-secret")
    get_settings.cache_clear()
    team = _team("Gadget Review")
    key, _, _ = _key(teams=[team])
    assert client.get("/api/v1/meetings").status_code == 401
    assert client.get("/api/v1/meetings", headers={"X-API-Key": "panel-secret"}).status_code == 401
    assert client.get("/api/v1/meetings", cookies={"hc_api_key": "panel-secret"}).status_code == 401
    assert client.get("/api/v1/meetings", headers=_auth("panel-secret")).status_code == 401
    assert client.get("/api/v1/meetings", headers=_auth(key)).status_code == 200
    assert client.get("/api/v1/meetings", headers={"X-API-Key": key}).json()["api_version"] == 1
    # the panel's routes still need the panel token, and a named key doesn't open them
    assert client.get("/api-keys").status_code == 401
    assert client.get("/api-keys", headers=_auth(key)).status_code == 401
    assert client.get("/api-keys", headers={"X-API-Key": "panel-secret"}).status_code == 200
    # the guide is public
    assert client.get("/api/v1/docs").status_code == 200


def test_revoked_key_is_401(client):
    team = _team("Gadget Review")
    key, key_id, _ = _key(teams=[team])
    keys.revoke(key_id)
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 401


def test_health(client):
    team = _team("Gadget Review")
    key, _, _ = _key(teams=[team])
    body = client.get("/api/v1/health", headers=_auth(key)).json()
    assert body["ok"] is True and body["api_version"] == 1 and body["key"]["name"] == "partner"


def test_caddyfile_bypasses_basic_auth_for_the_api():
    text = (ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")
    assert re.search(r"@protected not path[^\n]*/api/v1/\*", text)
    assert "/zoom/webhook" in text and "basic_auth @protected" in text


def test_guide_page_renders(client):
    body = client.get("/api/v1/docs").text
    assert "<h1>" in body and "Authorization: Bearer" in body


# ------------------------------------------------------------------ scoping


def test_ticked_teams_only_and_hidden_is_404(client):
    gadget, gizmo = _team("Gadget Review"), _team("Gizmo Sync")
    mine, other = _job("Gadget Review"), _job("Gizmo Sync")
    key, _, _ = _key(teams=[gadget])
    ids = [m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]]
    assert ids == [mine.job_id] and other.job_id not in ids
    assert client.get(f"/api/v1/meetings/{other.job_id}", headers=_auth(key)).status_code == 404
    assert client.get(f"/api/v1/meetings/{other.job_id}/transcript", headers=_auth(key)).status_code == 404
    assert client.get(f"/api/v1/meetings/{other.job_id}/files/final.mp4", headers=_auth(key)).status_code == 404
    assert gizmo != gadget


def test_old_team_name_counts_through_aliases(client):
    old, new = _team("Widget Lab"), _team("Gadget Review")
    job = _job("Widget Lab")
    series.merge(old, new)
    key, _, _ = _key(teams=[new])
    ids = [m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]]
    assert ids == [job.job_id]


def test_all_teams_flag_includes_teams_added_later(client):
    _team("Gadget Review")
    key, _, _ = _key(all_teams=True)
    _team("Gizmo Sync")
    later = _job("Gizmo Sync")
    ids = [m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]]
    assert later.job_id in ids


def test_editing_a_key_changes_its_teams_not_the_key(client):
    gadget, gizmo = _team("Gadget Review"), _team("Gizmo Sync")
    a, b = _job("Gadget Review"), _job("Gizmo Sync")
    key, key_id, _ = _key(teams=[gadget])
    assert [m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]] == [a.job_id]
    keys.update(key_id, teams=[gizmo])
    assert [m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]] == [b.job_id]
    with pytest.raises(keys.KeyProblem):
        keys.update(key_id, teams=[])


def test_private_and_never_post_hidden_unless_include_private(client):
    archive, never = _team("Gadget Review", "archive"), _team("Gizmo Sync", "never")
    a, n = _job("Gadget Review"), _job("Gizmo Sync")
    plain, _, _ = _key(teams=[archive, never])
    assert client.get("/api/v1/meetings", headers=_auth(plain)).json()["meetings"] == []
    assert client.get(f"/api/v1/meetings/{a.job_id}", headers=_auth(plain)).status_code == 404
    private, _, _ = _key(teams=[archive, never], include_private=True)
    ids = {m["id"] for m in client.get("/api/v1/meetings", headers=_auth(private)).json()["meetings"]}
    assert ids == {a.job_id, n.job_id}


def test_never_post_list_hides_a_public_teams_meeting(client):

    team = _team("Gadget Review")
    secret = _job("Gadget Review")
    other = _job("Gadget Review")
    job_store.get(other.job_id).zoom_meeting["meeting_id"] = "99999999999"
    list_only(["81234567890"])
    key, _, _ = _key(teams=[team])
    ids = {m["id"] for m in client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"]}
    assert secret.job_id not in ids
    assert client.get(f"/api/v1/meetings/{secret.job_id}", headers=_auth(key)).status_code == 404


def test_unfinished_jobs_are_not_listed(client):
    team = _team("Gadget Review")
    _job("Gadget Review", status=JobStatus.RENDERING_SHORTS)
    key, _, _ = _key(teams=[team])
    assert client.get("/api/v1/meetings", headers=_auth(key)).json()["meetings"] == []


# ------------------------------------------------------------------ meetings


def test_list_and_detail_shape_and_paging(client):
    team = _team("Gadget Review")
    jobs = [_job("Gadget Review") for _ in range(3)]
    jobs[0].youtube_status, jobs[0].youtube_url = "published", "https://youtu.be/AbCdEfGhIjK"
    jobs[0].youtube_video_id = "AbCdEfGhIjK"
    jobs[0].youtube_shorts[1] = YoutubeUpload(status="published", url="https://youtube.com/shorts/Zx9Yw8Vv7Uu",
                                              title="A short")
    job_store.update(jobs[0])
    key, _, _ = _key(teams=[team])
    page1 = client.get("/api/v1/meetings?limit=2", headers=_auth(key)).json()
    assert len(page1["meetings"]) == 2 and page1["next_cursor"]
    page2 = client.get(f"/api/v1/meetings?limit=2&cursor={page1['next_cursor']}", headers=_auth(key)).json()
    assert len(page2["meetings"]) == 1 and page2["next_cursor"] is None
    seen = {m["id"] for m in page1["meetings"] + page2["meetings"]}
    assert seen == {j.job_id for j in jobs}
    row = next(m for m in page1["meetings"] + page2["meetings"] if m["id"] == jobs[0].job_id)
    assert set(row) >= {"id", "title", "team", "meeting_date", "duration_s", "created_at", "updated_at",
                        "files_available", "counts", "youtube"}
    assert row["counts"] == {"shorts": 1, "topics": 0} and row["files_available"] is True
    assert row["duration_s"] == 1800.0 and row["team"]["key"] == team
    assert row["youtube"]["full"] == "https://youtu.be/AbCdEfGhIjK"
    assert row["youtube"]["shorts"][0]["url"].endswith("Zx9Yw8Vv7Uu")
    assert client.get("/api/v1/meetings?cursor=@@", headers=_auth(key)).status_code == 400
    assert client.get("/api/v1/meetings?since=2999-01-01", headers=_auth(key)).json()["meetings"] == []
    assert len(client.get(f"/api/v1/meetings?team={team}", headers=_auth(key)).json()["meetings"]) == 3
    detail = client.get(f"/api/v1/meetings/{jobs[0].job_id}", headers=_auth(key)).json()["meeting"]
    assert detail["api_version" if False else "id"] == jobs[0].job_id
    names = {f["name"]: f for f in detail["files"]}
    assert names["final.mp4"]["kind"] == "full" and names["final.mp4"]["sha256"] == "ab" * 32
    assert names["shorts/short_01.mp4"]["kind"] == "short"
    assert names["final.mp4"]["url"].endswith(f"/api/v1/meetings/{jobs[0].job_id}/files/final.mp4")
    assert detail["shorts"][0]["youtube_url"].endswith("Zx9Yw8Vv7Uu")
    assert {v["kind"] for v in detail["youtube_videos"]} == {"full", "short"}


# ------------------------------------------------------------------ files


def test_download_range_and_traversal(client):
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    key, _, _ = _key(teams=[team])
    url = f"/api/v1/meetings/{job.job_id}/files/final.mp4"
    full = client.get(url, headers=_auth(key))
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4" and len(full.content) == 10240
    part = client.get(url, headers={**_auth(key), "Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == bytes(range(10, 20))
    assert part.headers["content-range"] == "bytes 10-19/10240"
    assert client.get(f"/api/v1/meetings/{job.job_id}/files/shorts/short_01.mp4", headers=_auth(key)).status_code == 200
    for bad in ("secret.txt", "../job.json", "shorts/../../job.json", "%2e%2e/job.json", "job.json"):
        assert client.get(f"/api/v1/meetings/{job.job_id}/files/{bad}", headers=_auth(key)).status_code == 404
    assert client.get(f"/api/v1/meetings/{job.job_id}/files/final.mp4").status_code == 401


def test_files_removed_message_and_links_stay(client):
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    job.files_deleted = True
    job.youtube_status, job.youtube_url = "published", "https://youtu.be/AbCdEfGhIjK"
    job_store.update(job)
    key, _, _ = _key(teams=[team])
    r = client.get(f"/api/v1/meetings/{job.job_id}/files/final.mp4", headers=_auth(key))
    assert r.status_code == 404 and r.json()["detail"]["error_code"] == "files_removed"
    assert "files removed by the retention policy; YouTube links are still in /api/v1/meetings/" in r.json()["detail"]["message"]
    assert client.get(f"/api/v1/meetings/{job.job_id}/transcript", headers=_auth(key)).status_code == 404
    detail = client.get(f"/api/v1/meetings/{job.job_id}", headers=_auth(key)).json()["meeting"]
    assert detail["files_available"] is False and detail["files_note"]
    assert detail["youtube"]["full"] == "https://youtu.be/AbCdEfGhIjK"
    assert all(f["available"] is False and f["url"] is None for f in detail["files"])


def _posted(job, kind="full", index=None, vid="AbCdEfGhIjK"):
    from ledger import uploads
    item = uploads.full_item(job) if kind == "full" else uploads.short_item(job, index)
    get_ledger().begin(item, title=f"A made up {kind}", privacy="public", by="autopilot")
    get_ledger().published(item.key, vid)


def test_the_youtube_links_stay_for_ever_after_the_job_is_deleted(client):
    from archive import keep
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    job.youtube_status, job.youtube_url, job.youtube_video_id = "published", "https://youtu.be/AbCdEfGhIjK", "AbCdEfGhIjK"
    job.youtube_shorts[1] = YoutubeUpload(status="published", url="https://youtube.com/shorts/LmNoPqRsTuV",
                                          video_id="LmNoPqRsTuV", title="A made up short")
    _posted(job)
    _posted(job, "short", 1, "LmNoPqRsTuV")
    job_store.update(job)
    keep.uploaded(job, "full", None, "The words it went up with.")
    raw, _, _ = _key(teams=[team])
    other, _, _ = _key(teams=[_team("Robot Sync")])

    def ask(path, key=raw):
        return client.get(f"/api/v1{path}", headers=_auth(key))
    before, listed = ask(f"/meetings/{job.job_id}").json()["meeting"], ask("/youtube").json()
    api_main.delete_job_files(job_store, job.job_id)

    after = ask(f"/meetings/{job.job_id}").json()["meeting"]
    assert after["youtube"] == before["youtube"] and after["youtube"]["full"] == "https://youtu.be/AbCdEfGhIjK"
    assert after["youtube_videos"] == before["youtube_videos"] and len(after["youtube_videos"]) == 2
    assert after["title"] == before["title"] and after["team"] == before["team"] and after["counts"] == before["counts"]
    assert after["youtube_description"] == "The words it went up with."
    assert after["files_available"] is False and after["files_note"]
    assert [f["name"] for f in after["files"]] == ["final.mp4", "shorts/short_01.mp4"]
    assert all(f["available"] is False and f["url"] is None and f["size"] for f in after["files"])
    assert [m["id"] for m in ask("/meetings").json()["meetings"]] == [job.job_id]
    assert ask("/youtube").json() == listed and len(listed["videos"]) == 2
    r = ask(f"/meetings/{job.job_id}/files/final.mp4")
    assert r.status_code == 404 and r.json()["detail"]["error_code"] == "files_removed"
    assert ask(f"/meetings/{job.job_id}/transcript").json()["detail"]["error_code"] == "files_removed"
    # what a key may see is asked now, not when the meeting was edited
    assert ask(f"/meetings/{job.job_id}", other).status_code == 404 and ask("/meetings", other).json()["meetings"] == []
    series.set_row(team, tier="never")
    assert ask(f"/meetings/{job.job_id}").status_code == 404 and ask("/youtube").json()["videos"] == []


def test_the_texts_stay_the_same_when_only_the_files_are_deleted(client):
    """After "delete files afterwards" the folder still holds job.json."""
    from archive import keep
    from publish import delete_job_files as delete_files_only
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    folder = get_settings().jobs_dir / job.job_id
    (folder / "chapters.json").write_text(json.dumps({"entries": [
        {"t": 0, "title": "Highlights"}, {"t": 65.0, "title": "The plan"}, {"t": 300.0, "title": "Questions"}]}))
    row = {"index": 1, "file": "shorts/short_01.mp4", "title": "A made up short", "hook": "Why it works",
           "screen_hook_shown": "Why it works", "source_start": 10.0, "source_end": 50.0, "text": "it works"}
    (folder / "shorts" / "shorts.json").write_text(json.dumps([row]))
    (folder / "manifest.json").write_text(json.dumps({"shorts": [row]}))
    _posted(job)
    keep.uploaded(job, "full", None, "The words it went up with.")
    key, _, _ = _key(teams=[team])

    def ask():
        return client.get(f"/api/v1/meetings/{job.job_id}", headers=_auth(key)).json()["meeting"]
    before = ask()
    assert before["chapters"] and before["hooks"] == ["Why it works"]
    delete_files_only(job)
    job_store.update(job)
    assert folder.is_dir()
    after = ask()
    assert after["youtube_title"] == "A made up full" and after["youtube_description"] == "The words it went up with."
    assert after["chapters"] == before["chapters"] and after["hooks"] == before["hooks"]
    assert after["shorts"][0]["clip"] == before["shorts"][0]["clip"] == {"start": 10.0, "end": 50.0}


def test_transcript_formats(client):
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    key, _, _ = _key(teams=[team])
    base = f"/api/v1/meetings/{job.job_id}/transcript"
    assert "hello there" in client.get(base, headers=_auth(key)).text
    body = client.get(base + "?format=json", headers=_auth(key)).json()
    assert body["api_version"] == 1 and body["lines"][0]["text"] == "hello there"
    srt = client.get(base + "?format=srt", headers=_auth(key)).text
    assert "00:00:01,000 --> 00:00:02,500" in srt and "Sam: hello there" in srt
    assert client.get(base + "?format=pdf", headers=_auth(key)).status_code == 422


# ------------------------------------------------------------------ youtube list


def _post(job, kind, video_id, index=None, at="2026-11-04T09:00:00+00:00"):
    ledger = get_ledger()
    item = ledger_item(job, kind, index)
    ledger.begin(item, title=f"{kind} {video_id}", privacy="public", by="test")
    posted = ledger.published(item.key, video_id)
    # pin the time so ordering and `since` are predictable
    ledger._uploads[item.key].posted_at = at
    return posted


def ledger_item(job, kind, index):
    from ledger import uploads

    if kind == "full":
        return uploads.full_item(job)
    if kind == "short":
        return uploads.short_item(job, index)
    return uploads.topic_item(job, index)


def test_youtube_list_filters(client):
    gadget, gizmo = _team("Gadget Review"), _team("Gizmo Sync")
    a, b = _job("Gadget Review"), _job("Gizmo Sync")
    _post(a, "full", "AAAAAAAAAAA", at="2026-11-04T09:00:00+00:00")
    _post(a, "short", "BBBBBBBBBBB", 1, at="2026-11-05T09:00:00+00:00")
    _post(b, "full", "CCCCCCCCCCC", at="2026-11-06T09:00:00+00:00")
    key, _, _ = _key(teams=[gadget])
    allv = client.get("/api/v1/youtube", headers=_auth(key)).json()["videos"]
    assert [v["video_id"] for v in allv] == ["BBBBBBBBBBB", "AAAAAAAAAAA"]  # newest first, no other team
    assert [v["kind"] for v in client.get("/api/v1/youtube?kind=full", headers=_auth(key)).json()["videos"]] == ["full"]
    since = client.get("/api/v1/youtube?since=2026-11-05", headers=_auth(key)).json()["videos"]
    assert [v["video_id"] for v in since] == ["BBBBBBBBBBB"]
    wide, _, _ = _key(all_teams=True)
    both = client.get(f"/api/v1/youtube?team={gizmo}", headers=_auth(wide)).json()["videos"]
    assert [v["video_id"] for v in both] == ["CCCCCCCCCCC"]
    page = client.get("/api/v1/youtube?limit=1", headers=_auth(wide)).json()
    assert len(page["videos"]) == 1 and page["next_cursor"]
    assert client.get("/api/v1/youtube?kind=bogus", headers=_auth(key)).status_code == 422


# ------------------------------------------------------------------ panel routes


def test_panel_key_routes(client):
    team = _team("Gadget Review")
    r = client.post("/api-keys", json={"name": "site", "teams": [team], "notify_url": "https://example.com/hook"})
    assert r.status_code == 200
    body = r.json()
    assert body["key"].startswith("hc_") and body["signing_secret"].startswith("whsec_")
    key_id = body["record"]["id"]
    listed = client.get("/api-keys").json()["keys"]
    assert listed[0]["name"] == "site" and "key" not in listed[0] and "hash" not in listed[0]
    assert client.post("/api-keys", json={"name": "x"}).status_code == 400  # no team
    edit = client.post(f"/api-keys/{key_id}", json={"all_teams": True, "include_private": True})
    assert edit.json()["record"]["all_teams"] is True
    assert client.post(f"/api-keys/{key_id}/revoke").status_code == 200
    assert client.post(f"/api-keys/{key_id}/revoke").status_code == 404


# ------------------------------------------------------------------ push notices


class Receiver:
    def __init__(self):
        self.calls, self.ok = [], True

    def __call__(self, url, body, headers):
        self.calls.append((url, body, headers))
        return (True, "HTTP 200") if self.ok else (False, "HTTP 500")


@pytest.fixture
def receiver(monkeypatch):
    r = Receiver()
    monkeypatch.setattr(notify, "_post", r)
    return r


def test_signature_and_payload(receiver):
    team = _team("Gadget Review")
    made = keys.create("site", [team], notify_url="https://example.com/hook")
    job = _job("Gadget Review")
    notify.run_due(now=1000.0)
    assert len(receiver.calls) == 1
    url, body, headers = receiver.calls[0]
    assert url == "https://example.com/hook" and headers["X-HC-Event"] == "meeting.ready"
    rec = keys.get(made["record"]["id"])
    assert headers["X-HC-Signature"] == notify.sign(rec["signing_secret"], body)
    assert headers["X-HC-Signature"].startswith("sha256=")
    data = json.loads(body)
    assert data["event"] == "meeting.ready" and data["api_version"] == 1 and data["meeting_id"] == job.job_id
    assert data["links"]["meeting"].endswith(f"/api/v1/meetings/{job.job_id}")
    assert "final.mp4" in data["links"]["files"]


def test_notices_follow_team_and_private_rules(receiver):
    gadget = _team("Gadget Review")
    gizmo = _team("Gizmo Sync", "never")
    keys.create("a0", [gadget])
    _key_a = keys.create("a", [gadget], notify_url="https://a.example.com/h")
    keys.create("b", [gizmo], notify_url="https://b.example.com/h")  # sees nothing: never tier
    keys.create("c", [gizmo], include_private=True, notify_url="https://c.example.com/h")
    _job("Gadget Review")
    _job("Gizmo Sync")
    notify.run_due(now=1.0)
    targets = sorted(c[0] for c in receiver.calls)
    # a: the Gadget meeting; c: the Gizmo meeting; b: nothing
    assert targets == ["https://a.example.com/h", "https://c.example.com/h"]


def test_no_notice_for_a_meeting_before_the_url_was_set(receiver):
    team = _team("Gadget Review")
    _job("Gadget Review")
    made = keys.create("late", [team], notify_url="https://example.com/hook")
    rec = keys.all_records()[0]
    assert rec["id"] == made["record"]["id"]
    # the meeting finished before the key existed
    all_recs = keys.all_records()
    all_recs[0]["notify_since"] = "2999-01-01T00:00:00+00:00"
    files.write_json(files.state_dir() / "api_keys.json", {"keys": all_recs})
    notify.run_due(now=1.0)
    assert receiver.calls == []


def test_retry_backoff_then_give_up_and_no_duplicate_after_success(receiver):
    team = _team("Gadget Review")
    keys.create("site", [team], notify_url="https://example.com/hook")
    _job("Gadget Review")
    receiver.ok = False
    notify.run_due(now=0.0)
    assert len(receiver.calls) == 1
    notify.run_due(now=30.0)  # too early: 1 minute
    assert len(receiver.calls) == 1
    notify.run_due(now=61.0)
    assert len(receiver.calls) == 2
    notify.run_due(now=61.0 + 599)  # 10 minutes not yet over
    assert len(receiver.calls) == 2
    receiver.ok = True
    notify.run_due(now=61.0 + 600)
    assert len(receiver.calls) == 3
    notify.run_due(now=10 ** 6)  # delivered: never again
    assert len(receiver.calls) == 3


def test_gives_up_after_the_last_back_off(receiver):
    team = _team("Gadget Review")
    keys.create("site", [team], notify_url="https://example.com/hook")
    _job("Gadget Review")
    receiver.ok = False
    now = 0.0
    for wait in (0, *notify.BACKOFF_S):
        now += wait
        notify.run_due(now=now)
    assert len(receiver.calls) == 5
    notify.run_due(now=now + 10 ** 7)
    assert len(receiver.calls) == 5  # given up
    state = json.loads((files.state_dir() / notify.FILE).read_text(encoding="utf-8"))
    assert [v["status"] for v in state["items"].values()] == ["failed"]


def test_youtube_posted_notice_for_the_full_video(receiver):
    team = _team("Gadget Review")
    keys.create("site", [team], notify_url="https://example.com/hook")
    job = _job("Gadget Review")
    notify.run_due(now=1.0)
    assert [c[2]["X-HC-Event"] for c in receiver.calls] == ["meeting.ready"]
    _post(job, "full", "AAAAAAAAAAA", at="2999-01-01T00:00:00+00:00")
    notify.run_due(now=2.0)
    notify.run_due(now=3.0)
    assert [c[2]["X-HC-Event"] for c in receiver.calls] == ["meeting.ready", "meeting.youtube_posted"]


def test_test_event_and_last_status(receiver, client):
    team = _team("Gadget Review")
    made = keys.create("site", [team], notify_url="https://example.com/hook")
    key_id = made["record"]["id"]
    r = client.post(f"/api-keys/{key_id}/test")
    assert r.status_code == 200 and r.json()["last_delivery"]["ok"] is True
    assert receiver.calls[0][2]["X-HC-Event"] == "test"
    assert json.loads(receiver.calls[0][1])["event"] == "test"
    assert client.get("/api-keys").json()["keys"][0]["last_delivery"]["event"] == "test"
    no_url = keys.create("nourl", [team])
    assert client.post(f"/api-keys/{no_url['record']['id']}/test").status_code == 400


def test_private_address_is_refused():
    ok, why = notify._post("https://localhost/hook", b"{}", {})
    assert ok is False and why


# ------------------------------------------------------------------ hardening: limits, allowlist, audit


@pytest.fixture(autouse=True)
def _fresh_limits():
    from api import limits

    limits.reset()
    yield
    limits.reset()


def _setup(**kw):
    team = _team("Gadget Review")
    job = _job("Gadget Review")
    key, key_id, _ = _key(teams=[team])
    if kw:
        keys.update(key_id, **kw)
    return key, key_id, job


def test_headers_on_every_answer(client):
    key, _, job = _setup()
    r = client.get("/api/v1/meetings", headers=_auth(key))
    assert r.headers["x-ratelimit-limit"] == "60" and r.headers["x-ratelimit-remaining"] == "59"
    assert int(r.headers["x-ratelimit-reset"]) >= 1
    assert r.headers["cache-control"] == "no-store"
    missing = client.get("/api/v1/meetings/nope", headers=_auth(key))
    assert missing.status_code == 404 and missing.headers["x-ratelimit-limit"] == "60"
    bad = client.get("/api/v1/meetings", headers=_auth("hc_nope"))
    assert bad.status_code == 401 and bad.headers["x-ratelimit-remaining"] == "19"
    dl = client.get(f"/api/v1/meetings/{job.job_id}/files/final.mp4", headers=_auth(key))
    assert dl.headers["content-disposition"].startswith("attachment") and "final.mp4" in dl.headers["content-disposition"]
    assert dl.headers["x-ratelimit-limit"] == "20"


def test_per_minute_limit_429_and_refill(client, monkeypatch):
    from api import limits

    key, _, _ = _setup(rate_per_min=3)
    clock = [1000.0]
    monkeypatch.setattr(limits, "_now", lambda: clock[0])
    codes = [client.get("/api/v1/health", headers=_auth(key)).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = client.get("/api/v1/health", headers=_auth(key))
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
    assert r.json()["detail"]["error_code"] == "rate_limited" and r.headers["x-ratelimit-remaining"] == "0"
    clock[0] += 61
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 200


def test_daily_request_limit(client, monkeypatch):
    from api import limits

    key, _, _ = _setup()
    monkeypatch.setattr(limits, "DEFAULT_PER_DAY", 2)
    codes = [client.get("/api/v1/health", headers=_auth(key)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.get("/api/v1/health", headers=_auth(key)).json()["detail"]["error_code"] == "daily_limit"


def test_download_hourly_and_concurrent_limits(client):
    from api import limits

    key, key_id, job = _setup(downloads_per_hour=2)
    url = f"/api/v1/meetings/{job.job_id}/files/final.mp4"
    assert [client.get(url, headers=_auth(key)).status_code for _ in range(3)] == [200, 200, 429]
    r = client.get(url, headers=_auth(key))
    assert r.json()["detail"]["error_code"] == "download_limit" and int(r.headers["retry-after"]) > 1
    # a failed download (404) does not use up the hour
    keys.update(key_id, downloads_per_hour=0)
    for _ in range(5):
        assert client.get(f"/api/v1/meetings/{job.job_id}/files/shorts/short_09.mp4",
                          headers=_auth(key)).status_code == 404
    assert limits.window_headers(keys.get(key_id))["remaining"] == 18
    # two downloads running: a third is refused until one ends
    rec = keys.get(key_id)
    limits.start_download(rec)
    limits.start_download(rec)
    r = client.get(url, headers=_auth(key))
    assert r.status_code == 429 and r.json()["detail"]["error_code"] == "too_many_downloads"
    limits.finish_download(rec, 0)
    assert client.get(url, headers=_auth(key)).status_code == 200


def test_daily_volume_cap_counts_bytes_actually_sent(client):
    from api import limits

    key, key_id, job = _setup(gb_per_day=0.000005)  # about 5.4 KB
    url = f"/api/v1/meetings/{job.job_id}/files/final.mp4"
    assert client.get(url, headers={**_auth(key), "Range": "bytes=0-9"}).status_code == 206
    assert limits._usage[key_id]["bytes"] == 10
    assert client.get(url, headers=_auth(key)).status_code == 200  # 10 240 more bytes
    assert limits._usage[key_id]["bytes"] == 10250
    r = client.get(url, headers=_auth(key))
    assert r.status_code == 429 and r.json()["detail"]["error_code"] == "volume_limit"


def test_bad_key_guessing_locks_the_address(client, monkeypatch):
    from api import limits

    key, _, _ = _setup()
    clock = [5000.0]
    monkeypatch.setattr(limits, "_now", lambda: clock[0])
    codes = [client.get("/api/v1/health", headers=_auth(f"hc_guess{i}")).status_code for i in range(21)]
    assert codes[:20] == [401] * 20 and codes[20] == 429
    locked = client.get("/api/v1/health", headers=_auth(key))  # even a good key, from that address
    assert locked.status_code == 429 and 800 <= int(locked.headers["retry-after"]) <= 900
    clock[0] += 901
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 200


def test_client_ip_trusts_forwarded_for_only_from_the_proxy():
    from api import limits

    class Req:
        def __init__(self, host, xff=None):
            self.client = type("C", (), {"host": host})()
            self.headers = {"x-forwarded-for": xff} if xff else {}

    assert limits.client_ip(Req("172.18.0.3", "9.9.9.9, 203.0.113.7")) == "203.0.113.7"
    assert limits.client_ip(Req("127.0.0.1", "203.0.113.7")) == "203.0.113.7"
    assert limits.client_ip(Req("198.51.100.4", "203.0.113.7")) == "198.51.100.4"  # not our proxy: ignored
    assert limits.client_ip(Req("127.0.0.1", "garbage")) == "127.0.0.1"


def test_ip_allowlist_403(client):
    key, key_id, _ = _setup(ip_allowlist="203.0.113.0/24, 2001:db8::1")
    assert keys.list_keys()[0]["ip_allowlist"] == ["203.0.113.0/24", "2001:db8::1/128"]
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 403  # "testclient" is not listed
    inside = TestClient(api_main.app, client=("203.0.113.9", 5000))
    assert inside.get("/api/v1/health", headers=_auth(key)).status_code == 200
    outside = TestClient(api_main.app, client=("198.51.100.9", 5000))
    r = outside.get("/api/v1/health", headers=_auth(key))
    assert r.status_code == 403 and r.json()["detail"]["error_code"] == "ip_not_allowed"
    keys.update(key_id, ip_allowlist="")
    assert outside.get("/api/v1/health", headers=_auth(key)).status_code == 200
    with pytest.raises(keys.KeyProblem):
        keys.update(key_id, ip_allowlist="not-an-ip")


def test_rotate_issues_new_key_and_revokes_old_at_once(client):
    key, key_id, _ = _setup(rate_per_min=7)
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 200
    r = client.post(f"/api-keys/{key_id}/rotate")
    assert r.status_code == 200
    new = r.json()
    assert new["key"].startswith("hc_") and new["key"] != key and new["record"]["id"] != key_id
    assert new["record"]["rate_per_min"] == 7 and new["record"]["name"] == "partner"
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 401  # the old one, at once
    assert client.get("/api/v1/health", headers=_auth(new["key"])).status_code == 200
    assert client.post(f"/api-keys/{key_id}/rotate").status_code == 404
    stored = (get_settings().storage_dir / "state" / "api_keys.json").read_text(encoding="utf-8")
    assert new["key"] not in stored and key not in stored


def test_revoke_takes_effect_on_the_next_request(client):
    key, key_id, _ = _setup()
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 200
    keys.revoke(key_id)
    assert client.get("/api/v1/health", headers=_auth(key)).status_code == 401


def test_panel_edit_limits_and_usage_stats(client):
    key, key_id, job = _setup()
    r = client.post(f"/api-keys/{key_id}", json={"rate_per_min": 30, "downloads_per_hour": 5, "gb_per_day": 2,
                                                 "ip_allowlist": "203.0.113.0/24"})
    rec = r.json()["record"]
    assert (rec["rate_per_min"], rec["downloads_per_hour"], rec["gb_per_day"]) == (30, 5, 2.0)
    assert rec["ip_allowlist"] == ["203.0.113.0/24"]
    assert client.post(f"/api-keys/{key_id}", json={"ip_allowlist": "bogus"}).status_code == 400
    client.post(f"/api-keys/{key_id}", json={"ip_allowlist": ""})
    client.get("/api/v1/meetings", headers=_auth(key))
    client.get(f"/api/v1/meetings/{job.job_id}/files/final.mp4", headers=_auth(key))
    client.get("/api/v1/health", headers=_auth("hc_wrong"))
    body = client.get("/api-keys").json()
    k = body["keys"][0]
    assert k["usage"]["requests_today"] == 1 and k["usage"]["downloads_today"] == 1
    assert k["usage"]["last_ip"] == "testclient" and k["limits"]["per_minute"] == 30
    assert body["failed_auth_24h"] == 1


def test_errors_have_no_stack_trace(client, monkeypatch):
    key, _, job = _setup()

    def boom(_job):
        raise RuntimeError("secret internals /srv/app/x.py")

    monkeypatch.setattr("api.external.meeting_detail", boom)
    r = client.get(f"/api/v1/meetings/{job.job_id}", headers=_auth(key))
    assert r.status_code == 500 and r.json() == {"detail": {"error_code": "internal", "message": "internal error"}}
    assert "Traceback" not in r.text and "secret internals" not in r.text
    assert r.headers["cache-control"] == "no-store"
    bad = client.get("/api/v1/meetings?limit=0", headers=_auth(key))
    assert bad.status_code == 422 and bad.json()["detail"]["error_code"] == "bad_request"


def test_audit_log_lines_and_no_secrets(client):
    from api import limits

    key, key_id, job = _setup()
    client.get("/api/v1/meetings", headers=_auth(key))
    client.get(f"/api/v1/meetings/{job.job_id}/files/final.mp4", headers={**_auth(key), "Range": "bytes=0-99"})
    client.get("/api/v1/health", headers=_auth("hc_wrongwrongwrong"))
    text = (get_settings().storage_dir / "state" / "api_audit.jsonl").read_text(encoding="utf-8")
    assert key not in text and "hc_wrongwrongwrong" not in text and "whsec_" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 3
    assert rows[0]["key"] == key_id and rows[0]["name"] == "partner" and rows[0]["path"] == "/api/v1/meetings"
    assert rows[0]["status"] == 200 and rows[0]["ip"] == "testclient" and rows[0]["t"] and rows[0]["bytes"] > 0
    assert rows[1]["status"] == 200 and rows[1]["bytes"] == 100 and rows[1]["dl"] is True
    assert rows[2]["key"] is None and rows[2]["status"] == 401
    # a restart rebuilds today's counters from the log
    limits.reset()
    st = limits.stats(key_id)
    assert st["requests_today"] == 1 and st["downloads_today"] == 1 and limits._usage[key_id]["bytes"] == 100
    assert limits.failed_recent() == 1


def test_audit_log_is_trimmed_to_30_days():
    from api import limits

    path = get_settings().storage_dir / "state" / "api_audit.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = limits._now()
    old = {"ts": now - 31 * 86400, "key": "k", "path": "/old", "status": 200, "bytes": 0}
    new = {"ts": now - 29 * 86400, "key": "k", "path": "/new", "status": 200, "bytes": 0}
    path.write_text(json.dumps(old) + "\n" + json.dumps(new) + "\n", encoding="utf-8")
    assert limits.trim(now) == 1
    assert [json.loads(x)["path"] for x in path.read_text(encoding="utf-8").splitlines()] == ["/new"]


def test_a_deleted_key_leaves_the_list_and_stops_working_at_once():
    from fastapi.testclient import TestClient

    import api.main as api_main
    from api import keys as key_store

    made = key_store.create("Gone soon", ["gadget review"])
    client = TestClient(api_main.app)
    auth = {"Authorization": f"Bearer {made['key']}"}
    assert client.get("/api/v1/health", headers=auth).status_code == 200
    assert client.post(f"/api-keys/{made['record']['id']}/delete").json() == {"deleted": True}
    assert all(k["id"] != made["id"] for k in client.get("/api-keys").json()["keys"])
    assert client.get("/api/v1/health", headers=auth).status_code == 401
    assert client.post(f"/api-keys/{made['record']['id']}/delete").status_code == 404


def test_a_private_line_keeps_its_meeting_from_ordinary_keys(client, receiver):
    team = _team("Gadget Review")
    site = keys.create("site", [team], notify_url="https://example.com/hook")["key"]
    own = keys.create("own", [team], include_private=True)["key"]
    job = _job("Gadget Review", private_open=1)  # one of its lines waits for the owner's answer
    base = f"/api/v1/meetings/{job.job_id}"

    def ask(key):
        return [client.get(path, headers=_auth(key)).status_code
                for path in (base, f"{base}/transcript", f"{base}/files/final.mp4")]

    assert ask(site) == [404, 404, 404] and ask(own) == [200, 200, 200]
    assert client.get("/api/v1/meetings", headers=_auth(site)).json()["meetings"] == []
    notify.run_due(now=1.0)
    assert receiver.calls == []

    job.private_open = 0  # "this was fine"
    job_store.update(job)
    assert ask(site) == [200, 200, 200]
    notify.run_due(now=2.0)
    assert len(receiver.calls) == 1  # the notice was only late

    privacy.answer(source_of(job), ["a-line"], "private")  # these videos were made before that
    assert ask(site) == [404, 404, 404]
    privacy.answer(source_of(job), ["a-line"], None)
    assert ask(site) == [200, 200, 200]
