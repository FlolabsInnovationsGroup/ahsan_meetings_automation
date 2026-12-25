"""The Editor's side of the buddy hub: best-effort joining, call tokens, reels, signed links, events, proxy refusal."""

import base64
import json
import os
import re
import stat
import threading
import time
import uuid
from datetime import timedelta
from pathlib import Path

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

import api.main as api_main
from buddy import reels as buddy_reels
from buddy import runtime as buddy_runtime
from buddy import signing
from buddy.config import BuddySettings, load_settings
from buddy.errors import BuddyError
from buddy.keys import load_or_create_keys
from buddy.tokens import TokenVerifier
from core.config import get_settings
from core.models import YoutubeUpload
from publish import settings as pub_settings
from tests.contract_check import check_output, tools_of
from tests.test_publish import _finished_job

PREFIX = "/buddy"


def _b64(n: int) -> str:
    return base64.urlsafe_b64encode(n.to_bytes(32, "big")).rstrip(b"=").decode()


class Hub:
    """A fake hub: signs call tokens, serves its keys, records what the buddy sends."""

    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.pem = self.key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption())
        nums = self.key.public_key().public_numbers()
        self.jwk = {"kty": "EC", "crv": "P-256", "x": _b64(nums.x), "y": _b64(nums.y), "kid": "hub-1",
                    "alg": "ES256", "use": "sig"}
        self.requests: list[httpx.Request] = []
        self.up = True
        self.registered: dict | None = None
        self.events: list[dict] = []

    def token(self, *, aud="buddy:video-editing", exp_in=60, tool="list_reels", scopes=None, key=None,
              sub="buddy:social", **more) -> str:
        now = int(time.time())
        claims = {"iss": "flobrain-hub", "aud": aud, "iat": now, "exp": now + exp_in, "jti": str(uuid.uuid4()),
                  "sub": sub, "tool": tool, "scopes": [f"tool:{tool}"] if scopes is None else scopes, **more}
        return jwt.encode(claims, key or self.pem, algorithm="ES256", headers={"kid": "hub-1"})

    def auth(self, **kw) -> dict:
        return {"Authorization": f"Bearer {self.token(**kw)}"}

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.up:
            raise httpx.ConnectError("hub is down")
        path = request.url.path
        if path.endswith("/buddies/"):
            self.registered = {"secret": request.headers.get("x-registration-secret"),
                               "body": json.loads(request.content)}
            return httpx.Response(201, json={})
        if path.endswith("/platform/token"):
            return httpx.Response(200, json={"access_token": "plat", "expires_in": 600})
        if path.endswith("/platform/events"):
            self.events.append(json.loads(request.content))
            return httpx.Response(202, json={})
        if path.endswith("jwks.json"):
            return httpx.Response(200, json={"keys": [self.jwk]})
        return httpx.Response(404)


@pytest.fixture
def hub():
    return Hub()


@pytest.fixture
def rt(hub, tmp_path):
    settings = BuddySettings(data_dir=tmp_path / "buddy", registration_secret="reg-secret")
    runtime = buddy_runtime.build_runtime(settings, hub_transport=httpx.MockTransport(hub.handler),
                                          jwks_fetch=lambda: {"keys": [hub.jwk]})
    buddy_runtime.set_runtime(runtime)
    pub_settings.save({"series_mode": "allow_all"})  # the fixture jobs are in no team yet
    yield runtime
    buddy_runtime.set_runtime(None)


@pytest.fixture
def client(rt):
    return TestClient(api_main.app)  # no `with`: the background thread stays off


INTERFACE = {tool: name for name in ("media.reels.v1", "media.stats.v1", "media.editing.v1") for tool in tools_of(name)}


def _call(client, hub, name, input_=None, *, request_id=None, **kw):
    """Call a tool; whatever it answers must fit the hub's contract."""
    headers = hub.auth(tool=name, **kw) | ({"X-Request-Id": request_id} if request_id else {})
    r = client.post(f"{PREFIX}/tools/{name}", json={"input": input_ or {}}, headers=headers)
    if r.status_code == 200:
        check_output(INTERFACE[name], name, r.json()["result"])
    return r


def _job(job_id="pub-1", **changes):
    job = _finished_job(job_id)
    for k, v in changes.items():
        setattr(job, k, v)
    api_main.job_store.update(job)
    return job


# ---- joining the hub is best-effort ----

def test_registers_with_the_secret_and_the_manifest(rt, hub):
    assert rt.try_register() is True
    assert hub.registered["secret"] == "reg-secret"
    body = hub.registered["body"]
    assert body["manifest"]["id"] == "video-editing" and body["base_url"] == "http://app:8000/buddy"
    assert body["manifest"]["provides"] == ["media.reels.v1", "media.stats.v1", "media.editing.v1"]
    assert body["public_jwk"]["kid"] == rt.keys.kid and "d" not in body["public_jwk"]


def test_no_secret_or_hub_down_only_logs(rt, hub):
    hub.up = False
    assert rt.try_register() is False  # hub unreachable
    hub.up = True
    rt.settings = BuddySettings(data_dir=rt.settings.data_dir, registration_secret="")
    assert rt.try_register() is False  # no secret
    assert hub.registered is None


def test_start_background_never_raises(monkeypatch):
    monkeypatch.setattr(buddy_runtime, "get_runtime", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    buddy_runtime.start_background()  # logged, not raised


def test_the_key_is_made_once_with_mode_600(tmp_path):
    a, b = load_or_create_keys(tmp_path / "k"), load_or_create_keys(tmp_path / "k")
    assert a.kid == b.kid and len(a.kid) == 16
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "k" / "buddy-es256.pem").stat().st_mode) == 0o600


def test_the_editor_answers_without_the_hub(client, rt):
    assert client.get(f"{PREFIX}/healthz").json() == {"status": "ok"}
    assert client.get(f"{PREFIX}/readyz").json() == {"status": "ready", "registered": False}


# ---- call tokens ----

def test_a_good_token_reads_the_manifest(client, hub):
    r = client.get(f"{PREFIX}/.well-known/buddy.json", headers=hub.auth())
    assert r.status_code == 200 and r.json()["id"] == "video-editing"


@pytest.mark.parametrize("kw", [{"aud": "buddy:social"}, {"exp_in": 600}, {"exp_in": -30},
                                {"key": ec.generate_private_key(ec.SECP256R1())}])
def test_bad_tokens_are_refused(client, hub, kw):
    r = client.get(f"{PREFIX}/.well-known/buddy.json", headers=hub.auth(**kw))
    assert r.status_code == 401 and r.json()["error_code"] == "UNAUTHENTICATED"


def test_no_token_and_a_replayed_token_are_refused(client, hub):
    assert client.get(f"{PREFIX}/.well-known/buddy.json").status_code == 401
    headers = hub.auth()
    assert client.get(f"{PREFIX}/.well-known/buddy.json", headers=headers).status_code == 200
    again = client.get(f"{PREFIX}/.well-known/buddy.json", headers=headers)
    assert again.status_code == 401 and "already used" in again.json()["message"]


def test_the_hub_keys_being_down_is_unavailable_not_a_crash(hub):
    def broken():
        raise RuntimeError("down")
    with pytest.raises(BuddyError) as e:
        TokenVerifier("video-editing", broken).verify(hub.token())
    assert e.value.code == "UNAVAILABLE"


def test_a_tool_needs_its_scope_and_unknown_tools_are_not_found(client, hub):
    r = _call(client, hub, "list_reels", scopes=[])
    assert r.status_code == 403 and r.json()["error_code"] == "ACCESS_DENIED"
    r = client.post(f"{PREFIX}/tools/nope", json={"input": {}}, headers=hub.auth(tool="nope"))
    assert r.status_code == 404 and r.json()["error_code"] == "NOT_FOUND"


def test_a_token_opens_only_the_tool_it_was_made_for(client, hub):
    both = ["tool:list_reels", "tool:get_reel"]
    r = client.post(f"{PREFIX}/tools/get_reel", json={"input": {"reel_id": "pub-1:short_01"}},
                    headers=hub.auth(tool="list_reels", scopes=both))
    assert r.status_code == 403 and r.json()["error_code"] == "ACCESS_DENIED"
    assert _call(client, hub, "list_reels", scopes=both).status_code == 200


def test_events_are_accepted_and_ignored(client, hub):
    r = client.post(f"{PREFIX}/events", json={"type": "social.post.published.v1"}, headers=hub.auth())
    assert r.status_code == 200 and r.json()["status"] == "ok"


# ---- list_reels ----

def test_list_reels_shape_order_and_filters(client, hub):
    _job("pub-1")
    _job("pub-2")
    old = get_settings().jobs_dir / "pub-1" / "shorts" / "short_01.mp4"
    os.utime(old, (1_700_000_000, 1_700_000_000))  # the oldest
    got = _call(client, hub, "list_reels").json()["result"]["reels"]
    ids = [r["reel_id"] for r in got]
    assert len(ids) == 6 and ids[-1] == "pub-1:short_01"  # newest first
    first = got[0]
    assert set(first) == {"reel_id", "meeting_id", "team", "title", "duration_s", "youtube_url",
                          "youtube_published_at", "created_at", "job_id", "width", "height", "youtube_public",
                          "updated_at", "hook", "style", "own_score", "quality", "experiment_id", "arm"}
    assert first["youtube_url"] is None and first["created_at"].endswith("Z")
    one = _call(client, hub, "list_reels", {"limit": 2}).json()["result"]["reels"]
    assert len(one) == 2
    since = _call(client, hub, "list_reels", {"since": "2024-01-01T00:00:00Z"}).json()["result"]["reels"]
    assert "pub-1:short_01" not in [r["reel_id"] for r in since]
    for bad in ({"limit": 0}, {"limit": 101}, {"limit": "x"}, {"since": 5}, {"since": "yesterday"}):
        assert _call(client, hub, "list_reels", bad).status_code == 400


def test_the_default_list_size_is_a_setting(client, hub):
    _job("pub-1")
    pub_settings.save({"buddy_list_limit": 2})
    assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 2


def test_unfinished_failed_never_post_and_cleaned_up_jobs_are_not_listed(client, hub):
    from core.models import JobStatus
    _job("pub-ok")
    _job("pub-run", status=JobStatus.BUNDLING)
    _job("pub-bad", status=JobStatus.FAILED)
    _job("pub-gone", files_deleted=True)
    _job("pub-ops", title="Operations team meeting")
    ids = {r["reel_id"].split(":")[0] for r in _call(client, hub, "list_reels").json()["result"]["reels"]}
    assert ids == {"pub-ok"}


def test_a_youtube_short_shows_its_link_and_time(client, hub):
    job = _job("pub-1")
    job.youtube_shorts[1] = YoutubeUpload(status="published", url="https://youtube.com/shorts/abc",
                                          publish_at="2026-12-01T10:00:00Z")
    api_main.job_store.update(job)
    got = {r["reel_id"]: r for r in _call(client, hub, "list_reels").json()["result"]["reels"]}
    assert got["pub-1:short_01"]["youtube_url"] == "https://youtube.com/shorts/abc"
    assert got["pub-1:short_01"]["youtube_published_at"] == "2026-12-01T10:00:00Z"
    assert got["pub-1:short_02"]["youtube_url"] is None


# ---- get_reel, signed links, streaming ----

def test_get_reel_gives_a_link_that_streams_that_file(client, hub):
    _job("pub-1")
    res = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert res["download_url"].startswith("http://app:8000/buddy/files/")
    assert res["size_bytes"] == len(b"short-1") and len(res["sha256"]) == 64
    assert res["download_expires_at"].endswith("Z")
    assert res["transcript_excerpt"] is None or isinstance(res["transcript_excerpt"], str)
    path = res["download_url"].removeprefix("http://app:8000")
    r = client.get(path)  # the link is the only credential: no call token
    assert r.status_code == 200 and r.content == b"short-1" and r.headers["content-type"] == "video/mp4"


def test_the_link_names_one_file_and_expires(client, hub, rt):
    _job("pub-1")
    token, _ = signing.sign(rt.file_key, "pub-1", 1, "mp4", ttl_s=60)
    assert client.get(f"{PREFIX}/files/{token}").content == b"short-1"
    forged = token[:-3] + ("AAA" if not token.endswith("AAA") else "BBB")
    assert client.get(f"{PREFIX}/files/{forged}").status_code == 403
    body, _, _ = token.partition(".")
    assert client.get(f"{PREFIX}/files/{body}.x").status_code == 403
    assert client.get(f"{PREFIX}/files/garbage").status_code == 403
    old, _ = signing.sign(rt.file_key, "pub-1", 1, "mp4", ttl_s=60, now=time.time() - 3600)
    r = client.get(f"{PREFIX}/files/{old}")
    assert r.status_code == 403 and "expired" in r.json()["message"]
    other, _ = signing.sign(b"x" * 32, "pub-1", 1, "mp4", ttl_s=60)
    assert client.get(f"{PREFIX}/files/{other}").status_code == 403  # another key


def test_the_link_lifetime_is_a_setting(client, hub):
    _job("pub-1")
    pub_settings.save({"buddy_link_minutes": 1})
    res = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    from datetime import UTC, datetime
    left = datetime.fromisoformat(res["download_expires_at"]) - datetime.now(UTC)
    assert 0 < left.total_seconds() <= 60


def test_never_post_is_refused_for_the_reel_and_for_a_link_already_given(client, hub, rt):
    job = _job("pub-1")
    token, _ = signing.sign(rt.file_key, "pub-1", 1, "mp4", ttl_s=600)
    job.title = "Operations team meeting"
    api_main.job_store.update(job)
    r = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"})
    assert r.status_code == 404 and r.json()["error_code"] == "NOT_FOUND"
    assert client.get(f"{PREFIX}/files/{token}").status_code == 404  # re-checked on every download


def test_a_reel_with_a_line_marked_private_waits_for_a_new_edit(client, hub, rt, monkeypatch):
    job = _job("pub-1")
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["allowed"] is True
    token, _ = signing.sign(rt.file_key, "pub-1", 1, "mp4", ttl_s=600)
    job.private_in_shorts = 1
    api_main.job_store.update(job)
    got = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert got["allowed"] is False and got["reason_code"] == "withdrawn"
    assert _call(client, hub, "list_reels").json()["result"]["reels"] == []
    assert client.get(f"{PREFIX}/files/{token}").status_code == 404
    api_main.archive_keep.catch_up()
    monkeypatch.setattr(buddy_reels.job_store, "get", lambda job_id: None)  # also when the job is long gone
    got = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert got["allowed"] is False and got["reason_code"] == "withdrawn"  # who has it already must take it down


def test_get_reel_bad_ids(client, hub):
    _job("pub-1")
    for bad in ("", "pub-1", "pub-1:short_09", "nope:short_01", "../x:short_01"):
        r = _call(client, hub, "get_reel", {"reel_id": bad})
        assert r.status_code in (400, 404), bad
    assert _call(client, hub, "get_reel", {}).status_code == 400


def test_transcript_excerpt_is_the_words_inside_the_reel_and_capped(client, hub):
    job = _job("pub-1")  # short 1 plays 110-150 s of the source
    words = [{"word": f"w{i}", "start": float(i), "end": i + 0.5, "speaker": "S"} for i in range(300)]
    path = get_settings().jobs_dir / "pub-1" / "transcript.json"
    path.write_text(json.dumps(words), encoding="utf-8")
    res = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    got = res["transcript_excerpt"].split()
    assert got[0] == "w110" and got[-1] == "w149" and "w109" not in got and "w150" not in got
    pub_settings.save({"buddy_excerpt_chars": 100})
    res = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert len(res["transcript_excerpt"]) <= 100 and res["transcript_excerpt"].endswith("…")
    assert job.job_id == "pub-1"


def test_description_only_once_on_youtube(client, hub):
    job = _job("pub-1")
    assert _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["description"] is None
    job.youtube_shorts[1] = YoutubeUpload(status="published", url="https://youtube.com/shorts/abc")
    api_main.job_store.update(job)
    res = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert res["youtube_url"] and isinstance(res["description"], str) and res["description"]


# ---- the outbox (when an event is made: test_archive_watch.py) ----

def _news(reel_id="pub-1:short_01"):
    assert buddy_runtime.queue_event("media.reel.published.v1", {
        "reel_id": reel_id, "meeting_id": "pub-1", "youtube_url": "https://youtube.com/shorts/abc"}) is True


def test_an_event_is_queued_and_the_outbox_sends_it(rt, hub):
    _news()
    assert len(rt.outbox.pending()) == 1
    assert rt.pump_once() == 1 and rt.outbox.pending() == []
    event = hub.events[0]
    assert event["type"] == "media.reel.published.v1" and event["source"] == "video-editing"
    assert event["data"] == {"reel_id": "pub-1:short_01", "meeting_id": "pub-1",
                             "youtube_url": "https://youtube.com/shorts/abc"}
    plat = next(r for r in hub.requests if r.url.path.endswith("/platform/events"))
    assert plat.headers["authorization"] == "Bearer plat"


def test_the_outbox_keeps_an_event_while_the_hub_is_down_and_retries(rt, hub):
    _news()
    hub.up = False
    assert rt.pump_once() == 0
    (entry,) = rt.outbox.pending()
    assert entry["attempts"] == 1 and entry["next_try_at"] > time.time()
    assert rt.pump_once() == 0  # backing off
    hub.up = True
    assert rt.outbox.pump(rt.platform.publish_event, now=time.time() + 3600) == 1


def test_events_that_keep_failing_do_not_hold_up_a_new_one(rt):
    """25 the hub can't take right now, and a 26th that it can."""
    stuck = {rt.outbox.add("media.reel.published.v1", {"n": n}) for n in range(25)}
    sent = []

    def send(event):
        if event["id"] in stuck:
            raise BuddyError("UNAVAILABLE", "not now")
        sent.append(event["id"])

    now = time.time()
    assert rt.outbox.pump(send, now=now) == 0
    new = rt.outbox.add("media.reel.published.v1", {"n": 26})
    assert rt.outbox.pump(send, now=now + 1) == 1 and sent == [new]
    assert len(rt.outbox.pending()) == 25  # none was dropped


def test_what_is_due_goes_out_oldest_first(rt):
    ids = [rt.outbox.add("media.reel.published.v1", {"n": n}) for n in range(8)]
    sent = []
    rt.outbox.pump(lambda event: sent.append(event["id"]), limit=5)
    assert sent == ids[:5]


def test_an_event_the_hub_refuses_is_parked_and_offered_again_after_joining_anew(rt, hub, monkeypatch):
    refused = {"error_code": "ACCESS_DENIED", "message": "not in the manifest"}
    real, knows = hub.handler, []

    def handler(request):
        if request.url.path.endswith("/platform/events") and not knows:
            return httpx.Response(403, json=refused)
        return real(request)

    rt.platform._http = httpx.Client(base_url="http://hub", transport=httpx.MockTransport(handler))
    rt.outbox.add("media.reel.published.v1", {"n": 1})
    assert rt.pump_once() == 0
    assert rt.outbox.pending() == [] and len(rt.outbox.parked()) == 1
    assert rt.pump_once() == 0
    [problem] = api_main._open_problems()
    assert problem["kind"] == "refused_events" and "ACCESS_DENIED" in problem["text"]
    knows.append(True)
    assert rt.try_register(again=True) is True
    assert rt.pump_once() == 1 and rt.outbox.parked() == [] and api_main._open_problems() == []


def test_a_hub_that_does_not_know_us_refuses_us_not_the_event(rt, hub):
    real = hub.handler

    def handler(request):
        if request.url.path.endswith("/platform/token"):
            return httpx.Response(403, json={"error_code": "ACCESS_DENIED"})
        return real(request)

    rt.platform._http = httpx.Client(base_url="http://hub", transport=httpx.MockTransport(handler))
    rt.outbox.add("media.reel.published.v1", {"n": 1})
    assert rt.pump_once() == 0
    assert len(rt.outbox.pending()) == 1 and rt.outbox.parked() == []


def test_a_file_that_is_no_event_is_moved_aside(rt):
    rt.outbox.add("media.reel.published.v1", {"n": 1})
    (rt.outbox.dir / "0.json").write_text("{ cut", encoding="utf-8")
    assert rt.outbox.pump(lambda event: None) == 1
    assert list(rt.outbox.dir.glob("*.json")) == [] and (rt.outbox.parked_dir / "0.json.unreadable").is_file()


def test_the_editor_joins_the_hub_again_every_hour(rt, hub, monkeypatch):
    """The hub may lose its list; the Editor must not stay unknown until a restart."""
    clock = {"t": 0.0}
    joined = []
    monkeypatch.setattr(buddy_runtime.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(buddy_runtime, "register", lambda *a: joined.append(clock["t"]))

    class Stop:
        def is_set(self):
            return clock["t"] > 3 * 3600

        def wait(self, seconds):
            clock["t"] += 60

    rt.stop = Stop()
    rt._loop()
    assert joined == [0.0, 3600.0, 7200.0, 10800.0]


def test_when_joining_again_fails_it_is_tried_every_few_minutes(rt, hub):
    assert rt.try_register() is True
    hub.up = False
    assert rt.try_register(again=True) is False and rt.registered is False
    hub.up = True
    assert rt.try_register() is True


def test_a_broken_buddy_side_does_not_break_publishing(monkeypatch):
    from archive import upkeep
    from tests.test_publish import FakeYoutube, _connect_fake_channel
    monkeypatch.setattr(buddy_runtime, "get_runtime", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    _connect_fake_channel()
    FakeYoutube(monkeypatch)
    job = _finished_job("pub-9")
    res = TestClient(api_main.app).post(f"/jobs/{job.job_id}/publish", json={"shorts": [{"index": 1}], "privacy": "public"})
    assert res.status_code == 200
    assert api_main.job_store.get("pub-9").youtube_shorts[1].status == "published"
    assert buddy_runtime.queue_event("media.reel.published.v1", {}) is False
    upkeep.run()  # logged, not raised


# ---- /buddy is never public ----

@pytest.mark.parametrize("header", ["X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded", "X-Real-IP"])
def test_a_request_through_the_proxy_is_refused(client, hub, rt, header):
    _job("pub-1")
    token, _ = signing.sign(rt.file_key, "pub-1", 1, "mp4", ttl_s=60)
    for path in (f"{PREFIX}/healthz", f"{PREFIX}/files/{token}", f"{PREFIX}/.well-known/buddy.json"):
        r = client.get(path, headers={header: "203.0.113.9", **hub.auth()})
        assert r.status_code == 404, (header, path)


def test_the_proxy_config_hides_buddy_and_the_editor_key_is_not_asked_for_it(monkeypatch):
    text = (Path(__file__).resolve().parents[1] / "deploy" / "Caddyfile").read_text()
    assert re.search(r"handle /buddy/\* \{\s*respond 404\s*\}", text)
    monkeypatch.setenv("HC_API_TOKEN", "secret-key")
    get_settings.cache_clear()
    c = TestClient(api_main.app)
    assert c.get(f"{PREFIX}/healthz").status_code == 200  # its own door; the other routes still need the key
    assert c.get("/jobs").status_code == 401


def test_an_undecided_team_is_held_under_the_allow_list_but_served_under_allow_all(client, hub):
    from publish import series
    _job("pub-new", title="Zyxqwv Planning Sync")
    series.set_row("zyxqwv planning", tier="unknown")
    def ids():
        return {r["reel_id"].split(":")[0] for r in _call(client, hub, "list_reels").json()["result"]["reels"]}
    pub_settings.save({"series_mode": "allow_list"})
    assert "pub-new" not in ids()
    pub_settings.save({"series_mode": "allow_all"})
    assert "pub-new" in ids()


# ---- the background thread, and another platform ----

def test_one_bad_moment_does_not_end_the_buddys_thread(rt, hub, monkeypatch):
    real, tries = pub_settings.current, []

    def current():
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError("the settings file is being put back")
        return real()
    monkeypatch.setattr(buddy_runtime.publishing, "current", current)
    monkeypatch.setattr(buddy_runtime, "FALLBACK_WAIT_S", 0.01)
    rt.start()
    until = time.monotonic() + 10
    while hub.registered is None and time.monotonic() < until:
        time.sleep(0.01)
    assert hub.registered is not None and not buddy_runtime.stopped()
    rt.close()
    rt.threads[0].join(10)


def test_news_that_does_not_leave_is_shown_on_the_page(rt, hub, monkeypatch):
    rt.outbox.add("media.reel.withdrawn.v1", {"reel_id": "pub-1:short_01", "reason_code": "owner"})

    def shown():
        return [p["text"] for p in api_main._open_problems() if p["kind"] == "waiting_events"]
    assert shown() == []  # it is new
    monkeypatch.setattr(buddy_runtime, "LATE_AFTER", timedelta(seconds=-1))
    assert ["1 message(s)" in text and "keeps trying" in text for text in shown()] == [True]
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    rt.threads.append(dead)
    assert ["restart the Editor" in text for text in shown()] == [True]
    rt.settings = BuddySettings(data_dir=rt.settings.data_dir)  # an Editor of its own, without a hub
    assert buddy_runtime.late_events() == []


def test_another_platform_needs_only_its_four_addresses(hub, tmp_path, monkeypatch):
    for name, value in {"PLATFORM_URL": "http://other:9000/base/", "PLATFORM_ISSUER": "other-platform",
                        "PLATFORM_AUDIENCE": "other-platform-in", "PLATFORM_JWKS_URL": "http://keys:9100/jwks.json",
                        "REGISTRATION_SECRET": "reg-secret"}.items():
        monkeypatch.setenv(name, value)
    other = buddy_runtime.build_runtime(load_settings(), hub_transport=httpx.MockTransport(hub.handler))
    assert other.try_register() is True
    other.outbox.add("media.reel.withdrawn.v1", {"reel_id": "pub-1:short_01", "reason_code": "owner"})
    assert other.pump_once() == 1
    with pytest.raises(BuddyError):  # this stand-in takes no usage; the address is what counts
        other.platform.report_usage({})
    assert other.verifier.verify(hub.token(iss="other-platform"))["sub"] == "buddy:social"
    with pytest.raises(BuddyError):
        other.verifier.verify(hub.token())  # signed with the same key, but in the old platform's name
    assert [str(r.url) for r in hub.requests] == [
        "http://other:9000/base/api/v2/buddies/", "http://other:9000/base/api/v2/platform/token",
        "http://other:9000/base/api/v2/platform/events", "http://other:9000/base/api/v2/platform/usage", "http://keys:9100/jwks.json"]
    signed = json.loads(hub.requests[1].content)["client_assertion"]
    assert jwt.decode(signed, options={"verify_signature": False})["aud"] == "other-platform-in"


def test_without_those_variables_everything_goes_to_the_hub(monkeypatch):
    for name in ("PLATFORM_URL", "PLATFORM_ISSUER", "PLATFORM_AUDIENCE", "PLATFORM_JWKS_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HUB_URL", "http://hub:8000/")
    where = load_settings().platform
    assert where.api("/buddies/") == "http://hub:8000/hub/api/v2/buddies/" and where.jwks_url == "http://hub:8000/hub/.well-known/jwks.json"
    assert (where.issuer, where.audience) == ("flobrain-hub", "flobrain-hub")
