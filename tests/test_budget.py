"""What the AI may cost (costs/budget.py), and telling the hub (buddy/usage.py)."""

import json
from datetime import timedelta
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from buddy import runtime as buddy_runtime
from buddy import usage
from buddy.config import BuddySettings
from buddy.errors import BuddyError
from core.models import JobRecord, JobStatus
from costs import budget, db, record_job
from costs.record import record_call
from publish import longdesc, thumbdesign, translate
from publish import settings as pub_settings
from tests.test_autopilot import T0, World, _meeting

MODEL = "claude-sonnet-5-5"  # $10 per million tokens out


def spend(usd, key="ai:x:1", job_id="other", day=None):
    record_call(key, {"calls": 1, "output_tokens": round(usd * 100_000)}, job_id=job_id, provider="anthropic", model=MODEL)
    if day:
        with db.connect() as con:
            con.execute("UPDATE events SET day=? WHERE key=?", (day, key))


# ------------------------------------------------------------------ the extras


def test_the_extras_stop_in_order_near_the_meetings_limit():
    """The critic first, then the cards, then the long descriptions; each limit works alike."""
    pub_settings.save({"ai_meeting_cap_usd": 1.0})

    def left(usd):
        spend(usd, job_id="m1")
        return [x for x in ("critic", "card", "translation", "description") if budget.allows(x, "m1")]

    assert left(0.69) == ["critic", "card", "translation", "description"]
    assert left(0.71) == ["card", "translation", "description"]
    assert left(0.81) == ["description"]
    assert left(0.91) == []
    assert budget.allows("critic", "m2")  # another meeting has its own limit
    pub_settings.save({"ai_meeting_cap_on": False})
    assert budget.allows("critic", "m1")


@pytest.mark.parametrize("scope", ["daily", "monthly"])
def test_the_day_and_the_month_stop_extras_too(scope):
    pub_settings.save({f"ai_{scope}_cap_usd": 2.0, "ai_near_cap_pct": 50})
    spend(1.1)
    assert not budget.allows("critic", "m1") and budget.allows("description", "m1")


def test_a_running_job_counts_before_the_meter_knows_it():
    pub_settings.save({"ai_meeting_cap_usd": 1.0})
    live = budget.Live("m1", {"calls": 3, "output_tokens": 80_000}, MODEL)
    assert budget.spent(live=live) == {"meeting": 0.8, "daily": 0.8, "monthly": 0.8}
    assert not budget.allows("critic", live=live)
    # its older row in the meter is part of what it has used now, not on top of it
    record_job(JobRecord(job_id="m1", status=JobStatus.DONE, llm_usage={"calls": 1, "output_tokens": 50_000}))
    with db.connect() as con:
        con.execute("UPDATE events SET usd=0.5, model=? WHERE key='ai:m1'", (MODEL,))
    assert budget.spent(live=live)["meeting"] == 0.8


def test_the_texts_at_upload_time_ask_the_budget(monkeypatch):
    asked = []
    monkeypatch.setattr(longdesc, "ask", lambda *a, **k: asked.append("description") or "")
    caller = SimpleNamespace(model=MODEL, generate=lambda *a, **k: asked.append("call") or SimpleNamespace(text="{}"))
    job = JobRecord(job_id="m1", status=JobStatus.DONE)

    def all_three():
        asked.clear()
        longdesc.body_for(job, kind="short", index=1, title="T", team="", text="word " * 40, chapters=[])
        thumbdesign.ask(job, title="T", hook="", team="", excerpt="x", corpus="x", job_id="m1", caller=caller)
        translate.localizations("A title", "A text", ["es"], job_id="m1", caller=caller)
        return list(asked)

    assert all_three() == ["description", "call", "call"]
    spend(0.95, job_id="m1")
    assert all_three() == []


# ------------------------------------------------------------------ at the limit


def test_yesterday_and_last_month_do_not_count():
    pub_settings.save({"ai_daily_cap_usd": 1, "ai_monthly_cap_usd": 5})
    spend(4, day="2020-01-31")
    assert budget.new_work() is None
    spend(1.0, key="ai:x:2")
    why = budget.new_work()
    assert why["scope"] == "daily" and "until midnight" in why["text"] and "AI limit per day" in why["text"]
    spend(5.0, key="ai:x:3")
    assert budget.new_work()["scope"] == "monthly"
    pub_settings.save({"ai_daily_cap_on": False, "ai_monthly_cap_on": False})
    assert budget.new_work() is None and budget.status()["daily"]["state"] == "off"


def test_there_is_no_ceiling_in_code():
    pub_settings.save({"ai_monthly_cap_usd": 5000, "ai_daily_cap_usd": 900, "ai_meeting_cap_usd": 80})
    assert budget.limits() == {"meeting": 80, "daily": 900, "monthly": 5000}
    pub_settings.save({"ai_monthly_cap_usd": 0})
    assert budget.new_work()["scope"] == "monthly"


def test_new_meetings_wait_with_a_reason_and_a_running_one_is_finished(monkeypatch):
    world = World(monkeypatch)
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=5), mid=1)
    world.step()
    first = world.meeting("m1")
    assert first.state == "processing"
    pub_settings.save({"ai_daily_cap_usd": 1})
    spend(1.2)
    world.zoom.meetings["m2"] = _meeting("m2", T0 - timedelta(hours=3), mid=2, topic="Cache Weekly")
    world.finish(first.job_id, "m1")
    world.step(minutes=30)
    world.step(minutes=1)
    assert world.meeting("m1").state == "posted"  # what was running is finished and posted
    m2 = world.meeting("m2")
    assert m2.state == "ready" and m2.attempts == 0 and len(world.submitted) == 1
    assert m2.error.startswith("Waiting: the AI budget is used up") and "AI limit per day" in m2.error
    before = m2.updated_at
    world.step(minutes=1)
    assert world.meeting("m2").updated_at == before  # said once, not every minute
    pub_settings.save({"ai_daily_cap_usd": 5})
    world.step(minutes=1)
    assert world.meeting("m2").state == "processing" and world.meeting("m2").error is None


def test_a_person_is_told_as_well(tmp_path):
    web = TestClient(api_main.app)
    pub_settings.save({"ai_monthly_cap_usd": 1})
    spend(1.5)
    answer = web.post("/jobs/youtube", json={"url": "https://youtu.be/x"})
    assert answer.status_code == 429 and answer.json()["error_code"] == "ai_budget"
    assert "AI limit per month" in answer.json()["detail"] and int(answer.headers["Retry-After"]) >= 60
    assert any(p["kind"] == "ai_budget" for p in web.get("/autopilot").json()["problems"])
    shown = web.get("/costs").json()["budget"]
    assert shown["monthly"]["state"] == "reached" and shown["waiting"] and shown["monthly"]["spent_usd"] == 1.5


def test_a_model_without_a_price_is_named():
    record_call("ai:x:1", {"calls": 1, "output_tokens": 10}, provider="openai", model="some-new-model")
    assert budget.status()["not_counted"] == ["some-new-model"]


def test_raising_a_limit_needs_a_yes_and_lowering_does_not():
    web = TestClient(api_main.app)

    def save(yes=False, **changes):
        return web.post("/publishing/settings" + ("?confirmed=true" if yes else ""), json=changes)

    assert save(ai_monthly_cap_usd=10).status_code == 200
    refused = save(ai_monthly_cap_usd=40, ai_daily_cap_on=False)
    assert refused.status_code == 409 and refused.json()["needs_yes"] == [
        "AI limit per day: no limit any more (it was $4.00)", "AI limit per month: $40.00 instead of $10.00"]
    assert pub_settings.current().ai_monthly_cap_usd == 10  # nothing was saved
    assert save(True, ai_monthly_cap_usd=40, ai_daily_cap_on=False).status_code == 200
    assert budget.limits() == {"meeting": 1.0, "daily": None, "monthly": 40}
    assert save(ai_daily_cap_on=True, critic_mode="off").status_code == 200  # switching one on is no raise


# ------------------------------------------------------------------ the hub


class HubMeter:
    """Counts like the hub: the same usage_id once."""

    def __init__(self):
        self.seen, self.fail_after = {}, None

    def __call__(self, report):
        if self.fail_after == "before":
            raise BuddyError("UNAVAILABLE", "down")
        self.seen[report["usage_id"]] = report
        if self.fail_after == "lost":
            raise BuddyError("TIMEOUT", "no answer")

    @property
    def usd(self):
        return round(sum(r["cost_usd"] for r in self.seen.values()), 6)


def _done(calls, out, job_id="m1"):
    job = JobRecord(job_id=job_id, status=JobStatus.DONE, title="Cache Weekly",
                    llm_usage={"calls": calls, "prompt_tokens": 1000, "output_tokens": out})
    record_job(job)
    with db.connect() as con:
        con.execute("UPDATE events SET model=?, usd=? WHERE key=?", (MODEL, out / 100_000, f"ai:{job_id}"))
    return job


def test_a_repeated_job_reports_its_use_once():
    hub = HubMeter()
    job = _done(4, 50_000)
    assert usage.send_new(hub) == 1 and usage.send_new(hub) == 0
    (first,) = hub.seen.values()
    assert first["item_ref"] == "m1" and first["purpose"] == "editing" and first["model"] == MODEL
    assert (first["cost_usd"], first["output_tokens"], first["input_tokens"]) == (0.5, 50_000, 1000)
    assert "Cache" not in json.dumps(first)  # no title goes along
    record_job(job)  # recorded again, nothing new in it
    assert usage.send_new(hub) == 0
    _done(6, 70_000)  # run again: only what came on top
    assert usage.send_new(hub) == 1 and hub.usd == 0.7


def test_a_lost_answer_is_not_counted_twice():
    hub = HubMeter()
    _done(4, 50_000)
    hub.fail_after = "lost"
    assert usage.send_new(hub) == 0 and len(hub.seen) == 1
    hub.fail_after = None
    _done(6, 70_000)  # it grew meanwhile
    assert usage.send_new(hub) == 1 and hub.usd == 0.5  # the very same report again
    assert usage.send_new(hub) == 1 and hub.usd == 0.7


def test_calls_without_a_price_do_not_stand_in_the_way():
    for n in range(usage.PER_ROUND + 5):
        record_call(f"ai:x:{n}", {"calls": 1, "output_tokens": 10}, provider="openai", model="some-new-model")
    spend(0.5, key="ai:reel:m1:1", job_id="m1")
    hub = HubMeter()
    assert usage.send_new(hub) == 1 and hub.usd == 0.5


def test_every_paid_description_counts():
    class Paid:
        model = MODEL
        out = 0

        @property
        def usage(self):
            return SimpleNamespace(as_dict=lambda: {"calls": self.out // 100_000, "output_tokens": self.out})

        def generate(self, *a):
            self.out += 100_000  # $1
            return SimpleNamespace(text="words")

    ai, job = Paid(), JobRecord(job_id="m1", status=JobStatus.DONE, title="Cache Weekly")
    for index in (1, 2, 2):  # two topic cuts, and one of them once more after a new edit
        longdesc.ask(job, kind="topic", index=index, title="T", team="", text="said", chapters=[], caller=ai)
    with db.connect() as con:
        con.execute("UPDATE events SET model=?", (MODEL,))
        db.reprice_ai_events(con)
        keys = [r["key"] for r in con.execute("SELECT key FROM events ORDER BY id")]
    assert keys == ["ai:description:m1:topic_01", "ai:description:m1:topic_02", "ai:description:m1:topic_02#2"]
    assert budget.spent("m1")["meeting"] == 3.0


def test_an_outage_loses_nothing():
    hub = HubMeter()
    hub.fail_after = "before"
    _done(1, 10_000)
    record_call("ai:critic:m1:topic:1", {"calls": 1, "output_tokens": 1000}, job_id="m1", provider="anthropic", model=MODEL)
    assert usage.send_new(hub) == 0
    hub.fail_after = None
    assert usage.send_new(hub) == 2 and hub.usd == 0.11
    assert sorted(r["purpose"] for r in hub.seen.values()) == ["critic", "editing"]


def test_what_was_spent_before_this_version_is_not_reported_as_new():
    _done(4, 50_000)
    with db.connect() as con:
        con.execute("PRAGMA user_version=1")
        con.execute("DELETE FROM prices WHERE model='claude-opus-5-6'")
        con.execute("DELETE FROM prices WHERE model='claude-haiku-4-5'")  # the owner's choice: stays gone
    db._ready.clear()
    hub = HubMeter()
    assert usage.send_new(hub) == 0
    with db.connect() as con:
        prices = db.load_prices(con)
    assert "claude-opus-5-6" in prices and "claude-haiku-4-5" not in prices


def test_the_report_goes_to_the_hubs_usage_address(tmp_path):
    got = []

    def handler(request):
        if request.url.path.endswith("/platform/token"):
            return httpx.Response(200, json={"access_token": "t", "expires_in": 600})
        got.append((request.url.path, json.loads(request.content)))
        return httpx.Response(201, json={"ok": True})

    runtime = buddy_runtime.build_runtime(BuddySettings(data_dir=tmp_path / "b", registration_secret="s"),
                                          hub_transport=httpx.MockTransport(handler), jwks_fetch=lambda: {"keys": []})
    _done(4, 50_000)
    assert runtime.report_usage() == 1
    ((path, body),) = got
    assert path == "/hub/api/v2/platform/usage"
    assert set(body) == {"usage_id", "model", "input_tokens", "output_tokens", "cost_usd", "purpose", "item_ref"}
