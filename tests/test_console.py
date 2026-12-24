"""The console (buddy/console*.py): what a signed-in person sees and does from the Command Center, by the
rules of the contract. The Editor in these tests is in console_house.py."""

import json
import time
import uuid
from datetime import UTC, datetime

import pytest

import api.main as api_main
from autopilot import never_post
from buddy import console, console_actions, console_reports
from buddy.errors import BuddyError
from buddy.kit.console import Who
from costs.record import record_call
from ledger import audit
from ledger.uploads import get_ledger, short_item
from publish import pullback, series
from publish import settings as publishing
from tests.console_house import (
    NEW,
    NEW_REEL,
    OPEN,
    OWNER,
    PRIVATE,
    REEL,
    TOOLS,
    Desk,
    House,
    fits,
)
from tests.contract_check import CONTRACTS
from tests.never_post_list import FROM_THE_PAGE
from tests.test_buddy import PREFIX, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_reel_fix import Studio

SCOPE = "console:manage"
ROOT = CONTRACTS.parent
OURS = json.loads((CONTRACTS / "console-v1.schema.json").read_text(encoding="utf-8"))["x-buddies"]["video-editing"]
READS = ("overview", "settings", "actions", "inbox", "activity", "numbers")


@pytest.fixture
def house(monkeypatch, request):
    if "rt" in request.fixturenames:  # it lets every team through; the house decides about that itself
        request.getfixturevalue("rt")
    return House(monkeypatch)


@pytest.fixture
def desk(house):
    return house.desk


def _refused(code: str, words: str = ""):
    return pytest.raises(BuddyError, match=words or None, check=lambda e: e.code == code)


def _ask(client, hub, tool, given=None, *, request_id=None, person=OWNER, **claims):  # noqa: F811
    name = f"console_{tool}"
    claims = {"sub": person, "actor_type": "user", "purpose": "console", "scopes": [f"tool:{name}", SCOPE]} | claims
    return client.post(f"{PREFIX}/tools/{name}", json={"input": given or {}},
                       headers=hub.auth(tool=name, **claims) | {"X-Request-Id": request_id or uuid.uuid4().hex})


def _everything(desk) -> dict:
    """Every page of every reading tool."""
    out = {t: desk.see(t) for t in READS}
    out["more settings"] = []
    cursor = out["settings"]["next_cursor"]
    while cursor:
        page = desk.see("settings", cursor=cursor)
        out["more settings"] += page["settings"]
        cursor = page["next_cursor"]
    out["reports"] = [desk.see("numbers", report=r["id"], days=365) for r in out["numbers"]["reports"]]
    return out


# ------------------------------------------------------------------ the contract


@pytest.mark.parametrize("tool", [name.removeprefix("console_") for name in TOOLS])
def test_the_console_examples_validate(house, client, hub, tool):  # noqa: F811
    """What the Command Center may send is never refused for its form, and every answer fits."""
    path = CONTRACTS / "interfaces" / "examples" / "console" / f"console_{tool}.json"
    examples = json.loads(path.read_text(encoding="utf-8"))
    assert examples
    for name, example in examples.items():
        fits(f"console_{tool}", "input", example["input"])
        fits(f"console_{tool}", "output", example["output"])
        r = _ask(client, hub, tool, example["input"])
        assert r.status_code == 200 or r.json()["error_code"] in ("NOT_FOUND", "ACCESS_DENIED", "CONFLICT"), (name, r.text)
        if r.status_code == 200:
            fits(f"console_{tool}", "output", r.json()["result"])


def test_every_answer_fits_the_contract(house, desk):
    record_call("ai:chat:1", {"calls": 1, "output_tokens": 50_000}, provider="anthropic", model="claude-sonnet-5-5")
    out = _everything(desk)  # Desk.see checks each of them
    assert out["settings"]["total"] == len(publishing.views())
    assert [r["id"] for r in out["numbers"]["reports"]] == [*OURS["reports"], "tests"]
    cost = next(r for r in out["reports"] if r["title"] == "What the AI cost")
    assert ["The chat", 0.5] in next(c for c in cost["cards"] if c["type"] == "table")["rows"]
    assert out["overview"]["cost"] == {"month_usd": 0.5, "day_usd": 0.5, "limit_usd": 25.0, "day_limit_usd": 4.0}


def test_every_action_and_inbox_kind_of_the_contract_is_here(house, desk, monkeypatch):
    actions = {a["id"]: a["risk"] for a in desk.see("actions")["actions"]}
    assert OURS["actions"].items() <= actions.items()
    assert console.console().problems() == []
    with house.world.engine.store.editing() as state:
        state.meetings["broken"] = house.meeting("broken", OPEN, "needs_attention", error="The AI did not answer.")
    monkeypatch.setattr(pullback, "open_problems", lambda: [{"video_id": "vid9", "title": PRIVATE, "since": "2026-12-01"}])
    found = desk.see("inbox")
    assert {i["kind"] for i in found["items"]} == set(OURS["inbox_kinds"])
    assert "Zebra" not in json.dumps(found) and desk.see("overview")["warnings"][0]["severity"] == "urgent"


def test_an_owner_choice_says_whether_it_was_made(desk):
    rows = {s["key"]: s for page in [_everything(desk)] for s in page["settings"]["settings"] + page["more settings"]}
    waiting = {k for k, s in rows.items() if s.get("owner_choice") and not s["chosen"]}
    assert "review_hours" in waiting and not rows["brand_line"].get("owner_choice")
    # the same value once more is a choice as well, and asks nothing
    saved = desk.see("set_setting", key="review_hours", value=rows["review_hours"]["value"], expected_old=rows["review_hours"]["value"],
                     preview=False)
    assert saved["saved"] and saved["risk"] == 1
    [row] = desk.see("settings", keys=["review_hours"])["settings"]
    assert row["chosen"] and audit.entries()[-1]["by"] == "owner"


# ------------------------------------------------------------------ who may


def test_only_a_signed_in_person_through_the_console(house, client, hub):  # noqa: F811
    assert _ask(client, hub, "overview").status_code == 200
    for wrong in ({"actor_type": "buddy", "person": "buddy:growth"}, {"purpose": "interface"}, {"scopes": ["tool:console_overview"]},
                  {"scopes": [SCOPE]}, {"person": "system:hub", "actor_type": "system"}):
        r = _ask(client, hub, "overview", **wrong)
        assert r.status_code == 403 and r.json()["error_code"] == "ACCESS_DENIED", wrong
    # a token for one tool opens no other
    r = client.post(f"{PREFIX}/tools/console_run", json={"input": {"action": "pause", "input": {}, "preview": False}},
                    headers=hub.auth(tool="console_overview", sub=OWNER, actor_type="user", purpose="console",
                                     scopes=["tool:console_overview", "tool:console_run", SCOPE]))
    assert r.status_code == 403 and not house.state.paused


def test_a_private_meeting_is_only_counted(house, desk, client, hub):  # noqa: F811
    """The planted title is in no answer of any tool, whatever is asked for."""
    record_call("ai:secret", {"calls": 1, "output_tokens": 10}, job_id="x", meeting=PRIVATE)
    audit.write(audit.Who("ann", "page"), "skip", key="secret", old="ready", new="skipped", text=PRIVATE, private=True)
    audit.write(audit.Who("ann", "page"), "never_post", text=f'Added "{PRIVATE}"', private=True)
    audit.write(audit.Who("ann", "page"), "note", key="meeting:secret", text=PRIVATE, new=PRIVATE, private=True)
    said = json.dumps(_everything(desk))
    for answer in (_ask(client, hub, "inbox"), _ask(client, hub, "activity"), _ask(client, hub, "settings", {"q": "zebra"})):
        said += answer.text
    assert "zebra" not in said.lower() and "secret" not in {i.split(":")[-1] for i in _ids(desk)}
    assert desk.see("overview")["private_count"] == 1
    for action in ("retry_meeting", "post_after_all", "skip_meeting", "edit_again"):
        with _refused("NOT_FOUND") as why:
            desk.ask(action, meeting="secret")
        assert "Zebra" not in str(why.value)
    # a team nobody decided about is named in the one question about it, and nowhere else
    rest = json.dumps({k: v for k, v in _everything(desk).items() if k != "inbox"})
    assert NEW not in rest and "Solar" not in rest
    found = desk.see("numbers", report="quality")
    assert ["a meeting of a new team", "Reel"] in [r[:2] for c in found["cards"] if c["type"] == "table" for r in c["rows"]]
    asked = [i for i in desk.see("inbox")["items"] if "Solar" in json.dumps(i)]
    assert [i["private_title"] for i in asked] == [True]


def _ids(desk) -> list[str]:
    return [i["id"] for i in desk.see("inbox")["items"]]


def test_the_private_words_never_leave_the_page(house, desk):
    publishing.save({"private_words": "Acme Rockets"})
    assert "Acme" not in json.dumps(_everything(desk))
    [row] = desk.see("settings", keys=["private_words"])["settings"]
    assert row["value"] is None and row["risk"] == 3
    told = desk.see("set_setting", key="private_words", value="Other Words", expected_old=None, preview=True)
    assert told["risk"] == 3 and told["state_token"] is None
    with _refused("ACCESS_DENIED", "own page"):
        desk.see("set_setting", key="private_words", value="Other Words", expected_old=None, preview=False)
    assert publishing.current().private_words == "Acme Rockets"


# ------------------------------------------------------------------ two steps


def test_pause_works_at_once_and_resume_needs_a_yes_and_says_how_many_start(house, desk):
    done = desk.see("run", action="pause", input={"reason": "audit week"}, preview=False)
    assert done["done"] and done["risk"] == 1 and house.state.paused
    over = desk.see("overview")
    assert over["state"] == "paused" and (over["paused"]["by"], over["paused"]["reason"]) == ("owner", "audit week")
    with _refused("ACCESS_DENIED", "needs a yes"):
        desk.see("run", action="resume", input={}, preview=False)
    told = desk.ask("resume")
    assert told["risk"] == 2 and "1 meeting starts" in told["effect_text"] and house.state.paused
    assert desk.yes("resume")["done"] and not house.state.paused
    assert desk.ask("resume")["risk"] == 1  # nothing would change


def test_a_yes_is_for_one_person_one_time_and_one_state(house, desk):
    desk.see("run", action="pause", input={}, preview=False)
    told = desk.ask("resume")
    yes = {"state_token": told["state_token"], "confirmed_by": OWNER, "confirmed_at": datetime.now(UTC).isoformat()}
    with pytest.raises(BuddyError):  # somebody else's
        Desk("user:mallory").see("run", action="resume", input={}, preview=False, confirmation=yes)
    with house.world.engine.store.editing() as state:
        state.meetings["later"] = house.meeting("later", OPEN, "ready")
    with _refused("CONFLICT"):  # one more meeting would start than the person was told
        desk.see("run", action="resume", input={}, preview=False, confirmation=yes)
    assert house.state.paused
    told = desk.ask("resume")
    yes["state_token"] = told["state_token"]
    assert desk.see("run", action="resume", input={}, preview=False, confirmation=yes)["done"]
    desk.see("run", action="pause", input={}, preview=False)
    with pytest.raises(BuddyError):  # used
        desk.see("run", action="resume", input={}, preview=False, confirmation=yes)
    assert house.state.paused


def test_the_same_request_twice_is_done_once(house, client, hub):  # noqa: F811
    given = {"action": "skip_meeting", "input": {"meeting": "ready"}, "preview": False}
    first, again = (_ask(client, hub, "run", given, request_id="r-1").json()["result"] for _ in range(2))
    assert first == again and first["done"] and house.state.meetings["ready"].state == "skipped"
    assert sum(e["kind"] == "skip" for e in audit.entries()) == 1
    r = _ask(client, hub, "run", {**given, "input": {"meeting": "held"}}, request_id="r-1")
    assert r.json()["error_code"] == "CONFLICT" and house.state.meetings["held"].state == "needs_attention"


def test_the_never_post_list_is_loosened_only_on_the_page(house, desk):
    before = never_post.entries()
    told = desk.ask("remove_never_word", word="operations")
    assert told["risk"] == 3 and "/app" in told["effect_text"] and told["state_token"] is None
    with _refused("ACCESS_DENIED", "own page"):
        desk.see("run", action="remove_never_word", input={"word": "operations"}, preview=False)
    assert never_post.entries() == before
    # making it longer runs at once
    done = desk.see("run", action="add_never_word", input={"word": "Budget Review"}, preview=False)
    assert done["done"] and "Budget Review" in never_post.entries()
    assert "Budget" not in json.dumps(desk.see("activity"))


def test_a_word_that_takes_something_down_needs_a_yes(house, desk):
    before = never_post.entries()
    waits = desk.ask("add_never_word", word="Kites")
    assert waits["risk"] == 2 and "2 meetings on the list are skipped" in waits["effect_text"]
    get_ledger().record_existing(short_item(api_main.job_store.get("fix-1"), 1), title="Why the page is quick",
                                 url="https://youtube.com/shorts/abcdefghijk")
    told = desk.ask("add_never_word", word="robots")
    assert told["risk"] == 2 and "1 video on YouTube is made private" in told["effect_text"]
    with _refused("ACCESS_DENIED"):
        desk.see("run", action="add_never_word", input={"word": "robots"}, preview=False)
    assert never_post.entries() == before
    assert desk.yes("add_never_word", word="robots")["done"] and "robots" in never_post.entries()


def test_a_warning_says_where_to_look(house, desk, monkeypatch):
    texts = {"unreadable_meetings": "Two could not be read.", "refused_events": "The hub refused some.", "ai_budget": "The budget is used up.",
             "no_zoom_accounts": "It knows no accounts.", "something_new": "Something else."}
    monkeypatch.setattr(api_main, "_open_problems", lambda: [{"kind": k, "text": t} for k, t in texts.items()])
    said = {w["text"]: w["fix_text"] for w in desk.see("overview")["warnings"]}
    for kind, words in (("unreadable_meetings", '"The server"'), ("refused_events", '"The server"'), ("ai_budget", '"What the AI may cost"'),
                        ("no_zoom_accounts", '"From Zoom"'), ("something_new", "page")):
        assert words in said[texts[kind]] and "On YouTube" not in said[texts[kind]], kind


def test_a_limit_of_nothing_is_not_no_limit(desk):
    publishing.save({"ai_monthly_cap_usd": 0, "ai_monthly_cap_on": True, "ai_daily_cap_on": False})
    cost = desk.see("numbers", report="ai_cost")
    assert next(c for c in cost["cards"] if c.get("label") == "Limit per month")["value"] == 0
    limits = console_reports.spending(7)["limits"]
    assert (limits["this month"]["limit"], limits["today"]["limit"]) == (0, "no limit")


# ------------------------------------------------------------------ settings


def test_a_setting_is_saved_logged_and_taken_back(house, desk):
    done = desk.set("hashtags_max", 3, yes=True)
    assert done["saved"] and publishing.current().hashtags_max == 3 and done["undo_until"]
    entry = audit.entries()[-1]
    assert (entry["by"], entry["where"], entry["key"]) == ("owner", "hub", "hashtags_max")
    line = desk.see("activity", kind="change")["entries"][0]
    assert "hashtags" in line["text"].lower() and line["by"] == "person" and line["by_name"] == "owner"
    assert desk.undo(line)["done"] and publishing.current().hashtags_max == 10


def test_a_value_that_does_not_fit_or_is_old_is_refused(desk):
    with _refused("INVALID_INPUT", "Most hashtags per video"):
        desk.set("hashtags_max", 5000)
    with _refused("CONFLICT", "is now"):
        desk.see("set_setting", key="hashtags_max", value=3, expected_old=7, preview=True)
    with _refused("INVALID_INPUT"):
        desk.set("hashtags_max", None)


@pytest.mark.parametrize(("key", "quieter", "louder"), [
    ("ai_daily_cap_usd", 1.0, 50.0), ("chat_monthly_cap_on", None, False), ("series_mode", None, "allow_all"),
    ("outside_tests", None, True)])
def test_what_costs_more_or_makes_more_public_needs_a_yes(house, desk, key, quieter, louder):
    if quieter is not None:
        assert desk.set(key, quieter)["risk"] == 1
    told = desk.set(key, louder)
    assert told["risk"] == 2 and told["effect_text"] and told["state_token"]
    if key == "series_mode":
        assert "2 of them wait now" in told["effect_text"]
    now = getattr(publishing.current(), key)
    with _refused("ACCESS_DENIED"):
        desk.see("set_setting", key=key, value=louder, expected_old=now, preview=False)
    assert getattr(publishing.current(), key) == now
    assert desk.set(key, louder, yes=True)["saved"] and getattr(publishing.current(), key) == louder


# ------------------------------------------------------------------ meetings and teams


def test_allowing_a_team_names_the_surprise(house, desk):
    publishing.save({"full_per_day": 1})
    told = desk.ask("team_public", team="solar kites")
    assert told["risk"] == 2 and "2 waiting meetings go public over the next 2 days" in told["effect_text"]
    assert "Solar" not in told["effect_text"]  # nobody decided about it yet: only the inbox names it
    assert series.lookup_key("solar kites").tier is None
    done = desk.yes("team_public", team="solar kites")
    assert done["done"] and series.lookup_key("solar kites").tier == "public"
    assert not any(m.series_hold for m in house.state.meetings.values())
    assert "team_undecided" not in {i["kind"] for i in desk.see("inbox")["items"]}


@pytest.mark.parametrize(("meetings", "per_day", "scheduled", "words"), [
    (1, 8, True, "It goes public in the next free slot"), (2, 8, True, "They go public within the next day"),
    (3, 2, True, "They go public over the next 2 days"), (3, 2, False, "They go public as soon as they are uploaded.")])
def test_when_they_go_public(meetings, per_day, scheduled, words):
    publishing.save({"full_per_day": per_day, "scheduled": scheduled, "review_hours": 0})
    assert console_actions._when(meetings).startswith(words)


def test_a_team_set_to_never_is_not_changed_here_any_more(house, desk):
    done = desk.see("run", action="team_never", input={"team": "solar kites"}, preview=False)
    assert done["done"] and series.lookup_key("solar kites").tier == "never"
    assert house.state.meetings["new1"].state == "skipped"
    for action in ("team_public", "team_archive"):
        with _refused("NOT_FOUND", "own page"):
            desk.ask(action, team="solar kites")
    assert "Solar" not in json.dumps(_everything(desk))


def test_a_team_that_was_public_comes_back_from_never_only_on_the_page(house, desk):
    told = desk.ask("team_never", team="garden robots")
    assert told["risk"] == 1 and "only on the Editor's own page" in told["effect_text"]
    done = desk.see("run", action="team_never", input={"team": "garden robots"}, preview=False)
    assert done["done"] and done["undo"] is None
    line = next(e for e in desk.see("activity", kind="change")["entries"] if e["text"].startswith("A team was decided"))
    assert line["undo"] is None
    entry = audit.entries()[-1]
    told = desk.ask("undo_change", id=entry["id"])
    assert told["risk"] == 3 and "/app" in told["effect_text"] and told["state_token"] is None
    with _refused("ACCESS_DENIED", "own page"):
        desk.see("run", action="undo_change", input={"id": entry["id"]}, preview=False)
    assert series.lookup_key("garden robots").tier == "never"


@pytest.mark.parametrize("mode", ["allow_list", "allow_all"])
def test_never_for_a_new_team_is_taken_back_here_unless_it_would_then_post(house, desk, mode):
    publishing.save({"series_mode": mode})
    done = desk.see("run", action="team_never", input={"team": "solar kites"}, preview=False)
    if mode == "allow_all":
        assert done["undo"] is None and desk.ask("undo_change", id=audit.entries()[-1]["id"])["risk"] == 3
        return
    assert desk.ask("undo_change", **done["undo"]["input"])["risk"] == 1
    assert desk.undo(done)["done"] and series.lookup_key("solar kites").tier is None


def test_a_held_meeting_is_posted_after_all_only_with_a_yes(house, desk):
    [item] = [i for i in desk.see("inbox", kind="meeting_held")["items"]]
    assert item["title"].startswith(OPEN) and "a check found a fault" in item["why"] and "Meeting:" not in item["why"]
    good = next(c for c in item["choices"] if c["style"] == "good")
    assert desk.ask(good["action"], **good["input"])["risk"] == 2
    assert desk.yes(good["action"], **good["input"])["done"]
    assert house.state.meetings["held"].state != "needs_attention"


def test_every_button_of_the_inbox_is_an_action_that_runs(house, desk):
    with house.world.engine.store.editing() as state:
        state.meetings["noname"] = house.meeting("noname", "", "ready", series_hold=True)
        state.meetings["broken"] = house.meeting("broken", OPEN, "needs_attention", error="The AI did not answer.", job_id="fix-1")
    items = desk.see("inbox")["items"]
    assert len(items) == 4
    for item in items:
        for choice in item["choices"]:
            assert desk.ask(choice["action"], **choice["input"])["effect_text"], choice
    video = next(i for i in items if i["id"] == "meeting_failed:broken")["preview"]
    assert video["type"] == "video" and video["video_url"].endswith(f"/preview/reel/{REEL}")


def test_skipping_and_notes_can_be_taken_back(house, desk):
    done = desk.see("run", action="skip_meeting", input={"meeting": "ready"}, preview=False)
    assert house.state.meetings["ready"].state == "skipped"
    told = desk.ask(done["undo"]["action"], **done["undo"]["input"])
    assert told["risk"] == 2  # it would be edited and posted again
    assert desk.undo(done)["done"] and house.state.meetings["ready"].state == "ready"
    note = desk.see("run", action="add_note", input={"scope": "team", "team": "Garden Robots", "text": "Look for the arm"}, preview=False)
    assert series.lookup_key("garden robots").notes == "Look for the arm"
    assert desk.undo(note)["done"] and series.lookup_key("garden robots").notes == ""


# ------------------------------------------------------------------ one reel again


def test_a_hook_nobody_said_is_refused(desk):
    with _refused("INVALID_INPUT", "Nobody says") as why:
        desk.ask("fix_reel", reel_id=REEL, hook="Quantum doubles our sales")
    assert "Change one reel" not in str(why.value)
    with _refused("NOT_FOUND"):
        desk.ask("fix_reel", reel_id="none:short_01", hook="The cache")


def test_a_reel_of_a_new_team_is_not_changed_here_and_not_quoted(house, desk):
    """What is said in it goes to nobody until somebody decided about the team."""
    for wish in ({"start_sentence": 1}, {"hook": "The cache"}, {"hook": "Quantum doubles our sales"}, {"end_sentence": 99}):
        with _refused("ACCESS_DENIED", "Nobody has decided about this team yet") as why:
            desk.ask("fix_reel", reel_id=NEW_REEL, **wish)
        assert '"' not in str(why.value)
    on_the_page = console.console().call("console_run", {"action": "fix_reel", "input": {"reel_id": NEW_REEL, "start_sentence": 1}, "preview": True},
                                         Who("", "page", "p-1"))
    assert on_the_page["risk"] == 2 and "it starts with" in on_the_page["effect_text"]


def _wait(fix_id):
    until = time.monotonic() + 20
    while (found := api_main.reel_fix_state(fix_id))["state"] not in ("succeeded", "failed") or api_main.job_queue.running_job_id:
        assert time.monotonic() < until, found
        time.sleep(0.02)
    return found


def test_one_reel_is_made_again_after_a_yes(house, desk, client, hub, monkeypatch):  # noqa: F811
    studio = Studio(monkeypatch)
    given = {"action": "fix_reel", "input": {"reel_id": REEL, "hook": "The page feels quick"}}
    told = _ask(client, hub, "run", {**given, "preview": True}).json()["result"]
    assert told["risk"] == 2 and 'the first frame says "The page feels quick"' in told["effect_text"] and not studio.asked
    r = _ask(client, hub, "run", {**given, "preview": False, "confirmation": {
        "state_token": told["state_token"], "confirmed_by": OWNER, "confirmed_at": datetime.now(UTC).isoformat()}}).json()
    assert r["status"] == "job" and r["result"]["job_id"] == r["job"]["id"] and not r["result"]["done"]
    assert _wait(r["job"]["id"])["state"] == "succeeded"
    assert client.get(f"/reels/fix/{r['job']['id']}").json() == {
        "reel_id": REEL, "state": "succeeded", "text": "A reel was made again and took the place of the old one."}
    assert client.get("/reels/fix/none").status_code == 404
    assert house.reel_file().read_bytes() == b"new 1"
    job = client.get(f"{PREFIX}/jobs/{r['job']['id']}", headers=hub.auth(tool="jobs", scopes=[]))
    assert job.status_code == 200 and job.json()["result"]["state"] == "succeeded"
    assert client.get(f"{PREFIX}/jobs/{r['job']['id']}", headers=hub.auth(tool="chat")).status_code == 403
    assert any(e["kind"] == "work" and "made again" in e["text"] for e in desk.see("activity")["entries"])


def test_a_failing_re_render_keeps_the_old_file(house, desk, monkeypatch):
    studio, old = Studio(monkeypatch), house.reel_file().read_bytes()
    studio.fault = "2 seconds are black"
    done = desk.yes("fix_reel", reel_id=REEL, hook="The page feels quick")
    assert _wait(done["job_id"])["state"] == "failed"
    assert studio.asked and house.reel_file().read_bytes() == old
    line = next(e for e in desk.see("activity")["entries"] if e["kind"] == "failed" and "made again" in e["text"])
    assert "2 seconds are black" in line["text"]


def test_a_short_on_youtube_stays_and_the_question_says_so(house, desk):
    item = short_item(api_main.job_store.get("fix-1"), 1)
    get_ledger().record_existing(item, title="Why the page is quick", url="https://youtube.com/shorts/abcdefghijk")
    assert "on YouTube already stays as it is" in desk.ask("fix_reel", reel_id=REEL, hook="The page feels quick")["effect_text"]


def test_what_change_this_reel_starts_from(house, client):  # noqa: F811
    now = client.get(f"/reels/{REEL}/text").json()
    assert (now["hook"], now["look"], now["drawings"]) == ("The cache", "reel", 1)
    assert [s["n"] for s in now["sentences"] if s["in_reel"]] == [2, 4, 5]
    assert [look["value"] for look in now["looks"]] == ["reel", "new", "classic"] and all(look["label"] for look in now["looks"])
    assert client.get("/reels/none/text").status_code == 404


def test_the_preview_of_a_reel_is_sent_in_parts_and_never_a_private_one(house, client):  # noqa: F811
    whole = house.reel_file().read_bytes()
    r = client.get(f"/preview/reel/{REEL}", headers={"Range": "bytes=2-4"})
    assert r.status_code == 206 and r.content == whole[2:5] and r.headers["content-type"] == "video/mp4"
    assert r.headers["content-range"] == f"bytes 2-4/{len(whole)}"
    assert client.get("/preview/reel/none").status_code == 404
    series.set_row("garden robots", tier="never")
    assert client.get(f"/preview/reel/{REEL}").status_code == 404


# ------------------------------------------------------------------ our own page


def test_the_page_uses_the_same_console_with_the_same_rules(house, client):  # noqa: F811
    over = client.get("/overview").json()
    assert over["state"] in ("running", "problem") and over["inbox_count"] == 2 and over["next_out"] is None
    assert PRIVATE not in json.dumps(over)
    pause = {"action": "pause", "input": {}, "preview": False}
    assert client.post("/console/run", json=pause).status_code == 403 and not house.state.paused  # another program
    client.headers.update(FROM_THE_PAGE)
    assert client.post("/console/run", json=pause).json()["done"]
    r = client.post("/console/run", json={"action": "resume", "input": {}, "preview": False})
    assert r.status_code == 403 and r.json()["detail"] == "This needs a yes first."
    assert audit.entries()[-1]["where"] == "page" and client.post("/console/nothing", json={}).status_code >= 400


def test_the_page_calls_only_routes_that_exist():
    """The strip, the chat and "Change this reel" are on the page, and what they ask for is there."""
    page = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
    for id in ("strip", "stripNeeds", "chatSheet", "chatForm", "choicesSection"):
        assert f'id="{id}"' in page, id
    paths = {getattr(route, "path", "") for route in api_main.app.routes}
    for asked, path in (("/overview", "/overview"), ("/console/${tool}", "/console/{tool}"), ("/chat", "/chat"), ("/chat/click", "/chat/click"),
                        ("/reels/fix/$", "/reels/fix/{fix_id}"), ("/text`", "/reels/{reel_id}/text")):
        assert asked in page and path in paths, path
