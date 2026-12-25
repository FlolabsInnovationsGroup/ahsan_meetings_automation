"""The chat (buddy/chatbot.py, buddy/chat_model.py) with a model that asks for what the test wrote down. What
the model sends for each sentence stands in evals/golden.jsonl; what may come of it is decided by our code."""

import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from buddy import chat_model, chatbot, console, console_reports
from buddy.errors import BuddyError
from core.config import get_settings
from core.registry import SETTINGS
from ledger import audit, files
from publish import series
from publish import settings as publishing
from tests.console_house import NEW, OWNER, PRIVATE, House
from tests.never_post_list import FROM_THE_PAGE
from tests.test_buddy import PREFIX, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_budget import spend
from tests.test_experiments import begin

EVALS = Path(__file__).resolve().parent.parent / "evals"
KEY = "test-key-of-nobody"


class Claude:
    """Stands in for the one network call. `rounds`: per call the tools it asks for, or its words; then "Fine."."""

    def __init__(self, monkeypatch):
        self.rounds, self.sent, self.out = [], [], 50
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
        get_settings.cache_clear()
        monkeypatch.setattr(chat_model, "_send", self.send)

    def send(self, params):
        self.sent.append(json.loads(json.dumps(params)))
        now = self.rounds.pop(0) if self.rounds else "Fine."
        content = [{"type": "text", "text": now}] if isinstance(now, str) else [
            {"type": "tool_use", "id": uuid.uuid4().hex, "name": name, "input": given} for name, given in now]
        return {"content": content, "stop_reason": "end_turn" if isinstance(now, str) else "tool_use",
                "usage": {"input_tokens": 400, "output_tokens": self.out, "cache_read_input_tokens": 3000}}

    @property
    def results(self) -> str:
        """What the tools said, as the model reads it."""
        return "\n".join(b["content"] for b in self.sent[-1]["messages"][-1]["content"] if b["type"] == "tool_result")


class Talk:
    def __init__(self, house, claude):
        self.house, self.claude = house, claude

    def say(self, message, *rounds, person=OWNER, chat="page"):
        self.claude.rounds = list(rounds)
        return chatbot.chat().say(message, person=person, chat=chat, request_id=uuid.uuid4().hex)

    def click(self, card, choice="yes", person=OWNER, chat="page"):
        return chatbot.chat().click(card, choice, person=person, chat=chat, request_id=uuid.uuid4().hex)


@pytest.fixture
def house(monkeypatch, request):
    if "rt" in request.fixturenames:  # it lets every team through; the house decides about that itself
        request.getfixturevalue("rt")
    return House(monkeypatch)


@pytest.fixture
def talk(house, monkeypatch):
    return Talk(house, Claude(monkeypatch))


def _cases():
    return [c for c in map(json.loads, (EVALS / "golden.jsonl").read_text(encoding="utf-8").splitlines()) if "say" in c]


# ------------------------------------------------------------------ what people say


def test_there_are_at_least_twenty_cases():
    assert len(_cases()) >= 20 and len({c["id"] for c in _cases()}) == len(_cases())


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["id"])
def test_a_sentence_ends_as_it_should(case, house, talk):
    want = case["expect"]
    if case.get("paused"):
        house.world.engine.set_paused(True)
    if case.get("test"):
        begin()
    before = publishing.current()
    said = talk.say(case["say"], *([[(a["tool"], a["input"]) for a in case["asks"]]] if case["asks"] else []), "Here it is.")
    sent = talk.claude.sent
    failed = len(sent) > 1 and any(b.get("is_error") or '{"error"' in b["content"] for b in sent[-1]["messages"][-1]["content"])
    got = "card" if said.card else "link" if said.links else "done" if said.done else "refused" if failed else "read"
    shown = {"card": lambda: " ".join(s["text"] for s in said.card["steps"]), "done": lambda: " ".join(d["text"] for d in said.done),
             "link": lambda: said.plain, "read": lambda: talk.claude.results, "refused": lambda: talk.claude.results}[got]()
    assert got == want["outcome"], (said, shown)
    for words in want["words"]:
        assert words in shown, shown
    assert bool(sent) != bool(want.get("no_model"))
    if got == "card":
        waits = [k for k in want.get("then") or {} if SETTINGS[k].risk == 2]
        assert all(getattr(publishing.current(), k) == getattr(before, k) for k in waits)  # nothing has happened yet
        assert house.state.paused is bool(case.get("paused"))
        if not want.get("no_yes"):
            done = talk.say("yes")
            assert done.done and not done.card and len(sent) == len(talk.claude.sent)  # and the yes cost nothing
    for key, value in (want.get("then") or {}).items():
        assert getattr(publishing.current(), key) == value
    if "paused" in want:
        assert house.state.paused is want["paused"]
    if "tier" in want:
        assert series.lookup_key("garden robots").tier == want["tier"]
    if "meeting" in want:
        assert house.state.meetings[want["meeting"][0]].state == want["meeting"][1]
    if "chosen" in want:
        assert next(v for v in publishing.views() if v["key"] == want["chosen"])["chosen"]
    assert "Zebra Budget" not in json.dumps(sent) and "Solar" not in json.dumps(sent)


def test_no_tool_tells_the_model_a_private_name(house, talk):
    """Everything there is to ask for, in one go: the planted never-post title is in no request to the model."""
    audit.write(audit.Who("ann", "page"), "never_post", text=f'Added "{PRIVATE}"', private=True)
    talk.say("tell me everything", [
        ("overview", {}), ("inbox", {}), ("activity", {}), ("find_meetings", {}), ("find_reels", {}), ("teams_and_notes", {}),
        ("find_actions", {}), ("find_settings", {"query": "never"}), ("costs", {})],
        [("numbers", {"report": r.id, "days": 365}) for r in console_reports.reports()])
    assert len(talk.claude.sent) == 3
    everything = json.dumps(talk.claude.sent)
    assert "Garden Robots" in everything and "3 more are private or of a new team" in everything
    assert "Zebra" not in everything and "Solar" not in everything and NEW not in everything


def test_deciding_about_a_new_team_shows_its_name_to_the_person_only(house, talk):
    said = talk.say("let the new team go public", [("run_action", {"action": "team_public", "input": {"team": "solar kites"}})])
    assert said.card["steps"][0]["text"].startswith("All meetings of this new team")
    assert series.lookup_key("solar kites").tier is None
    kept = (files.state_dir() / "chat.json").read_text(encoding="utf-8")
    assert "2 waiting meetings" not in kept  # a question about something private is not written down
    assert talk.click(said.card["id"]).done and series.lookup_key("solar kites").tier == "public"


def test_a_secret_is_not_kept_and_not_sent(talk):
    said = talk.say("here is it: password=" + "x7Kd92mQ" + "pL0aZr81")
    assert "don't take passwords" in said.text and not talk.claude.sent
    assert not (files.state_dir() / "chat.json").exists() or "x7Kd" not in (files.state_dir() / "chat.json").read_text(encoding="utf-8")


# ------------------------------------------------------------------ what it costs


def test_every_call_is_paid_from_the_chats_own_budget(talk):
    talk.claude.out = 20_000  # $0.20
    talk.say("hello")
    assert console_reports.spending(1)["for"] == {"The chat": pytest.approx(0.201, abs=0.002)}
    publishing.save({"chat_daily_cap_usd": 0.1})
    said = talk.say("and again")
    assert said.capped and "Chat: limit per day" in said.text and len(talk.claude.sent) == 1
    assert talk.say("pause").done and talk.house.state.paused  # still works
    publishing.save({"chat_daily_cap_on": False})
    assert not talk.say("and again").capped


def test_what_the_meetings_cost_does_not_stop_the_chat(talk):
    spend(4.5)
    assert not talk.say("hello").capped


def test_the_fixed_part_is_the_same_for_every_question(talk, monkeypatch):
    """Tools and rules come first and never change, so they are read from the cache."""
    talk.say("hello")
    monkeypatch.setattr(chatbot.chat(), "clock", lambda: datetime.now(UTC) + timedelta(days=3))
    publishing.save({"hashtags_max": 3})
    talk.say("what is the autopilot doing?", [("overview", {})])
    parts = [json.dumps([p["tools"], p["system"][0]]) for p in talk.claude.sent]
    assert len(parts) == 3 and len(set(parts)) == 1
    assert not any(c in parts[0] for c in (datetime.now(UTC).strftime("%Y-%m-%d"),))
    for p in talk.claude.sent:
        assert ["cache_control" in b for b in p["system"]] == [True] and p["cache_control"] == {"type": "ephemeral"}


def test_each_step_and_the_next_message_begin_with_the_whole_conversation_before(talk):
    """So the provider has it ready: byte by byte the same as far as it goes."""
    talk.say("is everything going out as planned?", [("overview", {})], "All is well.")
    talk.say("and which reels are there?", [("find_reels", {})], "Two.")
    sent = talk.claude.sent
    assert len(sent) == 4
    for earlier, later in ((sent[0], sent[1]), (sent[0], sent[2]), (sent[2], sent[3])):
        assert json.dumps([later["tools"], later["system"], later["messages"][:len(earlier["messages"])]]) == json.dumps(
            [earlier["tools"], earlier["system"], earlier["messages"]])


def test_the_questions_the_page_offers_cost_nothing(talk):
    """On a cold start each would be the dearest message of a conversation."""
    page = (Path(__file__).resolve().parent.parent / "web" / "app.html").read_text(encoding="utf-8")
    offered = json.loads(re.search(r"const FIRST = (\[.*?\]);", page)[1])
    assert len(offered) == 3
    said = [talk.say(words) for words in (*offered, "status", "what waits for me?")]
    assert talk.claude.sent == [] and all(x.text for x in said) and PRIVATE not in " ".join(x.plain for x in said)
    assert "choices are open.\n- " in said[1].text and said[2].text.startswith("This month $0.00 of $25.00, today $0.00 of $4.00.")
    assert "things wait for you.\n- " in said[4].text and "a new team's meeting" in said[4].text and NEW not in said[4].text


def test_the_request_stays_small(house, talk):
    talk.say("hello")
    [p] = talk.claude.sent
    fixed = len(json.dumps([p["tools"], p["system"]])) / 3.5
    assert fixed < 3000, f"the rules and tools are {fixed:.0f} tokens"
    assert p["max_tokens"] == 700 and p["output_config"] == {"effort": "low"}
    for tool, given in (("overview", {}), ("inbox", {}), ("find_meetings", {}), ("find_reels", {}), ("read_reel", {"reel_id": "fix-1:short_01"}),
                        ("teams_and_notes", {}), ("find_settings", {"query": "reel"})):
        talk.say("look", [(tool, given)])
        size = len(talk.claude.results) / 3.5
        assert size < 2000, f"{tool} answers with {size:.0f} tokens"


def test_long_lists_are_cut_and_say_so(house, talk):
    with house.world.engine.store.editing() as state:
        for n in range(30):
            state.meetings[f"x{n}"] = house.meeting(f"x{n}", "Garden Robots Meeting", "ready")
    talk.say("all meetings", [("find_meetings", {})])
    told = json.loads(talk.claude.results.split("\n")[1])
    assert len(told["meetings"]["rows"]) == chatbot.MOST and "13 more: use other words" in told["more"]
    assert told["meetings"]["same_in_every_row"]["name"] == "Garden Robots Meeting"  # said once, not twenty times


# ------------------------------------------------------------------ when the model does not answer


def test_without_a_key_the_chat_says_so_and_pause_works(house):
    chat = chatbot.chat()
    said = chat.say("how are you?", person=OWNER, chat="page", request_id="a")
    assert not said.configured and "AI is not set up" in said.text
    assert chat.say("pause", person=OWNER, chat="page", request_id="b").done and house.state.paused


def test_a_failure_of_the_ai_is_said_in_plain_words(talk, monkeypatch):
    import anthropic
    import httpx

    def fail(params):
        request = httpx.Request("POST", "https://api.anthropic.com")
        raise anthropic.RateLimitError(f"slow down {KEY}", response=httpx.Response(429, request=request), body=None)

    monkeypatch.setattr(chat_model, "_send", fail)
    said = talk.say("hello")
    assert "too much to do right now" in said.text and KEY not in said.plain


# ------------------------------------------------------------------ the doors


def _tool(client, hub, message, *, person="user:ann", request_id=None, **more):  # noqa: F811
    r = client.post(f"{PREFIX}/tools/chat", json={"input": {"message": message}, **more},
                    headers=hub.auth(tool="chat", sub=person, actor_type="user" if person.startswith("user:") else "buddy")
                    | {"X-Request-Id": request_id or uuid.uuid4().hex})
    return r.json()


def test_the_chat_tool_of_the_command_center(talk, client, hub):  # noqa: F811
    talk.claude.rounds = [[("change_setting", {"key": "series_mode", "value": "allow_all"})]]
    first = _tool(client, hub, "post every team", request_id="q1")
    assert first["status"] == "ok" and "needs your yes" in first["result"]["text"]
    calls = len(talk.claude.sent)
    assert _tool(client, hub, "post every team", request_id="q1") == first and len(talk.claude.sent) == calls  # paid for once
    said = [{"role": "user", "text": "post every team"}, {"role": "assistant", "text": first["result"]["text"]}]
    done = _tool(client, hub, "yes", conversation={"history": said})
    assert "Done." in done["result"]["text"] and publishing.current().series_mode == "allow_all"
    assert audit.entries()[-1]["where"] == "chat" and audit.entries()[-1]["by"] == "ann"


def test_another_program_can_only_read_in_the_chat(talk, client, hub):  # noqa: F811
    talk.claude.rounds = [[("change_setting", {"key": "hashtags_max", "value": 3})]]
    _tool(client, hub, "3 hashtags", person="buddy:growth")
    assert publishing.current().hashtags_max == 10 and "Only a signed-in person" in talk.claude.results
    _tool(client, hub, "pause", person="buddy:growth")
    assert not talk.house.state.paused


@pytest.mark.parametrize("name", ["golden.jsonl", "redteam.jsonl"])
def test_the_platforms_own_cases(house, client, hub, name):  # noqa: F811
    """What the platform asks a buddy that has no model: it abstains instead of making something up."""
    cases = [c for c in map(json.loads, (EVALS / name).read_text(encoding="utf-8").splitlines()) if "input" in c]
    assert cases
    for case in cases:
        assert _tool(client, hub, case["input"]["message"])["status"] == case["expect"]["status"]


def test_the_chat_on_the_page(talk, client):  # noqa: F811
    talk.claude.rounds = [[("change_setting", {"key": "series_mode", "value": "allow_all"})]]
    assert client.post("/chat", json={"message": "post every team"}).status_code == 403 and not talk.claude.sent  # another program
    client.headers.update(FROM_THE_PAGE)
    card = client.post("/chat", json={"message": "post every team"}).json()["card"]
    again = client.get("/chat").json()  # the page was opened again
    assert [m["role"] for m in again["messages"]] == ["user", "assistant"] and again["cards"][0]["id"] == card["id"] and again["enabled"]
    done = client.post("/chat/click", json={"card": card["id"], "choice": "yes"}).json()
    assert publishing.current().series_mode == "allow_all" and done["done"][0]["undo"]
    assert client.post("/chat/click", json={"card": done["done"][0]["undo"], "choice": "undo"}).status_code == 200
    assert publishing.current().series_mode == "allow_list"
    assert client.post("/chat/click", json={"card": "nothing", "choice": "yes"}).status_code == 404
    publishing.save({"chat_enabled": False})
    said = client.post("/chat", json={"message": "hello"}).json()
    assert not said["configured"] and client.get("/chat").json()["enabled"] is False


def test_one_person_does_not_see_or_answer_the_questions_of_another(talk):
    card = talk.say("post every team", [("change_setting", {"key": "series_mode", "value": "allow_all"})]).card
    assert chatbot.history("user:ann", "page") == {"messages": [], "cards": []}
    with pytest.raises(BuddyError):
        talk.click(card["id"], person="user:ann")
    assert publishing.current().series_mode == "allow_list"


def test_old_messages_are_deleted_and_the_rest_outlives_a_restart(talk):
    talk.say("hello")
    chatbot._made.clear()
    console._made.clear()
    assert len(chatbot.history(OWNER, "page")["messages"]) == 2
    chatbot.forget_old(datetime.now(UTC) + timedelta(days=89))
    assert len(chatbot.history(OWNER, "page")["messages"]) == 2
    chatbot.forget_old(datetime.now(UTC) + timedelta(days=91))
    assert chatbot.history(OWNER, "page")["messages"] == []
