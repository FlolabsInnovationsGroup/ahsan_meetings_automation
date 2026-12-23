"""The first start of a release that no longer has the company's Zoom IDs and accounts in its
code: the server keeps exactly the never-post list and the accounts it had."""

import json
import os
import re
import subprocess

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from autopilot import carry_over, emails, never_post
from core.config import get_settings
from ledger import files, prefs
from tests.conftest import TEAM_IDS
from tests.server_stand_in import ROOT

IDS = TEAM_IDS
TEAM, BUDDY = "team@example.com", "second@example.com"
# as the releases before had them
OLD_NEVER_POST = 'CORE_GROUPS = {\n    "Their Zoom meetings": (\n' + "".join(
    f'        "{i}",  # a team meeting\n' for i in IDS) + "    ),\n}\n"
OLD_CONFIG = f'class Settings:\n    zoom_default_email: str = "{TEAM}"\n    zoom_emails: list[str] = ["{BUDDY}"]\n'
OLD_LIST = [*never_post.CORE_ENTRIES, *IDS, *never_post.NEW_DEFAULTS_V2]


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A server's clone: the old release, then this one, then one more change of the same files."""
    repo = tmp_path / "clone"
    repo.mkdir()

    def commit(never: str, config: str) -> None:
        for path, text in (("autopilot/never_post.py", never), ("core/config.py", config)):
            (repo / path).parent.mkdir(exist_ok=True)
            (repo / path).write_text(text, encoding="utf-8")
        for args in (["add", "-A"], ["commit", "-q", "-m", "x"]):
            subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@example.com", *args], cwd=repo, check=True,
                           capture_output=True, env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull})

    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True, capture_output=True)
    commit('OLDEST = ("80000000000",)\n', OLD_CONFIG.replace(TEAM, "oldest@example.com"))
    commit(OLD_NEVER_POST, OLD_CONFIG)
    commit((ROOT / "autopilot" / "never_post.py").read_text(encoding="utf-8"),
           (ROOT / "core" / "config.py").read_text(encoding="utf-8"))
    commit("# later\n", "# later\n")
    monkeypatch.setenv("RELEASE_HISTORY", str(repo / ".git"))
    # the environment of the tests names accounts; this server's .env does not
    monkeypatch.delenv("ZOOM_EMAILS", raising=False)
    monkeypatch.setenv("ZOOM_DEFAULT_EMAIL", "")
    get_settings.cache_clear()
    return repo


@pytest.fixture(autouse=True)
def nothing_in_the_background(monkeypatch):
    """These tests start the app for real; its loops would only outlive them."""
    for module in (api_main.autopilot_loop, api_main.archive_upkeep):
        monkeypatch.setattr(module, "start", lambda *a: None)
        monkeypatch.setattr(module, "stop", lambda *a: None)
    monkeypatch.setattr(api_main.buddy_runtime, "start_background", lambda: None)
    monkeypatch.setattr(api_main.buddy_runtime, "stop_background", lambda: None)
    monkeypatch.setattr(api_main, "_sweep_loop", lambda: None)
    monkeypatch.setattr(api_main, "_backfill_costs", lambda: None)


def saved(name: str, data: dict) -> None:
    files.write_json(files.state_dir() / name, data)


@pytest.mark.parametrize(("old_prefs", "in_force"), [
    ({"job_retention_hours": 12}, OLD_LIST),  # nobody ever changed the list
    ({"never_post": [*OLD_LIST, "board"], "never_post_defaults_v2": True}, [*OLD_LIST, "board"]),
    # changed on the page: a word more, and one of the IDs taken off by typing it
    ({"never_post": [*[e for e in OLD_LIST if e != IDS[1]], "board"], "never_post_taken_off": [IDS[1]],
      "never_post_defaults_v2": True}, [*[e for e in OLD_LIST if e != IDS[1]], "board"]),
])
def test_an_old_prefs_file_keeps_the_same_never_post_list_and_accounts(server, old_prefs, in_force):
    saved("prefs.json", old_prefs)
    with TestClient(api_main.app) as client:  # the real first start
        body = client.get("/autopilot").json()
        assert body["never_post"] == in_force
        assert set(IDS) <= set(body["never_post_core"])
        assert not [p for p in body["problems"] if p["kind"] == "not_carried_over"]
        assert client.get("/zoom/emails").json()["emails"] == [
            {"email": TEAM, "autopilot": True, "default": True}, {"email": BUDDY, "autopilot": False, "default": False}]
        assert client.get("/zoom/status").json()["host_email"] == TEAM
    kept = json.loads((files.state_dir() / "prefs.json").read_text(encoding="utf-8"))
    assert {k: kept[k] for k in old_prefs} == old_prefs  # nothing of the owner's was rewritten
    assert (never_post.match("Renamed by somebody", IDS[0]) is not None)
    assert (never_post.match("Renamed by somebody", IDS[1]) is not None) == (IDS[1] in in_force)


def test_a_saved_account_list_stays_as_it_is(server):
    saved("autopilot.json", {"enabled": True})
    rows = [{"email": TEAM, "autopilot": False}, {"email": "more@example.com", "autopilot": True}]
    saved("emails.json", {"emails": rows})
    assert carry_over.run()
    assert [{k: r[k] for k in ("email", "autopilot")} for r in emails.list_emails()] == rows
    with pytest.raises(ValueError, match="default account"):
        emails.remove_email(TEAM)


def test_what_env_says_wins_over_the_old_code(server, monkeypatch):
    monkeypatch.setenv("ZOOM_DEFAULT_EMAIL", "env@example.com")
    monkeypatch.setenv("ZOOM_EMAILS", "[]")
    get_settings.cache_clear()
    saved("prefs.json", {})
    assert carry_over.run()
    assert [r["email"] for r in emails.list_emails()] == ["env@example.com"]


def test_it_happens_once_and_a_person_can_still_take_an_id_off(server):
    saved("prefs.json", {})
    assert carry_over.run()
    with pytest.raises(never_post.CoreEntry):  # as fixed as before: no program can
        never_post.set_entries([e for e in OLD_LIST if e != IDS[0]])
    never_post.set_entries([e for e in OLD_LIST if e != IDS[0]], typed=[IDS[0]])
    assert carry_over.run()
    assert IDS[0] not in never_post.entries() and IDS[1] in never_post.entries()


def test_a_new_server_takes_nothing_over(server):
    with TestClient(api_main.app) as client:
        assert client.get("/zoom/emails").json()["emails"] == []
        assert client.get("/zoom/recordings").status_code == 400
        assert client.get("/autopilot").json()["problems"] == []
        # the first account someone adds is the one the page starts with
        client.post("/zoom/emails", json={"email": "first@example.com"})
        client.post("/zoom/emails", json={"email": "a-second@example.com"})
        rows = client.get("/zoom/emails").json()["emails"]
    assert [(r["email"], r["default"], r["autopilot"]) for r in rows] == [
        ("first@example.com", True, False), ("a-second@example.com", False, False)]
    assert never_post.entries() == list(never_post.DEFAULT_ENTRIES)


def test_a_history_that_cannot_be_read_is_said_and_tried_again(server, monkeypatch):
    saved("prefs.json", {"job_retention_hours": 12})
    monkeypatch.setenv("RELEASE_HISTORY", str(server / "gone"))
    get_settings.cache_clear()
    with TestClient(api_main.app) as client:
        problem = next(p for p in client.get("/autopilot").json()["problems"] if p["kind"] == "not_carried_over")
        assert "Never post" in problem["text"] and "From Zoom" in problem["text"]
        assert client.get("/health").json()["status"] == "ok"
    assert not prefs.carried_over()
    monkeypatch.setenv("RELEASE_HISTORY", str(server / ".git"))
    get_settings.cache_clear()
    assert carry_over.run() and set(IDS) <= set(never_post.entries()) and carry_over.problem() is None


def test_ids_can_be_set_in_env(monkeypatch):
    monkeypatch.setenv("NEVER_POST_ZOOM_IDS", '["811 1110 0009"]')
    get_settings.cache_clear()
    assert never_post.match("Anything", 81111100009) is not None and "81111100009" in never_post.core_entries()


def test_no_meeting_id_account_or_server_address_is_in_the_code():
    """This repo is public. Only made-up ones: 8111110...., 81234567890 and @example.com."""
    listed = subprocess.run(["git", "ls-files", "*.py", "*.yml", "*.html", "*.example", "*.sh", "*.md",
                             "deploy"],
                            check=False, cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip("not a git checkout")
    number = re.compile(r"(?<![\d.])8[1-9]\d{9}(?!\d)")
    address = re.compile(r"(?<![\d.])(?!127\.|0\.0|10\.|192\.168|172\.1[67]\.|203\.0\.113|169\.254|255\.)"
                         r"\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")
    made_up = re.compile(r"8111110\d{4}|81234567890|86012345678|88123456789")
    found = []
    for name in listed.stdout.splitlines():
        text = (ROOT / name).read_text(encoding="utf-8")
        found += [f"{name}: a meeting ID" for m in number.findall(text) if not made_up.fullmatch(m)]
        if name.startswith(("deploy", ".github", "docs", "core", "autopilot", "api", "DEPLOY", "README", ".env")):
            found += [f"{name}: {m}" for m in address.findall(text) if m != "3.121.45.67"]
            found += [f"{name}: an account" for m in re.findall(r"[\w.+-]+@[\w-]+\.[a-z]+", text)
                      if not m.endswith(("@example.com", "@github.com", "@else.com"))]
    assert found == []
