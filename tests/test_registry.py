"""One settings registry: every setting is described once, .env gives the starting value, a
stale save is refused, and a job keeps the settings it started with."""

import dataclasses
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import outputs as outputs_module
import pipeline as pipeline_module
from buddy.kit import safety
from core import registry
from core.config import Settings, get_settings
from core.models import JobStatus
from core.registry import GROUPS, SETTINGS
from ledger import audit, files, prefs
from publish import settings as publishing
from tests.test_buddy import _call, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_pipeline import _make_job, _patch_common

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "web" / "app.html").read_text(encoding="utf-8")
FROM_PAGE = {"Origin": "http://testserver"}
ANN = audit.Who("Ann", "page")


@pytest.fixture
def web():
    return TestClient(api_main.app)


def _save(web, changes, expected=None, yes=False, headers=None):
    return web.patch("/publishing/settings" + ("?confirmed=true" if yes else ""), headers=headers or FROM_PAGE,
                     json={"changes": changes, "expected": expected or {}})


# ------------------------------------------------------------------ every setting is described


def test_every_setting_has_a_label_help_group_and_risk():
    assert {f.name for f in dataclasses.fields(publishing.Publishing)} == set(SETTINGS)
    for name, s in SETTINGS.items():
        assert s.label and not s.label.endswith(".") and len(s.help) >= 6, name
        assert s.group in GROUPS and s.risk in (1, 2, 3), name
        assert s.aliases, name
        assert "_" not in name or name not in s.help + s.label, f"{name}: a raw key in its words"
        kind = publishing.kind_of(name)
        if kind in ("int", "float", "int_list"):
            assert s.low is not None and s.high is not None and s.low < s.high, name
        if kind in ("choice", "str_list"):
            assert s.choices and all(label for _, label in s.choices), name
        if kind in ("str", "text") and name != "translation_languages":
            assert s.longest or name in ("language", *publishing._PLAYLIST_TEMPLATES), name
        assert s.quieter in (None, "lower", "higher", "on", "off"), name
        if s.quieter in ("on", "off"):
            assert kind == "bool", name
        if s.order:
            assert set(s.order) == {v for v, _ in s.choices}, name


def test_every_starting_value_passes_its_own_check():
    for name in SETTINGS:
        value = getattr(publishing.DEFAULTS, name)
        assert publishing._check(name, value) == value, name
        for v in SETTINGS[name].test_values:
            publishing._check(name, v)


def test_only_one_choice_is_called_recommended_and_it_is_the_starting_value():
    for name, s in SETTINGS.items():
        advised = [v for v, label in (*s.choices, *s.suggested) if "(recommended" in label]
        assert len(advised) <= 1, name
        if advised:
            assert advised[0] == getattr(publishing.DEFAULTS, name), name


def test_no_setting_name_exists_only_in_the_page(web):
    """The page is drawn from the registry: it holds no list of its own, and every setting it names is a real one."""
    assert "PUB_GROUPS" not in PAGE and 'fetch("/settings/registry")' in PAGE
    named = set(re.findall(r"\bsettings\.([a-z][a-z0-9_]+)", PAGE)) | set(re.findall(r"JSON\.stringify\(\{ ([a-z_]+): ", PAGE))
    named -= {"filter", "map", "find", "py"}  # the list itself, and publish/settings.py; next, what other routes take
    known = set(SETTINGS) | {"key", "keys", "changes", "entries", "prices", "hours", "email", "uuid", "rows", "job_id", "word", "text", "meeting_uuid"}
    assert "scheduled" in named and named <= known, named - known
    listed = {s.label for s in SETTINGS.values()}
    assert not [label for label in listed if len(label) > 24 and f'"{label}"' in PAGE]
    body = web.get("/settings/registry").json()
    assert body["groups"] == list(GROUPS)
    assert {s["key"] for s in body["settings"]} == set(SETTINGS)
    for s in body["settings"]:
        assert {"key", "type", "default", "label", "help", "group", "unit", "choices", "min", "max", "advanced", "aliases",
                "risk", "outside", "testable", "owner_choice", "chosen", "changed", "value"} <= set(s), s["key"]


def test_the_settings_tables_of_the_documents_name_real_settings():
    for document in ("README.md", "DEPLOY.md"):
        text = (ROOT / document).read_text(encoding="utf-8")
        for name in re.findall(r"^\| [^|\n]*\(`([a-z_]+)`(?:, `[a-z_]+`)*\) \|", text, re.MULTILINE):
            assert name in SETTINGS, f"{document}: {name}"


def test_the_help_about_hashtags_says_what_youtube_does():
    s = SETTINGS["hashtags_max"]
    assert "more than 60" in s.help and "15 " not in s.help and publishing.DEFAULTS.hashtags_max == 10
    assert dict(SETTINGS["thumbnail_mode"].choices)["test"] == "Test: half and half"


# ------------------------------------------------------------------ where a value comes from


def test_the_env_value_then_the_stored_value_wins(web, monkeypatch):
    assert publishing.current().shorts_max_s == Settings.model_fields["shorts_max_s"].default == 60
    monkeypatch.setenv("SHORTS_MAX_S", "45")
    monkeypatch.setenv("AUTOPILOT_PRIVACY", "unlisted")
    monkeypatch.setenv("SHORTS_CATEGORIES", '["concept"]')
    get_settings.cache_clear()
    cfg = publishing.current()
    assert (cfg.shorts_max_s, cfg.autopilot_privacy, cfg.shorts_categories) == (45, "unlisted", ("concept",))
    row = next(s for s in web.get("/settings/registry").json()["settings"] if s["key"] == "shorts_max_s")
    assert (row["value"], row["default"], row["env"]) == (45, 45, "SHORTS_MAX_S")

    publishing.save({"shorts_max_s": 50}, ANN)
    monkeypatch.setenv("SHORTS_MAX_S", "30")  # .env is changed afterwards: the page's value stays
    get_settings.cache_clear()
    assert publishing.current().shorts_max_s == 50
    assert publishing.effective().shorts_max_s == 50 and publishing.effective().shorts_categories == ["concept"]
    assert get_settings().shorts_max_s == 30


def test_every_choice_that_lived_in_env_starts_with_that_value():
    env = get_settings()
    cfg = publishing.as_dict()
    assert len(registry.FROM_ENV) == 25  # the model is the setting ai_model: "" = as set up on the server
    for name in registry.FROM_ENV:
        assert cfg[name] == getattr(env, name), name
        assert SETTINGS[name].env == name.upper()
    assert publishing.effective() is env  # nothing chosen: not even a copy


def test_an_old_prefs_file_loads_unchanged():
    old = {"job_retention_hours": 12, "never_post": ["board"], "ai_notes": {"text": "x", "until": "2027-01-01T00:00:00+00:00"},
           "publishing": {"max_per_day": 20, "hashtags": False, "links_text": "https://flolabs.example", "critic_mode": "decide",
                          "full_per_day": 6, "_rules_version": 7}}
    path = files.state_dir() / "prefs.json"
    files.write_json(path, old)
    before = path.read_bytes()
    cfg = publishing.current()
    assert (cfg.max_per_day, cfg.hashtags, cfg.links_text, cfg.full_per_day) == (20, False, "https://flolabs.example", 6)
    assert cfg.job_retention_hours == 12
    changed = {"max_per_day", "hashtags", "links_text", "critic_mode", "full_per_day", "job_retention_hours"}
    base = publishing.defaults()
    assert {n for n in SETTINGS if getattr(cfg, n) != getattr(base, n)} == changed
    publishing.views()
    assert path.read_bytes() == before  # reading writes nothing
    # what was set before counts as chosen, everything else still waits
    assert set(publishing.chosen_keys()) == {"critic_mode"}
    publishing.save({"hashtags": True}, ANN)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["job_retention_hours"] == 12 and saved["never_post"] == ["board"] and saved["ai_notes"] == old["ai_notes"]
    assert saved["publishing"] == {k: v for k, v in old["publishing"].items() if k != "hashtags"}
    assert set(saved["settings_chosen"]) == {"critic_mode"}


# ------------------------------------------------------------------ saving


def test_a_save_changes_only_what_was_sent(web):
    publishing.save({"max_per_day": 20}, audit.Who("", "chat"))
    assert _save(web, {"hashtags_max": 3}, {"hashtags_max": 10}).status_code == 200
    cfg = publishing.current()
    assert (cfg.max_per_day, cfg.hashtags_max) == (20, 3)


def test_a_stale_save_is_refused_and_says_who_was_first(web):
    publishing.save({"max_per_day": 20}, audit.Who("", "chat"))
    res = _save(web, {"max_per_day": 12, "hashtags_max": 3}, {"max_per_day": 24, "hashtags_max": 10})
    assert res.status_code == 409
    body = res.json()
    assert body["error_code"] == "changed_meanwhile" and body["keys"] == ["max_per_day"]
    assert re.fullmatch(r"Videos per day: this was changed at \d\d:\d\d by chat\. It is now: 20 videos\. Nothing was saved\.",
                        body["detail"])
    assert body["settings"]["max_per_day"] == 20
    assert publishing.current().hashtags_max == 10  # nothing of it was saved
    # the same value as the other one chose is no quarrel
    assert _save(web, {"max_per_day": 20}, {"max_per_day": 24}).status_code == 200


def test_what_makes_something_public_asks_for_a_yes_and_the_quiet_way_does_not(web):
    res = _save(web, {"series_mode": "allow_all"}, {"series_mode": "allow_list"})
    assert res.status_code == 409 and res.json()["needs_yes"] == ["Teams that post: Every team instead of Only teams on the list"]
    assert publishing.current().series_mode == "allow_list"
    assert _save(web, {"series_mode": "allow_all"}, yes=True).status_code == 200
    assert _save(web, {"series_mode": "allow_list"}).status_code == 200  # back to asking about each team
    assert _save(web, {"ai_daily_cap_usd": 9}).json()["needs_yes"] == ["AI limit per day: $9.00 instead of $4.00"]
    assert _save(web, {"ai_daily_cap_usd": 2}).status_code == 200


def test_who_saved_it_is_the_person_at_the_front_door(web):
    import base64

    signed_in = {"Authorization": "Basic " + base64.b64encode(b"ann:not-a-real-one").decode()}
    _save(web, {"hashtags_max": 3}, headers={**FROM_PAGE, **signed_in})
    web.post("/publishing/settings", json={"hashtags_max": 4})  # a script: no page named itself
    first, second = audit.entries()
    assert (first["by"], first["where"], first["old"], first["new"]) == ("ann", "page", 10, 3)
    assert (second["by"], second["where"]) == ("", "program")
    assert "not-a-real-one" not in (files.state_dir() / audit.FILE).read_text(encoding="utf-8")


@pytest.mark.parametrize(("name", "bad"), [
    ("shorts_criteria", "  "), ("highlights_criteria", "x" * 2001), ("autopilot_privacy", "secret"),
    ("autopilot_retry_minutes", []), ("autopilot_retry_minutes", "soon"), ("autopilot_retry_minutes", [0]),
    ("shorts_categories", ["gossip"]), ("local_timezone", "Moon/Base"), ("brand_line", "we <3 you"),
    ("outside_allowed_keys", ["privacy_mode"]), ("outside_allowed_keys", ["private_words"]), ("job_retention_hours", -1),
    ("content_min_words", True), ("end_card_headline", ""),
])
def test_a_bad_value_of_the_new_settings_is_refused(web, name, bad):
    res = _save(web, {name: bad}, yes=True)
    assert res.status_code == 400 and SETTINGS[name].label in res.json()["detail"]


@pytest.mark.parametrize("name", ["shorts_categories", "outside_allowed_keys"])
@pytest.mark.parametrize("bad", [[["a"]], [{}], [None]])
def test_a_list_of_something_else_than_names_is_refused_and_never_stops_the_app(web, name, bad):
    res = _save(web, {name: bad}, yes=True)
    assert res.status_code == 400 and "a list of names is needed" in res.json()["detail"]
    files.write_json(files.state_dir() / "prefs.json", {"publishing": {name: bad, "_rules_version": 7}})
    assert publishing.current() == dataclasses.replace(publishing.defaults(), **({name: ()} if name == "outside_allowed_keys" else {}))


def test_a_refused_value_is_explained_without_raw_names(web):
    def refused(changes):
        res = _save(web, changes, yes=True)
        assert res.status_code == 400
        return res.json()

    assert refused({"review_hours": 900}) == {
        "detail": "Hours to wait before going public: choose between 0 and 72.", "key": "review_hours"}
    said = refused({"reel_no_plan": "maybe"})["detail"]
    assert said.endswith("choose one of: No reel this time, and say why; Make a plain reel of the best moment, without drawings.")
    assert refused({"no_such": 1}) == {"detail": "There is no such setting.", "key": "no_such"}
    for name, s in SETTINGS.items():
        if s.choices and publishing.kind_of(name) == "choice":
            said = refused({name: "no such choice"})["detail"]
            assert not [v for v, label in s.choices if "_" in str(v) and str(v) in said], said


def test_taking_a_private_word_away_asks_for_a_yes_and_never_shows_it(web):
    assert _save(web, {"private_words": "Acme Rockets, Blue Heron"}).status_code == 200  # a longer list is only quieter
    assert _save(web, {"private_words": "acme rockets, Blue Heron, Initech"}).status_code == 200
    for value, gone in (("", 3), ("Blue Heron, Initech, Another", 1)):
        res = _save(web, {"private_words": value})
        assert res.status_code == 409 and res.json()["error_code"] == "needs_yes" and "acme" not in res.text.lower()
        assert f"{gone} of them" in res.json()["needs_yes"][0]
    assert publishing.current().private_words == "acme rockets\nBlue Heron\nInitech"
    assert _save(web, {"private_words": ""}, yes=True).status_code == 200 and not publishing.current().private_words


def test_switching_a_paid_call_on_asks_for_a_yes(web):
    for name in ("ai_descriptions", "thumbnail_ai"):
        assert _save(web, {name: False}).status_code == 200
        assert _save(web, {name: True}).json()["error_code"] == "needs_yes"


def test_the_help_of_every_model_says_where_a_cheaper_one_does():
    for name in SETTINGS:
        if name.endswith("_model"):
            assert re.search(r"cheap|Haiku", SETTINGS[name].help), name


def test_lists_can_be_typed_or_sent():
    assert publishing.save({"autopilot_retry_minutes": "10, 60"}).autopilot_retry_minutes == (10, 60)
    assert publishing.save({"shorts_categories": ["insight", "insight"]}).shorts_categories == ("insight",)
    with pytest.raises(ValueError, match="shorter than the longest"):
        publishing.save({"shorts_min_s": 50, "shorts_max_s": 40})


# ------------------------------------------------------------------ your choices


def test_a_choice_is_the_owners_once_a_person_saved_or_kept_it(web):
    def row(key):
        return next(s for s in web.get("/settings/registry").json()["settings"] if s["key"] == key)

    waiting = web.get("/settings/registry").json()["to_decide"]
    assert waiting == sum(s.owner_choice for s in SETTINGS.values()) and not row("privacy_mode")["chosen"]
    assert web.post("/settings/keep", json={"keys": ["privacy_mode"]}, headers=FROM_PAGE).json()["to_decide"] == waiting - 1
    assert row("privacy_mode")["chosen"] and publishing.current().privacy_mode == "cut"
    entry = audit.entries()[-1]
    assert (entry["kind"], entry["key"], entry["where"], entry["new"]) == ("choice", "privacy_mode", "page", "cut")
    # saving the same value is a choice too; a program's save is not
    _save(web, {"critic_mode": "advise"})
    assert row("critic_mode")["chosen"]
    web.post("/publishing/settings", json={"reel_no_plan": "plain"})
    assert not row("reel_no_plan")["chosen"]
    assert web.post("/settings/keep", json={"keys": ["hashtags_max"]}, headers=FROM_PAGE).status_code == 400


def test_a_kept_choice_stays_when_a_later_release_has_another_default(web, monkeypatch):
    web.post("/settings/keep", json={"keys": ["reel_no_plan"]}, headers=FROM_PAGE)
    later = dataclasses.replace(publishing.DEFAULTS, reel_no_plan="plain", reel_low_camera="hold")
    monkeypatch.setattr(publishing, "DEFAULTS", later)
    assert publishing.current().reel_no_plan == "skip" and publishing.current().reel_low_camera == "hold"


def test_the_decisions_of_the_plan_are_marked_as_the_owners():
    for name in ("shorts_min_own_score", "shorts_min_stands_alone", "shorts_min_stands_alone_other", "reel_no_plan", "critic_mode", "privacy_unsure", "buddy_share_speaker_names", "review_hours",
                 "views_rankings", "ai_model", "reel_model", "critic_model", "texts_model", "check_failed_short", "check_failed_long",
                 "checks_on", "use_ratings", "pull_back_days", "autopilot_privacy", "outside_tests", "outside_allowed_keys", "chat_model",
                 *(f"chat_{s}_cap_{x}" for s in ("daily", "monthly") for x in ("on", "usd")),
                 *(f"ai_{s}_cap_{x}" for s in ("meeting", "daily", "monthly") for x in ("on", "usd"))):
        assert SETTINGS[name].owner_choice, name


# ------------------------------------------------------------------ a job keeps its settings


def _run(monkeypatch, job_id, seen, on_render=None):
    calls = []
    _patch_common(monkeypatch, [], [], calls)
    real = outputs_module.publish_settings.looks

    def look():
        if on_render:
            on_render()  # somebody saves on the page in the middle of the job
        found = real()
        seen.append((found.shorts.style, found.full.loudness, publishing.effective().title_card_s, publishing.current().max_per_day))
        return found

    monkeypatch.setattr(outputs_module.publish_settings, "looks", look)
    job = _make_job(job_id)
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    monkeypatch.setattr(outputs_module.publish_settings, "looks", real)
    return job


def test_a_job_started_before_a_change_keeps_its_look(monkeypatch):
    seen = []

    def change():
        # in another thread, as the page does it: the job's own thread is the only one that is frozen
        import threading

        worker = threading.Thread(target=publishing.save, args=({
            "shorts_style": "classic", "full_loudness": False, "title_card_s": 7, "max_per_day": 20},))
        worker.start()
        worker.join()

    _run(monkeypatch, "j1", seen, change)
    assert seen == [("reel", True, 2, 20)]  # when videos go public is no part of the look: it counts at once
    assert publishing.current().shorts_style == "classic"  # and outside the job the new value is in force
    _run(monkeypatch, "j1", seen)  # carried on, or made again with the answers about private lines
    assert seen[-1][:3] == ("reel", True, 2)
    _run(monkeypatch, "j2", seen)  # the next meeting
    assert seen[-1] == ("classic", False, 7, 20)


def test_the_owners_private_words_count_at_once_and_are_not_written_into_the_job(tmp_path):
    with publishing.for_job(tmp_path):
        publishing.save({"private_words": "Acme", "ai_daily_cap_usd": 1, "critic_mode": "decide"})
        cfg = publishing.current()
        assert (cfg.private_words, cfg.ai_daily_cap_usd, cfg.critic_mode) == ("Acme", 1, "advise")
    kept = json.loads((tmp_path / publishing.JOB_FILE).read_text(encoding="utf-8"))
    assert "private_words" not in kept and "autopilot_privacy" not in kept and kept["critic_mode"] == "advise"


def test_what_is_private_counts_at_once_also_for_a_job_that_started_before(tmp_path):
    publishing.save({"privacy_mode": "warn", "privacy_money": False, "privacy_margin_s": 0})
    with publishing.for_job(tmp_path):
        assert publishing.current().privacy_mode == "warn"
    # a job of the version before kept these with its look
    path = tmp_path / publishing.JOB_FILE
    kept = json.loads(path.read_text(encoding="utf-8"))
    assert not [k for k in kept if k.startswith("privacy_")]
    path.write_text(json.dumps(kept | {"privacy_mode": "warn", "privacy_money": False}), encoding="utf-8")
    publishing.save({"privacy_mode": "cut", "privacy_money": True, "privacy_margin_s": 1})
    with publishing.for_job(tmp_path):  # tried again later, or made again with the answers
        cfg = publishing.current()
        assert (cfg.privacy_mode, cfg.privacy_money, cfg.privacy_margin_s) == ("cut", True, 1)


def test_a_job_file_that_cannot_be_read_does_not_stop_the_job(tmp_path):
    (tmp_path / publishing.JOB_FILE).write_text("{", encoding="utf-8")
    with publishing.for_job(tmp_path):
        assert publishing.current() == publishing.defaults()
    (tmp_path / publishing.JOB_FILE).write_text('{"shorts_caption_px": 5000, "full_hd": true}', encoding="utf-8")
    with publishing.for_job(tmp_path):
        assert publishing.current().full_hd and publishing.current().shorts_caption_px == 80


# ------------------------------------------------------------------ other programs


def test_what_no_other_program_may_ever_change():
    never = ("autopilot_privacy", "series_mode", "series_archive_privacy", "private_words", "pull_back_days", "outside_allowed_keys",
             "outside_tests", "checks_on", "check_failed_short", "check_failed_long", "use_ratings", "buddy_accept_notes",
             "buddy_share_speaker_names", "buddy_share_archive_reels", "translations", "altered_content", "review_hours", "scheduled",
             "quota_daily_units", "highlights_criteria", "shorts_criteria", "brand_line", "links_text",
             "ai_descriptions", "thumbnail_ai", "thumbnail_faces")
    for name, s in SETTINGS.items():
        if name in never or re.match(r"privacy_|critic_|ai_(meeting|daily|monthly|near|model)|.*_model$|hold_", name):
            assert not s.outside, name
    allowed = [v for v, _ in SETTINGS["outside_allowed_keys"].choices]
    assert set(allowed) == {n for n, s in SETTINGS.items() if s.outside}
    assert not publishing.DEFAULTS.outside_tests
    assert set(publishing.DEFAULTS.outside_allowed_keys) <= set(allowed)


def test_another_program_sees_the_settings_but_not_the_private_words(client, hub):  # noqa: F811
    publishing.save({"private_words": "Acme Rockets"})
    res = _call(client, hub, "list_settings")
    rows = {s["key"]: s for s in res.json()["result"]["settings"]}
    assert set(rows) == set(SETTINGS) - {"private_words"} and "Acme" not in res.text
    assert rows["title_style"]["caller_may_change"] and rows["title_style"]["test_values"] == ["topic_first", "meeting_date"]
    assert not rows["privacy_mode"]["caller_may_change"] and not rows["max_per_day"]["caller_may_change"]
    may = _call(client, hub, "list_settings", {"changeable_only": True}).json()["result"]["settings"]
    assert {s["key"] for s in may} == set(publishing.DEFAULTS.outside_allowed_keys)
    paged, cursor = [], ""
    while cursor is not None:
        part = _call(client, hub, "list_settings", {"limit": 100, "cursor": cursor}).json()["result"]
        paged, cursor = [*paged, *(s["key"] for s in part["settings"])], part["next_cursor"]
    assert paged == list(rows)


def test_another_program_changes_only_what_the_owner_allowed(client, hub):  # noqa: F811
    def apply(key, value, **more):
        return _call(client, hub, "apply_setting", {"key": key, "value": value, "reason": "people click it", "source": "advice 12", **more})

    assert apply("hashtags_max", 3).json()["result"] == {"key": "hashtags_max", "old": 10, "new": 3, "map_key": None}
    entry = audit.entries()[-1]
    assert (entry["where"], entry["reason"], entry["old"], entry["new"]) == ("program", "people click it", 10, 3) and entry["by"]
    assert apply("max_per_day", 3).json()["error_code"] == "ACCESS_DENIED"
    publishing.save({"outside_allowed_keys": ["max_per_day"]}, ANN)
    assert apply("max_per_day", 20, expected_old=24).status_code == 200
    late = apply("max_per_day", 19, expected_old=24)
    assert late.json()["error_code"] == "CONFLICT" and "It is now: 20 videos" in late.json()["message"]
    for key in ("private_words", "no_such_setting"):
        assert apply(key, "x").json()["error_code"] == "NOT_FOUND"
    assert apply("max_per_day", 900).json()["error_code"] == "INVALID_INPUT"
    assert apply("hashtags_max", 5).json()["error_code"] == "ACCESS_DENIED"  # taken off the list
    # damaged by hand: a setting that may never be on the list is refused all the same
    data = json.loads((files.state_dir() / "prefs.json").read_text(encoding="utf-8"))
    data["publishing"]["outside_allowed_keys"] = ["series_mode"]
    files.write_json(files.state_dir() / "prefs.json", data)
    assert apply("series_mode", "allow_all").json()["error_code"] == "ACCESS_DENIED"


def test_a_damaged_list_of_allowed_settings_allows_no_more_than_the_owner_did():
    path = files.state_dir() / "prefs.json"
    for saved, left in ((["max_per_day", "no_longer_there"], ("max_per_day",)), (["series_mode"], ()), ("???", ()), (7, ())):
        files.write_json(path, {"publishing": {"outside_allowed_keys": saved, "_rules_version": 7}})
        assert publishing.current().outside_allowed_keys == left, saved
    files.write_json(path, {})
    assert publishing.current().outside_allowed_keys == publishing.DEFAULTS.outside_allowed_keys


# ------------------------------------------------------------------ the new settings do something


def test_the_autopilot_waits_and_posts_as_the_settings_say(monkeypatch):
    from datetime import datetime, timedelta

    from tests.test_autopilot import T0, World, _meeting

    w = World(monkeypatch)
    publishing.save({"autopilot_retry_minutes": [5], "autopilot_max_retries": 1, "autopilot_privacy": "unlisted"}, ANN)
    w.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2))
    w.step()
    w.fail("job1")
    w.step(minutes=1)
    m = w.meeting("m1")
    assert m.state == "ready" and datetime.fromisoformat(m.next_try_at) == w.now + timedelta(minutes=5)
    w.step(minutes=6)
    w.finish(w.meeting("m1").job_id, "m1")
    w.step(minutes=1)
    assert w.meeting("m1").state == "posted"
    assert {v["privacy"] for v in w.channel.videos.values()} == {"unlisted"}


def test_the_time_zone_of_the_team_is_one_setting_for_all():
    from costs import db as costs_db
    from publish import schedule

    publishing.save({"local_timezone": "Europe/Berlin"}, ANN)
    assert schedule.team_zone_name() == "Europe/Berlin" == costs_db.local_zone().key


def test_a_job_that_stopped_at_the_picks_is_rendered_with_the_settings_of_now(web, monkeypatch):
    seen = []
    monkeypatch.setattr(api_main, "_run_again", lambda job: seen.append((folder / publishing.JOB_FILE).exists()) or True)
    for job_id, status in (("p1", JobStatus.DECIDED), ("p2", JobStatus.FAILED)):
        job = _make_job(job_id)
        folder = get_settings().jobs_dir / job_id
        folder.mkdir(parents=True, exist_ok=True)
        with publishing.for_job(folder):
            pass
        job.status, job.retryable, job.selection_path = status, True, str(folder / "selection.json")
        for name in ("selection.json", "decisions.json"):
            (folder / name).write_text("{}", encoding="utf-8")
        job.decisions_path = str(folder / "decisions.json")
        api_main.job_store.create(job)
        assert web.post(f"/jobs/{job_id}/render").status_code == 200
    assert seen == [False, True]  # a render that broke off goes on as it began


def test_the_words_of_the_company_are_settings():
    from publish import describe
    from slice.endcard import render_end_card

    publishing.save({"brand_line": "", "playlist_description": "Our talks", "end_card_headline": "See it all", "end_card_line": ""})
    job = _make_job("j3")
    job.title = "Garden Robots Meeting"
    assert describe._summary_lines(job) == [line for line in describe._summary_lines(job) if "FloLabs" not in line]
    assert "Garden Robots team meeting" in describe._summary_lines(job)[-1]
    assert publishing.looks().shorts.card_headline == "See it all"
    folder = files.state_dir()
    folder.mkdir(parents=True, exist_ok=True)
    pictures = [render_end_card(folder / f"{k}.png", "A topic", (216, 384), **words).read_bytes() for k, words in enumerate(
        ({}, {"headline": "See it all"}, {"cue": ""}, {"cue": "On our channel"}))]
    assert len(set(pictures)) == 4


def test_what_youtube_asks_about_every_upload_is_a_setting():
    from publish import youtube

    status = youtube.insert_body("T", "D", "private", made_for_kids=False, altered_content=True)["status"]
    assert status["containsSyntheticMedia"] is True and status["selfDeclaredMadeForKids"] is False


# ------------------------------------------------------------------ a setting that got another name


def test_no_setting_sounds_like_a_secret():
    """The shared kit gives out no value of a name like *secret* or *password*, and lets nobody change it from outside."""
    assert [k for k in SETTINGS if k != "private_words" and (safety.never_changeable(k) or safety.is_secret_name(k))] == []


def test_a_renamed_setting_keeps_what_was_chosen():
    old, new = "privacy_secrets", "privacy_logins"
    assert prefs.RENAMED[old] == new and set(prefs.RENAMED.values()) <= set(SETTINGS) and not set(prefs.RENAMED) & set(SETTINGS)
    prefs.set_publishing({old: False, "_rules_version": publishing.RULES_VERSION}, {old: "2026-12-20T10:00:00+00:00"})
    line = audit.write(ANN, "setting", key=old, old=True, new=False, undo={"was_set": False, "was_chosen": False})
    assert publishing.current().privacy_logins is False and new in publishing.chosen_keys()
    assert audit.last_change(new)["id"] == line["id"]
    publishing.save({"hashtags_max": 3}, ANN)  # another save writes the new name down
    kept = json.loads((files.state_dir() / prefs.FILE).read_text(encoding="utf-8"))
    assert kept["publishing"][new] is False and old not in kept["publishing"] and list(kept["settings_chosen"]) == [new]
    assert publishing.undo(audit.find(line["id"]), ANN).privacy_logins is True
    assert SETTINGS[new].live  # so no job's folder keeps its value
