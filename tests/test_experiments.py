# ruff: noqa: F811  (the fixtures come from test_buddy)
"""Tests of settings (publish/experiments.py): who may start one, which side a video gets, what takes it out
again, and that the side is what the video is really made and posted with."""

import json
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from random import Random
from types import SimpleNamespace

import pytest

import outputs
import pipeline
import slice.pipeline as sp
from analytics import db as views
from api.main import job_store
from archive import db, keep, upkeep
from core.config import get_settings
from core.models import JobRecord, JobStatus, YoutubeUpload
from core.registry import SETTINGS
from decide import topics
from ledger import audit
from publish import describe, experiments, series, thumbnail
from publish import settings as publishing
from reels import fix
from slice.captions import Cue
from tests import test_publish as posting
from tests.contract_check import check_input
from tests.never_post_list import FROM_THE_PAGE
from tests.test_buddy import _call, _job, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_openings import _lines, _two_openings
from tests.test_pipeline import _make_job, _owner_clips, _scored_meeting
from tests.test_reel_fix import Studio, _reel_job
from tests.test_topic_select import cfg, moment, plain, segs

ANN = audit.Who("Ann", "page")
TEAM = "Garden Robots Meeting"
VALUES = {"title_style": ("topic_first", "meeting_date"), "shorts_hook_seconds": (0, 2.5), "reel_caption_style": ("phrase", "phrase_active_word"),
          "reel_opening": ("claim", "question"), "shorts_style": ("reel", "new"), "full_opening": ("highlights", "best_moment"),
          "full_intro": ("first", "after_opening"), "thumbnail_mode": ("custom", "off")}


def _asked(key="title_style", **more) -> dict:
    a, b = VALUES[key]
    return {"experiment_id": str(uuid.uuid4()), "key": key, "arms": [{"arm": "A", "value": a}, {"arm": "B", "value": b}], "design": "alternate",
            "platforms": ["youtube"], "seed": 7, "max_items": 40, "ends_at": (datetime.now(UTC) + timedelta(days=60)).isoformat(),
            "reason": "See which is watched longer.", "source": "analysis", **more}


def begin(key="title_style", **more) -> str:
    """A running test, as another program starts it."""
    publishing.save({"outside_tests": True}, ANN)
    ask = _asked(key, **more)
    experiments.start(id=ask["experiment_id"], key=key, arms={a["arm"]: a["value"] for a in ask["arms"]}, design=ask["design"],
                      platforms=ask["platforms"], format=ask.get("format"), seed=ask["seed"], max_items=ask["max_items"],
                      ends_at=datetime.fromisoformat(ask["ends_at"]), reason=ask["reason"], source=ask["source"], caller="growth")
    return ask["experiment_id"]


@pytest.fixture(autouse=True)
def team():
    series.set_row("garden robots", label="Garden Robots", tier="public")


def _tests(job_id: str, title=TEAM) -> experiments.JobTests:
    folder = get_settings().jobs_dir / job_id
    return experiments.for_job(JobRecord(job_id=job_id, status=JobStatus.QUEUED, title=title), folder)


def _items() -> list[dict]:
    with db.connect() as con:
        return db.rows(con, "SELECT * FROM experiment_item ORDER BY at, job_id, idx")


def _state(id_: str) -> str:
    return next(t["state"] for t in experiments.listed() if t["experiment_id"] == id_)


# ------------------------------------------------------------------ which side


@pytest.mark.parametrize("seed", range(6))
def test_forty_shorts_are_split_twenty_and_twenty(seed):
    """Meetings with one, two or three Shorts, in any order: the sides are never more than one apart, two Shorts of one
    meeting always have both, and no video ever has two sides."""
    id_, chance = begin("shorts_hook_seconds", seed=seed), Random(seed)
    given = []
    for n in range(40):
        tests = _tests(f"job-{n}")
        inside = [tests.give("short", k + 1) for k in range(chance.choice((1, 1, 2, 3)))]
        if None not in inside and len(inside) > 1:
            assert {inside[0].arm, inside[1].arm} == {"A", "B"}
        given += [side.arm for side in inside if side]
        count = Counter(given)
        assert abs(count["A"] - count["B"]) <= 1
    assert Counter(given) == {"A": 20, "B": 20} and _state(id_) == "full"
    items = _items()
    assert len({(i["job_id"], i["kind"], i["idx"]) for i in items}) == len(items) == 40
    assert {i["arm"]: json.loads(i["value"]) for i in items} == {"A": 0, "B": 2.5}
    assert _tests("job-after").give("short", 1) is None  # new videos are made as the setting says


def test_the_first_side_of_a_pair_is_chance_and_the_same_seed_gives_the_same_sides():
    firsts = []
    for seed in range(20):
        begin("title_style", seed=seed)
        firsts.append(_tests(f"first-{seed}").give("full").arm)
        publishing.save({"outside_tests": False}, ANN)
    assert set(firsts) == {"A", "B"}
    rows = [{"arm": "A", "applied": 1, "job_id": "x"}, {"arm": "B", "applied": 1, "job_id": "y"}]
    assert len({experiments._next_arm(rows, "7", "z", "short") for _ in range(5)}) == 1


def test_long_videos_are_paired_from_meeting_to_meeting():
    begin("reel_opening", format="topic")
    first, second = _tests("m1"), _tests("m2")
    one, two = first.give("topic", 1), first.give("topic", 2)
    assert one.arm == two.arm and second.give("topic", 1).arm != one.arm


def test_a_video_keeps_its_side_whatever_happens_later():
    id_ = begin("shorts_hook_seconds")
    side = _tests("m1").give("short", 1)
    publishing.save({"shorts_hook_seconds": 4}, ANN)  # ends the test
    assert _state(id_) == "stopped"
    assert _tests("m1").give("short", 1) == side  # the job is started once more
    assert experiments.cfg_of("m1", "short", 1).shorts_hook_seconds == side.value
    assert experiments.cfg_of("m2", "short", 1).shorts_hook_seconds == 4 == publishing.current().shorts_hook_seconds
    begin("reel_caption_style")
    assert _tests("m1").give("short", 1) == side  # and never goes into a second test
    assert _tests("m3").give("short", 1).key == "reel_caption_style"


def test_a_job_takes_part_in_the_tests_of_the_moment_it_started():
    before = _tests("early")
    begin("shorts_hook_seconds")
    assert before.give("short", 1) is None and _tests("early").give("short", 1) is None
    publishing.forget_job(get_settings().jobs_dir / "early")
    assert _tests("early").give("short", 1) is not None


@pytest.mark.parametrize("title", ["Operations team meeting", "Solar Kites Meeting", "A talk"])
def test_only_videos_for_everyone_take_part(title):
    series.set_row("solar kites", label="Solar Kites", tier="archive")
    begin("title_style")
    assert _tests("m1", title).give("full") is None and _items() == []


def test_a_test_ends_on_its_last_day():
    id_ = begin("title_style")
    with db.connect() as con:
        con.execute("UPDATE experiment SET ends_at=?", (db.stamp(datetime.now(UTC) - timedelta(minutes=1)),))
    assert _tests("m1").give("full") is None and _state(id_) == "ended"
    begin("full_opening")  # the next one may start


# ------------------------------------------------------------------ starting one, through the contract


def _start(client, hub, **more):
    ask = _asked(more.pop("key", "title_style"), **more)
    check_input("media.editing.v1", "start_experiment", ask)
    return ask, _call(client, hub, "start_experiment", ask)


def _code(answer) -> str:
    return answer.json()["error_code"] if "error_code" in answer.json() else answer.json()["error"]["code"]


def test_another_program_needs_the_owners_yes(client, hub):
    _, refused = _start(client, hub)
    assert refused.status_code == 403 and "Let other programs run tests" in refused.text and experiments.listed() == []
    publishing.save({"outside_tests": True, "outside_allowed_keys": ["shorts_style"]}, ANN)
    _, refused = _start(client, hub)
    assert refused.status_code == 403 and "Title style" in refused.text  # not on the owner's list
    offered = {s["key"]: s for s in _call(client, hub, "list_settings").json()["result"]["settings"]}
    assert offered["shorts_style"]["testable"] and not offered["title_style"]["testable"]


def test_a_test_starts_once_and_is_listed(client, hub):
    publishing.save({"outside_tests": True}, ANN)
    ask, first = _start(client, hub)
    assert first.status_code == 200 and first.json()["result"]["state"] == "running"
    assert _call(client, hub, "start_experiment", ask).json()["result"] == first.json()["result"]  # the answer got lost
    assert _call(client, hub, "start_experiment", {**ask, "seed": 8}).status_code == 409
    _, second = _start(client, hub, key="full_opening")
    assert second.status_code == 409 and "One at a time" in second.text
    assert _start(client, hub, key="reel_caption_style")[1].status_code == 200  # about other videos
    [mine] = [t for t in _call(client, hub, "list_experiments").json()["result"]["experiments"] if t["key"] == "title_style"]
    assert (mine["format"], mine["state"], mine["items_a"], mine["items_b"], mine["stopped_reason"]) == ("full", "running", 0, 0, None)
    assert mine["arms"] == ask["arms"]


@pytest.mark.parametrize(("more", "words"), [
    ({"key": "title_style", "design": "crossed"}, "only the design alternate"),
    ({"key": "title_style", "platforms": ["youtube", "tiktok"]}, "on YouTube only"),
    ({"key": "title_style", "format": "short"}, "not about Shorts"),
    ({"key": "shorts_hook_seconds", "arms": [{"arm": "A", "value": 0}, {"arm": "B", "value": 4}]}, "these two only"),
    ({"key": "title_style", "arms": [{"arm": "A", "value": "meeting_date"}, {"arm": "B", "value": "meeting_date"}]}, "the same value"),
    ({"key": "title_style", "ends_at": "2026-01-01T00:00:00+00:00"}, "over before it begins"),
])
def test_what_can_not_be_tested_is_said_in_words(client, hub, more, words):
    publishing.save({"outside_tests": True}, ANN)
    _, answer = _start(client, hub, **more)
    assert answer.status_code == 400 and words in answer.text, answer.text
    assert experiments.listed() == []


@pytest.mark.parametrize(("key", "settings", "words"), [
    ("reel_caption_style", {"shorts_style": "new"}, "reel look"), ("full_intro", {"full_opening": "none"}, "no intro or no opening"),
    ("shorts_style", {"shorts_per_meeting": 0}, "No Shorts are made"), ("title_style", {"autopilot_privacy": "unlisted"}, "for everyone"),
])
def test_a_test_nobody_could_see_is_refused(client, hub, key, settings, words):
    publishing.save({"outside_tests": True, **settings}, ANN)
    _, answer = _start(client, hub, key=key)
    assert answer.status_code == 409 and words in answer.text, answer.text


def test_everything_that_can_be_tested_knows_its_videos():
    assert {key for key, s in SETTINGS.items() if s.testable} == set(experiments.FORMATS) == set(VALUES)
    for key in experiments.FORMATS:
        begin(key)
        publishing.save({"outside_tests": False}, ANN)
    assert set(experiments.FORMATS) | {"topic_min_score", "shorts_min_own_score", "hashtags_max"} == set(publishing.DEFAULTS.outside_allowed_keys)


# ------------------------------------------------------------------ stopping one


def test_a_person_who_changes_the_setting_stops_its_test(client):
    id_ = begin("title_style")
    client.headers.update(FROM_THE_PAGE)
    assert client.patch("/publishing/settings", json={"changes": {"hashtags_max": 3}, "expected": {}}).status_code == 200
    assert _state(id_) == "running"  # another setting
    assert client.patch("/publishing/settings", json={"changes": {"title_style": "meeting_date"}, "expected": {}}).status_code == 200
    [test] = experiments.listed()
    assert test["state"] == "stopped" and test["stopped_reason"] == "setting_changed"
    said = client.get("/audit").json()["changes"][0]
    assert said["text"] == "A test was stopped, because the setting was changed: Title style"


def test_taking_a_change_back_stops_it_too():
    publishing.save({"title_style": "meeting_date"}, ANN)
    entry = audit.last_change("title_style")
    id_ = begin("title_style")
    publishing.undo(entry, ANN)
    assert _state(id_) == "stopped"


def test_the_owner_ends_all_tests_with_one_switch():
    ids = [begin("title_style"), begin("shorts_style")]
    publishing.save({"outside_allowed_keys": ["title_style"]}, ANN)
    assert [_state(i) for i in ids] == ["running", "stopped"]
    publishing.save({"outside_tests": False}, ANN)
    assert _state(ids[0]) == "stopped"


def _stop(client, hub, id_, keep=None, **kw):
    return _call(client, hub, "stop_experiment", {"experiment_id": id_, "keep": keep, "reason": "We know enough."}, **kw)


def test_the_program_that_started_it_stops_it_and_keeps_the_winner(client, hub):
    id_ = begin("title_style")
    _tests("m1").give("full")
    assert _stop(client, hub, id_).status_code == 403  # the caller of these tests is another program
    done = _stop(client, hub, id_, "B", sub="buddy:growth").json()["result"]
    assert done == {"experiment_id": id_, "state": "stopped", "items_a": done["items_a"], "items_b": 1 - done["items_a"], "kept": "meeting_date"}
    assert publishing.current().title_style == "meeting_date"
    last = audit.last_change("title_style")
    assert (last["by"], last["where"], last["reason"]) == ("growth", "program", "We know enough.")
    assert _stop(client, hub, id_, "B", sub="buddy:growth").json()["result"] == done  # once more: nothing changes
    assert _stop(client, hub, "no-such-test", sub="buddy:growth").status_code == 404


def test_the_winner_never_goes_over_what_a_person_chose(client, hub):
    id_ = begin("shorts_hook_seconds")
    publishing.save({"shorts_hook_seconds": 3}, ANN)
    assert _stop(client, hub, id_, "A", sub="buddy:growth").status_code == 409
    assert publishing.current().shorts_hook_seconds == 3
    other = begin("title_style")
    publishing.save({"outside_allowed_keys": ["shorts_style"]}, ANN)
    assert _stop(client, hub, other, "B", sub="buddy:growth").status_code == 403
    assert publishing.current().title_style == "topic_first"


def test_the_page_shows_who_started_it_and_a_person_stops_it(client):
    begin("shorts_hook_seconds")
    _tests("m1").give("short", 1)
    [test] = client.get("/tests").json()["tests"]
    assert test["what"] == "Hook card seconds" and test["by"] == "growth" and test["running"] and test["videos"] == "Shorts"
    assert sorted((s["value"], s["count"]) for s in test["sides"]) in ([("0 seconds", 0), ("2.5 seconds", 1)], [("0 seconds", 1), ("2.5 seconds", 0)])
    client.headers.update(FROM_THE_PAGE)
    ask = {"action": "stop_test", "input": {"test": test["id"]}}
    told = client.post("/console/run", json={**ask, "preview": True}).json()
    assert told["risk"] == 1 and "stops after 1 video" in told["effect_text"]
    done = client.post("/console/run", json={**ask, "preview": False}).json()
    assert done["done"] and not client.get("/tests").json()["tests"][0]["running"]
    assert client.post("/console/run", json={**ask, "preview": True}).status_code == 409


# ------------------------------------------------------------------ the video is really made like that


def _run(monkeypatch, job_id, *, calls=None, lines=None, title=TEAM, **result):
    """One meeting through the pipeline, with drawn-up renderers that give back the look they were asked for."""
    _scored_meeting(monkeypatch, calls if calls is not None else [])
    looks, plain = {}, outputs.render_short_clip

    def short(source, flac, clip, *args, style, look, **kw):
        looks[clip.index] = (style, look, clip)
        made = plain(source, flac, clip, *args)
        made.style, made.plan, made.hook_text = style, {"hook": "A hook"}, "A hook"
        made.cues = [Cue(0, 1, "a", (Cue(0, 1, "a"),))]
        for name, value in result.items():
            setattr(made, name, value)
        return made

    monkeypatch.setattr(outputs, "render_short_clip", short)
    job = _make_job(job_id, native_transcript_path="t.vtt", title=title)
    job_store.create(job)
    pipeline.run_pipeline(job, job_store.update)
    assert job.status == JobStatus.DONE, job.error
    return job, looks


def _of(job_id: str, kind="short") -> dict[int, dict]:
    with db.connect() as con:
        return {v["idx"]: v for v in db.rows(con, "SELECT * FROM video WHERE job_id=? AND kind=?", job_id, kind)}


@pytest.mark.parametrize(("key", "read"), [
    ("shorts_hook_seconds", lambda style, look: look.hook_seconds), ("reel_caption_style", lambda style, look: look.caption_style),
    ("shorts_style", lambda style, look: style)])
def test_two_shorts_of_one_meeting_get_both_sides_and_are_made_like_that(monkeypatch, key, read):
    publishing.save({"second_reel_min_own_score": 0, "second_reel_max_gap": 10})
    id_ = begin(key)
    job, looks = _run(monkeypatch, "job-sides")
    kept = _of(job.job_id)
    assert set(kept) == {1, 2} == set(looks) and {v["arm"] for v in kept.values()} == {"A", "B"}
    for index, video in kept.items():
        style, look, _ = looks[index]
        assert read(style, look) == dict(zip("AB", VALUES[key], strict=True))[video["arm"]] and video["experiment_id"] == id_
    assert _of(job.job_id, "full")[0]["arm"] is None


@pytest.mark.parametrize(("key", "made"), [
    ("shorts_style", {"style": "classic"}), ("reel_caption_style", {"cues": [Cue(0, 1, "a")]}),
    ("shorts_hook_seconds", {"hook_text": "", "plan": None})])
def test_a_short_that_can_not_show_the_difference_leaves_the_test(monkeypatch, key, made):
    begin(key, max_items=2)
    job, _ = _run(monkeypatch, "job-other", **made)
    assert all(v["arm"] is None and v["experiment_id"] is None for v in _of(job.job_id).values())
    assert all(not i["applied"] and i["why"] for i in _items())
    [test] = experiments.listed()
    assert test["state"] == "running" and test["items_a"] + test["items_b"] == 0  # its place is free again


@pytest.mark.parametrize("key", ["full_opening", "full_intro"])
def test_full_videos_are_put_together_as_their_side_says(monkeypatch, key):
    _owner_clips()
    publishing.save({"highlights_file_enabled": False})
    begin(key)
    orders = {"highlights": "intro+highlights+card+cleaned+outro", "best_moment": "intro+opening+card+cleaned+outro",
              "first": "intro+highlights+card+cleaned+outro", "after_opening": "highlights+intro+card+cleaned+outro"}
    sides = {}
    for n in range(4):
        job, _ = _run(monkeypatch, f"job-{n}")
        video = _of(job.job_id, "full")[0]
        sides[n] = video["arm"]
        value = dict(zip("AB", VALUES[key], strict=True))[video["arm"]]
        assert (get_settings().jobs_dir / job.job_id / job.artifacts["final.mp4"].path).read_bytes() == b"mp4:" + orders[value].encode()
    assert Counter(sides.values()) == {"A": 2, "B": 2} and sides[0] != sides[1] and sides[2] != sides[3]


def test_a_full_video_that_has_no_such_opening_is_left_out_before_it_gets_a_side(monkeypatch):
    begin("full_opening")
    monkeypatch.setattr(pipeline, "_opening", lambda job, cfg, *a, **k: pipeline._Opening("none" if cfg.full_opening == "best_moment" else cfg.full_opening))
    job, _ = _run(monkeypatch, "job-none")
    assert _items() == [] and _of(job.job_id, "full")[0]["arm"] is None


def test_a_short_opens_on_the_claim_or_on_the_question(monkeypatch):
    begin("reel_opening")
    lines = _lines(question={21})
    moment = _two_openings(lines)
    tests, cfg = _tests("m1"), publishing.effective()
    ways = pipeline._both_openings(tests, [moment], lines, cfg, None, None, None, 240.0)[moment.id]
    assert ways["claim"].start == lines[23].start and ways["question"].start == lines[21].start and ways["question"].opens_on == "question"
    # a moment without a question is no test of it, and gets no side
    assert pipeline._both_openings(tests, [_two_openings(_lines())], _lines(), cfg, None, None, None, 240.0) == {}
    assert tests.compares("short", "reel_opening", "question") and not _tests("m2", "A talk").compares("short", "reel_opening")

    made = {}

    def short(source, flac, clip, media, words, out_path, *a, **kw):
        made[clip.index] = clip
        return sp.ShortResult(clip, out_path, out_path, 25, 30.0, 1, style="reel")

    monkeypatch.setattr(outputs, "render_short_clip", short)
    publishing.save({"checks_on": False, "shorts_end_card": False})
    for n in (1, 2):  # two meetings, a pair
        inp = SimpleNamespace(job_dir=get_settings().jobs_dir / f"p{n}", source=None, media=None, words=[], title="", recording_type=None,
                              job_id=f"p{n}", reel_plan=None, critic=None, private=[], shorts=[ways["claim"].model_copy(update={"index": 1})],
                              spares=[], shorts_most=1, tests=_tests(f"p{n}"), openings={moment.id: ways})
        out = SimpleNamespace(shorts=[], artifacts={}, warnings=[], no_short_reason="", refused=[])
        outputs._render_shorts(inp, out, publishing.looks().shorts, None, get_settings().jobs_dir, None, lambda *a: pytest.fail(str(a)), None)
        side = experiments.side_of(f"p{n}", "short", 1)
        assert made[1].start == ways[side.value].start and made[1].index == 1
    assert {i["arm"] for i in _items()} == {"A", "B"}


def test_topic_videos_open_on_their_side_too():
    begin("reel_opening", format="topic")
    lines = [{**s, "text": "Why is that?" if i == 114 else "So it is."} for i, s in enumerate(segs())]
    both = moment(0, 400, 1000, peak_index=117, short_start=464.0, openings=[(464.0, 9.0), (456.0, 6.0)])
    whole, chapters = plain()
    seen = {}
    for n, best in enumerate((both, both, both.model_copy(update={"openings": []}))):
        tests = _tests(f"m{n}")

        def opening_of(number, has_both, tests=tests):
            tests.give("topic", number, lambda key: key != "reel_opening" or has_both)
            return tests.cfg("topic", number).reel_opening

        [cut] = topics.pick_cuts(whole, chapters, [best], cfg(reel_opening="auto"), segments=lines, opening_of=opening_of)
        side = experiments.side_of(f"m{n}", "topic", 1)
        seen[n] = side and side.arm
        assert cut.open_span[0] == (456.0 if side and side.value == "question" else 464.0)
    assert {seen[0], seen[1]} == {"A", "B"} and seen[2] is None  # the last one has only one line to open on
    _tests("m0").after_topics([{"file": "topic/topic_01.mp4", "open_s": 15.0}])
    _tests("m1").after_topics([{"file": "topic/topic_01.mp4", "open_s": 0.0}])  # it lost its opening on the way
    assert [bool(i["applied"]) for i in _items()] == [True, False]


def test_the_re_rank_is_asked_for_the_question_only_when_a_test_needs_it(monkeypatch):
    asked = []
    for job_id in ("without", "with"):
        _scored_meeting(monkeypatch, [])
        plain = pipeline.rerank_moments
        monkeypatch.setattr(pipeline, "rerank_moments", lambda *a, plain=plain, **k: asked.append(k.get("question", False)) or plain(*a, **k))
        job = _make_job(job_id, native_transcript_path="t.vtt", title=TEAM)
        pipeline.run_pipeline(job, lambda j: None)
        begin("reel_opening") if job_id == "without" else None
    assert asked == [False, True]


# ------------------------------------------------------------------ the video is really posted like that


def _post(client, job_id, title=None):
    """The page's button: with the title it suggests, or one that was typed."""
    title = title or client.get(f"/jobs/{job_id}/publish").json()["full"]["title"]
    answer = client.post(f"/jobs/{job_id}/publish", json={"privacy": "public", "title": title})
    assert answer.status_code == 200, answer.text


def _full_job(job_id: str) -> JobRecord:
    job = _job(job_id, title=TEAM)
    folder = get_settings().jobs_dir / job_id
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["highlights"] = [{"final_at_s": 1.0, "source_start": 0, "source_end": 20, "title": f"How the soil sensor number {job_id[-1]} wakes the pump",
                               "text": f"how the soil sensor number {job_id[-1]} wakes the pump every morning"}]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return job


def test_a_full_video_goes_up_with_the_title_of_its_side(client, monkeypatch):
    posting._connect_fake_channel()
    publishing.save({"scheduled": False, "ai_descriptions": False})
    begin("title_style")
    fake = posting.FakeYoutube(monkeypatch)
    for n in (1, 2):
        job = _full_job(f"job-{n}")
        side = _tests(job.job_id).give("full")
        _post(client, job.job_id)
        title = fake.uploads[-1]["title"]
        assert ("soil sensor" in title) == (side.value == "topic_first"), title
        [row] = [v for v in _of(job.job_id, "full").values()]
        assert (row["arm"], row["title_style"]) == (side.arm, side.value)
        seen = views.get_video(row["video_id"])
        assert (seen["arm"], seen["experiment_id"], seen["title_style"]) == (side.arm, side.experiment_id, side.value)
    assert {i["arm"] for i in _items()} == {"A", "B"}


def test_a_title_a_person_typed_is_no_side(client, monkeypatch):
    posting._connect_fake_channel()
    publishing.save({"scheduled": False, "ai_descriptions": False})
    begin("title_style")
    fake = posting.FakeYoutube(monkeypatch)
    _tests(_full_job("job-1").job_id).give("full")
    _post(client, "job-1", title="My own title")
    assert fake.uploads[-1]["title"] == "My own title"
    assert _of("job-1", "full")[0]["arm"] is None and _items()[0]["why"] == "a person gave it another title"
    _job("job-2", title=TEAM)  # nothing in it to make a title of
    (get_settings().jobs_dir / "job-2" / "chapters.json").write_text("{}")
    job = job_store.get("job-2")
    job.chapters_path = None
    job_store.update(job)
    monkeypatch.setattr(describe, "_title_candidates", lambda job, label=None: [])
    _tests("job-2").give("full")
    _post(client, "job-2")
    assert _items()[1]["why"] == "there was no topic for its title"


def test_the_picture_follows_the_side_and_one_that_was_refused_does_not_count():
    begin("thumbnail_mode")
    wants = {}
    for n in (1, 2):
        job = _job(f"job-{n}", title=TEAM)
        job.youtube_status, job.youtube_url, job.youtube_video_id = "published", f"https://youtu.be/v{n}", f"v{n}"
        job_store.update(job)
        side = _tests(job.job_id).give("full")
        keep.keep(job)
        upload = SimpleNamespace(job_id=job.job_id, kind="full", index=None, video_id=f"v{n}")
        wants[side.value] = (n, thumbnail._wants_ours(upload, publishing.current()))
        cfg = experiments.cfg_of(job.job_id, "full", 0)
        assert thumbnail.arm(job, "full", SimpleNamespace(topic=TEAM, key=str(n)), upload, cfg) == ("custom" if side.value == "custom" else "auto")
    assert wants["custom"][1] is True and wants["off"][1] is False
    n = wants["custom"][0]
    thumbnail._settle(f"v{n}", "full", "custom_failed")
    assert experiments.side_of(f"job-{n}", "full", 0) is None and _of(f"job-{n}", "full")[0]["arm"] is None
    thumbnail._settle(f"v{n}", "full", "custom")  # it worked the second time
    assert experiments.side_of(f"job-{n}", "full", 0) is not None and _of(f"job-{n}", "full")[0]["arm"]


# ------------------------------------------------------------------ leaving


def test_a_video_that_is_never_posted_gives_its_place_to_another():
    begin("title_style", max_items=2)
    first, second = _tests("gone").give("full"), _tests("here").give("full")
    assert first.arm != second.arm and experiments.listed()[0]["state"] == "full"
    upkeep.run()
    assert all(i["applied"] for i in _items())  # it may still be edited or wait for a person
    with db.connect() as con:
        con.execute("UPDATE experiment_item SET at=?", (db.stamp(datetime.now(UTC) - timedelta(days=2)),))
    (get_settings().jobs_dir / "gone" / experiments.TESTS_FILE).unlink()
    (get_settings().jobs_dir / "gone").rmdir()
    upkeep.run()
    assert experiments.side_of("gone", "full", 0) is None and experiments.side_of("here", "full", 0) == second
    assert experiments.listed()[0]["state"] == "running"
    assert _tests("next").give("full").arm == first.arm  # the side that is short of one


def test_a_reel_a_person_changed_leaves_only_when_the_side_is_changed(monkeypatch):
    Studio(monkeypatch)
    job = _reel_job("fix-1")
    job.title = TEAM
    job.zoom_meeting = {"topic": TEAM}
    job_store.update(job)
    begin("shorts_style")
    folder = get_settings().jobs_dir / "fix-1"
    tests = experiments.for_job(job, folder)
    with db.connect() as con:
        con.execute("UPDATE experiment SET arms=?", (json.dumps({"A": "reel", "B": "reel"}),))
    assert tests.give("short", 1).value == "reel"
    fix.make(fix.plan("fix-1:short_01", fix.Wish(takeaway="The page feels quick now")))
    assert experiments.side_of("fix-1", "short", 1) is not None
    fix.make(fix.plan("fix-1:short_01", fix.Wish(look="new")))
    assert experiments.side_of("fix-1", "short", 1) is None and _items()[0]["why"] == "a person changed it"


def test_the_side_travels_with_the_video_and_the_reel(client, hub):
    job = _job("pub-1", title=TEAM)
    job.youtube_shorts = {1: YoutubeUpload(status="published", video_id="vs1", url="https://youtu.be/vs1")}
    job_store.update(job)
    id_ = begin("shorts_style")
    side = _tests("pub-1").give("short", 1)
    keep.keep(job)
    with views.connect() as con:
        views.upsert_video(con, "vs1", ours=1, kind="short", job_id="pub-1", published_at="2026-12-01T10:00:00Z", privacy="public")
        views.upsert_snapshot(con, "vs1", "2026-12-02", 5, 1, 0)
    [video] = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    assert (video["experiment_id"], video["arm"]) == (id_, side.arm)
    reels = {r["reel_id"]: r for r in _call(client, hub, "list_reels").json()["result"]["reels"]}
    assert (reels["pub-1:short_01"]["experiment_id"], reels["pub-1:short_01"]["arm"]) == (id_, side.arm)
    assert reels["pub-1:short_02"]["experiment_id"] is None


def test_an_error_in_the_book_of_tests_never_stops_a_video(monkeypatch):
    begin("shorts_style")
    monkeypatch.setattr(experiments, "_get", lambda *a: (_ for _ in ()).throw(RuntimeError("disk gone")))
    tests = _tests("m1")
    assert tests.give("short", 1) is None and not tests.compares("short", "shorts_style")
    monkeypatch.setattr(experiments, "_running", lambda: (_ for _ in ()).throw(RuntimeError("disk gone")))
    assert _tests("m2").of == {}
    publishing.save({"shorts_style": "new"}, ANN)
    assert publishing.current().shorts_style == "new"


# ------------------------------------------------------------------ a test that is full


def test_a_full_test_can_be_stopped_and_stays_stopped(client, hub):
    id_ = begin("title_style", max_items=2)
    sides = {j: _tests(j).give("full") for j in ("m1", "m2")}
    assert all(sides.values()) and _state(id_) == "full"
    assert _stop(client, hub, id_, "B", sub="buddy:growth").json()["result"]["state"] == "stopped"
    assert _state(id_) == "stopped" and publishing.current().title_style == "meeting_date"
    experiments.leave("m1", "full", 0, "it was never posted")
    assert _state(id_) == "stopped" and _tests("m4").give("full") is None


def test_a_person_stops_a_full_test():
    id_ = begin("title_style", max_items=2)
    assert _tests("m1").give("full") and _tests("m2").give("full")
    experiments.stop_by_person(id_, ANN)
    assert _state(id_) == "stopped"
    with pytest.raises(experiments.No):
        experiments.stop_by_person(id_, ANN)


def test_a_full_test_goes_on_only_while_the_owner_allows_it():
    id_ = begin("title_style", max_items=2)
    tests = [_tests(j) for j in ("m1", "m2", "m3")]
    assert tests[0].give("full") and tests[1].give("full")
    publishing.save({"outside_tests": False}, ANN)
    experiments.leave("m1", "full", 0, "it was never posted")
    assert _state(id_) == "full" and tests[2].give("full") is None


def test_a_video_that_comes_back_needs_a_free_place():
    id_ = begin("title_style", max_items=2)
    tests = {j: _tests(j) for j in ("m1", "m2", "m3")}
    assert tests["m1"].give("full") and tests["m2"].give("full")
    experiments.leave("m1", "full", 0, "it was not made")
    assert _state(id_) == "running" and tests["m3"].give("full") and _state(id_) == "full"
    assert tests["m1"].give("full") is None and experiments.side_of("m1", "full", 0) is None
    assert sum(i["applied"] for i in _items()) == 2
    experiments.leave("m3", "full", 0, "it was not made")
    assert tests["m1"].give("full") and _state(id_) == "full"  # and the last free place ends it again


def test_an_id_in_capitals_is_answered_as_it_was_sent():
    sent = str(uuid.uuid4()).upper()
    assert begin("title_style", experiment_id=sent) == sent
    assert [t["experiment_id"] for t in experiments.listed()] == [sent]
    side = _tests("m1").give("full")
    assert side.experiment_id == sent and experiments.columns("m1", "full")["experiment_id"] == sent
    assert experiments.find(sent.lower())["id"] == sent


def test_the_pictures_of_topic_videos_are_asked_for_by_their_own_numbers(monkeypatch, tmp_path):
    """Topic 1 could not be made, and topic 2 is on the side with our own picture."""
    import deliver

    publishing.save({"thumbnail_mode": "off"}, ANN)
    started = []
    monkeypatch.setattr("slice.profile.probe_header", lambda path: started.append(path) or 1 / 0)
    sides = SimpleNamespace(cfg=lambda kind, n, base: SimpleNamespace(thumbnail_mode="custom" if n == 2 else "off"))
    job = JobRecord(job_id="m1", status=JobStatus.QUEUED, title=TEAM)
    deliver._topic_thumbnails(job, tmp_path, "a.mp4", [{"file": "topic/topic_02.mp4"}], sides)
    assert started
    deliver._topic_thumbnails(job, tmp_path, "a.mp4", [{"file": "topic/topic_01.mp4"}], sides)
    assert len(started) == 1
