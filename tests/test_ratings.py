# ruff: noqa: F811  (the fixtures come from test_buddy)
"""The owner's thumbs: kept with the reel for good, shown to the AI at the next pick, and
compared with the second opinion. And what the archive keeps of how each video was made."""

import json

import pytest

import api.main as api_main
import pipeline as pipeline_module
from api.jobs import job_store
from api.queue import delete_job_files
from archive import db, keep, ratings
from core.config import get_settings
from core.models import Moment, SegmentJudgment
from decide.gemini_client import RerankResult, rerank_moments
from publish import series
from publish import settings as pub_settings
from tests.never_post_list import list_only
from tests.test_buddy import _call, _job, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_quality_bar import _manifest, _rerank, _run, shorts  # noqa: F401  (a fixture)
from tests.test_reel_storyboard import FakeCaller


def _reel(reel_id):
    with db.connect() as con:
        return db.get(con, "reel", reel_id)


def _change(job_id, number=1, **fields):
    """Change the manifest row of a Short, as another edit would leave it."""
    path = get_settings().jobs_dir / job_id / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["shorts"][number - 1].update(fields)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _rate(client, reel_id, rating, reason=None, code=200):
    r = client.post(f"/reels/{reel_id}/rating", json={"rating": rating, "reason": reason})
    assert r.status_code == code, r.text
    return r.json()


# ------------------------------------------------------------------ rating


def test_a_rating_is_kept_also_when_the_job_is_gone(client):
    _job("pub-1")
    body = _rate(client, "pub-1:short_01", "good")
    assert (body["rated"], body["good"]) == (1, 1)
    _rate(client, "pub-1:short_02", "bad", "boring_start")
    assert (_reel("pub-1:short_02")["rating"], _reel("pub-1:short_02")["rating_reason"]) == ("bad", "boring_start")
    delete_job_files(job_store, "pub-1")
    listed = {r["reel_id"]: (r["rating"], r["reason"]) for r in client.get("/reels/ratings").json()["reels"]}
    assert listed == {"pub-1:short_01": ("good", None), "pub-1:short_02": ("bad", "boring_start"), "pub-1:short_03": (None, None)}
    _rate(client, "pub-1:short_01", None)  # taken back
    assert _reel("pub-1:short_01")["rating"] is None and _reel("pub-1:short_01")["rated_at"] is None


def test_not_good_needs_one_of_the_reasons(client):
    _job("pub-1")
    assert "Say why" in _rate(client, "pub-1:short_01", "bad", code=400)["detail"]
    _rate(client, "pub-1:short_01", "bad", "ugly", code=400)
    _rate(client, "nobody:short_01", "good", code=404)
    assert client.post("/reels/pub-1:short_01/rating", json={"rating": "great"}).status_code == 422
    reasons = {r["key"] for r in client.get("/reels/ratings").json()["reasons"]}
    assert reasons == {"boring_start", "needs_context", "wrong_cut", "wrong_name", "not_for_outsiders"}


def test_the_reels_of_one_job(client):
    _job("pub-1")
    _job("pub-2")
    body = client.get("/reels/ratings", params={"job_id": "pub-2"}).json()
    assert {(r["job_id"], r["index"]) for r in body["reels"]} == {("pub-2", k) for k in (1, 2, 3)}
    assert len(client.get("/reels/ratings").json()["reels"]) == 6


def test_a_new_edit_of_the_same_moment_keeps_the_rating_and_another_moment_does_not(client):
    job = _job("pub-1")
    _rate(client, "pub-1:short_01", "good")
    _rate(client, "pub-1:short_02", "good")
    start = _reel("pub-1:short_02")["source_start"]
    _change("pub-1", 1, title="A better title")
    _change("pub-1", 2, source_start=start + 60.0)
    job_store.update(job)
    keep.catch_up()
    assert _reel("pub-1:short_01")["rating"] == "good" and _reel("pub-1:short_01")["title"] == "A better title"
    assert _reel("pub-1:short_02")["rating"] is None


# ------------------------------------------------------------------ what the picker is told


def _five_of_each(client):
    for n in range(1, 5):
        _job(f"pub-{n}", title="Gadget Lab Meeting")
        _change(f"pub-{n}", 1, title=f"Good number {n}", text=f"This is how part {n} works. And more.")
        _change(f"pub-{n}", 2, title=f"Bad number {n}")
        job_store.update(job_store.get(f"pub-{n}"))
        _rate(client, f"pub-{n}:short_01", "good")
        _rate(client, f"pub-{n}:short_02", "bad", "needs_context")
    with db.connect() as con:  # rated one after the other
        for n in range(1, 5):
            con.execute("UPDATE reel SET rated_at=? WHERE job_id=?", (f"2026-10-0{n}T10:00:00+00:00", f"pub-{n}"))


def test_the_last_three_good_and_three_bad_ones_become_examples(client):
    assert ratings.examples() == ""  # nothing rated: the question stays as it was
    _five_of_each(client)
    text = ratings.examples()
    lines = text.splitlines()
    assert lines[2:4] and sum(line.startswith("good:") for line in lines) == 3
    assert sum(line.startswith("not good, needs context:") for line in lines) == 3
    assert "Good number 4" in text and "Good number 2" in text and "number 1" not in text
    assert 'it opens with "This is how part 4 works."' in text
    pub_settings.save({"ratings_examples": 1})
    assert ratings.examples().count("number") == 2
    pub_settings.save({"use_ratings": False})
    assert ratings.examples() == ""


def test_nothing_of_a_private_meeting_or_with_a_private_word_is_an_example(client):
    _five_of_each(client)
    pub_settings.save({"private_words": "number 4"})
    assert "number 4" not in ratings.examples() and "Good number 1" in ratings.examples()  # the next one takes its place
    list_only(["Gadget Lab"])
    assert ratings.examples() == ""


def test_a_reel_with_a_line_marked_private_or_thrown_away_is_no_example(client, monkeypatch):
    _five_of_each(client)
    folder = get_settings().jobs_dir / "pub-4"
    monkeypatch.setattr(api_main.private_lines, "load", lambda f: {"lines": [{"id": "x"}] if f == folder else []})
    monkeypatch.setattr(api_main, "_private_view", lambda job: {
        "open": 0, "lines": [{"id": "x", "answer": "private", "action": "warn"}]})
    assert "number 4" in ratings.examples()
    assert client.post("/jobs/pub-4/private", json={"lines": ["x"], "answer": "private"}).status_code == 200
    assert "number 4" not in ratings.examples() and "part 4" not in ratings.examples()
    keep.catch_up()
    with db.connect() as con:
        assert db.get(con, "video", "pub-4", "short", 1)["first_line"] is None
    delete_job_files(job_store, "pub-4")  # nor when the job, which knew of the line, is gone
    assert "number 4" not in ratings.examples() and "Good number 3" in ratings.examples()
    keep.withdraw("pub-3")
    assert "number 3" not in ratings.examples() and "Good number 2" in ratings.examples()


def test_a_team_that_was_not_decided_yet_gives_no_example(client):
    _five_of_each(client)
    pub_settings.save({"series_mode": "allow_list"})
    assert ratings.examples() == ""
    series.set_row("Gadget Lab", label="Gadget Lab", tier="public")
    assert "Good number 4" in ratings.examples()


def test_the_examples_stand_in_the_question_which_moments_to_pick(client):
    _five_of_each(client)
    js = [SegmentJudgment(index=i, start=10.0 * i, end=10.0 * i + 9, text=f"Line {i}.", speaker="A", decision="keep") for i in range(6)]
    moment = Moment(id=0, start=0, end=29, first_index=0, last_index=2, score=8, category="concept")

    def asked(examples):
        caller = FakeCaller("{}", "{}")
        rerank_moments([moment], js, caller=caller, examples=examples)
        return caller.calls
    with_them = asked(ratings.examples())
    assert all("<rated>" in contents for _, contents, _ in with_them)
    assert with_them[0][1].index("Good number 4") < with_them[0][1].index("Line 0.")
    without = asked("")
    assert not any("<rated>" in contents for _, contents, _ in without)
    assert with_them[0][0] == without[0][0]  # the cached part of the question is the same


def test_the_pipeline_hands_them_over_and_a_broken_archive_stops_nothing(shorts, monkeypatch):
    seen = []

    def rerank(cands, judgments, **k):
        seen.append(k.get("examples"))
        return RerankResult(cands, True)
    monkeypatch.setattr(pipeline_module, "rerank_moments", rerank)
    monkeypatch.setattr(ratings, "examples", lambda: "<rated>one</rated>")
    _run("bar-1")
    monkeypatch.setattr(ratings, "examples", lambda: 1 / 0)
    _run("bar-2")
    assert seen == ["<rated>one</rated>", None]


# ------------------------------------------------------------------ the second opinion against the owner


def test_after_enough_ratings_the_page_offers_to_let_the_second_opinion_decide(client):
    pub_settings.save({"ratings_for_critic": 5})
    for n in range(1, 4):
        _job(f"pub-{n}")
        for k, state in ((1, "pass"), (2, "drop"), (3, "not_checked")):
            _change(f"pub-{n}", k, critic={"state": state, "percent": 80, "about": "the AI's own words"})
        job_store.update(job_store.get(f"pub-{n}"))
    for n in (1, 2):
        _rate(client, f"pub-{n}:short_01", "good")
        body = _rate(client, f"pub-{n}:short_02", "bad", "wrong_cut")
        _rate(client, f"pub-{n}:short_03", "good")  # nobody gave a second opinion: it does not count
    critic = body["critic"]
    assert (critic["compared"], critic["agreed"], critic["agreed_pct"], critic["enough"]) == (4, 4, 100, False)
    assert not critic["propose_decide"]
    critic = _rate(client, "pub-3:short_01", "bad", "boring_start")["critic"]  # it said pass
    assert (critic["compared"], critic["agreed"], critic["agreed_pct"], critic["enough"]) == (5, 4, 80, True)
    assert critic["propose_decide"]
    pub_settings.save({"critic_mode": "decide"})
    assert not client.get("/reels/ratings").json()["critic"]["propose_decide"]
    pub_settings.save({"critic_mode": "advise"})
    critic = _rate(client, "pub-3:short_02", "good")["critic"]  # it said drop: 4 of 6 is not much alike
    assert critic["enough"] and not critic["propose_decide"]


def test_only_a_signed_in_person_can_rate(client, monkeypatch):
    _job("pub-1")
    monkeypatch.setenv("HC_API_TOKEN", "secret-token")
    get_settings.cache_clear()
    assert client.post("/reels/pub-1:short_01/rating", json={"rating": "good"}).status_code == 401
    assert client.get("/reels/ratings").status_code == 401


# ------------------------------------------------------------------ how each video was made


def test_the_archive_keeps_how_each_video_was_made(shorts, monkeypatch):
    import outputs as outputs_module
    from quality import report, videos

    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    real = outputs_module.render_short_clip

    def made(*a, **k):
        result = real(*a, **k)
        result.boards, result.said = ["list", "number"], "This is the first line. This is the second."
        result.critic = {"state": "fix", "percent": 61, "marks": {"opening": 2}, "stops": [], "about": "not kept", "unclear": "nor this"}
        return result
    monkeypatch.setattr(outputs_module, "render_short_clip", made)
    monkeypatch.setattr(videos, "short", lambda *a: report.Report(measured={"lufs": -14.1, "cuts": 3}))
    ticks = iter(range(0, 100000, 7))
    monkeypatch.setattr(outputs_module.time, "monotonic", lambda: float(next(ticks)))
    job = _run()
    with db.connect() as con:
        row = db.get(con, "video", job.job_id, "short", 1)
        full = db.get(con, "video", job.job_id, "full", 0)
    assert (row["own_score"], row["on_camera_share"], row["look"], row["fell_back"]) == (9, 0.9, "reel", None)
    assert json.loads(row["critic"]) == {"state": "fix", "percent": 61, "marks": {"opening": 2}, "stops": []}
    assert row["first_line"] == "This is the first line." and json.loads(row["boards"]) == ["list", "number"]
    assert json.loads(row["checks"]) == {"lufs": -14.1, "cuts": 3, "found": []} and row["quality_state"] == "pass"
    assert set(json.loads(row["prompt_versions"])) == {"rerank", "reel", "critic"}
    assert row["render_s_per_s"] > 0 and full["render_s_per_s"] is not None
    assert _manifest(job)["prompt_versions"] == json.loads(full["prompt_versions"])


def test_a_new_render_replaces_the_notes_of_the_one_before(client):
    job = _job("pub-1")
    _change("pub-1", 1, quality_state="warn", quality_notes=["it is 2.0 LU quieter than it should be"], fell_back="black", style="new")
    job_store.update(job)
    keep.catch_up()
    _change("pub-1", 1, quality_state="pass", quality_notes=[], fell_back=None, style="reel")
    job_store.update(job)
    keep.catch_up()
    with db.connect() as con:
        row = db.get(con, "video", "pub-1", "short", 1)
    assert (row["quality_state"], row["fell_back"], row["look"]) == ("pass", None, "reel")
    assert json.loads(row["quality_notes"] or "[]") == []


def test_a_never_post_meeting_keeps_no_first_line(client):
    _job("pub-1", title="Gadget Lab Meeting")
    _change("pub-1", 1, text="Something that was said.")
    job_store.update(job_store.get("pub-1"))
    keep.catch_up()

    def line():
        with db.connect() as con:
            return db.get(con, "video", "pub-1", "short", 1)["first_line"]
    assert line() == "Something that was said."
    list_only(["Gadget Lab"])
    keep.private_text()
    assert line() is None


@pytest.mark.parametrize(("state", "shown", "allowed"), [("pass", "pass", True), ("warn", "warn", True), ("hold", "warn", False)])
def test_what_other_programs_are_told_of_the_checks(client, hub, state, shown, allowed):
    _job("pub-1")
    _change("pub-1", 1, quality_state=state, quality_notes=[] if state == "pass" else ["the picture is black for 1.0 s"])
    job_store.update(job_store.get("pub-1"))
    reels = {r["reel_id"]: r for r in _call(client, hub, "list_reels").json()["result"]["reels"]}
    assert _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]["allowed"] is allowed
    if allowed:
        assert reels["pub-1:short_01"]["quality"]["state"] == shown
    assert "rating" not in json.dumps(reels)
