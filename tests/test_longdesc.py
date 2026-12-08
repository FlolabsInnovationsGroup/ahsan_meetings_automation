"""The AI-written description body (publish/longdesc.py) and how describe.py uses it."""

import json
from types import SimpleNamespace

import pytest

from core.config import get_settings
from core.models import JobRecord, JobStatus
from publish import describe, longdesc
from publish import settings as pub_settings

CHAPTERS = [(0, "Highlights"), (120, "Session store on Redis"), (300, "Camera calibration"),
            (500, "Open questions"), (700, "Next steps")]
SAID = ("We moved the session store to Redis because the old store kept timing out under load. "
        "The camera calibration uses a checkerboard and runs every morning. ") * 3

GOOD = (
    "This video covers how the team moved its session store to Redis and how camera calibration now runs. "
    "It is useful for engineers who run services with sessions.\n\n"
    "What we cover:\n"
    "- Why the old session store timed out under load and what changed\n"
    "- How the checkerboard calibration runs every morning\n"
    "- What is still open after the move to Redis, and what comes next\n\n"
    "Key takeaways:\n"
    "- Timeouts went away after the move\n"
    "- Calibration is now a daily routine\n"
) + "- " + "Plain detail that fills out the point. " * 8 + "\n"


class FakeCaller:
    def __init__(self, text=GOOD, fail=False):
        self.text, self.fail, self.calls, self.systems, self.payloads = text, fail, 0, [], []
        self.usage = SimpleNamespace(as_dict=lambda: {"calls": self.calls, "prompt_tokens": 10 * self.calls,
                                                      "output_tokens": 5 * self.calls})

    def generate(self, system, payload, schema=None):
        self.calls += 1
        self.systems.append(system)
        self.payloads.append(payload)
        if self.fail:
            raise RuntimeError("boom")
        return SimpleNamespace(text=self.text)


def _job(job_id="l-1", said=SAID, title="Multi-modal perception team meeting") -> JobRecord:
    folder = get_settings().jobs_dir / job_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps({"job_id": job_id, "shorts": [], "highlights": []}), encoding="utf-8")
    (folder / "chapters.json").write_text(json.dumps(
        {"entries": [{"t": t, "title": n} for t, n in CHAPTERS]}), encoding="utf-8")
    if said:
        (folder / "transcript_clean.json").write_text(json.dumps(
            {"lines": [{"text": said, "section": "meeting", "speaker": "A", "start": 0, "end": 5}]}), encoding="utf-8")
    return JobRecord(job_id=job_id, status=JobStatus.DONE, title=title, meeting_date="2026-11-04")


@pytest.fixture(autouse=True)
def _no_posted(monkeypatch):
    monkeypatch.setattr(describe, "_posted_titles", lambda: set())


def _use(monkeypatch, caller):
    import decide.gemini_client as gc

    monkeypatch.setattr(gc, "make_caller", lambda: caller)
    return caller


def _body(job, caller, kind="full", text=SAID, title="Moving the session store"):
    return longdesc.body_for(job, kind=kind, index=1, title=title, team="Multi-modal perception", text=text,
                             chapters=["Session store on Redis"], caller=caller)


def test_prompt_carries_the_rules():
    system = longdesc.system_prompt("full")
    for needle in ("What we cover", "Key takeaways", "6 to 12", "2,800", "no emojis", "em dashes", "game-changer",
                   "delve", "Never write a person's name", "No links, no hashtags and no timestamps",
                   "passwords", "API keys", "Proofread"):
        assert needle in system
    assert "4 to 8" in longdesc.system_prompt("topic") and "2 to 4" in longdesc.system_prompt("short")


def test_the_payload_has_the_title_team_chapters_and_what_was_said():
    caller = FakeCaller()
    assert _body(_job(), caller)
    payload = json.loads(caller.payloads[0])
    assert payload["title"] == "Moving the session store" and payload["team"] == "Multi-modal perception"
    assert payload["chapters"] == ["Session store on Redis"] and "checkerboard" in payload["said"]


def test_clean_removes_dashes_emojis_hashtags_links_markdown_and_times():
    raw = ("**This video** covers the move \u2014 and the checks \u2013 in detail \U0001F680. See https://example.com/x "
           "or www.example.org #Redis at 9:30 for more words here.\n\n## What we cover:\n"
           "* The Redis move\u2014done\n\u2022 Calibration `daily` runs and more words to pad this line\n"
           "1. Open questions that remain for the team to settle\n" + "- Extra filler point with words. " * 20)
    out = longdesc.clean_body(raw, kind="short")
    for bad in ("\u2014", "\u2013", "\U0001F680", "http", "www.", "#", "**", "`", "9:30"):
        assert bad not in out
    assert out.startswith("This video covers the move, and the checks - in detail")
    assert "- The Redis move, done" in out and "- Calibration daily runs" in out and "- Open questions" in out
    assert "9.30" in out
    assert "\n\n\n" not in out


def test_leaks_and_people_are_dropped_line_by_line():
    raw = ("Opening sentence about what the video covers for the engineers.\n\nWhat we cover:\n"
           "- The budget for the new servers is $5,000\n"
           "- The API key for the store was rotated\n"
           "- Who has access to the production database\n"
           "- Ahsan explained the Redis move in detail\n"
           "- The Redis move itself and why it helps with timeouts under load\n")
    out = longdesc.clean_body(raw, kind="short", names={"ahsan"})
    assert "budget" not in out and "API key" not in out and "access" not in out and "Ahsan" not in out
    assert "The Redis move itself" in out


def test_never_post_words_do_not_filter_the_body():
    # the never-post list is for the meeting's title only
    out = longdesc.clean_body("A plain opening about operations planning and what the team did this week, with a few more plain words to be long enough.",
                              kind="short", title="Operations")
    assert "operations planning" in out


def test_length_is_capped_at_a_line():
    raw = "Opening sentence about the video.\n\nWhat we cover:\n" + "\n".join(f"- Point number {n} " + "word " * 30 for n in range(60))
    out = longdesc.clean_body(raw, kind="topic")
    assert len(out) <= 2400 and out.splitlines()[-1].startswith("- Point number")


def test_too_short_is_rejected():
    assert longdesc.clean_body("Too short.", kind="full") == ""


def test_cache_means_no_second_ai_call(monkeypatch):
    caller, job = FakeCaller(), _job()
    first = _body(job, caller)
    assert first and caller.calls == 1
    assert (get_settings().jobs_dir / "l-1" / "descriptions.json").is_file()
    assert _body(job, caller) == first and caller.calls == 1
    _body(job, caller, text=SAID + " A new fact was said about the encoder boards.")  # other inputs: asked again
    assert caller.calls == 2


def test_failure_falls_back_and_is_not_cached():
    job = _job()
    assert _body(job, FakeCaller(fail=True)) == ""
    assert _body(job, FakeCaller(text="nope")) == ""
    assert not (get_settings().jobs_dir / "l-1" / "descriptions.json").exists()


def test_setting_off_or_nothing_said_makes_no_call():
    caller = FakeCaller()
    pub_settings.save({"ai_descriptions": False})
    assert _body(_job(), caller) == "" and caller.calls == 0
    pub_settings.save({"ai_descriptions": True})
    assert _body(_job(), caller, text="short") == "" and caller.calls == 0


def test_full_description_uses_the_body_and_keeps_chapters_links_and_tags(monkeypatch):
    _use(monkeypatch, FakeCaller())
    pub_settings.save({"links_text": "Website: https://example.com"})
    text = describe.full_description(_job())
    assert text.startswith("This video covers how the team moved")
    assert "What we cover:" in text and "00:00" in text or "0:00" in text
    assert "Website: https://example.com" in text and text.rstrip().endswith("#FloLabs")
    assert len(text.encode("utf-8")) <= describe.DESCRIPTION_LIMIT - describe.SHORTS_ROOM
    assert "Also in this meeting" not in text


def test_a_long_body_gives_way_before_the_chapters(monkeypatch):
    big = "Opening about the meeting for the engineers who build things.\n\nWhat we cover:\n" + "\n".join(
        f"- Point {n} " + "plain words " * 25 for n in range(11))
    # the cleaner caps at 3500; make the links large so the body has to give way
    links = "\n".join(f"Link {n}: https://example.com/{n}" for n in range(28))
    _use(monkeypatch, FakeCaller(text=big))
    pub_settings.save({"links_text": links})
    job = _job()
    text = describe.full_description(job)
    assert len(text.encode("utf-8")) <= describe.DESCRIPTION_LIMIT - describe.SHORTS_ROOM
    chapters = describe._redacted_chapters(describe._chapters_text(job))
    assert chapters in text
    assert "Point 0 " in text and "Point 10 " not in text
    assert links.splitlines()[0] in text


def test_ai_descriptions_off_is_the_old_description(monkeypatch):
    caller = _use(monkeypatch, FakeCaller())
    pub_settings.save({"ai_descriptions": False})
    text = describe.full_description(_job())
    assert caller.calls == 0 and "A real R&D team meeting from FloLabs Innovations Group." in text


def test_no_ai_answer_keeps_the_template_summary(monkeypatch):
    _use(monkeypatch, FakeCaller(fail=True))
    assert "A real R&D team meeting from FloLabs Innovations Group." in describe.full_description(_job())


def test_topic_and_short_descriptions_use_the_body(monkeypatch):
    caller = _use(monkeypatch, FakeCaller())
    job = _job()
    topic = describe.TopicInfo(index=1, file="topic/topic_01.mp4", title="Session store on Redis", hook="Why it timed out.",
                               screen_hook="", source_start=0, source_end=60, cleaned_start=0, cleaned_end=60,
                               duration_s=60, open_s=0, card_s=0, at_s=100, text=SAID, chapters=())
    out = describe.topic_description(topic, job, "https://youtu.be/x")
    assert "Why it timed out." in out and "What we cover:" in out and "Full meeting: https://youtu.be/x" in out
    short = describe.ShortInfo(index=1, file="shorts/short_01.mp4", title="Moving to Redis", hook="Hook line.",
                               source_start=0, source_end=30, at_s=10, text=SAID)
    out = describe.short_description(short, job)
    assert "Hook line." in out and "What we cover:" in out and "From the full meeting" in out
    assert caller.calls == 2


def test_hashtags_up_to_ten_with_brand_last_and_never_over_fifteen():
    assert pub_settings.DEFAULTS.hashtags_max == 10
    job = _job()
    extra = [f"#Tool{n}" for n in range(14)]
    tags = describe._hashtags(job, extra).split()
    assert len(tags) == 10 and tags[0] == "#Tool0" and tags[-1] == "#FloLabs"
    pub_settings.save({"hashtags_max": 15})
    tags = describe._hashtags(job, extra).split()
    assert len(tags) == 15 and tags[-1] == "#FloLabs"
    with pytest.raises(ValueError):
        pub_settings.save({"hashtags_max": 16})


def test_a_saved_five_is_reset_to_ten_by_the_rules_version(monkeypatch):
    from ledger import prefs

    monkeypatch.setattr(prefs, "publishing", lambda: {"_rules_version": 5, "hashtags_max": 5})
    assert pub_settings.current().hashtags_max == 10
