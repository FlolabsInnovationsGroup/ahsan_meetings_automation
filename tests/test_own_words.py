"""The words of every video are the owner's: the company's name, the hashtags of a field, the app's lines in
the descriptions and how the AI writes them. Synthetic data only; no AI call is made."""

import pytest

from publish import (
    caption_track,
    describe,
    extras,
    longdesc,
    run,
    series,
    thumbart,
    translate,
    youtube_extra,
)
from publish import settings as pub_settings
from slice import endcard
from tests.test_hashtags_and_tags import _full_tags, _job, _row
from tests.test_topic_packaging import _info, job_with_topics

FULL = "https://youtu.be/full1"


@pytest.fixture(autouse=True)
def _no_posted(monkeypatch):
    monkeypatch.setattr(describe, "_posted_titles", lambda: set())
    pub_settings.save({"ai_descriptions": False})


# ------------------------------------------------------------------ the company's name


def test_another_company_name_stands_everywhere(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(thumbart.Canvas, "text", lambda self, x, y, text, *a, **k: drawn.append(text))
    pub_settings.save({"brand_name": "Acme Kites", "brand_hashtag": "#AcmeKites"})
    job = job_with_topics()
    assert describe.series_label(job).startswith("Acme Kites")
    assert describe.full_title(job).count("Acme Kites") == 1 and "FloLabs" not in describe.full_title(job)
    assert describe.topic_title(_info(job), job).split(" | ")[1].startswith("Acme Kites")
    assert _full_tags(job)[-1] == "#AcmeKites" and describe.search_tags(job)[-1] == "Acme Kites"
    thumbart.brand(thumbart.Canvas((1280, 720)), left=True)
    endcard.render_end_card(tmp_path / "card.png", "A title", brand=pub_settings.looks().shorts.brand)
    assert "Acme" in drawn[0] and "".join(drawn[:2]) == "Acme Kites" and "Acme Kites" in drawn and "FloLabs" not in drawn
    assert "the word Acme Kites, " in translate._system() and "Acme Kites" in translate.protected_tokens("by Acme Kites")


def test_without_a_company_name_nothing_is_left_hanging():
    pub_settings.save({"brand_name": "", "brand_hashtag": ""})
    job = job_with_topics()
    title, topic = describe.full_title(job), describe.topic_title(_info(job), job)
    assert "FloLabs" not in title + topic and not topic.endswith("|") and "| |" not in title
    assert "#FloLabs" not in _full_tags(job) and "FloLabs" not in describe.search_tags(job)
    nameless = _job("Weekly Sync", rows=[_row(1)], job_id="n-1")
    assert describe.series_label(nameless) == ""
    for found in (describe.full_title(nameless), *describe.title_variants(nameless)):
        assert not found.strip().endswith("|") and "|  " not in found
    assert translate._system().count("FloLabs") == 0


def test_a_meeting_posted_under_the_old_company_name_is_still_known():
    job = job_with_topics()
    before = describe.full_title(job).lower()
    pub_settings.save({"brand_name": "Acme Kites"})
    assert before in describe.title_variants(job) and describe.full_title(job).lower() in describe.title_variants(job)


def test_the_caption_track_has_the_owners_name(monkeypatch, tmp_path):
    sent = {}
    monkeypatch.setattr(youtube_extra, "insert_caption", lambda video, file, **kw: sent.update(kw))
    monkeypatch.setattr("publish.youtube.has_scope", lambda scope: True)
    (tmp_path / "a.srt").write_text("1", encoding="utf-8")
    pub_settings.save({"language": "de", "caption_track_name": "Deutsch"})
    caption_track.run(extras.Task(kind="captions", item_key="k", video_kind="full", video_id="v1", file=str(tmp_path / "a.srt")))
    assert sent == {"language": "de", "name": "Deutsch"}


# ------------------------------------------------------------------ hashtags


def test_the_teams_own_hashtags_come_before_those_of_its_field():
    series.set_row("moonbeam", label="Moonbeam", hashtags=["#MoonbeamLab", "#OpenHardware"])
    job = _job("Moonbeam Team Meeting")
    assert _full_tags(job) == ["#Redis", "#MoonbeamLab", "#OpenHardware", "#FloLabs"]  # not #Tech #Innovation as well
    pub_settings.save({"hashtags_max": 3})
    assert _full_tags(job) == ["#Redis", "#MoonbeamLab", "#FloLabs"]


def test_the_owner_writes_the_hashtags_of_a_field():
    pub_settings.save({"field_hashtags": "moonbeam: #SolarSails #Moon\n*: #Science"})
    assert _full_tags(_job("Moonbeam Team Meeting"))[1:3] == ["#SolarSails", "#Moon"]
    assert "Solar Sails" in describe.search_tags(_job("Moonbeam Team Meeting"))
    assert "#Science" in _full_tags(_job("Zebra Team Meeting"))
    pub_settings.save({"field_hashtags": ""})
    assert _full_tags(_job("Zebra Team Meeting")) == ["#Redis", "#Zebra", "#FloLabs"]


@pytest.mark.parametrize("key, value", [
    ("field_hashtags", "robots #Robots"), ("field_hashtags", "robots: Robots"), ("field_hashtags", "robots: #shorts"),
    ("brand_hashtag", "FloLabs"), ("brand_hashtag", "#Flo Labs"), ("brand_name", "<b>"), ("desc_from_meeting", "From {somebody}"),
    ("desc_full_meeting", "Full {team}"), ("desc_clip_starts", "At {time"), ("desc_shorts_heading", "")])
def test_what_can_not_be_used_is_refused_in_words(key, value):
    with pytest.raises(ValueError):
        pub_settings.save({key: value})


# ------------------------------------------------------------------ the lines of a description


def test_the_owner_changes_and_leaves_out_lines():
    job = job_with_topics()
    info, short = _info(job), describe.load_shorts(job)[0]
    usual = describe.topic_description(info, job, FULL)
    assert "\nFull meeting: https://youtu.be/full1" in usual and "team meeting of " in usual
    pub_settings.save({"desc_from_meeting": "Recorded on {day} by {team}.", "desc_full_meeting": "All of it:", "desc_from_full": "Out of: {topic}",
                       "desc_clip_starts": "", "desc_whole_topic": "More:", "desc_shorts_heading": "Short ones:"})
    text = describe.topic_description(info, job, FULL)
    assert "Recorded on " in text and "\nAll of it: https://youtu.be/full1" in text
    said = describe.short_description(short, job, FULL)
    assert "Out of: " in said and "This clip starts" not in said and FULL in said
    assert "\nMore:\nhttps://youtu.be/cut" in describe.short_description(short, job, FULL, "https://youtu.be/cut")
    assert describe.shorts_block([(1, "A", FULL)]).startswith("Short ones:\n")
    pub_settings.save({"desc_from_meeting": "", "desc_full_meeting": "", "desc_from_full": "", "desc_whole_topic": ""})
    assert FULL not in describe.topic_description(info, job, FULL)
    assert run.listed_words("A title", describe.topic_description(info, job, FULL)) is None


@pytest.mark.parametrize("line, values, words", [
    ("From the {team} team meeting of {day}.", {"team": "", "day": "4 May 2026"}, "From the team meeting of 4 May 2026."),
    ("From the {team} team meeting of {day}.", {"team": "Alpha", "day": ""}, "From the Alpha team meeting."),
    ("{team} team meeting, {day}.", {"team": "Alpha", "day": ""}, "Alpha team meeting."),
    ("From the full meeting: {topic}", {"topic": ""}, "From the full meeting"),
    ("Starts at 0:30, see {time}", {"time": "1:05"}, "Starts at 0.30, see 1:05")])
def test_a_line_without_one_of_its_values_still_reads_well(line, values, words):
    assert describe._filled(line, **values) == words


def test_the_block_of_shorts_is_kept_as_it_is_in_a_translation():
    pub_settings.save({"desc_shorts_heading": "Short ones:"})
    for heading in ("Short ones:", pub_settings.DEFAULTS.desc_shorts_heading):
        text, kept = translate._split(f"About Short ones: of us.\n\n{heading}\n• A — {FULL}", "")
        assert kept == [f"{heading}\n• A — {FULL}"] and text.startswith("About Short ones: of us.")


# ------------------------------------------------------------------ what the AI writes


def test_the_owner_says_how_the_ai_writes():
    usual = longdesc._hash("full", "t", "x", "y", [])
    pub_settings.save({"ai_desc_length": "short", "ai_desc_covers": "In this video", "ai_desc_takeaways": "", "ai_desc_avoid": "synergy,\nmoonshot"})
    system = longdesc.system_prompt("full")
    assert "'In this video:' followed by 3 to 5" in system and "takeaways" not in system.lower()
    assert "(for example: synergy, moonshot)" in system and "never more than 1200 characters" in system and "Be brief." in system
    assert longdesc._hash("full", "t", "x", "y", []) != usual  # another question, so not the old answer
    body = "Sentence about the robot arm and its new sensor loop. " * 60
    assert len(longdesc.clean_body(body, kind="full")) <= 1200
    pub_settings.save({"ai_desc_avoid": "", "ai_desc_covers": ""})
    assert "no buzzwords or hype; no" in longdesc.system_prompt("full") and "useful for. Length" in longdesc.system_prompt("full")
