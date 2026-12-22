"""Names and terms: heard as -> write as, before anything is made from the transcript."""

import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import pipeline as pipeline_module
from core.config import get_settings
from core.models import JobStatus, Segment, Word
from ledger import files
from publish import series
from tests.never_post_list import list_only
from tests.test_pipeline import _judgments, _long_media, _make_job, _patch_common
from transcribe import glossary


@pytest.fixture
def client():
    return TestClient(api_main.app)


def _fix(text, topic=None):
    return glossary.for_topic(topic).text(text)


def test_an_entry_is_found_as_whole_words_in_any_case_and_spacing():
    glossary.save("post grass, post-gress", "Postgres")
    assert _fix("We moved to Post Grass, and post  gress's fine.") == "We moved to Postgres, and Postgres's fine."
    assert _fix("The outpost grass is green") == "The outpost grass is green"
    assert _fix("post grassland") == "post grassland"


def test_the_longest_way_wins_and_a_replacement_is_not_replaced_again():
    glossary.save("red is", "Redis")
    glossary.save("red is cluster", "Redis Cluster")
    glossary.save("redis", "REDIS")
    assert _fix("the red is cluster and the red is") == "the Redis Cluster and the Redis"


def test_a_teams_entry_counts_for_that_team_only_and_wins():
    series.set_row("Gadget Lab", label="Gadget Lab", tier="public")
    glossary.save("mark two", "Mark II")
    glossary.save("mark two", "MK2", team="Gadget Lab")
    assert _fix("the mark two board", "Gadget Lab Meeting (2026-11-03)") == "the MK2 board"
    assert _fix("the mark two board", "Weekly Sync") == "the Mark II board"
    with pytest.raises(KeyError):
        glossary.save("a b", "AB", team="Nobody Knows")


def test_single_words_become_one_over_the_time_they_took():
    glossary.save("post grass", "Postgres")
    spoken = ["We", "use", "post", "grass,", "right?", "Post", "grass"]
    words = [Word(word=w, start=i, end=i + 0.8, speaker="A" if i < 6 else "B") for i, w in enumerate(spoken)]
    got = glossary.for_topic(None).words(words)
    assert [(w.word, w.start, w.end) for w in got] == [
        ("We", 0, 0.8), ("use", 1, 1.8), ("Postgres,", 2, 3.8), ("right?", 4, 4.8),
        ("Post", 5, 5.8), ("grass", 6, 6.8)]  # two people said the last two


@pytest.mark.parametrize(("heard", "write"), [("", "X"), (" , ", "X"), ("a", "X"), ("post grass", ""), ("post <b>", "X"),
                                              ("x" * 201, "X"), ("post grass", "x" * 61)])
def test_an_entry_that_makes_no_sense_is_refused(client, heard, write):
    assert client.post("/glossary", json={"heard": heard, "write": write}).status_code == 400
    assert glossary.entries() == []


def test_the_page_can_add_change_and_remove_an_entry(client):
    body = client.post("/glossary", json={"heard": "post grass, my sequel", "write": "Postgres"}).json()
    (entry,) = body["entries"]
    assert (entry["heard"], entry["write"], entry["team"]) == ("post grass, my sequel", "Postgres", None)
    client.post("/glossary", json={"id": entry["id"], "heard": "post grass, my sequel", "write": "PostgreSQL"})
    assert [e["write"] for e in client.get("/glossary").json()["entries"]] == ["PostgreSQL"]
    # what is heard the same way belongs to the newest entry
    client.post("/glossary", json={"heard": "my sequel", "write": "MySQL"})
    assert {e["heard"]: e["write"] for e in glossary.entries()} == {"post grass": "PostgreSQL", "my sequel": "MySQL"}
    assert client.delete(f"/glossary/{entry['id']}").status_code == 200
    assert client.delete(f"/glossary/{entry['id']}").status_code == 404
    assert client.post("/glossary", json={"id": "gone", "heard": "a b", "write": "AB"}).status_code == 404


def test_the_list_is_kept_with_the_servers_state_and_never_in_git():
    glossary.save("post grass", "Postgres")
    path = files.state_dir() / glossary.FILE
    assert path.exists()
    root = Path(__file__).resolve().parent.parent
    tracked = subprocess.run(["git", "check-ignore", "-q", "storage/state/glossary.json"], cwd=root, check=False)
    assert tracked.returncode == 0
    path.write_text("{broken", encoding="utf-8")  # a damaged file comes back from its copy
    assert [e["write"] for e in glossary.entries()] == ["Postgres"]


# ------------------------------------------------------------------ a whole meeting


SAID = ["We moved the data to post grass last week.", "The post grass server answers in half the time.",
        "Everyone at Zentrix wanted that for years.", "So the queue service talks to it as well."]


def _run(monkeypatch, source, job_id="glossary-1", judge=None, **patches):
    _patch_common(monkeypatch, [], [])
    monkeypatch.setattr(pipeline_module, "probe_media", _long_media)
    lines = [(text, 10.0 * i, 10.0 * i + 9) for i, text in enumerate(SAID * 10)]
    if source == "asr":
        words = [Word(word=w, start=a + k * 0.9, end=a + k * 0.9 + 0.8, speaker="Maya Lopez")
                 for text, a, _ in lines for k, w in enumerate(text.split())]
        monkeypatch.setattr(pipeline_module, "transcribe", lambda path: words)
    else:
        segments = [Segment(speaker="Maya Lopez", start=a, end=b, text=t) for t, a, b in lines]
        words = [Word(word=s.text, start=s.start, end=s.end, speaker=s.speaker) for s in segments]
        monkeypatch.setattr(pipeline_module, "load_uploaded_transcript", lambda path, **k: (words, segments))
    if judge is not None:
        monkeypatch.setattr(pipeline_module, "judge_segments", lambda segments, **k: judge(segments))
    for name, fake in patches.items():
        monkeypatch.setattr(pipeline_module, name, fake)
    job = _make_job(job_id, title="Data team", native_transcript_path=None if source == "asr" else "t.vtt")
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    return job


@pytest.mark.parametrize("source", ["zoom", "asr"])
def test_the_ai_and_everything_after_it_only_see_the_right_name(monkeypatch, source):
    glossary.save("post grass", "Postgres")
    seen = []

    def judge(segments):
        seen.append([s.text for s in segments])
        return _judgments(segments)

    job = _run(monkeypatch, source, judge=judge)
    (texts,) = seen
    assert texts[:2] == ["We moved the data to Postgres last week.", "The Postgres server answers in half the time."]
    folder = get_settings().jobs_dir / job.job_id
    for name in ("transcript.json", "segments.json", "clean_transcript.json", "transcript_clean.txt"):
        text = (folder / name).read_text(encoding="utf-8").lower()
        assert "post grass" not in text and "postgres" in text, name


def test_chapters_get_sentences_when_the_transcript_is_our_own(monkeypatch):
    from decide.chapters import ChapterResult

    got = []

    def chapters(words, duration, caller=None, notes=""):
        got.append([w.word for w in words])
        return ChapterResult([], False, ["too short"])

    _run(monkeypatch, "asr", generate_chapters=chapters)
    assert got[0][:2] == SAID[:2]


# ------------------------------------------------------------------ offers


def test_a_name_in_what_is_published_is_offered_until_someone_settles_it(monkeypatch, client):
    said = " ".join(SAID)
    published = ["Why everyone at Zentrix wanted this", "The queue service"]
    assert glossary.offer(said, published, people={"maya", "lopez"}, meeting="Data team") == ["Zentrix"]
    assert glossary.offer(said, published, people=set(), meeting="Data team 2") == ["Zentrix"]
    (offer,) = client.get("/glossary").json()["offers"]
    assert offer["word"] == "Zentrix" and offer["seen"] == 2 and "wanted that" in offer["example"]
    assert client.post("/glossary/fine", json={"word": "Zentrix"}).json()["offers"] == []
    assert client.post("/glossary/fine", json={"word": "Zentrix"}).status_code == 404
    assert glossary.offer(said, published, people=set()) == []


def test_an_entry_settles_the_offer():
    glossary.offer("We asked Zen Tricks about it.", ["Zen Tricks answers"], people=set())
    assert [o["word"] for o in glossary.offers()] == ["Zen Tricks"]
    glossary.save("zen tricks", "Zentrix")
    assert glossary.offers() == []
    assert glossary.offer("We asked Zentrix about it.", ["Zentrix answers"], people=set()) == []


def test_people_tools_common_words_and_unpublished_names_are_not_offered():
    said = ("On Monday Maya asked Redis for the Table. The table was fine. We called Zentrix. And Then Dmitri left. "
            "Then we ate.")
    published = ["Monday with Maya, Redis and the Table"]
    assert glossary.offer(said, published, people={"maya"}) == []


def test_a_finished_meeting_offers_its_names_and_a_private_one_never(monkeypatch):
    from decide.gemini_client import RerankResult

    def rerank(cands, judgments, **k):
        return RerankResult([m.model_copy(update={"short_worthy": True, "reranked": True, "score": 9, "stands_alone": 9,
                                                  "title": "What Zentrix wanted for years"}) for m in cands], True)

    def judge(segments):
        return [j.model_copy(update={"highlight_score": 9, "highlight_category": "concept"}) if 4 <= j.index < 8 else j
                for j in _judgments(segments)]

    def run(job_id):
        return _run(monkeypatch, "zoom", job_id, judge, rerank_moments=rerank)

    list_only(["data team"])
    run("private-1")
    assert glossary.offers() == []
    list_only([])
    run("open-1")
    assert [o["word"] for o in glossary.offers()] == ["Zentrix"]
    assert glossary.offers()[0]["meeting"] == "Data team"
