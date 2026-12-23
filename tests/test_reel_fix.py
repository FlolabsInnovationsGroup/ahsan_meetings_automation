"""One Short made again with a few things changed (reels/fix.py). Invented words and names only."""

import json
import shutil
import subprocess
import zipfile

import pytest

import slice.pipeline as sp
from api.jobs import job_store
from api.queue import delete_job_files
from archive import db
from core.config import get_settings
from core.models import ShortClip, YoutubeUpload
from ledger import audit
from ledger.uploads import get_ledger, short_item
from publish import describe, series
from publish import settings as publishing
from quality import videos as checks
from quality.report import Report
from reels import fix, shelf
from tests.test_publish import _finished_job

REEL = "fix-1:short_01"
SAID = ["We looked at the page first.", "The cache keeps the last answer for ten minutes.", "Maya had coffee.",
        "So the second question costs us nothing at all.", "That is why the page feels so quick now.", "Next we talk about lunch."]
EACH = 8.0  # seconds a sentence
HAVE_FFMPEG = shutil.which("ffmpeg") is not None


def _lines():
    return [{"start": 100 + i * EACH, "end": 100 + i * EACH + 7.5, "speaker": "Maya Lopez"} for i in range(len(SAID))]


def _reel_job(job_id="fix-1", **kw):
    """A finished job with the plan of its first Short: sentences 2, 4 and 5, with the third one cut out."""
    job = _finished_job(job_id, **kw)
    folder = get_settings().jobs_dir / job_id
    (folder / "transcript.json").write_text(json.dumps([{**t, "word": s} for t, s in zip(_lines(), SAID, strict=True)]))
    (folder / "segments.json").write_text(json.dumps([{**t, "text": s} for t, s in zip(_lines(), SAID, strict=True)]))
    clip = ShortClip(index=1, moment_id=3, start=107.8, end=139.7, score=9, title="Why the page is quick", hook="It costs nothing")
    plan = {"keep": [[107.8, 115.7], [123.8, 139.7]], "hook": "The cache", "takeaway": "The page feels quick", "boards": [
        {"kind": "list", "start": 108.0, "title": "", "items": [{"label": "last answer", "at": 109.0}, {"label": "second question", "at": 125.0}]}]}
    (folder / "reel_plans.json").write_text(json.dumps([{"index": 1, "clip": clip.model_dump(), "style": "reel", "plan": plan}]))
    job.video_s = 200.0
    job_store.update(job)
    return job


class Studio:
    """Stands in for ffmpeg and the renderer: writes what it was asked for into the file."""

    def __init__(self, monkeypatch):
        self.asked, self.error, self.fault, self.falls_back = [], None, "", False
        monkeypatch.setattr("slice.profile.probe_media", lambda path: type("Media", (), {
            "audio_channels": 1, "duration": 200.0, "video_duration": 200.0})())
        monkeypatch.setattr("slice.ffmpeg_wrapper.extract_audio_flac", lambda source, flac, *a: flac.write_bytes(b"flac"))
        monkeypatch.setattr("pipeline.measured_levels", lambda *a: [])
        monkeypatch.setattr("outputs._card_picture", lambda *a: None)
        monkeypatch.setattr(sp, "render_short_clip", self.render)
        monkeypatch.setattr(checks, "short", self.check)

    def render(self, source, flac, clip, recording, words, out, srt, work, font, *, style, reel_plan, **kw):
        if self.error:
            raise self.error
        board = reel_plan(clip, words, None, 60) if style == "reel" else None
        self.asked.append((clip, board, style))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"new {len(self.asked)}".encode())
        srt.write_text("captions")
        return sp.ShortResult(clip, out, srt, 100, 25.0, 2, style="new" if self.falls_back else style, layout_kind="reel",
                              hook_text=board.hook if board else clip.screen_hook or "", plan=board.as_dict() if board else None,
                              said="The cache keeps the last answer" if board else "", layout_metrics={"on_camera": 0.9})

    def check(self, result, look, silences, cfg, folder, name, size):
        found = Report()
        if self.fault:
            found.add("black", self.fault, fault=True)
        return found


@pytest.fixture
def studio(monkeypatch):
    publishing.save({"series_mode": "allow_all"})
    return Studio(monkeypatch)


def _shown(reel_id=REEL):
    with db.connect() as con:
        return db.get(con, "reel", reel_id)


def _refused(wish, match, reel_id=REEL):
    with pytest.raises(fix.CantFix, match=match):
        fix.plan(reel_id, wish)


# ------------------------------------------------------------------ what is refused


def test_a_hook_nobody_said_is_refused(studio):
    _reel_job()
    _refused(fix.Wish(hook="90% faster pages"), 'Nobody says "90')
    _refused(fix.Wish(hook="Kubernetes in ten minutes"), "Nobody says|too long")
    _refused(fix.Wish(takeaway="We saved 40 dollars"), 'Nobody says "40')
    _refused(fix.Wish(title="How FloBrain does it"), 'Nobody says "FloBrain"')
    _refused(fix.Wish(hook="Quantum sales"), 'Nobody says anything like "Quantum sales"')
    _refused(fix.Wish(takeaway="Buy it today"), "Nobody says anything like")
    assert fix.plan(REEL, fix.Wish(hook="Ten minutes")).changes == ('the first frame says "Ten minutes"',)
    # it was said, but not in what is left of the reel
    _refused(fix.Wish(hook="Ten minutes", start_sentence=4), 'Nobody says "10"')


def test_the_texts_keep_the_rules_of_every_other_reel(studio):
    _reel_job()
    _refused(fix.Wish(hook="a hook that goes on and on for far too long"), "too long: at most 5 words and 30 characters")
    _refused(fix.Wish(hook="Ask Maya"), "Nobody says|person's name")
    _refused(fix.Wish(title="More at www.example.com"), "a link|Nobody says")
    _refused(fix.Wish(title=" "), "can't be empty")
    _refused(fix.Wish(look="classic", hook="The cache"), "classic look has no words")
    _refused(fix.Wish(look="new", takeaway="So quick"), "Only the reel look")
    _refused(fix.Wish(), "Say what to change")
    _refused(fix.Wish(hook="x"), "no such reel", "fix-1:short_09")


def test_a_private_line_never_gets_into_a_reel(studio):
    _reel_job()
    line = _lines()[0]
    folder = get_settings().jobs_dir / "fix-1"
    (folder / "privacy.json").write_text(json.dumps({"mode": "cut", "lines": [
        {"id": "x", "start": line["start"], "end": line["end"], "text": SAID[0], "action": "cut", "kind": "money"}]}))
    _refused(fix.Wish(start_sentence=1), "Something private is said there")
    assert SAID[0] not in json.dumps(fix.read(REEL)) and SAID[1] in json.dumps(fix.read(REEL))


def test_a_never_post_meeting_has_no_reel_to_change(studio, monkeypatch):
    _reel_job()
    monkeypatch.setattr("autopilot.never_post.entries", lambda: ["weekly sync"])
    _refused(fix.Wish(drawings="none"), "^There is no such reel.$")
    with pytest.raises(fix.CantFix, match="^There is no such reel.$"):
        fix.read(REEL)


def test_when_the_files_are_gone_it_says_until_when_they_were_there(studio):
    _reel_job()
    delete_job_files(job_store, "fix-1")
    _refused(fix.Wish(drawings="none"), r"were on the server until \d+ \w+ \d{4}, \d\d:\d\d")


def test_a_reel_from_before_this_and_a_busy_meeting_are_refused(studio):
    job = _reel_job()
    job.youtube_shorts[2] = YoutubeUpload(status="uploading")
    job_store.update(job)
    _refused(fix.Wish(drawings="none"), "being uploaded right now")
    job.youtube_shorts = {}
    job_store.update(job)
    (get_settings().jobs_dir / "fix-1" / "reel_plans.json").unlink()
    _refused(fix.Wish(drawings="none"), "Edit the meeting again")


# ------------------------------------------------------------------ what is made


def test_only_that_reel_is_made_again_and_everything_follows(studio):
    job = _reel_job()
    shelf.fill_from(job) if fix.archive_keep.keep(job) else None
    before = _shown()
    assert shelf.path_of(before).read_bytes() == b"short-1"
    change = fix.plan(REEL, fix.Wish(hook="Ten minutes", title="The cache costs nothing", drawings="none"))
    assert not change.on_youtube and len(change.changes) == 3
    assert fix.run(change)

    clip, board, style = studio.asked[0]
    assert len(studio.asked) == 1 and style == "reel" and (clip.start, clip.end) == (107.8, 139.7)
    assert board.hook == "Ten minutes" and board.boards == [] and board.takeaway == "The page feels quick"
    folder = get_settings().jobs_dir / "fix-1"
    assert (folder / "shorts" / "short_01.mp4").read_bytes() == b"new 1"
    assert (folder / "shorts" / "short_02.mp4").read_bytes() == b"short-2" and not (folder / "tmp").exists()
    info = describe.load_shorts(job_store.get("fix-1"))[0]
    assert info.index == 1 and info.title == "The cache costs nothing"
    after = _shown()
    assert shelf.path_of(after).read_bytes() == b"new 1" and after["updated_at"] > before["updated_at"]
    assert after["title"] == "The cache costs nothing" and after["hook"] == "Ten minutes"
    assert audit.entries()[-1]["kind"] == "reel_fixed" and audit.entries()[-1]["private"]
    # the next change starts from this one
    assert fix.read(REEL)["hook"] == "Ten minutes" and fix.read(REEL)["drawings"] == 0


def test_a_new_start_and_end_keep_what_was_cut_out(studio):
    _reel_job()
    numbered = {s["n"]: s for s in fix.read(REEL)["sentences"]}
    assert [n for n, s in numbered.items() if s["in_reel"]] == [2, 4, 5] and numbered[3]["text"] == "Maya had coffee."
    assert fix.run(fix.plan(REEL, fix.Wish(start_sentence=1, end_sentence=5)))
    clip, board, _ = studio.asked[0]
    assert clip.start == pytest.approx(99.75) and clip.end == pytest.approx(140.0, abs=0.4)
    assert len(board.keep) == 2 and board.keep[0][0] == clip.start and (board.keep[0][1], board.keep[1][0]) == (115.7, 123.8)
    assert board.boards and fix.run(fix.plan(REEL, fix.Wish(end_sentence=4)))
    clip, board, _ = studio.asked[1]
    assert 131 < clip.end < 132.1 and board.takeaway in ("", "The page feels quick")
    _refused(fix.Wish(start_sentence=5, end_sentence=5), "8 seconds long. A reel has 15 to")
    _refused(fix.Wish(start_sentence=5, end_sentence=2), "first must come before the last")


@pytest.mark.parametrize("break_it", [lambda s: setattr(s, "error", RuntimeError("ffmpeg fell over")),
                                      lambda s: setattr(s, "fault", "the picture is black for 3 seconds"),
                                      lambda s: setattr(s, "falls_back", True)])
def test_a_failing_re_render_keeps_the_old_file(studio, break_it):
    job = _reel_job()
    fix.archive_keep.keep(job)
    shelf.fill_from(job)
    folder = get_settings().jobs_dir / "fix-1"
    kept = {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file() and p.name not in ("settings.json", "job.json")}
    before = _shown()
    change = fix.plan(REEL, fix.Wish(drawings="none"))
    break_it(studio)
    assert not fix.run(change)
    assert {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and p.name not in ("settings.json", "job.json")} == kept
    assert _shown() == before and shelf.path_of(before).read_bytes() == b"short-1"
    last = audit.entries()[-1]
    assert last["kind"] == "reel_failed" and "could not be made again" in last["text"] and "ffmpeg" not in last["text"]


def test_a_short_on_youtube_stays_there_and_the_answer_says_so(studio):
    job = _reel_job()
    item = short_item(job, 1)
    get_ledger().record_existing(item, title="Why the page is quick", url="https://youtube.com/shorts/abcdefghijk")
    change = fix.plan(REEL, fix.Wish(drawings="none"))
    assert change.on_youtube and fix.read(REEL)["on_youtube"]
    assert fix.run(change) and get_ledger().get(item.key).url == "https://youtube.com/shorts/abcdefghijk"


def test_the_zip_holds_the_new_one_and_the_rest_unchanged(studio):
    _reel_job(in_zip=True)
    assert fix.run(fix.plan(REEL, fix.Wish(drawings="none")))
    with zipfile.ZipFile(job_store.get("fix-1").bundle_path) as zf:
        assert zf.read("shorts/short_01.mp4") == b"new 1" and zf.read("shorts/short_02.mp4") == b"short-2"
        assert len(zf.namelist()) == len(set(zf.namelist())) and zf.testzip() is None


def test_a_recording_that_was_deleted_is_fetched_again_and_deleted_after(studio, monkeypatch):
    job = _reel_job()
    from pathlib import Path
    Path(job.source_path).unlink()
    _refused(fix.Wish(drawings="none"), "can't be fetched again")
    job.zoom_meeting_uuid = "uuid-1=="
    job_store.update(job)
    monkeypatch.setenv("DELETE_SOURCE_WHEN_DONE", "true")
    get_settings.cache_clear()

    def fetch(copy, update):
        source = get_settings().jobs_dir / copy.job_id / "source.mp4"
        source.write_bytes(b"again")
        copy.source_path, copy.status = str(source), "downloading"
        update(copy)

    monkeypatch.setattr("pipeline._fetch_zoom_recording", fetch)
    assert fix.run(fix.plan(REEL, fix.Wish(drawings="none")))
    now = job_store.get("fix-1")
    assert now.status == "done" and not (get_settings().jobs_dir / "fix-1" / "source.mp4").exists()


@pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")
def test_a_short_is_really_rendered_again(monkeypatch):
    """No stand-ins: a drawn recording, ffmpeg, and the real checks."""
    publishing.save({"series_mode": "allow_all", "check_gap_s": 5, "shorts_end_card": False})
    monkeypatch.setattr(sp, "_aligned_times", lambda *a, **k: {})
    job = _reel_job()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=25:d=150", "-f", "lavfi", "-i",
                    "aevalsrc='0.2*sin(440*2*PI*t)*(0.6+0.4*sin(9*t))':d=150", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
                    "-shortest", job.source_path], check=True)
    assert fix.run(fix.plan(REEL, fix.Wish(look="new", hook="Ten minutes", end_sentence=4))), audit.entries()[-1]
    path = get_settings().jobs_dir / "fix-1" / "shorts" / "short_01.mp4"
    from slice.profile import probe_header
    header = probe_header(path)
    assert (header.width, header.height) == (1080, 1920) and 20 < header.video_duration < 25
    assert _shown()["style"] == "new" and _shown()["hook"] == "Ten minutes"


def test_the_plan_of_every_short_is_kept_with_the_job(monkeypatch):
    import pipeline
    from tests.test_pipeline import _make_job, _scored_meeting

    _scored_meeting(monkeypatch, [])
    job = _make_job("job-plans", native_transcript_path="t.vtt", title="Garden sync")
    pipeline.run_pipeline(job, lambda j: None)
    plans = json.loads((get_settings().jobs_dir / "job-plans" / "reel_plans.json").read_text(encoding="utf-8"))
    assert [p["index"] for p in plans] == [1, *range(2, len(plans) + 1)]
    assert ShortClip.model_validate(plans[0]["clip"]).title and "plan" in plans[0]


def test_team_off_counts_like_never(studio):
    job = _reel_job()
    job.title = "Gadget Lab Meeting"
    job_store.update(job)
    series.set_row("Gadget Lab", label="Gadget Lab", tier="never")
    _refused(fix.Wish(drawings="none"), "^There is no such reel.$")
