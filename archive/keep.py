"""Writes what is known about a finished job into the archive.

It is done when the job ends, when one of its videos goes up and right before
its files are deleted. catch_up() then looks for whatever was missed (a crash
in between, jobs from before the archive existed), by the time job.json last
changed, so it costs next to nothing when there is nothing new.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import UTC, datetime

from core.config import get_settings
from core.logging import get_logger
from core.models import ArtifactInfo, JobRecord, JobStatus, YoutubeUpload

from . import db
from .rule import NEVER_POST, TEAM_OFF, UNDECIDED, allowed

logger = get_logger(__name__)

FILLED = "filled_at"  # meta: the first fill is done
MAX_TOPICS = 30
MAX_EXCERPT = 1500
EDGE_S = 0.5
MAX_FIRST_LINE = 200
ANOTHER_MOMENT_S = 2.0
_UNNAMED = {"", "speaker", "unknown"}
_lock = threading.RLock()


def reel_id_of(job_id: str, index: int) -> str:
    return f"{job_id}:short_{index:02d}"


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _job_dir(job: JobRecord):
    return get_settings().jobs_dir / job.job_id


# ------------------------------------------------------------------ what a job says


def _team(*names: str | None) -> tuple[str | None, str | None]:
    """(key, name) of the team, from the first name that has one in it."""
    from publish import series

    for name in names:
        key = series.series_key(name) if name else ""
        if key:
            row = series.lookup_key(key)
            return (row.key if row else key), ((row.label if row else "") or series._label_of(name) or key)
    return None, None


def _topics(job: JobRecord) -> list[str]:
    from publish import describe

    found = [topic.title for topic in describe.load_topics(job)]
    chapters = _read_json(_job_dir(job) / "chapters.json")
    for row in (chapters.get("entries") if isinstance(chapters, dict) else None) or []:
        title = row.get("title") if isinstance(row, dict) else None
        if isinstance(title, str) and title.strip().lower() != "highlights":
            found.append(title)
    seen: dict[str, str] = {}
    for title in (" ".join(t.split()) for t in found):
        if title:
            seen.setdefault(title.lower(), title)
    return list(seen.values())[:MAX_TOPICS]


def _speakers(words) -> list[str]:
    names: dict[str, None] = {}
    for word in words if isinstance(words, list) else []:
        name = " ".join(str(word.get("speaker") or "").split()) if isinstance(word, dict) else ""
        if name.lower() not in _UNNAMED:
            names[name] = None
    return list(names)


def _said(words, start: float | None, end: float | None) -> str:
    """The words spoken in [start, end] of the recording. A line may stick out a little: a
    cut lies where it is quiet, not where the transcript says the line starts."""
    if start is None or end is None or not isinstance(words, list):
        return ""
    try:
        said = (str(w["word"]).strip() for w in words
                if start - EDGE_S <= float(w["start"]) and float(w["end"]) <= end + EDGE_S
                and start <= (float(w["start"]) + float(w["end"])) / 2 <= end)
        return " ".join(" ".join(said).split())
    except (KeyError, TypeError, ValueError):
        return ""


def _chapters(job: JobRecord) -> list[list]:
    found = _read_json(_job_dir(job) / "chapters.json")
    return [[row["t"], str(row["title"])] for row in (found.get("entries") if isinstance(found, dict) else None) or []
            if isinstance(row, dict) and "t" in row and "title" in row]


def _covers(job: JobRecord) -> dict[int, float]:
    """Short number -> a moment in it that makes a good still (the one its thumbnail is cut at)."""
    from publish import thumbframes as frames

    found = {}
    rows = _read_json(_job_dir(job) / frames.THUMBS_DIR / frames.THUMBS_FILE)
    for row in rows if isinstance(rows, list) else []:
        scores = row.get("scores") if isinstance(row, dict) else None
        at = scores.get("in_short_s") if isinstance(scores, dict) else None
        if isinstance(at, int | float) and row.get("video") == frames.VIDEO_SHORT:
            found[row.get("index")] = float(at)
    return found


# ------------------------------------------------------------------ writing


def keep(job: JobRecord, *, old: bool = False) -> bool:
    """Write a finished job. `old`: from the first fill, whose videos the other
    buddies are not told about any more. Returns whether it was a finished job."""
    if job.status != JobStatus.DONE:
        return False
    with _lock:
        _keep(job, old)
    return True


def _still_in(folder, source: str) -> list[dict]:
    from decide import privacy

    return privacy.still_in(folder, source)


def _keep(job: JobRecord, old: bool) -> None:
    from ledger import uploads
    from publish import describe
    from publish import settings as publishing

    folder = _job_dir(job)
    info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
    topic, meeting_id = uploads._zoom_names(job)
    seen = _seen(job.job_id)
    here = not job.files_deleted  # else only job.json is left: what is known stays
    words = _read_json(folder / "transcript.json") if here else None
    names = _speakers(words)
    if isinstance(words, list):  # what the privacy pass cut out is not written down here either
        from decide import privacy

        words = privacy.public_rows(folder, [w for w in words if isinstance(w, dict)])
    team_key, team = _team(topic, job.title)
    verdict = allowed(topic, meeting_id, team_key, title=job.title)
    private = verdict.reason in (NEVER_POST, TEAM_OFF)  # nothing that was said in it is written down
    # a line that waits for an answer, or one called private that these videos still have, is in the topics and chapters
    held = job.private_open > 0 or (bool(_still_in(folder, uploads.source_of(job))) if here else job.private_in_shorts > 0)
    tell = here and not private and not held
    try:
        minutes = float(info.get("duration_min"))
    except (TypeError, ValueError):
        minutes = 0.0
    final = job.artifacts.get("final.mp4")
    shorts = {info.index: info for info in describe.load_shorts(job)}
    rendered = describe.rendered_shorts(job)
    manifest = _read_json(folder / "manifest.json") if here else None
    rows = {row.get("file"): row for name in ("shorts", "topics")
            for row in (manifest.get(name) if isinstance(manifest, dict) else None) or [] if isinstance(row, dict)}
    covers = _covers(job) if here else {}
    now = db.now_iso()
    with db.connect() as con:
        before = db.get(con, "meeting", job.job_id)
        db.save(con, "meeting", (job.job_id,),
                source=uploads.source_of(job), title=" ".join(job.title.split()) or None, topic=topic,
                meeting_id=meeting_id, team_key=team_key, team=team, date=job.meeting_date,
                duration_s=round(minutes * 60, 1) if minutes > 0 else None,
                final_s=final.duration_s if final else None,
                no_short_reason=job.no_short_reason or None,
                topics=_dump(_topics(job)) if tell else None, chapters=_dump(_chapters(job)) if tell else None,
                text_left_out=int(private), private_open=job.private_open, private_in_shorts=job.private_in_shorts,
                speaker_count=len(names) or None,
                speakers=_dump(names) if publishing.current().buddy_share_speaker_names else None,
                files=_dump({name: {"bytes": a.bytes, "duration_s": a.duration_s, "sha256": a.sha256}
                             for name, a in job.artifacts.items() if a.status == "ok"}),
                created_at=db.when(job.created_at) or now,
                finished_at=(before or {}).get("finished_at") or db.when(job.updated_at) or now,
                updated_at=now, seen=seen)
        if held:  # what an earlier look wrote down goes too; the answer or the next render brings them back
            db.put(con, "meeting", (job.job_id,), topics=None, chapters=None)
        if here and (before or {}).get("files_gone_at"):
            db.put(con, "meeting", (job.job_id,), files_gone_at=None)
        if (before or {}).get("replaced_at"):  # it was thrown away and is back after all
            db.put(con, "meeting", (job.job_id,), replaced_at=None)
        for index in sorted(rendered):
            _keep_reel(con, job, index, shorts.get(index), rows.get(f"shorts/short_{index:02d}.mp4") or {}, words,
                       covers.get(index), now, private=private, undecided=verdict.reason == UNDECIDED)
        if here and isinstance(manifest, dict):  # a new edit of the same job made fewer Shorts
            for reel in db.rows(con, "SELECT * FROM reel WHERE job_id=? AND withdrawn_at IS NULL", job.job_id):
                if reel["idx"] not in rendered:
                    db.put(con, "reel", (reel["reel_id"],), withdrawn_at=now, withdrawn_reason="owner", updated_at=now)
        if isinstance(manifest, dict) and isinstance(manifest.get("final"), dict):
            rows["final.mp4"] = manifest["final"]
        versions = manifest.get("prompt_versions") if isinstance(manifest, dict) else None
        _keep_videos(con, job, rendered, rows, old, now, private=private or job.private_in_shorts > 0, versions=versions)
        if job.private_in_shorts:  # also when the files are gone
            con.execute("UPDATE video SET first_line=NULL, edit_map=NULL WHERE job_id=?", (job.job_id,))
        if held:  # the line may be in the words of a longer video, too (never in a Short: it waits)
            con.execute("UPDATE video SET hook=NULL, first_line=NULL, edit_map=NULL WHERE job_id=? AND kind!='short' "
                        "AND url IS NULL", (job.job_id,))
        if verdict.reason == NEVER_POST:
            _drop_text(con, job.job_id)


def _drop_text(con, job_id: str) -> None:
    """Take out what was said in a meeting of the never-post list."""
    db.put(con, "meeting", (job_id,), topics=None, chapters=None, text_left_out=1)
    con.execute("UPDATE reel SET excerpt=NULL WHERE job_id=?", (job_id,))
    con.execute("UPDATE video SET description=NULL, first_line=NULL, edit_map=NULL WHERE job_id=?", (job_id,))


def private_text() -> None:
    """The never-post list can change later: a meeting that is on it now loses its text, and
    one that is private no more gets it back from its job, while that is still here."""
    with _lock, db.connect() as con:
        for row in db.rows(con, "SELECT *, (topics IS NOT NULL OR chapters IS NOT NULL "
                                "OR EXISTS (SELECT 1 FROM reel WHERE reel.job_id=meeting.job_id AND excerpt IS NOT NULL) "
                                "OR EXISTS (SELECT 1 FROM video WHERE video.job_id=meeting.job_id "
                                "AND (description IS NOT NULL OR first_line IS NOT NULL OR edit_map IS NOT NULL))"
                                ") AS has_text FROM meeting"):
            if not row["has_text"] and not row["text_left_out"]:
                continue
            verdict = allowed(row["topic"], row["meeting_id"], row["team_key"], title=row["title"])
            if verdict.reason == NEVER_POST and row["has_text"]:
                _drop_text(con, row["job_id"])
            elif row["text_left_out"] and verdict.certain and verdict.reason not in (NEVER_POST, TEAM_OFF):
                db.put(con, "meeting", (row["job_id"],), text_left_out=0, seen=None)  # catch_up() writes it again


def _dump(value) -> str | None:
    return json.dumps(value, ensure_ascii=False) if value else None


def _keep_reel(con, job: JobRecord, index: int, info, row: dict, words, cover: float | None, now: str, *,
               private: bool, undecided: bool) -> None:
    reel_id = reel_id_of(job.job_id, index)
    artifact = job.artifacts.get(f"shorts/short_{index:02d}.mp4")
    state = job.youtube_shorts.get(index)
    duration = artifact.duration_s if artifact is not None else None
    if duration is None and info is not None:
        duration = info.source_end - info.source_start
    before = db.get(con, "reel", reel_id)
    title = " ".join(((info.title if info else "") or (state.title if state else "")).split())
    if not title and not (before or {}).get("title"):
        title = f"Clip {index}"
    text = ""
    if info is not None and not private:  # a reel cuts words out of its window: only the ones left in it are its words
        window = "" if info.style == "reel" and info.text else _said(words, info.source_start, info.source_end)
        text = window or info.text
    if before and info is not None and before["source_start"] is not None and before["rating"] \
            and abs(before["source_start"] - info.source_start) > ANOTHER_MOMENT_S:
        db.put(con, "reel", (reel_id,), rating=None, rating_reason=None, rated_at=None)  # it was given to another moment
    changed = db.save(
        con, "reel", (reel_id,), job_id=job.job_id, idx=index, title=title or None,
        hook=" ".join(str(row.get("screen_hook_shown") or row.get("screen_hook") or row.get("hook") or "").split()) or None,
        style=(info.style if info else None) or None, duration_s=round(duration, 3) if duration else None,
        source_start=info.source_start if info else None, source_end=info.source_end if info else None,
        excerpt=" ".join(text.split())[:MAX_EXCERPT] or None, cover_at_s=cover,
        undecided=1 if undecided and before is None else None,
        created_at=(before or {}).get("created_at") or _made_at(job, index) or now)
    if job.private_in_shorts:  # the owner called a line in it private: whoever has the reel must take it down
        if not (before or {}).get("withdrawn_at"):
            db.put(con, "reel", (reel_id,), withdrawn_at=now, withdrawn_reason="owner", withdrawn_told=0)
            changed = True
    elif (before or {}).get("withdrawn_reason") == "owner":  # rendered again after it was gone, or the answer was taken back
        db.put(con, "reel", (reel_id,), withdrawn_at=None, withdrawn_reason=None, withdrawn_told=0)
        changed = True
    if changed:
        db.put(con, "reel", (reel_id,), updated_at=now)


def _made_at(job: JobRecord, index: int) -> str | None:
    try:
        made = (_job_dir(job) / f"shorts/short_{index:02d}.mp4").stat().st_mtime
    except OSError:
        return db.when(job.updated_at)
    return db.stamp(datetime.fromtimestamp(made, UTC))


def _first_line(row: dict) -> str | None:
    """The first sentence that is said in a video, as far as it goes on one line."""
    text = " ".join(str(row.get("text") or "").split())
    found = re.match(r".+?[.!?…](?=\s|$)", text)
    return (found[0] if found else text)[:MAX_FIRST_LINE] or None


def _how_made(row: dict, private: bool, versions) -> dict:
    """The columns of a video that say how this rendering was made and what was found in it
    (archive/db.py)."""
    critic, checks = row.get("critic"), row.get("checks")
    marks = {k: critic[k] for k in ("state", "percent", "marks", "stops") if k in critic} if isinstance(critic, dict) else None
    found = {**(checks.get("measured") or {}), "found": sorted({f["check"] for f in checks.get("findings") or []})} \
        if isinstance(checks, dict) and checks.get("state") != "unchecked" else None
    return {"quality_state": row.get("quality_state") or None, "quality_notes": _dump(row.get("quality_notes")),
            "critic": _dump(marks), "first_line": None if private else _first_line(row), "boards": _dump(row.get("boards")),
            "look": row.get("style") or None, "fell_back": row.get("fell_back") or None, "checks": _dump(found),
            "prompt_versions": _dump(versions), "render_s_per_s": _number(row.get("render_s_per_s")),
            "edit_map": None if private else _dump(row.get("edit_map"))}  # the chapters' titles are in it


def _keep_videos(con, job: JobRecord, rendered: set[int], rows: dict, old: bool, now: str, *, private: bool,
                 versions=None) -> None:
    """One row per video, with what we know of how it was made and where it is."""
    from publish import describe, experiments

    states = {("full", 0): None}
    states |= {("topic", i): job.youtube_topics.get(i) for i in describe.rendered_topics(job) | set(job.youtube_topics)}
    states |= {("short", i): job.youtube_shorts.get(i) for i in rendered | set(job.youtube_shorts)}
    for (kind, index), state in states.items():
        name = {"full": "final.mp4", "topic": f"topic/topic_{index:02d}.mp4", "short": f"shorts/short_{index:02d}.mp4"}[kind]
        row, artifact = rows.get(name) or {}, job.artifacts.get(name)
        fields = {
            "hook": " ".join(str(row.get("screen_hook_shown") or row.get("screen_hook") or "").split()) or None,
            "short_style": row.get("style") or None, "layout": row.get("layout") or None,
            "own_score": _score(row.get("own_score")), "on_camera_share": _number(row.get("on_camera")),
            "duration_s": artifact.duration_s if artifact is not None else None,
            **experiments.columns(job.job_id, kind, index),
        }
        upload = _upload_of(job, kind, index)
        if upload is not None:  # the upload list is the final word on what is on the channel
            fields |= _where(upload)
        elif kind == "full" and job.youtube_status == "published" and job.youtube_url:
            fields |= {"url": job.youtube_url, "video_id": job.youtube_video_id}
        elif state is not None:
            fields["title"] = state.title or None
            if state.status == "published" and state.url:
                fields |= {"url": state.url, "video_id": state.video_id, "publish_at": db.when(state.publish_at)}
        _save_video(con, (job.job_id, kind, index), now, made=_how_made(row, private, versions) if row else None, **fields)
        if old and kind == "short" and fields.get("url"):
            db.put(con, "reel", (reel_id_of(job.job_id, index),), published_told=1)


def _upload_of(job: JobRecord, kind: str, index: int):
    """This video of the job in the upload list, once it is on YouTube."""
    from ledger import uploads

    item = {"full": lambda: uploads.full_item(job), "topic": lambda: uploads.topic_item(job, index),
            "short": lambda: uploads.short_item(job, index)}[kind]()
    upload = uploads.get_ledger().get(item.key)
    return upload if upload is not None and upload.state == "published" and upload.job_id == job.job_id else None


def _where(upload) -> dict:
    return {"title": upload.title or None, "url": upload.url, "video_id": upload.video_id,
            "publish_at": db.when(upload.publish_at), "posted_at": db.when(upload.posted_at),
            "privacy": upload.privacy or None}


def _save_video(con, key: tuple[str, str, int], now: str, made: dict | None = None, **fields) -> None:
    """A change of a Short's video is a change of the reel, too: others ask for what changed.
    `made`: what belongs to one rendering, where nothing is an answer too (a note of the
    rendering before does not stay)."""
    before = db.get(con, "video", *key) or {}
    if before.get("video_id") and fields.get("video_id") not in (None, before["video_id"]):  # it went up once more
        db.put(con, "video", key, public=0, public_at=None, checked_at=None)
        if key[1] == "short":
            db.put(con, "reel", (reel_id_of(key[0], key[2]),), published_told=0)
    changed = db.save(con, "video", key, **fields, **{k: v for k, v in (made or {}).items() if v is not None})
    gone = {k: None for k, v in (made or {}).items() if v is None and before.get(k) is not None}
    db.put(con, "video", key, **gone)
    if changed or gone:
        db.put(con, "video", key, updated_at=now)
        if key[1] == "short":
            db.put(con, "reel", (reel_id_of(key[0], key[2]),), updated_at=now)


def _number(value) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _score(value) -> float | None:
    number = _number(value)
    return round(min(10.0, max(0.0, number)), 2) if number is not None else None


# ------------------------------------------------------------------ the hooks


def finishing(job: JobRecord) -> None:
    """Everything of the job is made and its folder is about to be tidied: write it
    down and put its Shorts on the shelf. Never raises: what is missed here is
    done by the next round (archive/upkeep.py)."""
    from reels import shelf

    try:
        with _lock:
            _keep(job, old=False)
        shelf.fill_from(job)
    except Exception:
        logger.exception("job %s: could not be written to the archive", job.job_id)


def uploaded(job: JobRecord, kind: str, index: int | None, description: str = "") -> None:
    """A video of the job went up. Never raises into the upload."""
    try:
        from publish import experiments

        keep(job)
        with db.connect() as con:
            if (db.get(con, "meeting", job.job_id) or {}).get("text_left_out"):
                description = ""
            _save_video(con, (job.job_id, kind, index or 0), db.now_iso(), description=description or None,
                        title_style=experiments.cfg_of(job.job_id, kind, index).title_style)
    except Exception:
        logger.exception("job %s: an upload could not be written to the archive", job.job_id)


def before_delete(job: JobRecord | None) -> None:
    """The files of this job are about to go. Never raises: a clean-up must go on."""
    from reels import shelf

    try:
        if job is not None and not job.files_deleted and keep(job):
            shelf.fill_from(job)
            with db.connect() as con:
                db.put(con, "meeting", (job.job_id,), files_gone_at=db.now_iso())
    except Exception:
        logger.exception("job %s: could not be written to the archive before its files go", job.job_id)


def withdraw(job_id: str, *, replaced: bool = False) -> None:
    """A person threw this job away: its Shorts must not be used any more, except
    those already on YouTube. `replaced`: the meeting is edited again, so this
    edit is no meeting of its own any more. What was said in them goes, too. Never raises."""
    try:
        with _lock, db.connect() as con:
            now = db.now_iso()
            for reel in db.rows(con, "SELECT reel.*, video.url FROM reel LEFT JOIN video ON video.job_id=reel.job_id "
                                     "AND video.kind='short' AND video.idx=reel.idx WHERE reel.job_id=? "
                                     "AND withdrawn_at IS NULL", job_id):
                if replaced or not reel["url"]:
                    db.put(con, "reel", (reel["reel_id"],), withdrawn_at=now, withdrawn_reason="owner", excerpt=None,
                           updated_at=now)
                    db.put(con, "video", (job_id, "short", reel["idx"]), first_line=None, edit_map=None)
            if replaced:
                db.put(con, "meeting", (job_id,), replaced_at=now)
    except Exception:
        logger.exception("job %s: its Shorts could not be withdrawn", job_id)


# ------------------------------------------------------------------ catching up


def _seen(job_id: str) -> str | None:
    try:
        found = (get_settings().jobs_dir / job_id / "job.json").stat()
    except OSError:
        return None
    return f"{found.st_mtime_ns}:{found.st_size}"


def catch_up() -> None:
    """Write every finished job that is new or changed since it was written."""
    from api.jobs import job_store

    with _lock:
        with db.connect() as con:
            first = db.get_meta(con, FILLED) is None
            known = {row["job_id"]: row["seen"] for row in db.rows(con, "SELECT job_id, seen FROM meeting")}
        for job_id in job_store.list_ids():
            if known.get(job_id) is not None and known[job_id] == _seen(job_id):
                continue
            try:
                job = job_store.get(job_id)
                if job is not None:
                    keep(job, old=first and job_id not in known)
            except Exception:
                logger.exception("job %s: could not be written to the archive", job_id)
        if first:
            _from_the_lists()
            with db.connect() as con:
                db.set_meta(con, FILLED, db.now_iso())


def follow_uploads() -> None:
    """What changed on the upload list without a change of the job: a new time to go
    public (publish/repack.py), a video a person found on YouTube."""
    from ledger.uploads import get_ledger

    now = db.now_iso()
    with _lock, db.connect() as con:
        for upload in get_ledger().posted():
            if db.get(con, "meeting", upload.job_id) is not None:
                _save_video(con, (upload.job_id, upload.kind, upload.index or 0), now, **_where(upload))


def _from_the_lists() -> None:
    """The first fill, for meetings whose job is gone already: what the upload
    list, the autopilot's record and the views database still know of them."""
    from analytics import db as views
    from autopilot.store import store
    from ledger.uploads import get_ledger

    with db.connect() as con:
        for upload in reversed(get_ledger().posted()):  # oldest first: the newest name wins
            if not upload.job_id:
                continue
            topic, meeting_id = upload.topic, upload.meeting_id
            if topic is None and upload.source.startswith("zoom:"):
                followed = store.find(upload.source.removeprefix("zoom:"))
                if followed is not None:
                    topic, meeting_id = followed.topic or None, followed.meeting_id
            if db.get(con, "meeting", upload.job_id) is None:
                team_key, team = _team(topic, upload.meeting)
                at = db.when(upload.posted_at) or db.now_iso()
                db.save(con, "meeting", (upload.job_id,), source=upload.source, topic=topic, meeting_id=meeting_id,
                        title=" ".join(upload.meeting.split()) or None, team_key=team_key, team=team,
                        date=upload.meeting_date, created_at=at, finished_at=at, updated_at=at)
            if upload.kind == "short" and upload.index:
                reel_id = reel_id_of(upload.job_id, upload.index)
                if db.get(con, "reel", reel_id) is None:
                    at = db.when(upload.posted_at) or db.now_iso()
                    clip = upload.clip or (None, None)
                    db.save(con, "reel", (reel_id,), job_id=upload.job_id, idx=upload.index, title=upload.title or None,
                            style=upload.style, source_start=clip[0], source_end=clip[1], created_at=at, updated_at=at,
                            duration_s=round(clip[1] - clip[0], 3) if upload.clip else None, published_told=1)
            _save_video(con, (upload.job_id, upload.kind, upload.index or 0), db.now_iso(), **_where(upload),
                        short_style=upload.style, layout=upload.layout)
        with views.connect() as known:
            made = [dict(row) for row in known.execute("SELECT * FROM videos WHERE ours=1 AND video_id != ''")]
        for row in made:
            for note in db.rows(con, "SELECT * FROM video WHERE video_id=?", row["video_id"]):
                db.save(con, "video", (note["job_id"], note["kind"], note["idx"]), hook=note["hook"] or row["screen_hook"],
                        title_style=row["title_style"], short_style=note["short_style"] or row["short_style"],
                        layout=note["layout"] or row["layout"], thumb_arm=row["thumb_arm"],
                        duration_s=note["duration_s"] or row["duration_s"])


# ------------------------------------------------------------------ reading back


def as_job(row: dict, videos: list[dict]) -> JobRecord:
    """The record of a job whose folder is gone, as far as the archive knows it: its
    names, dates, what was made (no file is there any more) and its links."""
    made = json.loads(row["files"] or "{}")
    job = JobRecord(
        job_id=row["job_id"], status=JobStatus.DONE, title=row["title"] or "", meeting_date=row["date"],
        zoom_meeting={"topic": row["topic"], "meeting_id": row["meeting_id"]},
        artifacts={name: ArtifactInfo(path=name, on_disk=False, **about) for name, about in made.items()},
        created_at=datetime.fromisoformat(row["created_at"]), updated_at=datetime.fromisoformat(row["finished_at"]),
        files_deleted=True, private_open=row["private_open"], private_in_shorts=row["private_in_shorts"])
    for video in videos:
        if not video["url"]:
            continue
        if video["kind"] == "full":
            job.youtube_status, job.youtube_url, job.youtube_video_id = "published", video["url"], video["video_id"]
        else:
            where = job.youtube_shorts if video["kind"] == "short" else job.youtube_topics
            where[video["idx"]] = YoutubeUpload(status="published", title=video["title"] or "", url=video["url"],
                                                video_id=video["video_id"], publish_at=db.shown(video["publish_at"]))
    return job


def gone_jobs(here: set[str]) -> list[JobRecord]:
    """as_job() of every archived meeting whose job is not in `here` (and was not edited again)."""
    with db.connect() as con:
        videos: dict[str, list[dict]] = {}
        for video in db.rows(con, "SELECT * FROM video WHERE url IS NOT NULL"):
            videos.setdefault(video["job_id"], []).append(video)
        return [as_job(row, videos.get(row["job_id"], []))
                for row in db.rows(con, "SELECT * FROM meeting WHERE replaced_at IS NULL") if row["job_id"] not in here]


def known(job_id: str) -> dict | None:
    """Everything kept about one meeting: its row, with "videos" and "reels"; None when unknown."""
    with db.connect() as con:
        row = db.get(con, "meeting", job_id)
        if row is None or row["replaced_at"]:
            return None
        return {**row, "videos": db.rows(con, "SELECT * FROM video WHERE job_id=? ORDER BY kind, idx", job_id),
                "reels": db.rows(con, "SELECT * FROM reel WHERE job_id=? ORDER BY idx", job_id)}


def forget_names() -> None:
    """The owner stopped sharing the speakers' names: none stays behind here."""
    with db.connect() as con:
        con.execute("UPDATE meeting SET speakers=NULL WHERE speakers IS NOT NULL")


def names_from_jobs() -> None:
    """The owner shares the names (again): add them where the transcript is still here."""
    from api.jobs import job_store

    with db.connect() as con:
        for row in db.rows(con, "SELECT job_id FROM meeting WHERE speakers IS NULL AND speaker_count > 0"):
            if job_store.get(row["job_id"]) is not None:
                names = _speakers(_read_json(get_settings().jobs_dir / row["job_id"] / "transcript.json"))
                db.save(con, "meeting", (row["job_id"],), speakers=_dump(names))


def no_short_reasons(sources: list[str]) -> dict[str, str]:
    """source ("zoom:<uuid>") -> why its newest edit has no Short, for those that have none."""
    if not sources:
        return {}
    marks = ",".join("?" * len(sources))
    with db.connect() as con:
        rows = db.rows(con, f"SELECT source, no_short_reason FROM meeting WHERE replaced_at IS NULL AND source IN "
                            f"({marks}) ORDER BY finished_at", *sources)
    return {row["source"]: row["no_short_reason"] for row in rows if row["no_short_reason"]}
