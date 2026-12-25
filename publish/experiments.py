"""Tests: one setting with two values, so that it can be seen which does better. Another program starts
them, when the owner allows it (`outside_tests`); a person can stop them at any time. What the numbers
say is judged by whoever started the test, never here.

Which videos take part is frozen in the job when it first starts (tests.json in its folder), only for a
team that is posted for everyone. A video gets its side when it is planned: the first video of a pair by
chance, the second the other side, so the sides are never more than one apart. The Shorts of one meeting
make the pairs among themselves; long videos are paired from meeting to meeting. The side stands on the
video for good, in the archive and in the views database, and is what everything that makes or posts
that video reads (`cfg_of`). A video is in one test at most, ever.

What can't be compared leaves the test, and its place goes to another video: a video that was not made or
is never posted, and one where the choice made no difference (no question to open on, a reel that had to
be made in another look). Where that can be known before, it is asked before a side is given, so that it
says nothing about either side.

A test ends by itself at its last video (`full`) or its last day (`ended`). It is stopped by whoever
started it, by a person, or because somebody changed the setting that is tested."""

from __future__ import annotations

import json
import threading
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from random import Random

from archive import db
from core.config import get_settings
from core.logging import get_logger
from core.registry import SETTINGS, say
from ledger import audit

from . import settings as publishing

logger = get_logger(__name__)

ARMS = ("A", "B")
RUNNING, STOPPED, FULL, ENDED = "running", "stopped", "full", "ended"
CHANGED = "setting_changed"  # stopped_reason, as the contract names it
SHORT, TOPIC, LONG = "short", "topic", "full"
YOUTUBE = "youtube"
DESIGN = "alternate"
# the videos a setting is about; the first one counts when the caller names none
FORMATS = {
    "shorts_hook_seconds": (SHORT,), "reel_caption_style": (SHORT,), "shorts_style": (SHORT,), "reel_opening": (SHORT, TOPIC),
    "full_opening": (LONG,), "full_intro": (LONG,), "title_style": (LONG,), "thumbnail_mode": (LONG, TOPIC),
}
VIDEOS = {SHORT: "Shorts", TOPIC: "topic videos", LONG: "full videos"}
GONE_AFTER = timedelta(days=1)

_lock = threading.RLock()  # a side is given, and a test begun or ended, one at a time


class No(ValueError):
    """Why something can't be done, in words for a person; `code` is the contract's word for it."""

    def __init__(self, text: str, code: str = "INVALID_INPUT") -> None:
        super().__init__(text)
        self.code = code


# ------------------------------------------------------------------ what a video gets


@dataclass(frozen=True)
class Side:
    experiment_id: str
    arm: str
    key: str
    value: object


def _side(row: dict | None) -> Side | None:
    return Side(row["experiment_id"], row["arm"], row["setting"], json.loads(row["value"])) if row else None


_ITEM = ("SELECT i.*, e.setting FROM experiment_item i JOIN experiment e ON e.id=i.experiment_id WHERE i.applied=1 AND i.job_id=?")


def side_of(job_id: str, kind: str, index: int) -> Side | None:
    """The side this video has, None when it is in no test. Never raises: no answer means the normal settings."""
    try:
        with db.connect() as con:
            return _side(next(iter(db.rows(con, f"{_ITEM} AND i.kind=? AND i.idx=?", job_id, kind, index or 0)), None))
    except Exception:
        logger.exception("could not look up whether a video is in a test; the normal settings are used")
        return None


def cfg_of(job_id: str, kind: str, index: int | None = 0, base: publishing.Publishing | None = None) -> publishing.Publishing:
    """The settings as they are for this video: the value of its side wins."""
    base = base or publishing.current()
    side = side_of(job_id, kind, index or 0)
    return replace(base, **{side.key: side.value}) if side else base


def columns(job_id: str, kind: str, index: int | None = 0) -> dict:
    """The side as it is stored with the video."""
    side = side_of(job_id, kind, index or 0)
    return {"experiment_id": side.experiment_id, "arm": side.arm} if side else {}


def _next_arm(rows: list[dict], seed: str, job_id: str, kind: str) -> str:
    """The side of the next video of a test. `rows`: every video it had so far."""
    inside = Counter(r["arm"] for r in rows if r["applied"] and r["job_id"] == job_id)
    if inside and kind != SHORT:
        return max(ARMS, key=lambda arm: inside[arm])  # long videos are compared from meeting to meeting
    for count in (inside, Counter(r["arm"] for r in rows if r["applied"])):
        if count["A"] != count["B"]:
            return "A" if count["A"] < count["B"] else "B"
    return Random(f"{seed}:{len(rows)}").choice(ARMS)


TESTS_FILE = "tests.json"


@dataclass
class JobTests:
    """The tests the videos of one job take part in. Without a job it does nothing."""

    job_id: str = ""
    of: dict[str, str] = field(default_factory=dict)  # kind of video -> the test

    def _test(self, kind: str) -> dict | None:
        if not self.of.get(kind):
            return None
        try:
            with db.connect() as con:
                return _get(con, self.of[kind])
        except Exception:
            logger.exception("job %s: its test could not be read; the normal settings are used", self.job_id)
            return None

    def compares(self, kind: str, key: str, value: object = None) -> bool:
        """Whether this setting is tested on this kind of video here (with this value as one of the two)."""
        test = self._test(kind)
        return test is not None and test["setting"] == key and (value is None or value in test["arms"].values())

    def give(self, kind: str, index: int = 0, fits: Callable[[str], bool] = lambda key: True) -> Side | None:
        """The side of this video, given now when it has none yet. `fits(setting)`: whether both values can
        be made of this very video; when not, it is left out and nothing is given."""
        if not self.job_id:
            return None
        try:
            with _lock, db.connect() as con:
                had = next(iter(db.rows(con, "SELECT i.*, e.setting FROM experiment_item i JOIN experiment e ON e.id=i.experiment_id "
                                             "WHERE i.job_id=? AND i.kind=? AND i.idx=?", self.job_id, kind, index)), None)
                if had is not None:  # made again: the same side, also when the test is over
                    if not fits(had["setting"]):
                        _drop(con, had, "both values can't be made of it")
                        return None
                    return _side(had) if _apply(con, had) else None
                test = _get(con, self.of.get(kind) or "")
                if test is None or _over(con, test)["state"] != RUNNING or not fits(test["setting"]):
                    return None
                rows = db.rows(con, "SELECT * FROM experiment_item WHERE experiment_id=?", test["id"])
                arm = _next_arm(rows, test["seed"], self.job_id, kind)
                row = {"job_id": self.job_id, "kind": kind, "idx": index, "experiment_id": test["id"], "arm": arm,
                       "value": json.dumps(test["arms"][arm]), "applied": 1, "at": db.now_iso()}
                con.execute(f"INSERT INTO experiment_item ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", (*row.values(),))
                if sum(r["applied"] for r in rows) + 1 >= test["max_items"]:
                    _end(con, test["id"], FULL)
                logger.info("job %s: %s %d is side %s of the test of %s", self.job_id, kind, index, arm, test["setting"])
                return _side({**row, "setting": test["setting"]})
        except Exception:
            logger.exception("job %s: a side could not be given; the normal settings are used", self.job_id)
            return None

    def cfg(self, kind: str, index: int = 0, base: publishing.Publishing | None = None) -> publishing.Publishing:
        return cfg_of(self.job_id, kind, index, base) if self.job_id else base or publishing.current()

    def drop(self, kind: str, index: int, why: str) -> None:
        if self.job_id:
            leave(self.job_id, kind, index, why)

    # ---- after the render: did the choice make a difference?

    def after_shorts(self, results: list) -> None:
        """`results`: the Shorts (slice.pipeline.ShortResult) that were made."""
        made = {r.clip.index: r for r in results}
        for index, side in self._given(SHORT):
            result = made.get(index)
            why = "it was not made" if result is None else no_difference(side, result)
            if why:
                self.drop(SHORT, index, why)

    def after_full(self, out) -> None:
        """`out`: outputs.RenderOutputs."""
        for _, side in self._given(LONG):
            shown = {"full_opening": out.opening, "full_intro": "off" if not out.intro_s else "after_opening" if out.intro_at_s > 0 else "first"}
            if side.key in shown and shown[side.key] != side.value:
                self.drop(LONG, 0, "it could not be put together like that")

    def after_topics(self, rows: list[dict]) -> None:
        """`rows`: the topic videos of the manifest."""
        made = {int(row["file"].rsplit("_", 1)[1].removesuffix(".mp4")): row for row in rows}
        for index, side in self._given(TOPIC):
            if index not in made or (side.key == "reel_opening" and not made[index]["open_s"]):
                self.drop(TOPIC, index, "it was not made" if index not in made else "it has no opening")

    def _given(self, kind: str) -> list[tuple[int, Side]]:
        if not self.job_id:
            return []
        try:
            with db.connect() as con:
                return [(r["idx"], _side(r)) for r in db.rows(con, f"{_ITEM} AND i.kind=?", self.job_id, kind)]
        except Exception:
            logger.exception("job %s: its sides could not be read", self.job_id)
            return []


def no_difference(side: Side, result) -> str:
    """Why this finished Short can't stand for its side, "" when it can. The same for both sides, wherever
    the reason has nothing to do with the side."""
    if side.key == "shorts_style":
        return "" if result.style == side.value else "it had to be made in another look"
    if side.key == "reel_caption_style":
        if result.style != "reel":
            return "it had to be made in another look"
        return "" if 2 * sum(bool(cue.words) for cue in result.cues) >= len(result.cues) else "the times of its words are estimates"
    if side.key == "shorts_hook_seconds":
        if result.style not in ("reel", "new"):
            return "its look has no words on the first frame"
        return "" if result.hook_text or (result.plan or {}).get("hook") else "there were no words for the first frame"
    return ""


def for_job(job, folder: Path) -> JobTests:
    """The tests that run when this job first starts; the same ones when it is started again. Never raises."""
    path = folder / TESTS_FILE
    try:
        kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        if not isinstance(kept, dict):
            kept = {r["format"]: r["id"] for r in _running()} if _for_everyone(job) else {}
            folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(kept), encoding="utf-8")
        return JobTests(job.job_id, {str(k): str(v) for k, v in kept.items()})
    except Exception:
        logger.exception("job %s: the running tests could not be read; it takes part in none", job.job_id)
        return JobTests(job.job_id)


def _for_everyone(job) -> bool:
    """Whether the videos of this meeting go out for everyone: nobody could be counted on the others."""
    from . import series

    cfg, tier = publishing.current(), series.tier_for_job(job)
    return cfg.autopilot_privacy == "public" and (tier == "public" or (tier == "unknown" and cfg.series_mode == "allow_all"))


# ------------------------------------------------------------------ leaving a test


def _mark(con, row: dict, on: bool) -> None:
    """Writes the side beside the video in both databases, or takes it away."""
    from analytics import db as views
    from archive import keep

    values = (row["experiment_id"], row["arm"]) if on else (None, None)
    now = db.now_iso()
    video = db.get(con, "video", row["job_id"], row["kind"], row["idx"])
    if video is None or (video["experiment_id"], video["arm"]) == values:
        return
    db.put(con, "video", (row["job_id"], row["kind"], row["idx"]), experiment_id=values[0], arm=values[1], updated_at=now)
    if row["kind"] == SHORT:  # others ask which reels changed
        db.put(con, "reel", (keep.reel_id_of(row["job_id"], row["idx"]),), updated_at=now)
    if video["video_id"]:
        with views.connect() as known:
            known.execute("UPDATE videos SET experiment_id=?, arm=? WHERE video_id=?", (*values, video["video_id"]))


def _drop(con, row: dict, why: str) -> None:
    if row["applied"]:
        con.execute("UPDATE experiment_item SET applied=0, why=? WHERE job_id=? AND kind=? AND idx=?",
                    (why, row["job_id"], row["kind"], row["idx"]))
        logger.info("job %s: %s %d leaves its test: %s", row["job_id"], row["kind"], row["idx"], why)
        test = _get(con, row["experiment_id"])
        # its place is free again: the test goes on, unless another one runs there by now or it may not any more
        if test["state"] == FULL and _time(test["ends_at"]) > datetime.now(UTC) and _may_go_on(test) and not db.rows(
                con, "SELECT id FROM experiment WHERE state=? AND format=?", RUNNING, test["format"]):
            db.put(con, "experiment", (test["id"],), state=RUNNING, stopped_at=None)
    _mark(con, row, False)


def _may_go_on(test: dict) -> bool:
    """Whether the owner still allows this test, and nobody changed its setting since it began."""
    cfg, last = publishing.current(), audit.last_change(test["setting"])
    return (cfg.outside_tests and test["setting"] in cfg.outside_allowed_keys
            and (last is None or _time(last["at"]) < _time(test["started_at"]).replace(microsecond=0)))


def _apply(con, row: dict) -> bool:
    """The video counts in its test (again). False: it had left, and its place went to another one."""
    if not row["applied"]:
        test = _get(con, row["experiment_id"])
        free = test["max_items"] - sum(_counts(con, test["id"]).values())
        if free <= 0:
            return False
        con.execute("UPDATE experiment_item SET applied=1, why=NULL WHERE job_id=? AND kind=? AND idx=?",
                    (row["job_id"], row["kind"], row["idx"]))
        if free == 1 and test["state"] == RUNNING:
            _end(con, test["id"], FULL)
    _mark(con, row, True)
    return True


def _change(where: str, args: tuple, change: Callable) -> None:
    try:
        with _lock, db.connect() as con:
            for row in db.rows(con, f"SELECT i.* FROM experiment_item i JOIN experiment e ON e.id=i.experiment_id {where}", *args):
                change(con, row)
    except Exception:
        logger.exception("a video could not be taken out of its test")


def leave(job_id: str, kind: str, index: int | None, why: str) -> None:
    """This video does not count in its test (any more). Never raises."""
    _change("WHERE i.job_id=? AND i.kind=? AND i.idx=?", (job_id, kind, index or 0), lambda con, row: _drop(con, row, why))


def picture(video_id: str, ours: bool) -> None:
    """Whether our own picture is on this video now: one that was refused says nothing about pictures."""
    _change("JOIN video v ON v.job_id=i.job_id AND v.kind=i.kind AND v.idx=i.idx WHERE v.video_id=? AND e.setting='thumbnail_mode' "
            "AND i.value='\"custom\"'", (video_id,),
            _apply if ours else lambda con, row: _drop(con, row, "our picture is not on it"))


def title_counts(job, title: str) -> None:
    """Right before a full video goes up: in a test of titles it counts only when the app had a topic for its
    title, whichever side it is on, and when nobody typed another one."""
    from . import describe

    side = side_of(job.job_id, LONG, 0)
    if side is None or side.key != "title_style":
        return
    if title != describe.full_title(job):
        leave(job.job_id, LONG, 0, "a person gave it another title")
    elif not describe._title_candidates(job):
        leave(job.job_id, LONG, 0, "there was no topic for its title")


def tidy(now: datetime | None = None) -> None:
    """Ends the tests whose last day is over, and gives the places of videos that will never be posted to others."""
    now = now or datetime.now(UTC)
    with _lock, db.connect() as con:
        for test in _all(con):
            _over(con, test, now)
        for row in db.rows(con, "SELECT i.*, m.files_gone_at, m.replaced_at, m.job_id AS known FROM experiment_item i "
                                "LEFT JOIN video v ON v.job_id=i.job_id AND v.kind=i.kind AND v.idx=i.idx "
                                "LEFT JOIN meeting m ON m.job_id=i.job_id WHERE i.applied=1 AND v.video_id IS NULL AND i.at < ?",
                           db.stamp(now - GONE_AFTER)):
            here = (get_settings().jobs_dir / row["job_id"]).is_dir()
            if row["replaced_at"] or row["files_gone_at"] or not here:
                _drop(con, row, "it was never posted")


# ------------------------------------------------------------------ the tests themselves


def _read(row: dict) -> dict:
    return {**row, "arms": json.loads(row["arms"]), "platforms": json.loads(row["platforms"])}


def _get(con, id_: str) -> dict | None:
    row = next(iter(db.rows(con, "SELECT * FROM experiment WHERE lower(id)=?", id_.lower())), None)
    return _read(row) if row else None


def _all(con) -> list[dict]:
    return [_read(r) for r in db.rows(con, "SELECT * FROM experiment ORDER BY started_at DESC, id")]


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _end(con, id_: str, state: str, **more) -> None:
    db.put(con, "experiment", (id_,), state=state, stopped_at=db.now_iso(), **more)


def _over(con, test: dict, now: datetime | None = None) -> dict:
    """The test, ended when its last day is over."""
    if test["state"] == RUNNING and _time(test["ends_at"]) <= (now or datetime.now(UTC)):
        _end(con, test["id"], ENDED)
        return {**test, "state": ENDED}
    return test


def _running() -> list[dict]:
    with _lock, db.connect() as con:
        return [t for t in _all(con) if _over(con, t)["state"] == RUNNING]


def _counts(con, id_: str) -> dict[str, int]:
    found = {r["arm"]: r["n"] for r in db.rows(con, "SELECT arm, COUNT(*) n FROM experiment_item WHERE experiment_id=? AND applied=1 "
                                                    "GROUP BY arm", id_)}
    return {arm: found.get(arm, 0) for arm in ARMS}


def _value(key: str, value: object) -> object:
    s = SETTINGS[key]
    try:
        clean = publishing._check(key, value)
    except ValueError as exc:
        raise No(str(exc)) from exc
    if clean not in s.test_values:
        raise No(f"\"{s.label}\" can be tested with these two only: {' and '.join(say(s, v) for v in s.test_values)}.")
    return clean


def _no_use(cfg: publishing.Publishing, key: str, kind: str) -> str:
    """Why nobody would see a difference with the settings as they are, "" when they would."""
    if cfg.autopilot_privacy != "public":
        return "The videos do not go up for everyone now, so nobody could be counted."
    if (kind == SHORT and not cfg.shorts_per_meeting) or (kind == TOPIC and not (cfg.topic_cuts and cfg.topic_cuts_per_meeting)):
        return f"No {VIDEOS[kind]} are made now."
    if key == "reel_caption_style" and cfg.shorts_style != "reel":
        return "Shorts are not made in the reel look now, and only that one has these captions."
    if key == "shorts_hook_seconds" and cfg.shorts_style not in ("reel", "new"):
        return "The look that Shorts have now has no words on the first frame."
    if key == "reel_opening" and kind == TOPIC and not cfg.topic_cold_open:
        return "Topic videos start with their topic now, without an opening."
    if key == "full_intro" and (not cfg.intro_outro_enabled or cfg.full_opening == "none"):
        return "Full videos have no intro or no opening now."
    return ""


def start(*, id: str, key: str, arms: dict[str, object], design: str, platforms: list[str], format: str | None, seed: int, max_items: int,
          ends_at: datetime, reason: str, source: str, caller: str) -> dict:
    """Start a test, or say again how it was started: the same id twice changes nothing."""
    try:
        if id.lower() != str(uuid.UUID(id)):  # written in another way; capitals stay as they were sent
            id = str(uuid.UUID(id))
    except ValueError:
        raise No("experiment_id must be a uuid.") from None
    kinds = FORMATS.get(key, ())
    if key not in SETTINGS or not SETTINGS[key].testable or not kinds:
        raise No("This setting can't be tested.")
    label = SETTINGS[key].label
    kind = format or kinds[0]
    clean = {arm: _value(key, arms[arm]) for arm in ARMS}
    asked = {"caller": caller, "setting": key, "arms": clean, "design": design, "platforms": sorted(set(platforms)), "format": kind,
             "seed": str(seed), "max_items": max_items, "ends_at": db.stamp(ends_at if ends_at.tzinfo else ends_at.replace(tzinfo=UTC))}
    with _lock, db.connect() as con:
        known = _get(con, id)
        if known is not None:
            if any(known[name] != value for name, value in asked.items()):
                raise No("There is a test with this id already, and it is another one.", "CONFLICT")
            return _started(known)
        cfg = publishing.current()
        if not cfg.outside_tests:
            raise No(f"The owner has not allowed other programs to run tests (the setting \"{SETTINGS['outside_tests'].label}\").",
                     "ACCESS_DENIED")
        if key not in cfg.outside_allowed_keys:
            raise No(f"The owner has not allowed other programs to change \"{label}\".", "ACCESS_DENIED")
        if design != DESIGN:
            raise No("A video is made once and goes to one place, so only the design alternate works here.")
        if asked["platforms"] != [YOUTUBE]:
            raise No("The Editor posts on YouTube only.")
        if kind not in kinds:
            raise No(f"\"{label}\" is about {' and '.join(VIDEOS[k] for k in kinds)}, not about {VIDEOS.get(kind, kind)}.")
        if clean["A"] == clean["B"]:
            raise No("Both sides have the same value, so there is nothing to compare.")
        if _time(asked["ends_at"]) <= datetime.now(UTC):
            raise No("The test would be over before it begins.")
        if why := _no_use(cfg, key, kind):
            raise No(why, "CONFLICT")
        for other in _all(con):
            if _over(con, other)["state"] == RUNNING and other["format"] == kind:
                raise No(f"A test of \"{SETTINGS[other['setting']].label}\" runs on {VIDEOS[kind]} already. One at a time, or nobody "
                         "could say what made the difference.", "CONFLICT")
        row = {**asked, "arms": json.dumps(clean), "platforms": json.dumps(asked["platforms"]), "state": RUNNING,
               "started_at": db.now_iso(), "reason": reason, "source": source}
        db.save(con, "experiment", (id,), **row)
    audit.write(audit.Who(caller, "program"), "test_started", key=id, reason=reason,
                text=f"A test began: {label}, {say(SETTINGS[key], clean['A'])} or {say(SETTINGS[key], clean['B'])}")
    return _started({"id": id, **row})


def _started(row: dict) -> dict:
    return {"experiment_id": row["id"], "state": RUNNING, "started_at": db.shown(row["started_at"])}


def _stop(row: dict, reason: str, who: audit.Who) -> bool:
    """False: it was over already, and keeps the way it ended. A test that is only full can be stopped: it
    would go on when one of its videos leaves."""
    with _lock, db.connect() as con:
        test = _over(con, _get(con, row["id"]))
        if test["state"] not in (RUNNING, FULL):
            return False
        _end(con, row["id"], STOPPED, stopped_reason=reason, stopped_by=who.name[:64])
    said = "" if reason != CHANGED else ", because the setting was changed"
    audit.write(who, "test_stopped", key=row["id"], text=f"A test was stopped{said}: {SETTINGS[row['setting']].label}",
                reason="" if reason == CHANGED else reason)
    return True


def find(id_: str) -> dict:
    with db.connect() as con:
        row = _get(con, str(id_))
    if row is None:
        raise No("There is no such test.", "NOT_FOUND")
    return row


def stop(id_: str, *, keep: str | None, reason: str, caller: str, make: Callable[[str, object, str], None]) -> dict:
    """The program that started it stops it, and may make one side the setting. That is done by
    `make(setting, value, source)`, with the same checks as any change from outside, and never against a
    person who changed the setting meanwhile."""
    row = find(id_)
    if row["caller"] != caller:
        raise No("Another program started this test.", "ACCESS_DENIED")
    key = row["setting"]
    if keep and row["kept"] not in (None, keep):
        raise No(f"Side {row['kept']} was kept already.", "CONFLICT")
    if keep and row["kept"] is None:
        last = audit.last_change(key)
        by_others = last is not None and _time(last["at"]) >= _time(row["started_at"]).replace(microsecond=0) \
            and (last.get("where"), last.get("by")) != ("program", caller)
        if row["stopped_reason"] == CHANGED or by_others:
            raise No("This setting was changed meanwhile, so it stays as it is.", "CONFLICT")
        if key not in publishing.current().outside_allowed_keys:
            raise No(f"The owner has not allowed other programs to change \"{SETTINGS[key].label}\".", "ACCESS_DENIED")
    _stop(row, reason, audit.Who(caller, "program"))
    if keep and row["kept"] is None:
        make(key, row["arms"][keep], f"test {row['id'][:8]}")
        with db.connect() as con:
            db.put(con, "experiment", (row["id"],), kept=keep)
    kept = keep or row["kept"]
    with db.connect() as con:
        count = _counts(con, row["id"])
    return {"experiment_id": row["id"], "state": STOPPED, "items_a": count["A"], "items_b": count["B"],
            "kept": row["arms"][kept] if kept else None}


def stop_by_person(id_: str, who: audit.Who) -> None:
    if not _stop(find(id_), "A person stopped it.", who):
        raise No("This test is over already.", "CONFLICT")


def settings_changed(names: list[str], who: audit.Who, cfg: publishing.Publishing) -> None:
    """Whoever changes the tested setting ends its test; switching tests off ends all of them. Never raises:
    the change itself is saved already."""
    try:
        if not ({*names} & {*FORMATS, "outside_tests", "outside_allowed_keys"}):
            return
        for row in _running():
            if row["setting"] in names:
                _stop(row, CHANGED, who)
            elif not cfg.outside_tests:
                _stop(row, "The owner switched tests off.", who)
            elif row["setting"] not in cfg.outside_allowed_keys:
                _stop(row, "The owner took this setting off the list of what other programs may change.", who)
    except Exception:
        logger.exception("the test of a setting that was changed could not be ended")


# ------------------------------------------------------------------ how they stand


def listed() -> list[dict]:
    """As the contract wants them, the ended ones too, the newest first."""
    with _lock, db.connect() as con:
        out = []
        for test in _all(con):
            test, count = _over(con, test), _counts(con, test["id"])
            out.append({
                "experiment_id": test["id"], "key": test["setting"], "arms": [{"arm": a, "value": test["arms"][a]} for a in ARMS],
                "design": test["design"], "platforms": test["platforms"], "format": test["format"], "state": test["state"],
                "started_at": db.shown(test["started_at"]), "ends_at": db.shown(test["ends_at"]), "items_a": count["A"],
                "items_b": count["B"], "stopped_reason": test["stopped_reason"]})
        return out


SAID = {RUNNING: "running", STOPPED: "stopped", FULL: "over: every video has its side", ENDED: "over: its last day has passed"}


def views() -> list[dict]:
    """In words, for the page, the console and the chat."""
    with _lock, db.connect() as con:
        found = [(_over(con, t), _counts(con, t["id"])) for t in _all(con)]
    zone = publishing.team_zone()

    def day(text: str) -> str:
        at = _time(text).astimezone(zone)
        return f"{at.day} {at:%b %Y}"

    out = []
    for test, count in found:
        s, changed = SETTINGS[test["setting"]], test["stopped_reason"] == CHANGED
        out.append({
            "id": test["id"], "what": s.label, "videos": VIDEOS[test["format"]], "running": test["state"] == RUNNING,
            "sides": [{"side": a, "value": say(s, test["arms"][a]), "count": count[a]} for a in ARMS], "most": test["max_items"],
            "state": "stopped, because the setting was changed" if changed else SAID[test["state"]],
            "began": day(test["started_at"]), "until": day(test["ends_at"]), "by": test["caller"], "why": test["reason"] or "",
            "kept": say(s, test["arms"][test["kept"]]) if test["kept"] else None})
    return out
