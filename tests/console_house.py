"""An Editor with something going on in it, for the tests of the console and the chat. Every name is invented.

The planted meeting PRIVATE is on the never-post list and NEW is of a team nobody decided about; the first
may appear nowhere, the second only in the inbox item that asks about it."""

import json
import uuid
from datetime import UTC, datetime, timedelta

import api.main as api_main
from archive import db, keep
from autopilot.store import Meeting
from buddy import console
from buddy.kit.console import Who
from core.config import get_settings
from publish import series
from publish import settings as publishing
from tests.contract_check import CONTRACTS, _check
from tests.test_autopilot import World
from tests.test_reel_fix import REEL, _reel_job

PRIVATE = "Operations Zebra Budget"
NEW = "Solar Kites Meeting"
NEW_REEL = "kites-1:short_01"
OPEN = "Garden Robots Meeting"
OWNER = "user:owner"
TOOLS = json.loads((CONTRACTS / "console-v1.schema.json").read_text(encoding="utf-8"))["tools"]


def fits(tool: str, side: str, value: dict) -> None:
    _check(TOOLS[tool][side], value, f"the {side} of {tool}")


class Desk:
    """The console as the Command Center uses it; every answer must fit the contract."""

    def __init__(self, person: str = OWNER) -> None:
        self.person = person

    def see(self, tool: str, **given) -> dict:
        out = console.console().call(f"console_{tool}", given, Who(self.person, "console", uuid.uuid4().hex))
        fits(f"console_{tool}", "output", out)
        return out

    def two(self, tool: str, yes: bool, **asked) -> dict:
        told = self.see(tool, **asked, preview=True)
        if not yes:
            return told
        return self.see(tool, **asked, preview=False, confirmation={
            "state_token": told["state_token"], "confirmed_by": self.person, "confirmed_at": datetime.now(UTC).isoformat()})

    def ask(self, action: str, **given) -> dict:
        return self.two("run", False, action=action, input=given)

    def yes(self, action: str, **given) -> dict:
        return self.two("run", True, action=action, input=given)

    def set(self, key: str, value, yes: bool = False) -> dict:
        now = next(iter(self.see("settings", keys=[key])["settings"]))["value"]
        return self.two("set_setting", yes, key=key, value=value, expected_old=now)

    def undo(self, done: dict) -> dict:
        return self.yes(done["undo"]["action"], **done["undo"]["input"])


class House:
    """meetings: ready (Garden Robots), held (Garden Robots), new1 and new2 (Solar Kites, nobody decided), secret
    (never posted). Reel REEL is of an edited Garden Robots meeting whose files are there; NEW_REEL of an edited
    Solar Kites meeting that is on the channel, and whose videos got a note from the checks."""

    def __init__(self, monkeypatch) -> None:
        self.world = World(monkeypatch)
        engine = self.world.engine
        engine.store = api_main.autopilot_store  # one store, as in the running app
        engine.store._state = None
        monkeypatch.setattr(api_main, "autopilot_engine", engine)
        monkeypatch.setattr(api_main.autopilot_loop, "_engine", engine)
        publishing.save({"series_mode": "allow_list"})
        series.set_row("garden robots", label="Garden Robots", tier="public")
        series.set_row("solar kites", label="Solar Kites", tier=None)
        job = _reel_job("fix-1")
        job.title, job.zoom_meeting_uuid = "Garden Robots", "done"
        job.zoom_meeting = {"topic": OPEN, "meeting_id": 5001}
        api_main.job_store.update(job)
        new = _reel_job("kites-1")
        new.title, new.zoom_meeting_uuid, new.zoom_meeting = "Solar Kites", "kites", {"topic": NEW, "meeting_id": 5002}
        api_main.job_store.update(new)
        keep.catch_up()
        with db.connect() as con:
            con.execute("UPDATE video SET title='Solar Kites ' || kind, quality_state='warn', quality_notes='[\"A pause is too long.\"]' "
                        "WHERE job_id='kites-1'")
        with engine.store.editing() as state:
            for m in (
                self.meeting("ready", OPEN, "ready"),
                self.meeting("held", OPEN, "needs_attention", error="Held for a person: a check found a fault.\nMeeting: x"),
                self.meeting("new1", NEW, "ready", series_hold=True, series_key="solar kites"),
                self.meeting("new2", NEW, "ready", series_hold=True, series_key="solar kites"),
                self.meeting("secret", PRIVATE, "needs_attention", error=f"It failed.\nMeeting: {PRIVATE}"),
                self.meeting("done", OPEN, "posted", posted_at=datetime.now(UTC).isoformat(), job_id="fix-1")):
                state.meetings[m.uuid] = m
        self.desk = Desk()

    @staticmethod
    def meeting(id: str, topic: str, state: str, **more) -> Meeting:
        start = datetime.now(UTC) - timedelta(days=1)
        return Meeting(uuid=id, host_email="pm@example.com", topic=topic, start_time=start.isoformat(), state=state,
                       updated_at=start.isoformat(), **more)

    @property
    def state(self):
        return self.world.engine.store.read()

    def reel_file(self):
        return get_settings().jobs_dir / "fix-1" / "shorts" / "short_01.mp4"


__all__ = ["NEW", "NEW_REEL", "OPEN", "OWNER", "PRIVATE", "REEL", "TOOLS", "Desk", "House", "fits"]
