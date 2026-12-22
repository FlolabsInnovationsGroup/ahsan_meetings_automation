"""The autopilot's file (autopilot/store.py): one bad row never costs the rest,
it is written only when something changed, and old finished meetings move out."""

import json
from datetime import timedelta

import pytest

from autopilot.store import Meeting, Store
from ledger import files
from tests.test_autopilot import T0, World, _meeting


def _path():
    return files.state_dir() / "autopilot.json"


def _plant(**changes):
    """An autopilot.json with one good meeting, and whatever a test adds."""
    data = {"enabled": True, "start_after": "2026-11-01T00:00:00+00:00",
            "meetings": {"good": Meeting(uuid="good", topic="Robotics", state="skipped").model_dump(mode="json")}}
    data["meetings"].update(changes.pop("meetings", {}))
    files.write_json(_path(), {**data, **changes})


def _damaged() -> dict:
    return files.read_json(files.state_dir() / "autopilot.damaged.json", {})


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def test_a_row_this_version_does_not_know_keeps_the_switch_on_and_the_other_rows():
    _plant(meetings={"odd": {"uuid": "odd", "topic": "Later version", "state": "archived_elsewhere"}})
    state = Store().read()
    assert state.enabled is True and set(state.meetings) == {"good"}
    assert _damaged()["meetings"]["odd"]["state"] == "archived_elsewhere"


def test_one_unknown_or_unreadable_field_keeps_the_switch_on():
    _plant(brand_new_field={"a": 1}, paused="not a yes or no", schedule=[{"end_at": "2026-11-02T10:00:00+00:00",
                                                                         "email": "a@b.c"}, "nonsense"])
    state = Store().read()
    assert state.enabled is True and state.paused is False and set(state.meetings) == {"good"}
    assert len(state.schedule) == 1
    assert _damaged()["fields"]["paused"] == "not a yes or no"


def test_a_set_aside_row_survives_the_next_save_and_comes_back_when_it_can_be_read():
    row = {"uuid": "odd", "topic": "Later version", "state": "archived_elsewhere"}
    _plant(meetings={"odd": row})
    store = Store()
    with store.editing() as state:
        state.paused = True
    assert "odd" not in json.loads(_path().read_text(encoding="utf-8"))["meetings"]
    assert store.set_aside() == {"odd"}
    # the version that knows it is back
    files.write_json(files.state_dir() / "autopilot.damaged.json", {"meetings": {"odd": {**row, "state": "skipped"}}})
    again = Store()
    assert again.read().meetings["odd"].state == "skipped" and again.set_aside() == set()


def test_a_set_aside_meeting_is_not_picked_up_as_a_new_one(world):
    """A person skipped it; a file that can't be read must not post it after all."""
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2))
    with world.engine.store.editing() as state:
        state.meetings["m1"] = Meeting(uuid="m1", state="skipped", start_time=world.zoom.meetings["m1"]["start_time"])
    data = json.loads(_path().read_text(encoding="utf-8"))
    data["meetings"]["m1"]["state"] = "unheard_of"
    files.write_json(_path(), data)
    world.restart()
    world.engine.nudge("m1")
    world.step()
    assert world.engine.enabled() and world.submitted == [] and world.meeting("m1") is None


def test_a_file_that_is_no_json_at_all_is_kept_aside():
    _plant()
    for folder in (files.state_dir(), files.backup_dir()):
        (folder / "autopilot.json").write_text("{ cut short", encoding="utf-8")
    store = Store()
    with store.editing() as state:
        state.paused = True
    kept = list(files.state_dir().glob("autopilot.unreadable*"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == "{ cut short"


def test_the_file_is_written_only_when_something_changed(world, monkeypatch):
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2))
    world.step()
    world.busy = True  # its job runs
    world.step(minutes=1)
    writes = []
    real = files.write_json
    monkeypatch.setattr(files, "write_json", lambda path, data: (writes.append(path.name), real(path, data)))
    for _ in range(20):
        world.step(minutes=1)
    assert writes == []
    world.engine.set_paused(True)
    assert writes == ["autopilot.json"]


def test_finished_meetings_older_than_sixty_days_move_to_the_history(world):
    old, recent = T0 - timedelta(days=61), T0 - timedelta(days=59)
    with world.engine.store.editing() as state:
        for uuid, when, how in (("posted-old", old, "posted"), ("skipped-old", old, "skipped"),
                                ("posted-new", recent, "posted"), ("waiting-old", old, "needs_attention")):
            state.meetings[uuid] = Meeting(uuid=uuid, topic="Robotics", meeting_id="123456789", state=how,
                                           start_time=when.isoformat(), updated_at=when.isoformat())
    world.step()
    assert set(world.engine.store.read().meetings) == {"posted-new", "waiting-old"}
    lines = files.read_jsonl(files.state_dir() / "autopilot.history.jsonl")
    assert {line["meeting"]["uuid"] for line in lines} == {"posted-old", "skipped-old"}
    # still found by its uuid, and never taken for a new meeting
    store = Store()
    assert store.find("posted-old").meeting_id == "123456789" and store.find("posted-new") is not None
    assert store.find("nobody") is None


def test_an_archived_meeting_zoom_lists_again_is_not_new(world):
    """After a very long outage the check looks further back than the 60 days."""
    start = T0 - timedelta(days=70)
    world.engine.set_enabled(True)
    with world.engine.store.editing() as state:
        state.meetings["m1"] = Meeting(uuid="m1", state="skipped", error="Skipped by a person.",
                                       start_time=start.isoformat(), updated_at=start.isoformat())
    world.step()
    assert world.meeting("m1") is None
    world.zoom.meetings["m1"] = _meeting("m1", start)
    with world.engine.store.editing() as state:
        state.start_after = (T0 - timedelta(days=90)).isoformat()
        state.last_ok_check_at = None
    world.engine.nudge("m1")
    world.step(minutes=31)
    assert world.meeting("m1") is None and world.submitted == []


def test_the_switch_can_be_read_while_the_store_is_locked():
    import threading

    _plant()
    store = Store()
    assert store.enabled_now() is True  # straight from the file, before anything was loaded
    with store.editing() as state:
        answer = []
        reader = threading.Thread(target=lambda: answer.append(store.enabled_now()))
        reader.start()
        reader.join(2)
        assert answer == [True]
        state.enabled = False
    assert store.enabled_now() is False
