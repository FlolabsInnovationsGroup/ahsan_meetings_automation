"""Zoom made two recording sessions (two UUIDs) of one meeting: the autopilot
judges the meeting as a whole. An empty room's session is skipped, two real
halves are joined into one job, and a session of its own still goes the normal
way (real data: "Multi-modal perception team meeting", 2026-11-27)."""

from datetime import timedelta

import httpx
import pytest

from autopilot import never_post
from core.config import get_settings
from core.models import Segment
from decide.content import check_content
from ingest import zoom
from pipeline import _Sessions
from tests.test_autopilot import T0, World, _meeting
from tests.test_zoom import MP4, _download_client, _file
from tests.test_zoom import _meeting as _zoom_meeting

MID = 82216642444


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


@pytest.fixture
def zoom_env(monkeypatch):
    for name, value in (("ZOOM_ACCOUNT_ID", "acct-1"), ("ZOOM_CLIENT_ID", "client-1"),
                        ("ZOOM_CLIENT_SECRET", "secret-1"), ("ZOOM_HOST_EMAIL", "host@example.com")):
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()


def _real_case(world):
    """Session A: an empty 15-minute room; session B: the real meeting."""
    a = T0 - timedelta(hours=8)
    b = a + timedelta(minutes=31)
    world.zoom.meetings["A"] = _meeting("A", a, minutes=15, transcript=False, mid=MID, topic="Multi-modal perception team meeting")
    world.zoom.meetings["B"] = _meeting("B", b, minutes=57, mid=MID, topic="Multi-modal perception team meeting")


def test_an_empty_first_session_is_skipped_and_the_real_one_goes_alone(world):
    _real_case(world)
    world.step()
    a = world.meeting("A")
    assert a.state == "skipped"
    assert a.error.startswith("Empty session of a meeting that is posted from another session.")
    assert "Zoom recorded this meeting in 2 sessions" in a.error and "15 min" in a.error
    assert "has no speech transcript, the real meeting is the session at 02:31 UTC" in a.error
    assert "What the app did: nothing downloaded." in a.error and "What to do: nothing." in a.error
    assert world.meeting("B").state == "processing"
    assert world.submitted == [("B", False)] and world.extras["B"] == []  # no job for A


def test_an_empty_session_found_after_the_real_one_posted_is_skipped_too(world):
    start = T0 - timedelta(hours=9)
    world.zoom.meetings["B"] = _meeting("B", start, minutes=57, mid=MID)
    world.step()
    world.finish("job1", "B")
    world.step()
    assert world.meeting("B").state in ("posting", "posted")
    world.zoom.meetings["A"] = _meeting("A", start - timedelta(hours=1), minutes=10, transcript=False, mid=MID)
    world.step(minutes=30)
    assert world.meeting("A").state == "skipped" and world.meeting("A").error.startswith("Empty session")
    assert world.submitted == [("B", False)] and world.meeting("B").extra_uuids == []


def test_two_real_sessions_are_joined_into_one_job(world):
    first = T0 - timedelta(hours=5)
    world.zoom.meetings["H1"] = _meeting("H1", first, minutes=45, mid=MID)
    world.zoom.meetings["H2"] = _meeting("H2", first + timedelta(minutes=70), minutes=50, mid=MID)
    world.step()
    assert world.submitted == [("H1", False)] and world.extras["H1"] == ["H2"]
    h2 = world.meeting("H2")
    assert h2.state == "skipped" and h2.error.startswith("Joined into the session at 05:00 UTC.")
    assert world.meeting("H1").extra_uuids == ["H2"] and world.meeting("H1").state == "processing"


def test_a_group_waits_for_every_session_and_30_minutes_after_the_last(world):
    world.zoom.meetings["H1"] = _meeting("H1", T0 - timedelta(hours=2), minutes=40, mid=MID)
    # the second session ends 10 minutes from now, and Zoom is still making its video
    start2 = T0 - timedelta(minutes=50)
    world.zoom.meetings["H2"] = _meeting("H2", start2, minutes=60, video_ready=False, mid=MID)
    world.step()
    assert world.submitted == [] and world.meeting("H1").state == "ready"
    world.zoom.meetings["H2"] = _meeting("H2", start2, minutes=60, mid=MID)
    world.step(minutes=30)  # both processed, but the last ended only 20 minutes ago: a restart may come
    assert world.meeting("H2").state == "ready" and world.submitted == []
    world.step(minutes=30)
    assert world.submitted == [("H1", False)] and world.extras["H1"] == ["H2"]


def test_a_short_session_with_nothing_else_goes_the_normal_way(world):
    world.zoom.meetings["S"] = _meeting("S", T0 - timedelta(hours=5), minutes=10, transcript=False, mid=MID)
    world.step()
    assert world.meeting("S").state == "waiting_transcript"
    world.step(minutes=6 * 60)  # the wait for Zoom's transcript is over
    assert world.submitted == [("S", True)]  # a job, which counts the words of the whole recording
    assert world.meeting("S").state == "processing"


def test_a_session_of_another_day_is_not_the_same_meeting(world):
    world.zoom.meetings["D1"] = _meeting("D1", T0 - timedelta(hours=12), minutes=50, mid=MID)
    world.zoom.meetings["D2"] = _meeting("D2", T0 - timedelta(hours=5), minutes=50, mid=MID)  # 7 h later
    world.step()
    assert world.submitted == [("D1", False)]
    world.finish("job1", "D1")
    world.step()
    world.step(minutes=1)
    assert ("D2", False) in world.submitted


def test_the_never_post_list_still_wins(world):
    never_post.set_entries(["Multi-modal perception"])
    _real_case(world)
    world.step()
    assert world.submitted == []
    assert world.meeting("A").state == "skipped" and world.meeting("B").state == "skipped"
    assert "Empty session" not in (world.meeting("A").error or "")


def test_merge_sessions_joins_files_and_sums_the_numbers():
    a = _zoom_meeting([_file("MP4", "active_speaker", "2026-11-27T18:00:03Z", "2026-11-27T18:15:04Z", "https://zoom.us/a")],
                      uuid="A==", start="2026-11-27T18:00:03Z", duration=15, total_size=3)
    b = _zoom_meeting([_file("MP4", "active_speaker", "2026-11-27T18:31:11Z", "2026-11-27T19:28:32Z", "https://zoom.us/b"),
                       _file("TRANSCRIPT", "audio_transcript", "2026-11-27T18:31:11Z", "2026-11-27T19:28:32Z",
                             "https://zoom.us/t")],
                      uuid="B==", start="2026-11-27T18:31:11Z", duration=57, total_size=173)
    merged = zoom.merge_sessions(b, [a])
    assert merged["uuid"] == "B==" and merged["start_time"] == "2026-11-27T18:00:03Z"
    assert merged["duration"] == 72 and merged["total_size"] == 176 and len(merged["recording_files"]) == 3
    assert zoom.meeting_info(merged)["sessions"] == 2
    assert [p.video["download_url"] for p in zoom.choose_files(merged).parts] == ["https://zoom.us/a", "https://zoom.us/b"]
    assert b["duration"] == 57  # the lead's own record is not changed


def test_the_job_asks_zoom_for_every_session():
    class Client:
        def get_meeting(self, uuid):
            return _zoom_meeting([], uuid=uuid, start=f"2026-11-27T{18 if uuid == 'A==' else 19}:00:00Z")

        def download_file(self):
            return "kept"

    joined = _Sessions(Client(), ["B=="])
    meeting = joined.get_meeting("A==")
    assert meeting["uuid"] == "A==" and meeting["session_count"] == 2 and joined.download_file() == "kept"


def test_download_of_a_merged_meeting_gives_the_parts_in_time_order(zoom_env, tmp_path, monkeypatch):
    one = ("2026-11-27T18:00:00Z", "2026-11-27T18:10:00Z")
    two = ("2026-11-27T18:40:00Z", "2026-11-27T19:30:00Z")
    vtt1 = b"WEBVTT\n\n1\n00:00:01.000 --> 00:00:03.000\nJane Doe: Session one.\n"
    vtt2 = b"WEBVTT\n\n1\n00:00:02.000 --> 00:00:05.000\nBob Smith: Session two.\n"
    mp4_2 = MP4 + b"second"
    bodies = {"/v1": MP4, "/v2": mp4_2, "/t1": vtt1, "/t2": vtt2}
    first = _zoom_meeting([_file("MP4", "active_speaker", *one, "https://zoom.us/v1", len(MP4)),
                           _file("TRANSCRIPT", "audio_transcript", *one, "https://zoom.us/t1", len(vtt1))],
                          uuid="A==", start=one[0])
    second = _zoom_meeting([_file("MP4", "active_speaker", *two, "https://zoom.us/v2", len(mp4_2)),
                            _file("TRANSCRIPT", "audio_transcript", *two, "https://zoom.us/t2", len(vtt2))],
                           uuid="B==", start=two[0])
    merged = zoom.merge_sessions(second, [first])  # the later session leads: files still come out in time order
    joined = []

    def fake_concat(parts, dest, work):
        joined.append([p.name for p in parts])
        dest.write_bytes(b"".join(p.read_bytes() for p in parts))

    monkeypatch.setattr(zoom, "concat_parts", fake_concat)
    client = _download_client(lambda r: httpx.Response(200, content=bodies[r.url.path]))
    measured = {"part_01.mp4": 600.0, "part_02.mp4": 3000.0}
    source, vtt, info = zoom.download_meeting("B==", tmp_path, client=client, meeting=merged,
                                              probe_duration=lambda p: measured[p.name])
    assert source.read_bytes() == MP4 + mp4_2 and joined == [["part_01.mp4", "part_02.mp4"]]
    combined = vtt.read_text(encoding="utf-8")
    assert combined.index("Session one.") < combined.index("Session two.")
    assert "00:10:02.000 --> 00:10:05.000\nBob Smith: Session two." in combined  # shifted by session one's real length
    assert info["sessions"] == 2 and [p["offset_s"] for p in info["parts"]] == [0.0, 600.0]


def test_the_word_count_says_how_many_sessions_it_counted():
    segs = [Segment(speaker="S1", start=0, end=5, text="word " * 50)]
    one = check_content(segs, 4336, 200)
    two = check_content(segs, 4336, 200, sessions=2)
    assert "across" not in one.reason
    assert two.reason == "only 50 words are spoken in 72:16 of recording across 2 Zoom sessions (a meeting needs at least 200)"
