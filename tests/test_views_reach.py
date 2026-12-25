"""How often videos were shown, where viewers came from, what they searched for and where they left
(analytics/reach.py, yta.py, retention.py, missing.py), with recorded fake answers of YouTube."""

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from analytics import db, missing, reach, retention, yta
from publish import quota, youtube
from publish import settings as publishing
from tests.test_views_yta import _day, _http_error, _Req

BASIC = "channel_reach_basic_a1"
HEAD = "date,channel_id,video_id,video_thumbnail_impressions,video_thumbnail_impressions_ctr"


@pytest.fixture(autouse=True)
def allowed(monkeypatch):
    monkeypatch.setattr(youtube, "has_scope", lambda scope: True)
    monkeypatch.setattr(youtube, "youtube_status", lambda: {"connected": True})


def _know(*ids, days_ago=20, **more):
    at = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(timespec="seconds")
    with db.connect() as con:
        for video in ids:
            db.upsert_video(con, video, **{"ours": 1, "kind": "short", "privacy": "public", "published_at": at,
                                           "duration_s": 60.0, **more})


def _rows(table, order="day, video_id"):
    with db.connect() as con:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table} ORDER BY {order}")]


class FakeReporting:
    """jobs(), jobs().reports() and the files behind the links."""

    def __init__(self, files=None, error=None):
        self.files = files or {}  # report -> [(id, created, start, text)]
        self.ordered: list[str] = []
        self.error = error
        self.asked: list[dict] = []
        self.fetched: list[str] = []
        self._http = SimpleNamespace(request=self._request)

    def jobs(self):
        return SimpleNamespace(list=self._list, create=self._create, reports=lambda: SimpleNamespace(list=self._reports))

    def _list(self, **_kw):
        def run():
            if self.error:
                raise self.error
            return {"jobs": [self._job(r) for r in self.ordered]}
        return _Req(run)

    def _job(self, report):
        return {"id": f"job-{report}", "reportTypeId": report, "createTime": "2026-12-01T08:00:00Z"}

    def _create(self, body):
        def run():
            self.ordered.append(body["reportTypeId"])
            return self._job(body["reportTypeId"])
        return _Req(run)

    def _reports(self, jobId, **kw):
        self.asked.append({"job": jobId, **kw})
        report = jobId.removeprefix("job-")
        found = [f for f in self.files.get(report, []) if f[1] > kw.get("createdAfter", "")]
        return _Req(lambda: {"reports": [
            {"id": i, "createTime": created, "startTime": start,
             "downloadUrl": f"https://youtubereporting.googleapis.com/v1/media/{i}"} for i, created, start, _ in found]})

    def _request(self, url):
        name = url.rsplit("/", 1)[1]
        self.fetched.append(name)
        text = next(f[3] for files in self.files.values() for f in files if f[0] == name)
        return SimpleNamespace(status=200), text.encode()


def _file(name, created, day, *rows):
    text = "\n".join([HEAD, *(f"{day.replace('-', '')},UC1,{video},{n},{rate}" for video, n, rate in rows)])
    return name, created, f"{day}T08:00:00Z", text


def test_the_reports_are_ordered_once_and_new_files_are_read_once():
    _know("v1", "v2")
    fake = FakeReporting({BASIC: [_file("f1", "2026-12-03T01:00:00Z", "2026-12-01", ("v1", 200, 0.05), ("v2", 10, 0.0), ("strange", 9, 0.1))]})
    first = reach.pull(fake)
    assert first["ok"] and first["files"] == 1 and sorted(fake.ordered) == sorted(reach.REPORTS)
    assert [(r["video_id"], r["impressions"], r["ctr"]) for r in _rows("reach_daily")] == [("v1", 200, 0.05), ("v2", 10, 0.0)]
    fake.files[BASIC].append(_file("f2", "2026-12-04T01:00:00Z", "2026-12-02", ("v1", 100, 0.02)))
    again = reach.pull(fake)
    assert again["files"] == 1 and fake.fetched == ["f1", "f2"] and len(fake.ordered) == 3
    with db.connect() as con:
        shown = reach.shown(con)["v1"]
    assert shown == {"impressions": 300, "ctr": 4.0, "since": "2026-12-01"}  # clicked 12 of 300 times


def test_a_day_that_is_sent_again_replaces_and_does_not_add():
    _know("v1", "v2")
    first = _file("f1", "2026-12-03T01:00:00Z", "2026-12-01", ("v1", 200, 0.05), ("v2", 10, 0.1))
    better = _file("f2", "2026-12-05T01:00:00Z", "2026-12-01", ("v1", 260, 0.04))
    fake = FakeReporting({BASIC: [first]})
    reach.pull(fake)
    fake.files[BASIC].append(better)
    reach.pull(fake)
    assert [(r["video_id"], r["impressions"]) for r in _rows("reach_daily")] == [("v1", 260)]
    # the older file comes once more (its order is not promised): the newer one stays
    db.set_meta(reach.META_SEEN + BASIC, "2026-12-01T00:00:00Z")
    fake.files[BASIC] = [first]
    assert reach.pull(fake)["files"] == 0
    assert [(r["video_id"], r["impressions"]) for r in _rows("reach_daily")] == [("v1", 260)]


def test_the_places_and_the_end_screens_have_their_own_rows():
    _know("v1")
    places = """date,channel_id,video_id,traffic_source_type,traffic_source_detail,device_type,operating_system,\
video_thumbnail_impressions,video_thumbnail_impressions_ctr
20261201,UC1,v1,5,garden robots,102,19,30,0.10
20261201,UC1,v1,5,robots,101,18,10,0.30
20261201,UC1,v1,7,x,102,19,50,0"""
    ends = """date,channel_id,video_id,live_or_on_demand,subscribed_status,country_code,end_screen_element_type,\
end_screen_element_id,end_screen_element_clicks,end_screen_element_impressions,end_screen_element_click_rate
20261201,UC1,v1,on_demand,subscribed,PK,1,a,2,40,0.05
20261201,UC1,v1,on_demand,not_subscribed,PK,1,a,1,60,0.0167"""
    fake = FakeReporting({"channel_reach_combined_a1": [("p", "2026-12-03T01:00:00Z", "2026-12-01T08:00:00Z", places)],
                          "channel_end_screens_a2": [("e", "2026-12-03T01:00:00Z", "2026-12-01T08:00:00Z", ends)]})
    assert reach.pull(fake)["files"] == 2
    by = {r["source"]: (r["impressions"], round(r["ctr"], 3)) for r in _rows("reach_daily", "source")}
    assert by == {"5": (40, 0.15), "7": (50, 0.0)}
    assert [(r["shown"], r["clicks"]) for r in _rows("end_screens")] == [(100, 3)]
    with db.connect() as con:
        assert reach.shown(con) == {}  # the places are never added to the whole


def test_a_file_without_rows_is_a_day_without_numbers():
    _know("v1")
    fake = FakeReporting({BASIC: [("f1", "2026-12-03T01:00:00Z", "2026-12-01T08:00:00Z", HEAD)]})
    assert reach.pull(fake)["ok"]
    with db.connect() as con:
        assert reach.first_day(con) == "2026-12-01" and reach.shown(con) == {}


def test_a_link_that_does_not_lead_to_google_is_not_followed():
    for url in ("http://youtubereporting.googleapis.com/x", "https://example.com/x", "https://googleapis.com.example.com/x"):
        with pytest.raises(ValueError):
            reach._fetch(FakeReporting(), url)


@pytest.mark.parametrize("pull", [yta.pull_where, retention.pull, reach.pull])
def test_without_the_permission_there_is_a_plain_reason_and_no_error(monkeypatch, pull):
    _know("v1")
    monkeypatch.setattr(youtube, "has_scope", lambda scope: False)
    result = pull(SimpleNamespace())  # any call would fail
    assert not result["ok"] and not result["ran"] and "Reconnect" in result["status"]
    why = missing.why()
    assert set(why) == set(missing.WHAT) and all("every box ticked" in text for text in why.values())
    assert missing.overview()["reconnect"] is True


def test_the_reason_names_what_stops_the_numbers(monkeypatch):
    publishing.save({"views_reach": False, "views_retention_days": [0]})
    why = missing.why()
    assert "switched off" in why["impressions"] and "How often videos are shown" in why["impressions"]
    assert "switched off" in why["curve"] and why["days"] == missing.NEXT_LOOK
    publishing.save({"views_reach": True})
    reach.pull(FakeReporting(error=_http_error(403, "accessNotConfigured", "API not used")))
    assert "Reporting API is not turned on" in missing.why()["impressions"]
    reach.pull(FakeReporting())
    assert "on the day they are switched on" in missing.why()["impressions"]
    _know("v1")
    reach.pull(FakeReporting({BASIC: [_file("f1", "2026-12-03T01:00:00Z", "2026-12-01", ("v1", 1, 0))]}))
    assert "impressions" not in missing.why()
    monkeypatch.setattr(youtube, "youtube_status", lambda: {"connected": False})
    assert set(missing.why().values()) == {missing.NOT_CONNECTED}


# ------------------------------------------------------------------ the analytics questions


class FakeAnswers:
    """reports().query() answered by a function of what was asked."""

    def __init__(self, answer):
        self.answer, self.queries = answer, []

    def reports(self):
        return SimpleNamespace(query=self._query)

    def _query(self, **kw):
        def run():
            self.queries.append(kw)
            return {"rows": self.answer(kw)}
        return _Req(run)


def test_more_than_200_videos_are_all_read():
    ids = [f"v{n:03d}" for n in range(450)]
    _know(*ids)

    def answer(kw):
        asked = kw["filters"].removeprefix("video==").split(",") if "filters" in kw else ids
        return [[v, 1, 1, 1.0, 1.0, 1.0, 0, 2, 3] for v in asked[:200]]

    fake = FakeAnswers(answer)
    result = yta.pull_daily(_day(0), _day(0), service=fake)
    assert result["ok"] and result["rows"] == 450 and result["calls"] == 3
    assert {r["video_id"] for r in _rows("yta_daily")} == set(ids)
    assert {(r["likes"], r["comments"]) for r in _rows("yta_daily")} == {(2, 3)}


def test_after_a_break_every_day_since_the_last_good_one_is_read():
    _know("v1")
    fake = FakeAnswers(lambda kw: [["v1", 1, 1, 1.0, 1.0, 1.0, 0, 0, 0]])
    db.set_meta(yta.META_LAST, _day(12))
    yta.pull_daily(service=fake)
    days = [q["startDate"] for q in fake.queries]
    assert days[-1] == _day(0) and _day(11) in days and len(days) == 16  # the 4 days before the break may have been late
    assert db.get_meta(yta.META_LAST) == _day(0)
    fake.queries.clear()
    yta.pull_daily(service=fake)
    assert [q["startDate"] for q in fake.queries] == [_day(n) for n in (4, 3, 2, 1, 0)]
    db.set_meta(yta.META_LAST, _day(400))
    fake.queries.clear()
    yta.pull_daily(service=fake)
    assert len(fake.queries) == yta.CATCH_UP_DAYS


def test_a_day_that_failed_is_where_the_next_run_goes_on():
    _know("v1")
    bad = {_day(2)}

    def answer(kw):
        if kw["startDate"] in bad:
            raise _http_error(500, "backendError")
        return [["v1", 1, 1, 1.0, 1.0, 1.0, 0, 0, 0]]

    assert not yta.pull_daily(service=FakeAnswers(answer))["ok"]
    assert db.get_meta(yta.META_LAST) == _day(3)
    bad.clear()
    yta.pull_daily(service=FakeAnswers(answer))
    assert [r["day"] for r in _rows("yta_daily")][-5:] == [_day(n) for n in (4, 3, 2, 1, 0)]


def _where(ways, terms=()):
    def answer(kw):
        if "insightTrafficSourceDetail" in kw["dimensions"]:
            return [list(t) for t in terms]
        if "insightTrafficSourceType" in kw["dimensions"]:
            asked = kw["filters"].removeprefix("video==").split(",")
            return [row[1:] if len(asked) == 1 else row for row in ways if row[0] in asked]
        if "subscribedStatus" in kw["dimensions"]:
            return [[_day(0), "SUBSCRIBED", 3, 4, 5.0], [_day(0), "UNSUBSCRIBED", 30, 40, 50.0]]
        return [[_day(0), "shorts", 9, 10, 2.5, 1]]
    return FakeAnswers(answer)


def test_the_ways_the_words_and_the_channels_days():
    _know("v1", "v2")
    fake = _where([["v1", _day(0), "YT_SEARCH", 7], ["v1", _day(0), "SHORTS", 90], ["v2", _day(1), "PLAYLIST", 2]],
                  [["garden robots", 5], ["robot  arm", 2]])
    assert yta.pull_where(fake)["ok"]
    assert {(r["video_id"], r["source"], r["views"]) for r in _rows("traffic_daily")} == {
        ("v1", "YT_SEARCH", 7), ("v1", "SHORTS", 90), ("v2", "PLAYLIST", 2)}
    words = [q for q in fake.queries if q["dimensions"] == "insightTrafficSourceDetail"]
    assert [q["filters"] for q in words] == ["video==v1;insightTrafficSourceType==YT_SEARCH"]  # nobody searched for v2
    assert {(r["term"], r["views"]) for r in _rows("search_terms", "term") if r["term"]} == {("garden robots", 5), ("robot arm", 2)}
    assert {(r["split"], r["name"], r["engaged_views"], r["subs_gained"]) for r in _rows("split_daily", "name")} == {
        ("subscribed", "SUBSCRIBED", 3, None), ("subscribed", "UNSUBSCRIBED", 30, None), ("format", "shorts", 9, 1)}
    # the same days again: replaced, not added
    yta.pull_where(_where([["v1", _day(0), "YT_SEARCH", 8]], [["garden robots", 6]]))
    assert [(r["source"], r["views"]) for r in _rows("traffic_daily")] == [("YT_SEARCH", 8)]
    assert [(r["term"], r["views"]) for r in _rows("search_terms", "term") if r["term"]] == [("garden robots", 6)]


def test_one_video_alone_is_asked_for_without_its_name_in_the_answer():
    _know("v1")
    fake = _where([["v1", _day(0), "SHORTS", 90]])
    yta.pull_where(fake)
    assert fake.queries[0]["dimensions"] == "day,insightTrafficSourceType"
    assert [(r["video_id"], r["views"]) for r in _rows("traffic_daily")] == [("v1", 90)]


# ------------------------------------------------------------------ the viewing curve


def _curve(*points):
    return FakeAnswers(lambda kw: [list(p) for p in points])


def test_the_curve_is_read_at_the_ages_the_owner_chose():
    _know("old", days_ago=40)
    _know("young", days_ago=6)
    _know("new", days_ago=2)
    fake = _curve([0.01, 1.1, 0.6], [0.5, 0.6, None], [1.0, 0.3, 0.4])
    assert retention.pull(fake)["videos"] == 2
    asked = {q["filters"]: (q["startDate"], q["endDate"]) for q in fake.queries}
    assert set(asked) == {"video==old", "video==young"}  # the third day of the new one is not in yet
    for video, age in (("old", 28), ("young", 3)):
        start, end = map(date.fromisoformat, asked[f"video=={video}"])
        assert (end - start).days == age
    with db.connect() as con:
        points, age, was_asked = retention.curve_of(con, "young")
    assert points == [[0.01, 1.1, 0.6], [0.5, 0.6, None], [1.0, 0.3, 0.4]] and (age, was_asked) == (3, True)
    fake.queries.clear()
    retention.pull(fake)
    assert fake.queries == []  # once for each age


def test_an_empty_curve_is_asked_for_again_a_few_times():
    _know("v1", days_ago=40)
    for n in range(5):
        retention.pull(_curve())
        with db.connect() as con:
            con.execute("UPDATE retention SET at=?", ((datetime.now(UTC) - timedelta(days=4)).isoformat(),))
    assert _rows("retention", "video_id")[0]["tries"] == retention.TRIES
    with db.connect() as con:
        assert retention.curve_of(con, "v1") == ([], None, True)


def test_a_scheduled_video_is_as_old_as_its_time_to_go_public():
    at = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    assert retention.public_day({"privacy": "private", "publish_at": at, "published_at": "2026-01-01T00:00:00Z"}).isoformat() == \
        quota.day_of(datetime.fromisoformat(at))
    later = (datetime.now(UTC) + timedelta(days=3)).isoformat()
    assert retention.public_day({"privacy": "private", "publish_at": later, "published_at": "2026-01-01T00:00:00Z"}) is None


def test_the_marks_of_a_curve():
    points = [[k / 100, 1.0 if k <= 10 else 0.7 if k < 90 else 0.1, None] for k in range(1, 101)]
    card = [{"kind": "body", "start_s": 0, "end_s": 54.0, "label": None}, {"kind": "end_card", "start_s": 54.0, "end_s": 60.0, "label": None}]
    found = retention.marks(points, 60.0, card)
    # most left when the closing card came, which is no loss; before it at 6.6 seconds
    assert found == {"watched_at_3s": 1.0, "watched_at_30s": 0.7, "biggest_loss_at_s": 6.6}
    # in a meeting of 100 minutes one point is a minute: the first seconds can't be told
    long = retention.marks(points, 6000.0, [])
    assert long["watched_at_3s"] is None and long["watched_at_30s"] is None and long["biggest_loss_at_s"] == 5400.0
    assert retention.marks(points, 20.0, [])["watched_at_30s"] is None  # it is over by then
    assert set(retention.marks([], 60.0, []).values()) == {None} == set(retention.marks(points, None, []).values())


def test_every_look_at_youtube_reads_all_of_them(monkeypatch):
    from analytics import pull

    seen = []
    for module, name in ((yta, "pull_daily"), (yta, "pull_where"), (retention, "pull"), (reach, "pull")):
        monkeypatch.setattr(module, name, lambda *a, n=f"{module.__name__}.{name}", **k: seen.append(n) or {"status": "ok"})
    monkeypatch.setattr(pull, "_wanted_ids", lambda run, other: [])
    monkeypatch.setattr(pull, "_store", lambda found, asked: None)
    assert pull.pull_stats(SimpleNamespace())["ok"]
    assert seen == ["analytics.yta.pull_daily", "analytics.yta.pull_where", "analytics.retention.pull", "analytics.reach.pull"]
    assert json.dumps(missing.overview())


# ------------------------------------------------------------------ what one video or one quiet day may not spoil


def test_a_click_rate_in_percent_is_read_like_that_on_every_day():
    _know("v1", "v2")
    fake = FakeReporting({BASIC: [_file("f1", "2026-12-03T01:00:00Z", "2026-12-01", ("v1", 200, 0.5)),
                                  _file("f2", "2026-12-04T01:00:00Z", "2026-12-02", ("v1", 100, 4.0)),
                                  _file("f3", "2026-12-05T01:00:00Z", "2026-12-03", ("v1", 200, 0.5))]})
    reach.pull(fake)
    assert [round(r["ctr"], 6) for r in _rows("reach_daily")] == [0.005, 0.04, 0.005]


def test_a_video_that_youtube_refuses_does_not_keep_the_other_curves_away():
    _know("new", days_ago=6)
    _know("old", days_ago=40)

    def answer(kw):
        if kw["filters"] == "video==new":
            raise _http_error(400, "badRequest", "no such video")
        return [[0.5, 0.6, None]]

    result = retention.pull(FakeAnswers(answer))
    assert result["ok"] and result["videos"] == 1
    assert {(r["video_id"], r["points"] != "[]") for r in _rows("retention", "video_id")} == {("new", False), ("old", True)}


@pytest.mark.parametrize("error", [("400", "badRequest"), (403, "accessNotConfigured"), (429, "rateLimitExceeded")])
def test_when_every_curve_is_refused_no_try_is_used_up(error):
    _know(*(f"v{n}" for n in range(9)), days_ago=6)

    def answer(kw):
        raise _http_error(*error)

    fake = FakeAnswers(answer)
    result = retention.pull(fake)
    assert not result["ok"] and "stopped" in result["status"] and _rows("retention", "video_id") == []
    assert len(fake.queries) == (yta.MOST_REFUSED if error[0] == "400" else 1)


def test_a_video_that_youtube_refuses_does_not_keep_the_other_words_away():
    _know("v1", "v2")
    good = _where([["v1", _day(0), "YT_SEARCH", 7], ["v2", _day(0), "YT_SEARCH", 3]], [["garden robots", 5]])
    plain = good.answer

    def answer(kw):
        if kw["dimensions"] == "insightTrafficSourceDetail" and "v1" in kw["filters"]:
            raise _http_error(400, "badRequest")
        return plain(kw)

    good.answer = answer
    assert yta.pull_where(good)["ok"]
    assert {(r["video_id"], r["term"]) for r in _rows("search_terms", "term")} == {("v1", ""), ("v2", ""), ("v2", "garden robots")}


def test_an_error_of_the_program_is_said_in_plain_words(monkeypatch):
    monkeypatch.setattr(retention, "_due", lambda ages: 1 / 0)
    retention.pull(_curve())
    said = missing.why()["curve"]
    assert said == missing.WENT_WRONG and "Zero" not in said
