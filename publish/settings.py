"""Publishing choices the owner makes on the page (side panel, "Publishing"):
when videos go public, how many Shorts a meeting gets, and the words and
fields that go with each upload.

Saved in storage_dir/state/prefs.json under "publishing" (ledger/prefs.py).
A choice nobody made has the default below. Every value is checked when it is
saved, and a damaged saved value falls back to its default, so a bad file can
never make the app post more, or sooner, than chosen.

Defaults follow the research in research/youtube-growth/ (2026-11-14): spread
public videos out instead of posting a meeting's videos at once, leave time to
catch a mistake before anything goes public, fewer Shorts, titles that lead
with the topic.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields

from decide.pricing import MODELS
from ledger import prefs

# Every choice setting: name -> the values it accepts.
_CHOICES: dict[str, tuple[str, ...]] = {
    "title_style": ("topic_first", "meeting_date"),
    "shorts_style": ("classic", "new", "reel", "alternate"),
    "shorts_top_text": ("title", "none"),
    "shorts_layout": ("auto", "fit"),
    "shorts_screen_zoom": ("whole_slide", "zoom"),
    "shorts_speaker_layout": ("full", "panel"),
    "thumbnail_mode": ("off", "test", "custom"),
    "thumbnail_design": ("smart", "frame_only", "card_only"),
    "series_mode": ("allow_list", "allow_all"),
    "series_archive_privacy": ("unlisted", "skip"),
    "shorts_link_target": ("topic", "full"),
    "reel_no_plan": ("skip", "plain"),
    "reel_low_camera": ("warn", "hold"),
    "privacy_mode": ("off", "warn", "cut"),
    "privacy_unsure": ("hold", "cut", "keep"),
    "critic_mode": ("off", "advise", "decide"),
    "check_failed_short": ("drop", "next", "hold", "warn"),
    "check_failed_long": ("hold", "warn"),
    # "" = the model the server was set up with (ANTHROPIC_MODEL), or for the other
    # three the one that cuts the meetings
    "ai_model": ("", *MODELS),
    "reel_model": ("", *MODELS),
    "critic_model": ("", *MODELS),
    "texts_model": ("", *MODELS),
}
TITLE_STYLES = _CHOICES["title_style"]


@dataclass(frozen=True)
class Publishing:
    # --- when videos go public (publish/schedule.py) ----------------------
    # Upload public videos as private with a time YouTube makes them public
    # (status.publishAt), spread out by the rules below. Off = public at once.
    scheduled: bool = True
    # The first slot is at least this long after the upload. 0 = no waiting
    # period (nobody reviews); schedule.MIN_LEAD still keeps a slot ahead of
    # now, because YouTube needs that. Raise it to leave time to catch a
    # mistake in YouTube Studio before anyone sees it.
    review_hours: float = 0.0
    # At least this long between two videos going public, whatever kind
    # (owner, 2026-11-17: one hour between anything, use the whole day).
    min_gap_hours: float = 1.0
    # At most this many videos go public on one day (team time zone)...
    max_per_day: int = 24
    # ...of which at most this many are Shorts...
    shorts_per_day: int = 16
    # ...at most this many are full meetings...
    full_per_day: int = 8
    # ...and at most this many are topic videos.
    topic_per_day: int = 8
    # Slots only between these hours (team time zone, settings.local_timezone);
    # start < end, end is exclusive; 0 to 24 = all day.
    window_start_hour: int = 0
    window_end_hour: int = 24
    # A meeting's Shorts go public at least this long after its full video,
    # so the link in each Short points at a video that is already public.
    shorts_after_full_hours: float = 1.0
    # A video with no free slot within this many days is not uploaded; it
    # waits for a person (Publish button).
    max_days_ahead: int = 7

    # --- what is made and posted ------------------------------------------
    # The most Shorts cut per meeting. Every Short that meets the quality bar
    # is used, up to this number (a safety cap on render time). This setting
    # decides the count; SHORTS_COUNT from .env no longer caps it. With the
    # "reel" style the second one is made only when it is as strong as the
    # first (edl/highlights.second_is_as_strong).
    shorts_per_meeting: int = 2
    # How strict the bar is: a moment becomes a Short only when the AI itself
    # scored it at least this (0-10). Its rank in the meeting only orders them.
    shorts_min_own_score: float = 7.0
    # A second reel needs this score, and may be at most this far behind the first.
    second_reel_min_own_score: float = 8.0
    second_reel_max_gap: float = 1.0
    # When the AI turns down every moment tried for the reel: "skip" makes no
    # reel and says why; "plain" makes one of the best moment, without drawings.
    reel_no_plan: str = "skip"
    # How many moments are tried for one reel before giving up (one AI call each).
    reel_max_tries: int = 3
    # A camera box narrower than this (pixels in the recording) is too small to
    # enlarge: the reel shows the drawn voice instead of the person.
    reel_min_face_px: int = 180
    # A reel that shows its speaker for less than this share (%) of its length,
    # and no shared screen, is marked ("warn") or waits for a person ("hold").
    # 0 = never.
    reel_min_on_camera_pct: float = 30.0
    reel_low_camera: str = "warn"
    # The autopilot holds a meeting for a person instead of posting it when
    # its final video is longer / shorter than this (minutes; 0 = no limit).
    hold_over_minutes: float = 120.0
    hold_under_minutes: float = 3.0
    # ...and when the AI kept nothing (the video is then the whole recording), or
    # when more than this share (%) of what was said was cut (0 = no limit).
    hold_nothing_kept: bool = True
    hold_over_removed_pct: float = 85.0
    # A Zoom meeting that is ready to edit waits this long before the autopilot
    # starts it, so the owner can add notes for the AI (0 = no wait). A person
    # starting it by hand skips the wait.
    notes_hold_hours: float = 2.0

    # --- how long things are kept (api/main.py, autopilot/store.py) -------
    # The videos of a meeting (or Short) that waits for a person are kept this
    # many days, whatever "delete finished jobs after" says; 0 = no longer than
    # any other finished job.
    held_keep_days: int = 14
    # A meeting that was posted or skipped this many days ago leaves the
    # autopilot's list for its history file.
    autopilot_history_days: int = 60
    # Every Short stays on the shelf (reels/shelf.py) this many days after its
    # meeting was edited, for the apps that post it elsewhere...
    reel_keep_days: int = 30
    # ...as long as the shelf holds no more than this; above it the oldest ones
    # another program already took go first.
    reel_shelf_gb: float = 8.0
    # The page warns when the last backup that left the server is older than this
    # many hours (api/health.py); 0 = never.
    backup_warn_hours: int = 30

    # --- private things said aloud (decide/privacy.py) ---------------------
    # What happens to a line a company would not say in public: "cut" takes it
    # out of everything that can go public, "warn" only lists it, "off" doesn't look.
    privacy_mode: str = "cut"
    # A line that may be private: "hold" makes the meeting wait for a person (and
    # keeps the line out of the highlights and Shorts), "cut" takes it out, "keep"
    # lets it through.
    privacy_unsure: str = "hold"
    # What counts as private, kind by kind.
    privacy_clients: bool = True
    privacy_money: bool = True
    privacy_pay: bool = True
    privacy_health: bool = True
    privacy_people: bool = True
    privacy_secrets: bool = True
    privacy_contacts: bool = True
    privacy_asked: bool = True
    # The owner's own words (client and project names): a line with one is private.
    # Separated by commas or lines; kept in the data folder, never in git.
    private_words: str = ""
    # Seconds cut away on both sides of a private line: the times of words are estimates.
    privacy_margin_s: float = 0.3

    # --- the critic (reel/critic.py) ---------------------------------------
    # A second AI opinion on the finished words of a reel, before it is rendered:
    # "advise" only writes it down, "decide" lets it turn a reel down, "off" doesn't ask.
    critic_mode: str = "advise"
    # To pass: this share (%) of the weighted marks, and at least this mark (0-4) for
    # the opening, for standing alone and for the payoff.
    critic_pass_pct: float = 70.0
    critic_min_part: float = 3.0
    critic_weight_opening: float = 25.0
    critic_weight_alone: float = 25.0
    critic_weight_payoff: float = 20.0
    critic_weight_takeaway: float = 15.0
    critic_weight_concrete: float = 15.0
    # The most critic calls for one meeting (reels and topic cuts together).
    critic_max_calls: int = 4

    # --- where cuts are made (edl/quiet.py) --------------------------------
    # The times in a transcript are estimates: each cut moves to the quietest spot at
    # most this many seconds away (0 = cut exactly at the transcript's times)...
    cut_search_s: float = 0.4
    # ...and a kept part starts this long before the voice, and ends as long after it.
    cut_lead_in_s: float = 0.12
    # The cuts between two words inside a reel move less: there the word times are measured.
    reel_cut_search_s: float = 0.12
    # A word whose time the measurement is less sure of than this (0-1) is not cut at:
    # the cut goes to the end of its sentence.
    reel_cut_min_confidence: float = 0.3

    # --- the checks of every finished video (quality/) ---------------------
    checks_on: bool = True
    # A Short with a black picture, an empty first frame, missing sound or a pause over the
    # limit between two words (where pauses are shortened) is made once more in the "new"
    # look. When that fails too: "drop" it, drop it and try the "next" best moment (reels
    # only, reel_max_tries), "hold" it for a person, or let it go out with a note ("warn").
    check_failed_short: str = "drop"
    # The same faults in a full or topic video: "hold" it for a person, or only note it.
    check_failed_long: str = "hold"
    # The limits: seconds of black picture in a Short or topic video, and in a full video
    # (only every tenth second of that is looked at)...
    check_black_s: float = 0.5
    check_full_black_s: float = 10.0
    # ...of a picture that does not move, and of nobody speaking...
    check_frozen_s: float = 3.0
    check_gap_s: float = 1.2
    # ...how far the loudness may be off the chosen one (LU): in a Short, and in a full or
    # topic video, which are levelled with the whole meeting; and the highest peak (dBTP)...
    check_loudness_lu: float = 1.0
    check_loudness_long_lu: float = 3.0
    check_peak_db: float = -1.0
    # ...a caption's shortest time on screen and most characters a second, and how many
    # captions (%) may be outside that; the same for cuts in the middle of a word.
    check_caption_min_s: float = 0.7
    check_caption_cps: float = 20.0
    check_caption_pct: float = 10.0
    check_split_words_pct: float = 10.0

    # --- the owner's own rating of the reels (archive/ratings.py) ----------
    # Show the AI the last reels the owner called good and not good when it picks.
    use_ratings: bool = True
    # How many of each.
    ratings_examples: int = 3
    # After this many rated reels, and when the critic agreed on this many of a hundred, the
    # page offers to let it decide.
    ratings_for_critic: int = 30
    ratings_agree_pct: float = 75.0

    # --- what the AI may cost, and which model does what (costs/budget.py) --
    # Dollars. Each limit has its own switch; off = no limit. Close to a limit the
    # extras stop first; at the daily or monthly one new meetings wait.
    ai_meeting_cap_on: bool = True
    ai_meeting_cap_usd: float = 1.0
    ai_daily_cap_on: bool = True
    ai_daily_cap_usd: float = 4.0
    ai_monthly_cap_on: bool = True
    ai_monthly_cap_usd: float = 25.0
    # "Close to a limit" starts at this share (%) of it: the critic stops there, then
    # the designed thumbnail cards, then the long descriptions.
    ai_near_cap_pct: float = 70.0
    ai_model: str = ""
    reel_model: str = ""
    critic_model: str = ""
    texts_model: str = ""

    # --- private meetings (publish/pullback.py) ---------------------------
    # A video of a meeting that must not be public is made private when it went
    # up this many days ago or less; an older one is shown to the owner to make
    # private. 0 = no limit: every video, however old.
    pull_back_days: int = 30

    # --- the words (publish/describe.py) ----------------------------------
    # "topic_first": the best moment's title, then the team ("Moving the
    # session store to Redis | FloLabs IoT"); "meeting_date": the meeting's
    # name and day, as before.
    title_style: str = "topic_first"
    # A few hashtags at the end of each description.
    hashtags: bool = True
    # The most hashtags on one video (0 = none). YouTube shows the first 3 above
    # the title and ignores ALL of them when a video has more than 15.
    hashtags_max: int = 10
    # Let the AI write the body of each description (one call per video, cached):
    # what the video covers, bullet points, takeaways. Off = the short template summary.
    ai_descriptions: bool = True
    # Added at the end of every full video's description (website, socials).
    links_text: str = ""

    # --- upload fields (publish/youtube.py) -------------------------------
    # YouTube category: 28 Science & Technology, 27 Education, 22 People & Blogs.
    category_id: str = "28"
    # Language of the titles and of the speech.
    language: str = "en"

    # --- Shorts look (render/shorts look; "new style" fields only matter when
    # a Short is made in the new style) --------------------------------------
    # classic, new, reel (the speaker on white over drawings that build up as
    # they talk; the new look when a reel can't be made), or alternate (classic
    # and new in turn, logged to compare).
    shorts_style: str = "reel"
    shorts_hook_seconds: float = 2.5
    shorts_top_text: str = "title"
    shorts_end_line: str = "Full meeting on our channel"
    shorts_caption_px: int = 80
    shorts_caption_max_chars: int = 28
    shorts_layout: str = "auto"
    shorts_screen_zoom: str = "whole_slide"
    shorts_speaker_layout: str = "full"
    shorts_hd: bool = True
    shorts_trim_pauses: bool = True
    shorts_max_pause_s: float = 0.6
    # a closing card after the speech pointing to the full meeting video; it
    # counts against the Shorts maximum length
    # Shorts are up to 60 s with the end card; a complete, high-quality thought
    # that needs more may run long, up to this many seconds (end card included;
    # YouTube allows 3 minutes)
    shorts_long: bool = True
    shorts_long_max_seconds: float = 180.0
    shorts_end_card: bool = True
    shorts_end_card_seconds: float = 4.5

    # --- sound ---------------------------------------------------------------
    shorts_loudness: bool = True
    full_loudness: bool = True
    loudness_target_lufs: float = -14.0
    audio_denoise: bool = False

    # --- full video look -------------------------------------------------------
    full_hd: bool = False
    full_hook_overlay: bool = False

    # --- thumbnails ------------------------------------------------------------
    # "custom": every full and topic video gets our thumbnail (owner,
    # 2026-11-23); "test" leaves every other one on YouTube's own frame.
    thumbnail_mode: str = "custom"
    thumbnail_shorts: bool = False
    thumbnail_faces: bool = False
    thumbnail_label: bool = True
    # "smart": a real frame when the recording gave a good one (slides, demos,
    # hardware), else a designed card; "frame_only": real frames only (no
    # frame = YouTube's own picture); "card_only": always a designed card.
    thumbnail_design: str = "smart"
    # Let the AI (one call per card, the app's configured provider) design the
    # card of a video without a good frame; off = a card from the topic title.
    thumbnail_ai: bool = True

    # --- caption tracks --------------------------------------------------------
    captions_full: bool = True
    captions_shorts: bool = False

    # --- translations ----------------------------------------------------------
    # Off until the owner consents (YouTube's developer rules).
    translations: bool = False
    translation_languages: str = "es,pt,hi,id,ja,de"

    # --- playlists -------------------------------------------------------------
    playlists: bool = True
    playlist_shorts: bool = True
    playlist_cuts: bool = True
    playlist_full_template: str = "FloLabs {series}: team meetings"
    playlist_shorts_template: str = "FloLabs {series}: Shorts"
    playlist_cuts_template: str = "FloLabs {series}: topics"

    # --- teams -----------------------------------------------------------------
    series_mode: str = "allow_list"
    series_archive_privacy: str = "unlisted"

    # --- topic cuts --------------------------------------------------------------
    topic_cuts: bool = True
    topic_cuts_per_meeting: int = 1
    topic_min_minutes: float = 5.0
    topic_max_minutes: float = 20.0
    topic_min_score: float = 7.0
    topic_cold_open: bool = True
    topic_front_door: bool = True
    shorts_link_target: str = "topic"

    # --- views -----------------------------------------------------------------
    views_pull: bool = True
    views_include_other: bool = True
    views_watch_time: bool = True
    # Rankings stay off until YouTube accepts the derived-metrics amendment.
    views_rankings: bool = False

    # --- YouTube quota and follow-ups --------------------------------------------
    quota_daily_units: int = 10000
    quota_reserve_units: int = 2000
    extras_retry_days: int = 14

    # --- the buddy hub (buddy/): reels handed to the Social buddy ---------------
    # How long a reel's download link works.
    buddy_link_minutes: int = 15
    # The most characters of what is said in the reel, sent along with it.
    buddy_excerpt_chars: int = 1500
    # How many reels a list answers with when the caller names no limit.
    buddy_list_limit: int = 50
    # How often the Editor retries joining the hub while it is not joined.
    buddy_register_minutes: int = 10
    # How often the Editor joins the hub again while it is joined, in case the
    # hub lost its list.
    buddy_rejoin_minutes: int = 60
    # How often queued events (a reel went up) are sent to the hub.
    buddy_events_seconds: int = 5
    # Whether other buddies (Growth) may leave notes for the AI. Off: add_ai_note is refused.
    buddy_accept_notes: bool = True
    # The most notes from other buddies kept at once (the oldest go first).
    buddy_notes_max: int = 20
    # How many days of daily numbers get_channel_stats answers with.
    buddy_stats_days: int = 30
    # How many videos a stats list answers with when the buddy names no number.
    buddy_stats_limit: int = 100
    # The most topics listed for one meeting.
    buddy_meeting_topics: int = 8
    # Whether the names of the people who spoke go along with a meeting. Off:
    # only how many spoke, and no name is kept in the archive.
    buddy_share_speaker_names: bool = False
    # Whether the reels of a team set to Archive (its videos are unlisted) are
    # handed to the programs that post them in public.
    buddy_share_archive_reels: bool = False
    # How often the hub is told what the AI cost since the last time.
    buddy_usage_minutes: int = 10


DEFAULTS = Publishing()

# name: (low, high) for the numbers
_RANGES: dict[str, tuple[float, float]] = {
    "review_hours": (0, 72),
    "min_gap_hours": (0, 24),
    "max_per_day": (1, 24),
    "shorts_per_day": (0, 24),
    "full_per_day": (0, 24),
    "topic_per_day": (0, 24),
    "window_start_hour": (0, 23),
    "window_end_hour": (1, 24),
    "shorts_after_full_hours": (0, 168),
    "max_days_ahead": (1, 30),
    "shorts_per_meeting": (0, 10),
    "shorts_min_own_score": (0, 10),
    "second_reel_min_own_score": (0, 10),
    "second_reel_max_gap": (0, 10),
    "reel_max_tries": (1, 6),
    "reel_min_face_px": (60, 640),
    "reel_min_on_camera_pct": (0, 100),
    "hold_over_removed_pct": (0, 100),
    "hold_over_minutes": (0, 24 * 60),
    "hold_under_minutes": (0, 24 * 60),
    "notes_hold_hours": (0, 48),
    "held_keep_days": (0, 90),
    "autopilot_history_days": (14, 365),
    "reel_keep_days": (1, 120),
    "reel_shelf_gb": (1, 40),
    "backup_warn_hours": (0, 336),
    "pull_back_days": (0, 3650),
    "privacy_margin_s": (0, 2),
    "critic_pass_pct": (0, 100),
    "critic_min_part": (0, 4),
    "critic_weight_opening": (0, 100),
    "critic_weight_alone": (0, 100),
    "critic_weight_payoff": (0, 100),
    "critic_weight_takeaway": (0, 100),
    "critic_weight_concrete": (0, 100),
    "critic_max_calls": (0, 1000),
    "cut_search_s": (0, 1),
    "cut_lead_in_s": (0, 0.4),
    "reel_cut_search_s": (0, 0.3),
    "reel_cut_min_confidence": (0, 1),
    "check_black_s": (0.1, 30),
    "check_full_black_s": (1, 600),
    "check_frozen_s": (1, 60),
    "check_gap_s": (0.5, 30),
    "check_loudness_lu": (0.5, 10),
    "check_loudness_long_lu": (0.5, 20),
    "check_peak_db": (-6, 3),
    "check_caption_min_s": (0.1, 2),
    "check_caption_cps": (10, 60),
    "check_caption_pct": (0, 100),
    "check_split_words_pct": (0, 100),
    "ratings_examples": (0, 10),
    "ratings_for_critic": (5, 500),
    "ratings_agree_pct": (50, 100),
    # the owner's money: no ceiling of ours, only a check against a slip of the finger
    "ai_meeting_cap_usd": (0, 1_000_000),
    "ai_daily_cap_usd": (0, 1_000_000),
    "ai_monthly_cap_usd": (0, 1_000_000),
    "ai_near_cap_pct": (0, 100),
    "shorts_hook_seconds": (0, 5),
    "shorts_caption_px": (56, 110),
    "shorts_caption_max_chars": (16, 40),
    "shorts_max_pause_s": (0.3, 2.0),
    "shorts_end_card_seconds": (0, 6),
    "shorts_long_max_seconds": (61, 180),
    "loudness_target_lufs": (-23, -10),
    "topic_cuts_per_meeting": (0, 3),
    "topic_min_minutes": (2, 30),
    "topic_max_minutes": (5, 40),
    "topic_min_score": (0, 10),
    "quota_daily_units": (1000, 1000000),
    "quota_reserve_units": (0, 9000),
    "extras_retry_days": (1, 30),
    "hashtags_max": (0, 15),
    "buddy_link_minutes": (1, 60),
    "buddy_excerpt_chars": (100, 1500),
    "buddy_list_limit": (1, 100),
    "buddy_register_minutes": (1, 120),
    "buddy_rejoin_minutes": (5, 1440),
    "buddy_events_seconds": (1, 300),
    "buddy_notes_max": (1, 100),
    "buddy_stats_days": (1, 365),
    "buddy_stats_limit": (1, 500),
    "buddy_meeting_topics": (1, 30),
    "buddy_usage_minutes": (1, 1440),
}
END_LINE_LIMIT = 40  # characters
PLAYLIST_LIMIT = 150  # characters, with a 50-character series filled in
_PLAYLIST_TEMPLATES = ("playlist_full_template", "playlist_shorts_template", "playlist_cuts_template")
_CATEGORIES = {"1", "2", "10", "15", "17", "19", "20", "22", "23", "24", "25", "26", "27", "28"}
LINKS_LIMIT = 1000  # characters
PRIVATE_WORDS_LIMIT = 5000  # characters


def _check(name: str, value):
    """The value, cleaned, or ValueError with a plain message."""
    default = getattr(DEFAULTS, name)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name}: choose on or off.")  # noqa: TRY004 - a bad value from the page, answered as 400
        return value
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name}: must be a number.")  # noqa: TRY004 - a bad value from the page, answered as 400
        low, high = _RANGES[name]
        if not low <= value <= high:
            raise ValueError(f"{name}: choose between {low:g} and {high:g}.")
        return int(value) if isinstance(default, int) else float(value)
    if name in _CHOICES:
        if value not in _CHOICES[name]:
            raise ValueError(f"{name}: one of {', '.join(_CHOICES[name])}.")
        return value
    if name == "shorts_end_line":
        value = str(value).strip()
        if len(value) > END_LINE_LIMIT:
            raise ValueError(f"shorts_end_line: at most {END_LINE_LIMIT} characters.")
        if "<" in value or ">" in value:
            raise ValueError("shorts_end_line: no < or > signs.")
        return value
    if name == "translation_languages":
        codes = [c.strip() for c in str(value).split(",")]
        if not 1 <= len(codes) <= 10:
            raise ValueError("translation_languages: between 1 and 10 language codes.")
        for c in codes:
            if not (2 <= len(c) <= 8 and all(ch.isascii() and (ch.isalnum() or ch == "-") for ch in c)):
                raise ValueError(f"translation_languages: '{c}' is not a language code such as es or pt-BR.")
        if len({c.lower() for c in codes}) != len(codes):
            raise ValueError("translation_languages: each language only once.")
        return ",".join(codes)
    if name in _PLAYLIST_TEMPLATES:
        value = str(value).strip()
        if value.count("{series}") != 1 or value.replace("{series}", "").count("{") or value.replace("{series}", "").count("}"):
            raise ValueError(f"{name}: use {{series}} exactly once and no other braces.")
        if "<" in value or ">" in value:
            raise ValueError(f"{name}: no < or > signs.")
        if len(value.replace("{series}", "x" * 50)) > PLAYLIST_LIMIT:
            raise ValueError(f"{name}: too long (a playlist name is at most {PLAYLIST_LIMIT} characters).")
        return value
    if name == "category_id":
        value = str(value).strip()
        if value not in _CATEGORIES:
            raise ValueError("category_id: not a YouTube category number.")
        return value
    if name == "language":
        value = str(value).strip()
        if not (2 <= len(value) <= 8 and all(c.isalnum() or c == "-" for c in value)):
            raise ValueError("language: a language code such as en or en-GB.")
        return value
    if name == "private_words":
        words = [" ".join(w.split()) for w in re.split(r"[,\n]", str(value))]
        words = list(dict.fromkeys(w for w in words if w))
        for word in words:
            if len(re.sub(r"\W", "", word)) < 2:
                raise ValueError(f"private_words: '{word}' is too short; at least two letters.")
        value = "\n".join(words)
        if len(value) > PRIVATE_WORDS_LIMIT:
            raise ValueError(f"private_words: at most {PRIVATE_WORDS_LIMIT} characters.")
        return value
    if name == "links_text":
        value = str(value).replace("\r\n", "\n").strip()
        if len(value) > LINKS_LIMIT:
            raise ValueError(f"links_text: at most {LINKS_LIMIT} characters.")
        if "<" in value or ">" in value:
            raise ValueError("links_text: YouTube doesn't allow < or > in a description.")
        return value
    raise ValueError(f"Unknown setting: {name}.")


def _cross_check(values: dict) -> None:
    if values["window_start_hour"] >= values["window_end_hour"]:
        raise ValueError("The release window must start before it ends.")
    if values["shorts_per_day"] > values["max_per_day"]:
        raise ValueError("Shorts per day can't be more than videos per day.")
    for name, label in (("full_per_day", "Full meetings"), ("topic_per_day", "Topic videos")):
        if values[name] > values["max_per_day"]:
            raise ValueError(f"{label} per day can't be more than videos per day.")
    if values["topic_min_minutes"] >= values["topic_max_minutes"]:
        raise ValueError("A topic cut's shortest length must be less than its longest.")
    if values["quota_reserve_units"] >= values["quota_daily_units"]:
        raise ValueError("The quota kept in reserve must be less than the daily quota.")
    if sum(values[f"critic_weight_{part}"] for part in ("opening", "alone", "payoff", "takeaway", "concrete")) <= 0:
        raise ValueError("At least one of the critic's weights must be more than 0.")
    main = str(values["language"]).split("-")[0].lower()
    if any(c.split("-")[0].lower() == main for c in str(values["translation_languages"]).split(",")):
        raise ValueError("Translations can't include the video's own language.")


# About how many public meetings the team has in a week (research/youtube-growth),
# for the warning below.
WEEKLY_MEETINGS = 9
# About what share of meetings make a topic cut (score and length rules).
TOPIC_SHARE = 0.6
# About how many Shorts a meeting really yields: the quality bar, not the
# "Shorts per meeting" cap, decides, and few moments clear it (with the reel
# style it is one, two when the second is as strong: the cap of 2 applies).
TYPICAL_SHORTS = 3


def capacity_warning(p: Publishing | None = None) -> str | None:
    """A plain sentence when the choices can't fit a normal week, so Shorts
    would pile up and be skipped; None when they fit. Not an error: the owner
    may want exactly that."""
    p = p or current()
    if not p.scheduled:
        return None
    shorts = WEEKLY_MEETINGS * min(p.shorts_per_meeting, TYPICAL_SHORTS)
    if shorts > 7 * p.shorts_per_day:
        return (f"About {WEEKLY_MEETINGS} public meetings a week with {min(p.shorts_per_meeting, TYPICAL_SHORTS)} Shorts each is "
                f"{shorts} Shorts, but only {7 * p.shorts_per_day} fit in a week: some Shorts would be skipped.")
    if WEEKLY_MEETINGS > 7 * p.full_per_day:
        return (f"About {WEEKLY_MEETINGS} public meetings a week, but only {7 * p.full_per_day} full meetings "
                f"fit in a week: some would be skipped.")
    cuts = WEEKLY_MEETINGS * TOPIC_SHARE * p.topic_cuts_per_meeting if p.topic_cuts else 0
    if cuts > 7 * p.topic_per_day:
        return (f"About {round(cuts)} topic videos a week, but only {7 * p.topic_per_day} fit in a week: "
                f"some would be skipped.")
    videos = WEEKLY_MEETINGS + cuts + shorts
    if videos > 7 * p.max_per_day:
        if not cuts:
            return (f"About {WEEKLY_MEETINGS} public meetings a week make {WEEKLY_MEETINGS + shorts} videos, "
                    f"but only {7 * p.max_per_day} fit in a week: some would be skipped.")
        return (f"About {WEEKLY_MEETINGS} public meetings a week with topic cuts make about {round(videos)} videos, "
                f"but only {7 * p.max_per_day} fit in a week: some would be skipped.")
    if p.min_gap_hours > 0:
        fit = math.ceil((p.window_end_hour - p.window_start_hour) / p.min_gap_hours - 1e-9)  # slots start, start+gap, ... < end
        if fit < p.max_per_day:
            return (f"Only {fit} videos fit in the release hours with {p.min_gap_hours:g} h between them, "
                    f"but videos per day is {p.max_per_day}.")
    return None


def _without_main_language(values: dict) -> None:
    """Drop the video's own language from the translation list, so a list the
    owner never chose (the default, or a file saved before this check existed)
    can't clash with the language they did choose."""
    main = str(values["language"]).split("-")[0].lower()
    kept = [c for c in str(values["translation_languages"]).split(",") if c.split("-")[0].lower() != main]
    if not kept:
        kept = [c for c in DEFAULTS.translation_languages.split(",") if c.split("-")[0].lower() != main]
    values["translation_languages"] = ",".join(kept)


# Saves from before RULES_VERSION wrote out every setting, so the release rules
# of their day (a 12-hour wait, 10 AM to 10 PM, 6 a day, Shorts a day later)
# stayed in force after the owner changed the rules, and posting fell days
# behind. Those saved release numbers are dropped once, in favour of today's
# defaults; a save from now on keeps only what differs from the defaults, so
# a later change of the rules reaches every server.
RULES_VERSION = 7
_RULES_KEY = "_rules_version"
RELEASE_FIELDS = (
    "review_hours", "min_gap_hours", "max_per_day", "shorts_per_day", "full_per_day", "topic_per_day",
    "window_start_hour", "window_end_hour", "shorts_after_full_hours", "max_days_ahead", "shorts_per_meeting",
)
# field -> the rules version that reset it: a value saved before that version
# is dropped once (version 4: thumbnails went from the A/B test to ours on all; version 5: hashtags_max 8 -> 5; version 6: hashtags_max 5 -> 10;
# version 7: the reel, one or two Shorts a meeting: shorts_style and shorts_per_meeting move to the new defaults; the other release fields keep their saved values).
_RESET_AT = {**dict.fromkeys(RELEASE_FIELDS, 3), "thumbnail_mode": 4, "hashtags_max": 6,
             "shorts_style": 7, "shorts_per_meeting": 7}


def _saved() -> dict:
    """The saved choices, without values saved before the rules version that reset them."""
    saved = prefs.publishing()
    version = saved.get(_RULES_KEY)
    if not isinstance(version, int) or isinstance(version, bool):
        version = 0
    return {k: v for k, v in saved.items() if version >= _RESET_AT.get(k, 0)}


def current() -> Publishing:
    """The choices in force: saved ones that pass the checks, else defaults."""
    saved = _saved()
    values = asdict(DEFAULTS)
    for name in values:
        if name in saved:
            try:
                values[name] = _check(name, saved[name])
            except ValueError:
                pass  # a damaged value keeps its default
    _without_main_language(values)
    try:
        _cross_check(values)
    except ValueError:
        return DEFAULTS
    return Publishing(**values)


def checked(changes: dict) -> Publishing:
    """What the choices would be with `changes` (any subset of the fields); nothing is
    saved. Raises ValueError with a plain message when a value is wrong."""
    names = {f.name for f in fields(Publishing)}
    unknown = sorted(set(changes) - names)
    if unknown:
        raise ValueError(f"Unknown setting: {', '.join(unknown)}.")
    values = asdict(current())
    for name, value in changes.items():
        values[name] = _check(name, value)
    if "translation_languages" not in changes:
        _without_main_language(values)  # only an explicit list is refused for clashing
    _cross_check(values)
    return Publishing(**values)


def save(changes: dict) -> Publishing:
    """Check and save `changes`, as checked() does."""
    values = asdict(checked(changes))
    defaults = asdict(DEFAULTS)
    stored = {k: v for k, v in values.items() if v != defaults[k]}
    stored[_RULES_KEY] = RULES_VERSION
    prefs.set_publishing(stored)
    return Publishing(**values)


def as_dict(p: Publishing | None = None) -> dict:
    return asdict(p or current())


@dataclass(frozen=True)
class ShortsLook:
    """How one Short is rendered; a frozen snapshot so a render can't change mid-way."""
    style: str
    hook_seconds: float
    top_text: str
    end_line: str
    caption_px: int
    caption_max_chars: int
    layout: str
    screen_zoom: str
    speaker_layout: str
    hd: bool
    loudness: bool
    target_lufs: float
    denoise: bool
    trim_pauses: bool
    max_pause_s: float
    end_card: bool = False
    end_card_seconds: float = 4.5
    min_face_px: int = 180  # the smallest camera box a reel shows

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FullLook:
    """How a full video (and topic cut) is rendered."""
    loudness: bool
    target_lufs: float
    hd: bool
    hook_overlay: bool

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Looks:
    shorts: ShortsLook
    full: FullLook

    def as_dict(self) -> dict:
        return {"shorts": self.shorts.as_dict(), "full": self.full.as_dict()}


def looks(p: Publishing | None = None) -> Looks:
    """The look choices in force (a snapshot), for the render code and manifests."""
    p = p or current()
    return Looks(
        shorts=ShortsLook(
            style=p.shorts_style, hook_seconds=p.shorts_hook_seconds, top_text=p.shorts_top_text,
            end_line=p.shorts_end_line, caption_px=p.shorts_caption_px,
            caption_max_chars=p.shorts_caption_max_chars, layout=p.shorts_layout,
            screen_zoom=p.shorts_screen_zoom, speaker_layout=p.shorts_speaker_layout, hd=p.shorts_hd,
            loudness=p.shorts_loudness, target_lufs=p.loudness_target_lufs, denoise=p.audio_denoise,
            trim_pauses=p.shorts_trim_pauses, max_pause_s=p.shorts_max_pause_s,
            end_card=p.shorts_end_card, end_card_seconds=p.shorts_end_card_seconds,
            min_face_px=p.reel_min_face_px),
        full=FullLook(loudness=p.full_loudness, target_lufs=p.loudness_target_lufs, hd=p.full_hd,
                      hook_overlay=p.full_hook_overlay),
    )
