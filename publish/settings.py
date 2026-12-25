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

import json
import math
import re
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from datetime import UTC, tzinfo
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from core.config import Settings, get_settings
from core.logging import get_logger
from core.registry import FROM_ENV, SETTINGS, Setting, risk_of, say, say_change
from costs import budget
from ledger import audit, files, prefs

logger = get_logger(__name__)

TITLE_STYLES = tuple(v for v, _ in SETTINGS["title_style"].choices)


def _env(name: str):
    """The starting value of a setting that .env can set too (core/config.py)."""
    value = Settings.model_fields[name].default
    return tuple(value) if isinstance(value, list) else value


FIELD_HASHTAGS = """humanoid: #HumanoidRobots #Robotics
robotics, robotic, robot: #Robotics #Engineering
iot, internet of things: #IoT #EmbeddedSystems
space: #SpaceTech #Astronomy
perception, vision: #ComputerVision #AI
flobrain, backend: #AI #Backend
moodchanger: #MentalHealth #AppDevelopment
neuroscience: #Neuroscience
automation: #Automation #AI
design: #Design #UX
data, analytics: #DataAnalytics
frontend: #WebDevelopment
ai: #AI #MachineLearning
*: #Tech #Innovation"""
_HASHTAG = re.compile(r"#(?=\w*[A-Za-z])(?!shorts$)[A-Za-z0-9]{1,29}", re.IGNORECASE | re.ASCII)


@lru_cache(maxsize=8)
def field_rules(text: str) -> tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]:
    """The lines of field_hashtags: (words of a team's name, hashtags). Raises ValueError."""
    rules = []
    for line in filter(None, map(str.strip, text.splitlines())):
        names, colon, tags = line.partition(":")
        words = tuple(w for w in (" ".join(n.lower().split()) for n in names.split(",")) if w)
        found = tuple(tags.replace(",", " ").split())
        if not colon or not words:
            raise ValueError(f"'{line[:40]}' needs words, a colon and hashtags, such as robot: #Robotics.")
        if wrong := [t for t in found if not _HASHTAG.fullmatch(t)]:
            raise ValueError(f"'{wrong[0][:40]}' is not a hashtag: a # and up to 29 letters and digits, not #shorts.")
        rules.append((words, found))
    return tuple(rules)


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
    # The other half of the bar: the AI's mark (0-10) for whether a stranger can follow the
    # moment, for the kinds Shorts are taken from first and for all others. 0 = not looked at.
    shorts_min_stands_alone: float = 7.0
    shorts_min_stands_alone_other: float = 8.0
    # A second reel needs this score, and may be at most this far behind the first.
    second_reel_min_own_score: float = 8.0
    second_reel_max_gap: float = 1.0
    second_reel_min_stands_alone: float = 8.0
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
    # Fewer words than this in the whole transcript = an empty room: kept, never cut or posted.
    content_min_words: int = _env("content_min_words")
    # A Short is at least and at most this long, its end card included.
    shorts_min_s: float = _env("shorts_min_s")
    shorts_max_s: float = _env("shorts_max_s")

    # --- what the AI looks for (decide/prompts.py) -------------------------
    highlights_criteria: str = _env("highlights_criteria")
    shorts_criteria: str = _env("shorts_criteria")
    shorts_categories: tuple[str, ...] = _env("shorts_categories")

    # --- the highlights at the start of the full video (edl/highlights.py) --
    highlights_target_s: float = _env("highlights_target_s")
    highlights_max_fraction: float = _env("highlights_max_fraction")
    highlights_min_s: float = _env("highlights_min_s")
    highlights_min_score: float = _env("highlights_min_score")
    highlights_max_funny_share: float = _env("highlights_max_funny_share")
    highlights_file_enabled: bool = _env("highlights_file_enabled")

    # --- the autopilot (autopilot/engine.py) --------------------------------
    autopilot_privacy: str = _env("autopilot_privacy")
    autopilot_check_minutes: float = _env("autopilot_check_minutes")
    autopilot_transcript_wait_hours: float = _env("autopilot_transcript_wait_hours")
    autopilot_max_retries: int = _env("autopilot_max_retries")
    # Waits before a failed meeting is processed again (the owner's rule: about 30 min,
    # 2 h, 6 h); the last one counts for every further try.
    autopilot_retry_minutes: tuple[int, ...] = (30, 120, 360)
    local_timezone: str = _env("local_timezone")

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
    # Finished jobs nobody touched for this many hours are deleted; 0 = never. Kept under a
    # name of its own in prefs.json, as ledger/prefs.py always did.
    job_retention_hours: float = _env("job_retention_hours")
    # Who changed what, and when (ledger/audit.py), is kept this long.
    audit_keep_days: int = 730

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
    privacy_logins: bool = True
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
    # Pauses of at least this long are shortened in the full video (slice/silence.py).
    silence_cut_enabled: bool = _env("silence_cut_enabled")
    silence_min_s: float = _env("silence_min_s")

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
    # the title and ignores ALL of them when a video has more than 60.
    hashtags_max: int = 10
    # Let the AI write the body of each description (one call per video, cached):
    # what the video covers, bullet points, takeaways. Off = the short template summary.
    ai_descriptions: bool = True
    # How long it is ("long", "medium", "short"), its two headings ("" = without that list),
    # and what the AI is told not to write.
    ai_desc_length: str = "long"
    ai_desc_covers: str = "What we cover:"
    ai_desc_takeaways: str = "Key takeaways:"
    ai_desc_avoid: str = ("game-changer, revolutionize, unlock, leverage, seamless, cutting-edge, delve, dive into, "
                          "in today's fast-paced world, elevate, empower")
    # What a team is about: words of its name, then hashtags. The first line that fits wins;
    # "*" is for a team no line fits and that has no hashtags of its own.
    field_hashtags: str = FIELD_HASHTAGS
    # The company in titles, on cards and in the tags; "" = nowhere.
    brand_name: str = "FloLabs"
    brand_hashtag: str = "#FloLabs"
    # Added at the end of every full video's description (website, socials).
    links_text: str = ""
    # Who makes these videos: one sentence in the descriptions of full and topic videos.
    brand_line: str = "A real R&D team meeting from FloLabs Innovations Group."
    # The app's own lines in the descriptions; what stands in braces is filled in, "" = left out.
    desc_meeting: str = "{team} team meeting, {day}."
    desc_also: str = "Also in this meeting:"
    desc_from_meeting: str = "From the {team} team meeting of {day}."
    desc_full_meeting: str = "Full meeting:"
    desc_from_full: str = "From the full meeting: {topic}"
    desc_clip_starts: str = "This clip starts at {time} in the full video."
    desc_whole_topic: str = "The whole topic, from the start:"
    desc_shorts_heading: str = "Shorts from this meeting:"

    # --- upload fields (publish/youtube.py) -------------------------------
    # YouTube category: 28 Science & Technology, 27 Education, 22 People & Blogs.
    category_id: str = "28"
    # Language of the titles and of the speech.
    language: str = "en"
    # What YouTube asks about every upload (status.containsSyntheticMedia, selfDeclaredMadeForKids).
    altered_content: bool = False
    made_for_kids: bool = False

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
    # its score and its mark for standing alone
    shorts_long_min_score: float = 8.0
    shorts_long_max_seconds: float = 180.0
    shorts_end_card: bool = True
    shorts_end_card_seconds: float = 4.5
    end_card_headline: str = "Watch the full meeting"
    # no promise of a link: the related video can only be set by hand in YouTube Studio
    end_card_line: str = "Full meeting on our channel"

    # --- the reel look (reel/space.py, reel/draw.py, reel/render.py) ----------
    # What the apps leave free for our own words and drawings: "strict" is right for all
    # five (nothing below 1248 of 1920), "youtube" uses more of the frame (down to 1440).
    reel_safe_area: str = "strict"
    # The speaker's picture is this high (pixels of 1920).
    reel_speaker_height_px: int = 560
    # Captions: their size, the most characters of one, and their style: "phrase",
    # "phrase_active_word" (the word being said in the accent colour) or "few_words" (one to
    # three, larger). Where the times of the words are estimates it is always a phrase.
    reel_caption_px: int = 58
    reel_caption_chars: int = 34
    reel_caption_style: str = "phrase"
    reel_colours: str = "flolabs"
    reel_max_boards: int = 6
    # How long the last line stands over the drawings at the end (0 = not at all).
    reel_takeaway_seconds: float = 2.4
    # A cut inside one person's talk changes the size of the picture between 100% and this,
    # with the head in the same place (100 = never)...
    reel_cut_zoom_pct: int = 108
    # ...and with more cuts than this in ten seconds the shortest pieces go back in.
    reel_max_cuts_per_10s: int = 3

    # --- how Shorts and topic videos open (edl/highlights.py, decide/topics.py) --
    # On which of the lines the AI offered: the best of them ("auto"), the best that states
    # something ("claim"), or the question that is answered, when it named one ("question").
    reel_opening: str = "auto"

    # --- sound ---------------------------------------------------------------
    shorts_loudness: bool = True
    full_loudness: bool = True
    loudness_target_lufs: float = -14.0
    audio_denoise: bool = False

    # --- full video look -------------------------------------------------------
    full_hd: bool = False
    full_hook_overlay: bool = False
    # What a full video starts with: the "highlights" of the meeting, only its "best_moment"
    # (up to full_opening_seconds), or "none", straight into the meeting.
    full_opening: str = "highlights"
    full_opening_seconds: float = 30.0
    # The intro clip: "first", "after_opening", or "off".
    full_intro: str = "first"
    intro_outro_enabled: bool = _env("intro_outro_enabled")
    chapters_enabled: bool = _env("chapters_enabled")
    title_card_s: float = _env("title_card_s")
    transitions_enabled: bool = _env("transitions_enabled")
    transition_target_s: float = _env("transition_target_s")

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
    # What a viewer sees in YouTube's list of subtitles.
    caption_track_name: str = "English (FloLabs)"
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
    # What a playlist the app makes says about itself.
    playlist_description: str = "Real R&D team meetings from FloLabs Innovations Group."

    # --- teams -----------------------------------------------------------------
    series_mode: str = "allow_list"
    series_archive_privacy: str = "unlisted"

    # --- topic cuts --------------------------------------------------------------
    topic_cuts: bool = True
    topic_cuts_per_meeting: int = 1
    topic_min_minutes: float = 5.0
    topic_max_minutes: float = 20.0
    topic_min_score: float = 7.0
    # ...and the AI's mark for making sense to a stranger (0 = not looked at); a moment that is
    # only for the team can carry a topic video from this score on.
    topic_min_stands_alone: float = 6.0
    topic_outsider_min_score: float = 8.0
    topic_cold_open: bool = True
    topic_front_door: bool = True
    shorts_link_target: str = "topic"

    # --- views -----------------------------------------------------------------
    views_pull: bool = True
    views_include_other: bool = True
    views_watch_time: bool = True
    # How often each video was shown and clicked (the bulk reports of analytics/reach.py).
    views_reach: bool = True
    # The ways that led to our videos, and the words people had searched for (analytics/yta.py).
    views_search_terms: bool = True
    # At which ages (days) the viewing curve of a video is read (analytics/retention.py); 0 = never.
    views_retention_days: tuple[int, ...] = (3, 7, 28)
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

    # --- other programs that may change something (buddy/routes.py) -------------
    # The settings another program may change by itself (only those core/registry.py marks
    # `outside`); everything else it can only propose to a person.
    outside_allowed_keys: tuple[str, ...] = (
        "title_style", "shorts_style", "shorts_hook_seconds", "thumbnail_mode", "hashtags_max", "topic_min_score",
        "shorts_min_own_score", "reel_caption_style", "reel_opening", "full_opening", "full_intro")
    # Whether another program may run a test (publish/experiments.py): half of the next videos
    # one way, half another.
    outside_tests: bool = False

    # --- the chat on the page and in the Command Center (buddy/chatbot.py) -------
    chat_enabled: bool = True
    chat_model: str = "claude-sonnet-5-5"
    # A share of what the AI may cost in all, so that asking questions never stops the videos.
    chat_daily_cap_on: bool = True
    chat_daily_cap_usd: float = 0.50
    chat_monthly_cap_on: bool = True
    chat_monthly_cap_usd: float = 5.0
    chat_max_rounds: int = 6
    chat_max_output_tokens: int = 700
    chat_history_turns: int = 12
    chat_max_changes_message: int = 5
    chat_max_changes_hour: int = 30
    chat_confirm_minutes: int = 10
    chat_keep_days: int = 90


# The defaults of the code. defaults() has those of this server (.env).
DEFAULTS = Publishing()

_PLAYLIST_LIMIT = 150  # characters, with a 50-character series filled in
_PLAYLIST_TEMPLATES = ("playlist_full_template", "playlist_shorts_template", "playlist_cuts_template")


def defaults() -> Publishing:
    """What a setting is when nobody chose it: the value in .env where there is one, else DEFAULTS."""
    env = get_settings()
    return replace(DEFAULTS, **{k: tuple(v) if isinstance(v := getattr(env, k), list) else v for k in FROM_ENV})


def kind_of(name: str) -> str:
    """bool, int, float, choice, str_list, int_list, text (several lines) or str."""
    default, s = getattr(DEFAULTS, name), SETTINGS[name]
    if isinstance(default, tuple):
        return "int_list" if isinstance(default[0], int) else "str_list"
    if s.choices:
        return "choice"
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    return "float" if isinstance(default, float) else "text" if s.lines else "str"


class Refused(ValueError):
    """A value that can't be. The text is for a person; `key` is the setting's name for a program,
    `why` the reason alone."""

    def __init__(self, key: str, why: str, label: str = "") -> None:
        super().__init__(f"{label}: {why}" if label else why)
        self.key, self.why = key, why


def _number(value, s: Setting, whole: bool):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("must be a number.")  # noqa: TRY004 - a bad value from the page, answered as 400
    if not s.low <= value <= s.high:
        raise ValueError(f"choose between {s.low:g} and {s.high:g}.")
    return int(value) if whole else float(value)


def _list_of(value) -> list:
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, (list, tuple)):
        raise ValueError("a list is needed.")  # noqa: TRY004
    return list(value)


def _checked_value(name: str, value):
    s, kind = SETTINGS[name], kind_of(name)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError("choose on or off.")
        return value
    if kind in ("int", "float"):
        return _number(value, s, kind == "int")
    if kind == "choice":
        if isinstance(value, str):
            value = value.strip()
        if value not in [v for v, _ in s.choices]:
            raise ValueError(f"choose one of: {'; '.join(say(s, v) for v, _ in s.choices)}.")
        return value
    if kind == "str_list":
        names, known = _list_of(value), [v for v, _ in s.choices]
        if not all(isinstance(v, str) for v in names):
            raise ValueError("a list of names is needed.")
        found = list(dict.fromkeys(names))
        if wrong := [SETTINGS[v].label if v in SETTINGS else v for v in found if v not in known]:
            raise ValueError(f"{', '.join(wrong)} can't be chosen here.")
        return tuple(found)
    if kind == "int_list":
        try:
            found = [_number(int(v) if isinstance(v, str) else v, s, True) for v in _list_of(value)]
        except ValueError as exc:
            raise ValueError(str(exc) if "between" in str(exc) else "numbers separated by commas.") from exc
        if not 1 <= len(found) <= s.most:
            raise ValueError(f"between 1 and {s.most} numbers.")
        return tuple(found)
    return _checked_text(name, s, value)


def _checked_text(name: str, s: Setting, value) -> str:
    if name == "private_words":
        words = [" ".join(w.split()) for w in re.split(r"[,\n]", str(value))]
        words = list(dict.fromkeys(w for w in words if w))
        for word in words:
            if len(re.sub(r"\W", "", word)) < 2:
                raise ValueError(f"'{word}' is too short; at least two letters.")
        value = "\n".join(words)
    value = str(value).replace("\r\n", "\n").strip()
    if s.needed and not value:
        raise ValueError("it can't be empty.")
    if s.longest and len(value) > s.longest:
        raise ValueError(f"at most {s.longest} characters.")
    if s.plain and ("<" in value or ">" in value):
        raise ValueError("no < or > signs (YouTube doesn't allow them).")
    if s.fills is not None and (wrong := set(re.findall(r"\{[^{}]*\}|[{}]", value)) - {f"{{{f}}}" for f in s.fills}):
        raise ValueError(f"{', '.join(sorted(wrong))} can't be filled in here."
                         + (f" Use {' and '.join(f'{{{f}}}' for f in s.fills)}." if s.fills else ""))
    if name == "brand_hashtag" and value and not _HASHTAG.fullmatch(value):
        raise ValueError("a # and up to 29 letters and digits, such as #FloLabs.")
    if name == "field_hashtags":
        field_rules(value)
    if name == "translation_languages":
        codes = [c.strip() for c in value.split(",")]
        if not 1 <= len(codes) <= 10:
            raise ValueError("between 1 and 10 language codes.")
        for c in codes:
            if not (2 <= len(c) <= 8 and all(ch.isascii() and (ch.isalnum() or ch == "-") for ch in c)):
                raise ValueError(f"'{c}' is not a language code such as es or pt-BR.")
        if len({c.lower() for c in codes}) != len(codes):
            raise ValueError("each language only once.")
        return ",".join(codes)
    if name in _PLAYLIST_TEMPLATES:
        rest = value.replace("{series}", "")
        if value.count("{series}") != 1 or "{" in rest or "}" in rest:
            raise ValueError("use {series} exactly once and no other braces.")
        if len(value.replace("{series}", "x" * 50)) > _PLAYLIST_LIMIT:
            raise ValueError(f"too long (a playlist name is at most {_PLAYLIST_LIMIT} characters).")
    if name == "language" and not (2 <= len(value) <= 8 and all(c.isalnum() or c == "-" for c in value)):
        raise ValueError("a language code such as en or en-GB.")
    if name == "local_timezone":
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            raise ValueError("a time zone such as Asia/Karachi.") from exc
    return value


def _check(name: str, value):
    """The value, cleaned, or Refused with a plain message."""
    try:
        return _checked_value(name, value)
    except ValueError as exc:
        raise Refused(name, str(exc), SETTINGS[name].label) from None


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


def _without_old(saved: dict) -> dict:
    """The saved choices, without values saved before the rules version that reset them."""
    version = saved.get(_RULES_KEY)
    if not isinstance(version, int) or isinstance(version, bool):
        version = 0
    return {k: v for k, v in saved.items() if version >= _RESET_AT.get(k, 0)}


def _from(saved: dict) -> Publishing:
    base = defaults()
    values = {f.name: getattr(base, f.name) for f in fields(Publishing)}
    for name in values:
        if name in saved:
            try:
                values[name] = _check(name, saved[name])
            except ValueError:
                if name == "outside_allowed_keys":  # never more than the owner allowed
                    given = saved[name] if isinstance(saved[name], list) else []
                    values[name] = tuple(v for v, _ in SETTINGS[name].choices if v in given)
                # any other damaged value keeps its default
    _without_main_language(values)
    try:
        _cross_check(values)
    except ValueError:
        return base
    return Publishing(**values)


# What the running job was started with (for_job), in the thread that runs it.
_frozen: ContextVar[dict | None] = ContextVar("frozen settings", default=None)


def current() -> Publishing:
    """The choices in force: saved ones that pass the checks, else defaults. While a job
    runs, its thread gets the values the job started with (all but the `live` ones)."""
    now = _from(_without_old(prefs.publishing()))
    frozen = _frozen.get()
    return replace(now, **frozen) if frozen else now


JOB_FILE = "settings.json"


@contextmanager
def for_job(job_dir: Path) -> Iterator[None]:
    """Everything made in here uses the settings as they were when this job first started,
    so a change on the page never affects half a video. They are kept in the job's folder: a
    job that a restart cut off, or whose videos are made again, goes on with the same ones."""
    if _frozen.get() is not None:
        yield
        return
    path = job_dir / JOB_FILE
    now = current()
    values = {f.name: getattr(now, f.name) for f in fields(Publishing) if not SETTINGS[f.name].live}
    try:
        kept = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        logger.warning("%s can't be read; the job goes on with today's settings", path)
        kept = {}
    for name in values:
        if name in kept:
            try:
                values[name] = _check(name, kept[name])
            except ValueError:
                pass  # its rules changed since
    if not kept:
        job_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    token = _frozen.set(values)
    try:
        yield
    finally:
        _frozen.reset(token)


def forget_job(job_dir: Path) -> None:
    """The next start of this job takes the settings of that moment, and the tests that run then."""
    from .experiments import TESTS_FILE

    for name in (JOB_FILE, TESTS_FILE):
        (job_dir / name).unlink(missing_ok=True)


def effective(base: Settings | None = None) -> Settings:
    """core.config's settings with the choices of the page in place of what .env says."""
    base = base or get_settings()
    cfg, env = current(), get_settings()
    changed = {}
    for name in FROM_ENV:
        value, before = getattr(cfg, name), getattr(env, name)
        value = list(value) if isinstance(value, tuple) else value
        if value != before:
            changed[name] = value
    return base.model_copy(update=changed) if changed else base


# ------------------------------------------------------------------ changing them


class Stale(ValueError):
    """Somebody else changed the setting since the page was loaded."""

    def __init__(self, text: str, keys: list[str]) -> None:
        super().__init__(text)
        self.keys = keys


def _same(a, b) -> bool:
    as_list = [list(x) if isinstance(x, tuple) else x for x in (a, b)]
    return as_list[0] == as_list[1] and isinstance(a, bool) == isinstance(b, bool)


def checked(changes: dict) -> Publishing:
    """What the choices would be with `changes` (any subset of the fields); nothing is
    saved. Raises ValueError with a plain message when a value is wrong."""
    unknown = sorted(set(changes) - set(SETTINGS))
    if unknown:
        raise Refused(", ".join(unknown), "There is no such setting.")
    now = current()
    values = {f.name: getattr(now, f.name) for f in fields(Publishing)}
    for name, value in changes.items():
        values[name] = _check(name, value)
    if {"shorts_min_s", "shorts_max_s"} & set(changes) and values["shorts_min_s"] >= values["shorts_max_s"]:
        raise ValueError("The shortest Short must be shorter than the longest.")
    if "translation_languages" not in changes:
        _without_main_language(values)  # only an explicit list is refused for clashing
    _cross_check(values)
    return Publishing(**values)


def needs_yes(changes: dict) -> list[str]:
    """In plain words, which of these changes a person has to say yes to: they make
    something public, send something out or may cost more."""
    return _needs_yes(changes, current(), checked(changes))


def _needs_yes(names: Iterable[str], before: Publishing, after: Publishing) -> list[str]:
    found = budget.loosened(before, after)
    for name in names:
        old, new, s = getattr(before, name), getattr(after, name), SETTINGS[name]
        if _same(old, new) or name in budget.CAP_KEYS:
            continue
        if s.hidden:  # the private words: a longer list only keeps more out
            gone = len({w.casefold() for w in old.split("\n") if w} - {w.casefold() for w in new.split("\n")})
            if gone:
                found.append(f"{s.label}: {gone} of them {'is' if gone == 1 else 'are'} taken off the list and may then be in "
                             "videos, titles and descriptions")
        elif risk_of(s, old, new) > 1:
            found.append(say_change(s, old, new))
    return found


# one change at a time, from reading the old values to writing the new ones and the log
_change_lock = threading.RLock()


def save(changes: dict, who: audit.Who = audit.APP, expected: dict | None = None, reason: str = "") -> Publishing:
    """Check and save `changes`, as checked() does, and write each one down (ledger/audit.py).
    `expected`: the values the person saw. When one of them is no longer true nothing is
    saved and Stale says who changed it. A person's save makes the choice (see chosen_keys)."""
    with _change_lock:
        before = current()
        if expected:
            refuse_stale(changes, expected, before)
        after = checked(changes)
        chosen = chosen_keys()
        new_chosen = dict(chosen)
        if who.person:
            for name in changes:
                if SETTINGS[name].owner_choice and name not in chosen:
                    new_chosen[name] = files.now_iso()
        stored = _write(after, new_chosen)
        for name in fields_of(before, after):
            s = SETTINGS[name]
            old, new = getattr(before, name), getattr(after, name)
            audit.write(who, "setting", key=name, old=None if s.hidden else old, new=None if s.hidden else new,
                        reason=reason, undo={"was_set": name in stored, "was_chosen": name in chosen})
        _tests_hear(fields_of(before, after), who, after)
        for name in new_chosen:
            if name not in chosen and _same(getattr(before, name), getattr(after, name)):
                value = None if SETTINGS[name].hidden else getattr(after, name)
                audit.write(who, "choice", key=name, old=value, new=value, reason=reason)
        return after


def _tests_hear(names: list[str], who: audit.Who, after: Publishing) -> None:
    """A changed setting that is being tested ends its test (publish/experiments.py)."""
    if names:
        from . import experiments

        experiments.settings_changed(names, who, after)


def fields_of(before: Publishing, after: Publishing) -> list[str]:
    """The settings that differ."""
    return [f.name for f in fields(Publishing) if not _same(getattr(before, f.name), getattr(after, f.name))]


def refuse_stale(changes: dict, expected: dict, before: Publishing | None = None) -> None:
    """Raises Stale when a value the person saw is no longer the one in force."""
    before = before or current()
    lines, keys = [], []
    for name, seen in expected.items():
        if name not in SETTINGS or name not in changes:
            continue
        now = getattr(before, name)
        try:
            seen, wanted = _check(name, seen), _check(name, changes[name])
        except ValueError:
            wanted = changes[name]
        if _same(seen, now) or _same(wanted, now):
            continue
        last = audit.last_change(name)
        how = audit.when_and_by(last, team_zone()) if last else "meanwhile"
        is_now = "" if SETTINGS[name].hidden else f" It is now: {say(SETTINGS[name], now)}."
        lines.append(f"{SETTINGS[name].label}: this was changed {how}.{is_now}")
        keys.append(name)
    if lines:
        raise Stale(" ".join([*lines, "Nothing was saved."]), keys)


def _write(p: Publishing, chosen: dict) -> dict:
    """Save what differs from the defaults, and what the owner chose although it is the
    default (a later release may have another one). Returns what was saved before."""
    base = defaults()
    values = {f.name: getattr(p, f.name) for f in fields(Publishing)}
    stored = {k: v for k, v in values.items() if k in chosen or not _same(v, getattr(base, k))}
    stored[_RULES_KEY] = RULES_VERSION
    before = _without_old(prefs.publishing())
    prefs.set_publishing(stored, chosen)
    return before


def chosen_keys() -> dict[str, str]:
    """The owner_choice settings that a person made, and when. What an older version saved
    counts: somebody chose it."""
    known = prefs.settings_chosen()
    if known is None:
        base = defaults()
        now = current()
        saved = _without_old(prefs.publishing())
        known = {k: "" for k in saved if k in SETTINGS and not _same(getattr(now, k), getattr(base, k))}
    return {k: v for k, v in known.items() if k in SETTINGS and SETTINGS[k].owner_choice}


def keep(names: list[str], who: audit.Who) -> None:
    """"Keep this": the owner looked at these choices and leaves them as they are."""
    if unknown := sorted(n for n in names if n not in SETTINGS or not SETTINGS[n].owner_choice):
        raise ValueError(f"Not one of your choices: {', '.join(unknown)}.")
    now = current()
    save({n: getattr(now, n) for n in names}, who)


def _put_back(entry: dict) -> tuple[Publishing, Publishing]:
    """The choices now, and as they would be without what this entry of the log changed.
    ValueError when the setting was changed again since, or its old value was never written down."""
    name = entry["key"]
    s = SETTINGS.get(name)
    if s is None:
        raise ValueError("This setting does not exist any more.")
    if s.hidden:
        raise ValueError(f"{s.label}: its words are not kept in the list of changes, so this can't be undone.")
    now = current()
    if not _same(getattr(now, name), entry["new"]):
        last = audit.last_change(name)
        how = audit.when_and_by(last, team_zone()) if last else "since"
        raise ValueError(f"{s.label} was changed again {how}, so this can't be undone.")
    if (entry.get("undo") or {}).get("was_set", True):
        return now, checked({name: entry["old"]})
    # nobody had chosen it: the default is in force again (also one of .env outside our limits)
    after = replace(now, **{name: getattr(defaults(), name)})
    _cross_check(asdict(after))
    return now, after


def undo_says(entry: dict) -> tuple[str, int]:
    """What undo() would make true, in words, and how careful that has to be (risk 1 or more)."""
    now, after = _put_back(entry)
    name, s = entry["key"], SETTINGS[entry["key"]]
    old, new = getattr(now, name), getattr(after, name)
    if ask := _needs_yes([name], now, after):
        return ask[0], max(2, risk_of(s, old, new))
    return say_change(s, old, new), 1


def undo(entry: dict, who: audit.Who) -> Publishing:
    """Put back exactly what one entry of the log changed. ValueError as in _put_back."""
    name, extra = entry["key"], entry.get("undo") or {}
    with _change_lock:
        _, after = _put_back(entry)
        chosen = chosen_keys()
        was_chosen = name in chosen
        if not extra.get("was_chosen", True):
            chosen.pop(name, None)
        _write(after, chosen)
        audit.write(who, "setting", key=name, old=entry["new"], new=getattr(after, name), undoes=entry["id"],
                    undo={"was_set": True, "was_chosen": was_chosen})
        _tests_hear([name], who, after)
        return after


def as_dict(p: Publishing | None = None) -> dict:
    values = asdict(p or current())
    return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


def views() -> list[dict]:
    """Every setting with what a person reads about it and its value now, in the order of the
    page. For the page itself: another program gets it without what is `hidden`."""
    now, base, chosen, last = current(), defaults(), chosen_keys(), audit.last_changes()

    def plain(value):
        return list(value) if isinstance(value, tuple) else value

    out = []
    for name, s in SETTINGS.items():
        change = last.get(name)
        out.append({
            "key": name, "label": s.label, "help": s.help, "group": s.group, "type": kind_of(name),
            "value": plain(getattr(now, name)), "default": plain(getattr(base, name)),
            "choices": [{"value": v, "label": label} for v, label in s.choices] or None,
            "suggested": [{"value": v, "label": label} for v, label in s.suggested] or None,
            "min": s.low, "max": s.high, "unit": s.unit, "max_length": s.longest, "advanced": s.advanced,
            "aliases": list(s.aliases), "risk": s.risk, "quieter": s.quieter, "outside": s.outside,
            "testable": s.testable, "test_values": list(s.test_values) or None, "owner_choice": s.owner_choice,
            "chosen": name in chosen, "own_words": s.own_words, "hidden": s.hidden, "live": s.live, "env": s.env,
            "changed": {"at": change["at"], "by": audit.by(change), "old": change.get("old")} if change else None,
        })
    return out


def team_zone() -> tzinfo:
    """The team's time zone (local_timezone), else UTC."""
    try:
        return ZoneInfo(current().local_timezone)
    except (ZoneInfoNotFoundError, ValueError, OSError):  # only .env can still say something else
        return UTC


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
    card_headline: str = "Watch the full meeting"
    card_line: str = "Full meeting on our channel"
    brand: str = "FloLabs"
    # the reel look
    safe_area: str = "strict"
    speaker_height: int = 560
    reel_caption_px: int = 58
    reel_caption_chars: int = 34
    caption_style: str = "phrase"
    colours: str = "flolabs"
    takeaway_s: float = 2.4
    cut_zoom_pct: int = 108
    max_cuts_per_10s: int = 3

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
            min_face_px=p.reel_min_face_px, card_headline=p.end_card_headline, card_line=p.end_card_line,
            brand=p.brand_name,
            safe_area=p.reel_safe_area, speaker_height=p.reel_speaker_height_px, reel_caption_px=p.reel_caption_px,
            reel_caption_chars=p.reel_caption_chars, caption_style=p.reel_caption_style, colours=p.reel_colours,
            takeaway_s=p.reel_takeaway_seconds, cut_zoom_pct=p.reel_cut_zoom_pct,
            max_cuts_per_10s=p.reel_max_cuts_per_10s),
        full=FullLook(loudness=p.full_loudness, target_lufs=p.loudness_target_lufs, hd=p.full_hd,
                      hook_overlay=p.full_hook_overlay),
    )
