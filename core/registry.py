"""Every choice of the Editor, described once: what a person reads about it, which values
it takes, how careful a change has to be, and who may make it.

The page, the chat, the hub and other programs all read this list. The type and the value
a fresh install starts with stand in publish/settings.py (class Publishing); a new setting
needs an entry in both, and tests/test_registry.py names what is missing.

- risk: 1 can be undone or only makes things quieter; 2 makes something public, sends
  something out or costs money, so a person is asked for a yes; 3 only on the page itself.
- quieter / order: the direction that is always safe (risk 1, whatever `risk` says).
- owner_choice: a decision that is the owner's to make; the page lists it under "Your
  choices" until it was made.
- outside: another program may be allowed to change it, when its key is also in the
  setting `outside_allowed_keys`. Never for privacy, costs, models, teams, words that go
  out as they are, or anything about keys and the never-post list.
- live: counts at once, also for a job that is running. Everything else is frozen when a
  job starts (publish/settings.py for_job), so a change never affects half a video.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from decide.pricing import MODELS, PRICES


@dataclass(frozen=True)
class Setting:
    key: str
    risk: int
    label: str
    help: str
    group: str = ""
    choices: tuple[tuple[object, str], ...] = ()  # (value, label): nothing else is accepted
    suggested: tuple[tuple[object, str], ...] = ()  # offered on the page; any number in the range is accepted
    low: float | None = None
    high: float | None = None
    unit: str | None = None
    longest: int | None = None  # characters of a text
    most: int | None = None  # entries of a list
    needed: bool = False  # a text that can't be empty
    plain: bool = False  # a text without < or > (YouTube refuses them)
    fills: tuple[str, ...] | None = None  # what may stand in braces in this text; None: braces mean nothing
    lines: bool = False  # a text of several lines
    advanced: bool = False
    aliases: tuple[str, ...] = ()
    quieter: str | None = None  # lower, higher, on or off
    order: tuple[object, ...] = ()  # a choice's values from the quietest to the loudest
    outside: bool = False
    test_values: tuple = ()  # the two values a test compares; empty = can't be tested
    owner_choice: bool = False
    own_words: bool = False  # the owner's own content or decision: "Use the recommended settings" leaves it alone
    hidden: bool = False  # its value is shown on the page only: not in the log, not to other programs
    live: bool | None = None
    env: str | None = None  # the name in .env that gives the starting value

    @property
    def testable(self) -> bool:
        return bool(self.test_values)


def _s(key: str, risk: int, label: str, help: str, **more) -> Setting:
    return Setting(key, risk, label, help, **more)


def _models(same: str) -> tuple[tuple[str, str], ...]:
    """The Claude models with a price (decide/pricing.py), dollars per million tokens in / out."""
    def name(model: str) -> str:
        _, family, *version = model.split("-")
        costs = PRICES[model]
        price = " / ".join(f"${c:g}" if c == int(c) else f"${c:.2f}" for c in costs[:2])
        return f"Claude {family.capitalize()} {'.'.join(version)} ({price})"

    return (("", same), *((m, name(m)) for m in MODELS))


# What a finished video is posted with, and what the app does around it, is looked up when it
# is needed; how a video is made is frozen with its job. What is private is looked up as well: a
# job that is tried again after the owner became stricter must not go on with the looser rule.
LIVE_GROUPS = ("When videos go public", "Private things said aloud", "Private meetings", "Teams", "Autopilot", "How long things are kept", "Upload fields",
               "Playlists", "Caption tracks", "Translations", "Views", "YouTube quota", "Other programs", "Buddy hub", "Chat")

# These start with the value in .env (core/config.py), so a server that was set up there keeps
# what it has; a value saved on the page wins over it.
FROM_ENV = (
    "highlights_criteria", "shorts_criteria", "shorts_categories", "highlights_target_s", "highlights_max_fraction",
    "highlights_min_s", "highlights_min_score", "highlights_max_funny_share", "shorts_min_s", "shorts_max_s",
    "chapters_enabled", "content_min_words", "silence_cut_enabled", "silence_min_s", "transitions_enabled",
    "transition_target_s", "title_card_s", "intro_outro_enabled", "highlights_file_enabled", "local_timezone",
    "job_retention_hours", "autopilot_privacy", "autopilot_check_minutes", "autopilot_transcript_wait_hours",
    "autopilot_max_retries",
)

_GROUPS: tuple[tuple[str, tuple[Setting, ...]], ...] = (
    ("When videos go public", (
        _s("scheduled", 2, "Spread videos out (schedule them)",
           "Off: every video goes public as soon as it is uploaded.",
           quieter="on", aliases=("schedule", "spread out", "release plan")),
        _s("review_hours", 2, "Hours to wait before going public",
           "0-72. A video is uploaded at once but goes public only after this time, so you can look at it first. 0 = as soon as "
           "a slot is free.",
           low=0, high=72, unit="hours", owner_choice=True, quieter="higher",
           aliases=("review time", "waiting time", "review period")),
        _s("min_gap_hours", 1, "Hours between two videos",
           "The least time between two videos going public.",
           low=0, high=24, unit="hours", outside=True, aliases=("gap", "spacing", "time between videos")),
        _s("max_per_day", 2, "Videos per day",
           "The most videos that go public on one day (team time).",
           low=1, high=24, unit="videos", outside=True, quieter="lower", aliases=("videos a day", "daily limit")),
        _s("shorts_per_day", 2, "Shorts per day",
           "Of those, the most that are Shorts on one day (team time).",
           low=0, high=24, unit="Shorts", outside=True, quieter="lower", aliases=("shorts a day", "reels per day")),
        _s("full_per_day", 2, "Full meetings per day",
           "Of those, the most that are full meetings.",
           low=0, high=24, unit="videos", outside=True, quieter="lower", aliases=("full meetings a day",)),
        _s("topic_per_day", 2, "Topic videos per day",
           "Of those, the most that are topic videos.",
           low=0, high=24, unit="videos", outside=True, quieter="lower", aliases=("topic videos a day",)),
        _s("window_start_hour", 1, "Release hours from",
           "Earliest hour (0-23) a video goes public, in the team's time zone.",
           low=0, high=23, unit="o'clock", outside=True, aliases=("posting hours", "release hours", "earliest hour")),
        _s("window_end_hour", 1, "Release hours to",
           "Latest hour (1-24), in the team's time zone.",
           low=1, high=24, unit="o'clock", outside=True, aliases=("posting hours", "release hours", "latest hour")),
        _s("shorts_after_full_hours", 1, "Hours between a full video and its Shorts",
           "So the link in each Short points at a video that is already public.",
           low=0, high=168, unit="hours", advanced=True, outside=True, aliases=("shorts delay",)),
        _s("max_days_ahead", 1, "Days ahead before a video waits for a person",
           "With no free time that soon, it is not uploaded; you press Publish.",
           low=1, high=30, unit="days", advanced=True, aliases=("how far ahead",)),
    )),
    ("What is posted", (
        _s("shorts_per_meeting", 2, "Shorts per meeting",
           "The most to make; every Short must meet the quality bar below. With the reel style a meeting gets one, or two when "
           "the second is about as strong.",
           low=0, high=10, unit="Shorts", outside=True, quieter="lower",
           aliases=("reels per meeting", "how many shorts", "how many reels")),
        _s("shorts_min_own_score", 2, "How strict the bar for a Short is",
           "The score the AI gives a moment by itself, 0 to 10. A meeting without a moment that good gets no Short, and the "
           "reason is shown.",
           suggested=((5, "5: relaxed, a Short from most meetings"), (6, "6: a little relaxed"), (7, "7: strict (recommended)"),
                      (8, "8: very strict, only the strong ones"), (9, "9: only the best, many meetings get none")),
           low=0, high=10, unit="points", owner_choice=True, outside=True, quieter="higher",
           aliases=("reel bar", "quality bar", "how strict", "reel strictness")),
        _s("shorts_min_stands_alone", 2, "How well a Short must make sense without the meeting",
           "The AI's mark, 0 to 10, for whether a stranger can follow the moment; it counts beside the bar above. Lower: more "
           "Shorts, and more that need the meeting to be understood. 0 = not looked at.",
           low=0, high=10, unit="points", owner_choice=True, quieter="higher",
           aliases=("stands alone", "makes sense without the meeting")),
        _s("shorts_min_stands_alone_other", 2, "The same for moments of other kinds",
           "For moments that are not of the kinds Shorts are taken from first, for example funny ones. 0 = not looked at.",
           low=0, high=10, unit="points", owner_choice=True, quieter="higher", aliases=("stands alone, other kinds",)),
        _s("second_reel_min_own_score", 2, "Score a second reel needs",
           "A meeting gets a second reel only for a moment that scored at least this.",
           suggested=((7, "7: more second reels"), (8, "8 (recommended)"), (9, "9: hardly ever a second reel")), low=0,
           high=10, unit="points", owner_choice=True, outside=True, quieter="higher", aliases=("second reel bar",)),
        _s("second_reel_max_gap", 2, "How far the second reel may be behind the first (points)",
           "0-10. With 1, a first reel of 9 allows a second one of 8 or better.",
           low=0, high=10, unit="points", advanced=True, owner_choice=True, quieter="lower",
           aliases=("second reel distance",)),
        _s("second_reel_min_stands_alone", 2, "How well a second reel must make sense without the meeting",
           "The AI's mark, 0 to 10, as for the first one. 0 = not looked at.",
           low=0, high=10, unit="points", advanced=True, quieter="higher", aliases=("second reel stands alone",)),
        _s("reel_no_plan", 2, "When the AI says a meeting has no reel in it",
           "The AI turns a moment down when a stranger could not follow it, or when it is only news about who did what. The "
           "next best moments are tried first.",
           choices=(("skip", "No reel this time, and say why (recommended)"),
                    ("plain", "Make a plain reel of the best moment, without drawings")),
           owner_choice=True, order=("skip", "plain"), aliases=("no reel", "plain reel")),
        _s("reel_max_tries", 1, "Moments tried for one reel",
           "1-6. When the AI turns a moment down the next best one is tried, up to this many. Each try is one short AI call.",
           low=1, high=6, unit="moments", advanced=True, aliases=("tries", "attempts for a reel")),
        _s("reel_low_camera", 2, "When a reel hardly shows its speaker",
           "The camera is off, too small, or no box carries the speaker's name for sure. Warn: it is posted and marked. Hold: "
           "it waits until you have looked at it.",
           choices=(("warn", "Post it, with a note (recommended)"), ("hold", "Hold it for me")), owner_choice=True,
           order=("hold", "warn"), aliases=("camera off", "speaker not visible")),
        _s("reel_min_on_camera_pct", 1, "Hardly shows its speaker means less than (%)",
           "0-100. The share of the reel in which the speaker can be seen. Reels that show the shared screen are not counted. 0 "
           "= never.",
           low=0, high=100, unit="%", advanced=True, aliases=("on camera share",)),
        _s("reel_min_face_px", 1, "Smallest camera box to show in a reel (pixels)",
           "60-640, measured in the recording. A smaller box would be a blur when it is enlarged: the reel draws the voice "
           "instead.",
           low=60, high=640, unit="pixels", advanced=True, aliases=("smallest camera box",)),
        _s("shorts_min_s", 1, "Shortest Short (seconds)",
           "5-60. A moment that is shorter is widened with the sentences around it.",
           low=5, high=60, unit="seconds", advanced=True, aliases=("shortest reel",)),
        _s("shorts_max_s", 1, "Longest Short (seconds)",
           "15-180, end card included. Only a very good moment may run longer (see Longer Shorts).",
           low=15, high=180, unit="seconds", aliases=("longest reel", "length of a short")),
        _s("hold_nothing_kept", 2, "Hold for a person when the AI kept nothing",
           "The video is then the whole uncut recording. Off: it is posted like any other.",
           owner_choice=True, quieter="on", aliases=("nothing kept", "uncut meeting")),
        _s("hold_over_removed_pct", 2, "Hold for a person when more than this was cut out (%)",
           "0-100, 0 = never hold. The share of what was said; pauses don't count.",
           low=0, high=100, unit="%", owner_choice=True, aliases=("too much cut",)),
        _s("hold_over_minutes", 2, "Hold for a person when the video is longer than (minutes)",
           "0 = never hold.",
           low=0, high=1440, unit="minutes", aliases=("too long", "longest meeting")),
        _s("hold_under_minutes", 2, "Hold for a person when the video is shorter than (minutes)",
           "0 = never hold.",
           low=0, high=1440, unit="minutes", aliases=("too short", "shortest meeting")),
        _s("notes_hold_hours", 1, "Hours to wait for notes before the autopilot edits a meeting",
           "So you can add notes for the AI first. 0 = no wait; Start now skips it.",
           low=0, high=48, unit="hours", aliases=("wait for notes",)),
        _s("content_min_words", 2, "Fewest words that make a meeting",
           "0-5000. A recording in which fewer words were said is an empty room: it is kept on the server but never cut or "
           "posted.",
           low=0, high=5000, unit="words", advanced=True, quieter="higher", aliases=("empty room", "empty recording")),
    )),
    ("What the AI looks for", (
        _s("highlights_criteria", 1, "What is worth showing",
           "In your own words: which moments of a meeting belong in the highlights and get a high score. The AI reads this for "
           "every meeting.",
           longest=2000, lines=True, needed=True, own_words=True,
           aliases=("interesting moments", "highlights criteria", "what is interesting")),
        _s("shorts_criteria", 1, "What makes a good Short",
           "In your own words: which moments work for somebody who was not in the meeting.",
           longest=2000, lines=True, needed=True, own_words=True, aliases=("reel criteria", "shorts criteria")),
        _s("shorts_categories", 1, "Kinds of moments Shorts are taken from first",
           "Moments of other kinds need a higher score to become a Short.",
           choices=(("concept", "A concept explained"), ("new_architecture", "A new architecture"),
                    ("new_feature", "A new feature"), ("insight", "An insight"), ("decision", "A decision"),
                    ("funny", "Something funny")),
           advanced=True, aliases=("categories", "kinds of moments")),
    )),
    ("Topic cuts", (
        _s("topic_cuts", 2, "Make topic cuts",
           "A 5-20 minute single-topic video from the meeting's best chapter, posted on the release plan.",
           outside=True, quieter="off", aliases=("topic videos",)),
        _s("topic_cuts_per_meeting", 2, "Topic cuts per meeting",
           "0-3; 0 = none. Each adds a few minutes of rendering.",
           low=0, high=3, unit="videos", outside=True, quieter="lower", aliases=("how many topic videos",)),
        _s("topic_min_minutes", 1, "Shortest cut (minutes)",
           "2-30, less than the longest.",
           low=2, high=30, unit="minutes", outside=True, aliases=("shortest topic video",)),
        _s("topic_max_minutes", 1, "Longest cut (minutes)",
           "5-40; also caps the render time.",
           low=5, high=40, unit="minutes", outside=True, aliases=("longest topic video",)),
        _s("topic_min_score", 2, "Lowest best-moment score",
           "0-10. Only make a cut when its best moment scored at least this (the AI's score).",
           low=0, high=10, unit="points", outside=True, quieter="higher", aliases=("topic bar",)),
        _s("topic_min_stands_alone", 2, "How well the best moment of a topic cut must make sense without the meeting",
           "The AI's mark, 0 to 10, for whether a stranger can follow it. Lower: more topic cuts. 0 = not looked at.",
           low=0, high=10, unit="points", advanced=True, quieter="higher", aliases=("topic stands alone",)),
        _s("topic_outsider_min_score", 2, "Score a topic cut needs when its best moment is only for the team",
           "0-10. The AI says of each moment whether it is one for people outside the team. When it is not, the moment needs "
           "at least this score.",
           low=0, high=10, unit="points", advanced=True, quieter="higher", aliases=("topic only for the team",)),
        _s("topic_cold_open", 1, "Open on the best moment",
           "The cut opens on its best 15-40 seconds, then a title card, then the topic from its start.",
           outside=True, aliases=("cold open",)),
        _s("topic_front_door", 1, "Topic cut goes first",
           "The topic cut goes public first and tells subscribers; the full meeting follows a few hours later without a "
           "notification.",
           outside=True, aliases=("topic first",)),
        _s("shorts_link_target", 1, "Where Shorts link to",
           "A Short whose clip is inside a topic cut links to the cut; otherwise to the full meeting at that time.",
           choices=(("topic", "The topic cut when there is one"), ("full", "Always the full meeting")), outside=True,
           aliases=("link in shorts",)),
    )),
    ("Highlights at the start", (
        _s("highlights_target_s", 1, "Length of the highlights (seconds)",
           "0-900. The best moments at the start of the full video, together about this long.",
           low=0, high=900, unit="seconds", aliases=("length of the opening", "highlights reel")),
        _s("highlights_max_fraction", 1, "Most of the meeting they may take",
           "0.05-1. With 0.3 a 10-minute meeting gets at most 3 minutes of highlights.",
           low=0.05, high=1, unit="of 1", advanced=True, aliases=("share of highlights",)),
        _s("highlights_min_s", 1, "Fewest highlights (seconds)",
           "0-900. With less good material than this the full video starts without highlights.",
           low=0, high=900, unit="seconds", advanced=True, aliases=("least highlights",)),
        _s("highlights_min_score", 1, "Lowest place a moment may have",
           "0-10, by rank in its own meeting: 5 leaves out about the weaker half. It counts for the highlights and the Shorts.",
           low=0, high=10, unit="points", advanced=True, aliases=("highlights bar",)),
        _s("highlights_max_funny_share", 1, "Most of the highlights that may be funny",
           "0-1. 0.34 = a third; the rest is for learning.",
           low=0, high=1, unit="of 1", advanced=True, aliases=("funny moments", "humour")),
        _s("highlights_file_enabled", 1, "Also make the highlights as a file of their own",
           "For downloading. When the full video does not start with them, this makes the job a few minutes longer.",
           advanced=True, aliases=("highlights file",)),
    )),
    ("Shorts look", (
        _s("shorts_style", 1, "Shorts style",
           "Reel (the speaker on white, with drawings that build up as they talk; the new look if a reel can't be made), new "
           "(hook card, cropped slides, bigger captions, HD, levelled sound), classic (today's), or alternate (new and classic "
           "in turn, logged, so the two can be compared).",
           choices=(("reel", "Reel: speaker on white with drawings (recommended)"), ("alternate", "Alternate new and classic"),
                    ("new", "New"), ("classic", "Classic")),
           outside=True, test_values=("reel", "new"), aliases=("reel style", "look of the shorts", "reel look")),
        _s("shorts_hook_seconds", 1, "Hook card seconds",
           "How long the on-screen hook shows, large, from the first frame; 0 = none. In the reel style it stays until the "
           "first drawing changes, whatever the number, and 0 leaves it out.",
           low=0, high=5, unit="seconds", outside=True, test_values=(0, 2.5), aliases=("hook card", "opening card")),
        _s("shorts_top_text", 1, "Text at the top after the hook",
           "A small title at the top for the rest of the Short, or nothing (new style).",
           choices=(("title", "Small title"), ("none", "Nothing")), advanced=True, outside=True,
           aliases=("title on the short",)),
        _s("shorts_end_line", 1, "End line",
           "Shown over the last 2.5 s instead of an end card; adds no length. Up to 40 characters, no < or >; empty = none (new "
           "style).",
           plain=True, own_words=True, longest=40, aliases=("last line", "closing line")),
        _s("shorts_caption_px", 1, "Caption size (pixels)",
           "Caption size on the 1080-wide Short, 56-110 (new style).",
           low=56, high=110, unit="pixels", advanced=True, outside=True, aliases=("caption size", "subtitle size")),
        _s("shorts_caption_max_chars", 1, "Longest caption chunk (characters)",
           "16-40; captions never wrap to more than 2 lines (new style).",
           low=16, high=40, unit="characters", advanced=True, outside=True, aliases=("caption length",)),
        _s("shorts_layout", 1, "Picture layout",
           "Auto crops to the slide or speaker, chosen per clip from the picture; fit keeps the whole meeting frame, as today "
           "(new style).",
           choices=(("auto", "Auto crop"), ("fit", "Whole frame")), advanced=True, outside=True,
           aliases=("crop", "picture layout")),
        _s("shorts_screen_zoom", 1, "Screen shares",
           "The whole slide 1080 wide, or a closer 960-wide crop (bigger text, cuts slide edges) (new style).",
           choices=(("whole_slide", "Whole slide"), ("zoom", "Zoom in")), advanced=True, outside=True,
           aliases=("slides", "screen share zoom")),
        _s("shorts_speaker_layout", 1, "Speaker view",
           "Fill the whole vertical frame, or a 4:5 panel over a blurred copy (new style).",
           choices=(("full", "Fill the frame"), ("panel", "Panel")), advanced=True, outside=True, aliases=("speaker view",)),
        _s("shorts_hd", 1, "High-quality Shorts",
           "About 1.5x the render time, still about a minute per Short (new style).",
           advanced=True, aliases=("short quality", "HD shorts")),
        _s("shorts_trim_pauses", 1, "Shorten pauses",
           "Shorten pauses inside a Short (new style).",
           outside=True, aliases=("cut pauses", "shorten pauses")),
        _s("shorts_max_pause_s", 1, "Longest pause (seconds)",
           "A pause longer than this (0.3-2) is shortened to 0.2 s, and to this length at the start and the end of the Short.",
           low=0.3, high=2.0, unit="seconds", advanced=True, outside=True, aliases=("longest pause",)),
        _s("shorts_long", 1, "Longer Shorts",
           "Let a very good moment that needs more than the longest Short run on as a long Short. Everything else stays "
           "within the normal length.",
           outside=True, aliases=("long shorts",)),
        _s("shorts_long_min_score", 1, "Score and mark a long Short needs",
           "0-10. The moment needs this score, and the same mark for making sense without the meeting.",
           low=0, high=10, unit="points", advanced=True, aliases=("long short bar",)),
        _s("shorts_long_max_seconds", 1, "Longest long Short (seconds)",
           "End card included (61-180).",
           low=61, high=180, unit="seconds", advanced=True, outside=True, aliases=("longest short",)),
        _s("shorts_end_card", 1, "End card",
           "Close each Short (new style) with a card pointing to the full meeting video. Counts against the Shorts maximum "
           "length.",
           outside=True, aliases=("closing card",)),
        _s("shorts_end_card_seconds", 1, "End card seconds",
           "How long the end card shows (0-6).",
           low=0, high=6, unit="seconds", advanced=True, outside=True, aliases=("closing card time",)),
        _s("end_card_headline", 1, "Headline on the end card",
           "Up to 40 characters, no < or >.",
           longest=40, needed=True, plain=True, own_words=True, aliases=("end card words", "closing card headline")),
        _s("end_card_line", 1, "Line under the arrow on the end card",
           "Up to 50 characters, no < or >; empty = none. Promise no link here unless you set the related video by hand in "
           "YouTube Studio: a program can't do that.",
           longest=50, plain=True, own_words=True, aliases=("end card words", "closing card line")),
        _s("reel_opening", 1, "What Shorts and topic videos open on",
           "The AI offers two lines to start each moment on. Auto: the one it scored best. Claim: the best one that states "
           "something. Question: the question that is answered, when there is one. Without a fitting line it is as with auto.",
           choices=(("auto", "Auto: the best line (recommended)"), ("claim", "A claim"),
                    ("question", "The question that is answered")),
           outside=True, test_values=("claim", "question"), aliases=("first line", "opening of a reel", "start with a question")),
    )),
    ("Reel look", (
        _s("reel_safe_area", 1, "Part of the picture that is used",
           "Every app puts its buttons, the name and the text over the picture. All five apps: words and drawings stay where "
           "none of them does. YouTube only: more room for the drawings, but Instagram, Facebook and TikTok cover the lowest "
           "part of them.",
           choices=(("strict", "Safe in all five apps (recommended)"), ("youtube", "Safe on YouTube only")),
           owner_choice=True, outside=True, aliases=("safe area", "safe zone", "under the buttons")),
        _s("reel_colours", 1, "Colours",
           "The colours of the drawings, the hook and the last line. The background stays white.",
           choices=(("flolabs", "FloLabs: navy and orange (recommended)"), ("blue", "Blue"), ("green", "Green"),
                    ("plum", "Plum")),
           outside=True, aliases=("colors", "theme", "reel colours")),
        _s("reel_caption_style", 1, "Captions in a reel",
           "Phrases: a few words at a time. Phrases with the spoken word in colour: the same, and the word that is said now "
           "stands out. Few words: one to three words, larger. Where it is not sure when a word is said, it is always a phrase.",
           choices=(("phrase", "Phrases (recommended)"), ("phrase_active_word", "Phrases, the spoken word in colour"),
                    ("few_words", "One to three large words")),
           outside=True, test_values=("phrase", "phrase_active_word"), aliases=("caption style", "karaoke captions", "subtitles")),
        _s("reel_caption_px", 1, "Caption size in a reel (pixels)",
           "40-76, on the 1080-wide picture. A long caption gets smaller by itself, so that it never needs a third row.",
           low=40, high=76, unit="pixels", advanced=True, outside=True, aliases=("reel caption size", "subtitle size")),
        _s("reel_caption_chars", 1, "Longest caption in a reel (characters)",
           "16-44. Two short ones may join and be half as long again, so that none is gone in less than 0.7 seconds.",
           low=16, high=44, unit="characters", advanced=True, outside=True, aliases=("reel caption length",)),
        _s("reel_speaker_height_px", 1, "Height of the speaker (pixels)",
           "400-640, of the 1920 the picture is high. A higher one leaves less room for the drawings.",
           low=400, high=640, unit="pixels", advanced=True, outside=True, aliases=("size of the speaker", "speaker area")),
        _s("reel_max_boards", 1, "Most drawings in a reel",
           "1-8. A drawing stays until the next one starts.",
           low=1, high=8, unit="drawings", advanced=True, outside=True, aliases=("boards", "number of drawings")),
        _s("reel_takeaway_seconds", 1, "How long the last line shows (seconds)",
           "0-5. A few words that sum it up, over the drawings, at the very end. 0 = none.",
           low=0, high=5, unit="seconds", advanced=True, outside=True, aliases=("takeaway", "last words")),
        _s("reel_max_cuts_per_10s", 1, "Most cuts in ten seconds",
           "1-10. When a reel has more, the shortest pieces that were cut out go back in.",
           low=1, high=10, unit="cuts", advanced=True, outside=True, aliases=("jump cuts", "number of cuts")),
        _s("reel_cut_zoom_pct", 1, "Size of the speaker after a cut (%)",
           "100-120. At each cut the picture changes between 100% and this, so that the jump is not seen; the head stays in "
           "place. A small camera that is much enlarged already stays as it is. 100 = never.",
           low=100, high=120, unit="%", advanced=True, outside=True, aliases=("zoom at cuts", "hide cuts")),
    )),
    ("Full video look", (
        _s("intro_outro_enabled", 1, "Intro and outro clips",
           "Your own clips at the start and the end of the full video.",
           aliases=("intro", "outro")),
        _s("full_opening", 1, "What a full video starts with",
           "Highlights: the best moments, up to the length set above. Best moment: only the best one, then the title card, then "
           "the meeting. Nothing: straight into the meeting. When the meeting has no moment that is good enough it starts with "
           "the meeting.",
           choices=(("highlights", "The highlights (recommended)"), ("best_moment", "Only the best moment"),
                    ("none", "Nothing, straight into the meeting")),
           owner_choice=True, outside=True, test_values=("highlights", "best_moment"),
           aliases=("opening of the full video", "start of the video")),
        _s("full_opening_seconds", 1, "Longest best moment at the start (seconds)",
           "15-30. Counts when a full video starts with only its best moment.",
           low=15, high=30, unit="seconds", advanced=True, outside=True, aliases=("length of the best moment",)),
        _s("full_intro", 1, "Where the intro clip plays",
           "First: before everything. After the opening: the video starts with the highlights or the best moment, then comes "
           "the intro. Off: no intro; the outro stays.",
           choices=(("first", "First (recommended)"), ("after_opening", "After the opening"), ("off", "Off")),
           outside=True, test_values=("first", "after_opening"), aliases=("intro position", "logo clip")),
        _s("full_hd", 1, "High-quality full videos",
           "About 2x the render time (a 2-hour meeting can take over an hour longer).",
           advanced=True, aliases=("full video quality", "HD")),
        _s("full_hook_overlay", 1, "Topic over the start of the highlights reel",
           "Show the topic large over the first 3 s of the highlights reel at the start of the full video.",
           outside=True, aliases=("topic text at the start",)),
        _s("chapters_enabled", 1, "Chapters",
           "The AI divides the full video into chapters with a title. One AI call per meeting.",
           aliases=("chapter list",)),
        _s("title_card_s", 1, "Title card after the highlights (seconds)",
           "0-10, 0 = none. It also follows the best moment; a video without an opening has none.",
           low=0, high=10, unit="seconds", advanced=True, aliases=("title card",)),
        _s("transitions_enabled", 1, "Soft dissolves at the cuts",
           "Off: hard cuts.",
           aliases=("dissolve", "transitions")),
        _s("transition_target_s", 1, "Length of a dissolve (seconds)",
           "0.1-1.5.",
           low=0.1, high=1.5, unit="seconds", advanced=True, aliases=("transition length",)),
    )),
    ("Sound", (
        _s("shorts_loudness", 1, "Level the sound of Shorts",
           "Level each Short's sound to the loudness target (new style).",
           advanced=True, outside=True, aliases=("volume of shorts",)),
        _s("full_loudness", 1, "Level the sound of full videos",
           "Level the meeting sound to the loudness target (intro and outro keep their own level).",
           advanced=True, outside=True, aliases=("volume of full videos",)),
        _s("loudness_target_lufs", 1, "Loudness target (LUFS)",
           "-23 to -10. YouTube plays videos at about -14 and turns louder ones down.",
           low=-23, high=-10, unit="LUFS", advanced=True, outside=True, aliases=("volume", "loudness")),
        _s("audio_denoise", 1, "Reduce background noise",
           "Light noise reduction on new-style Shorts (Zoom already reduces noise; try it on a few first).",
           advanced=True, outside=True, aliases=("noise", "noise reduction")),
    )),
    ("Words", (
        _s("title_style", 1, "Title style",
           "How each video is named.",
           choices=(("topic_first", "Topic first, then the team (recommended)"), ("meeting_date", "Meeting name and date")),
           outside=True, test_values=("topic_first", "meeting_date"), aliases=("titles", "video names")),
        _s("hashtags", 1, "Add hashtags",
           "Hashtags at the end of each description.",
           outside=True, aliases=("tags",)),
        _s("ai_descriptions", 2, "Let the AI write long descriptions",
           "One AI call per video: what it covers, bullet points and takeaways, from what was said. Uploading the same video "
           "again costs nothing more. Off = a short summary without the AI.",
           quieter="off", aliases=("long descriptions", "description text")),
        _s("ai_desc_length", 1, "Length of the AI's descriptions",
           "Long: about 3,000 characters for a full video, with up to 12 points. Medium: about two thirds of that. Short: about "
           "a third. Videos that are up keep theirs.",
           choices=(("long", "Long (recommended for being found)"), ("medium", "Medium"), ("short", "Short")),
           aliases=("description length", "shorter descriptions")),
        _s("ai_desc_covers", 1, "Heading over the points the AI writes",
           "Up to 60 characters. Empty = no list of points.",
           longest=60, plain=True, own_words=True, advanced=True, aliases=("what we cover",)),
        _s("ai_desc_takeaways", 1, "Heading over the takeaways the AI writes",
           "Up to 60 characters. Empty = no takeaways.",
           longest=60, plain=True, own_words=True, advanced=True, aliases=("key takeaways",)),
        _s("ai_desc_avoid", 1, "Words the AI must not use in a description",
           "Separated by commas. The AI is told to leave them out.",
           longest=600, own_words=True, advanced=True, lines=True, aliases=("buzzwords", "forbidden words", "words to avoid")),
        _s("hashtags_max", 1, "Most hashtags per video",
           "0-15; 0 = none. The tools named in the video come first, then the team's own hashtags (Teams page), then those of "
           "its field; the company's hashtag is always last. "
           "YouTube shows the first 3 above the title, and ignores all of them when a video has more than 60.",
           low=0, high=15, unit="hashtags", outside=True, aliases=("number of hashtags", "how many hashtags")),
        _s("field_hashtags", 1, "Hashtags by field",
           "One line for each field: words of a team's name, a colon, then the hashtags. The first line that fits a team counts. "
           "The line that starts with * is for a team that no other line fits and that has no hashtags on the Teams page. "
           "The same words become search tags.",
           longest=3000, own_words=True, advanced=True, lines=True, aliases=("field hashtags", "hashtags for a team")),
        _s("brand_name", 1, "Company name on the videos",
           "Stands before the team in every title, on designed thumbnails and end cards, and as the last search tag. Up to 30 "
           "characters. Empty = no company name.",
           longest=30, plain=True, own_words=True, aliases=("company name", "brand name")),
        _s("brand_hashtag", 1, "The company's hashtag",
           "Always the last hashtag under a video. Letters and digits after the #. Empty = none.",
           longest=30, own_words=True, aliases=("company hashtag", "brand hashtag")),
        _s("links_text", 2, "Links added to every full video's description",
           "Your website or socials. No < or > signs.",
           plain=True, own_words=True, longest=1000, lines=True, aliases=("links", "website", "socials")),
        _s("brand_line", 1, "Sentence about the company in every description",
           "Up to 200 characters, no < or >; empty = none. It stands in the descriptions of full and topic videos.",
           longest=200, plain=True, own_words=True, aliases=("company line", "about us")),
        _s("desc_meeting", 1, "Description: which meeting it is",
           "Under a full video without a description by the AI. {team} and {day} are filled in. Empty = left out.",
           longest=200, plain=True, own_words=True, advanced=True, aliases=("meeting line",), fills=("team", "day")),
        _s("desc_also", 1, "Description: other topics of the meeting",
           "Before the names of up to three chapters, under a full video without a description by the AI. Empty = left out.",
           longest=100, plain=True, own_words=True, advanced=True, aliases=("other topics line",), fills=()),
        _s("desc_from_meeting", 1, "Description: where a topic video comes from",
           "{team} and {day} are filled in. Empty = left out.",
           longest=200, plain=True, own_words=True, advanced=True, aliases=("topic video line",), fills=("team", "day")),
        _s("desc_full_meeting", 1, "Description: before the link to the full video",
           "Under a topic video. Empty = the link is left out too.",
           longest=100, plain=True, own_words=True, advanced=True, aliases=("full meeting link words",), fills=()),
        _s("desc_from_full", 1, "Description: where a Short comes from",
           "{topic} is the name of the meeting and its day. Empty = left out.",
           longest=200, plain=True, own_words=True, advanced=True, aliases=("short comes from line",), fills=("topic",)),
        _s("desc_clip_starts", 1, "Description: where a Short starts in the full video",
           "{time} is filled in. Empty = left out.",
           longest=200, plain=True, own_words=True, advanced=True, aliases=("clip starts line",), fills=("time",)),
        _s("desc_whole_topic", 1, "Description: before the link to the topic video",
           "Under a Short that is part of a topic video. Empty = only the link.",
           longest=200, plain=True, own_words=True, advanced=True, aliases=("topic video link words",), fills=()),
        _s("desc_shorts_heading", 1, "Description: heading over the list of Shorts",
           "Under a full video, before the links to its Shorts.",
           longest=100, plain=True, own_words=True, advanced=True, needed=True, aliases=("shorts list heading",), fills=()),
    )),
    ("Thumbnails", (
        _s("thumbnail_mode", 1, "Custom thumbnails for full videos",
           "Off: YouTube picks. Test: half get ours, half YouTube's (fair split per team, recorded per video). Custom: all get "
           "ours.",
           choices=(("custom", "Custom for all (recommended)"), ("test", "Test: half and half"), ("off", "Off")),
           outside=True, test_values=("custom", "off"), aliases=("thumbnails", "custom thumbnails")),
        _s("thumbnail_shorts", 1, "Thumbnails on Shorts too",
           "Our own picture on Shorts as well. YouTube has allowed this only for a short time, and it has not been tried on our "
           "channel yet.",
           outside=True, aliases=("thumbnails on shorts",)),
        _s("thumbnail_faces", 1, "Allow faces",
           "Allow a camera or gallery frame (people's faces) when the moment has no shared screen; off = a text card in the "
           "team's colour.",
           aliases=("faces on thumbnails",)),
        _s("thumbnail_label", 1, "Add a short label",
           "A 2-5 word label (from the checked title or hook) and the team chip on the thumbnail.",
           outside=True, aliases=("words on thumbnails",)),
        _s("thumbnail_design", 1, "Thumbnail design",
           "Smart: a real frame when the recording has a good one (slides, demos, hardware), otherwise a designed card with an "
           "illustration. Frame only: real frames only, no good frame = YouTube's own picture. Card only: always a designed "
           "card.",
           choices=(("smart", "Smart: frame or designed card (recommended)"), ("frame_only", "Real frames only"),
                    ("card_only", "Designed cards only")),
           outside=True, aliases=("thumbnail look",)),
        _s("thumbnail_ai", 2, "Let the AI design cards for videos without a good frame",
           "One short AI call per card (about a cent); the words must come from the video and are checked like a title. Off = a "
           "card from the topic title.",
           quieter="off", aliases=("designed cards", "AI thumbnails")),
    )),
    ("Private things said aloud", (
        _s("privacy_mode", 2, "Lines a company would not say in public",
           "Looked for in every meeting, by the AI and by rules. Cut: they are taken out of the videos, captions, titles and "
           "descriptions. Only tell me: they stay in and are listed on the job's page. Off: nobody looks.",
           choices=(("cut", "Cut them out (recommended)"), ("warn", "Leave them in, only tell me"), ("off", "Don't look for them")),
           owner_choice=True, order=("cut", "warn", "off"), aliases=("private lines", "privacy pass", "confidential")),
        _s("privacy_unsure", 2, "When a line may be private, but it is not sure",
           "Hold: the meeting waits until you have answered, and the line stays out of the highlights and Shorts. Cut: it is "
           "taken out like the others. Let through: it stays in and is listed.",
           choices=(("hold", "Hold the meeting for me (recommended)"), ("cut", "Cut it out"), ("keep", "Let it through")),
           owner_choice=True, order=("cut", "hold", "keep"), aliases=("unsure lines", "maybe private")),
        _s("privacy_clients", 2, "Private: clients",
           "A client in trouble, or what a named client said, wants or pays.",
           owner_choice=True, quieter="on", aliases=("client names", "clients")),
        _s("privacy_money", 2, "Private: money",
           "Every amount of money, and budgets, debts and invoices. Public prices are cut as well, because a rule can't tell "
           "them apart.",
           owner_choice=True, quieter="on", aliases=("prices", "budgets", "money")),
        _s("privacy_pay", 2, "Private: pay",
           "What a person earns or asks for.",
           owner_choice=True, quieter="on", aliases=("salary", "pay")),
        _s("privacy_health", 2, "Private: health and private life",
           "Somebody's health or family matters.",
           owner_choice=True, quieter="on", aliases=("health", "family")),
        _s("privacy_people", 2, "Private: complaints about a person",
           "Also how well somebody works.",
           owner_choice=True, quieter="on", aliases=("complaints about people",)),
        _s("privacy_logins", 2, "Private: passwords and keys",
           "A password, key, code or login read out loud.",
           owner_choice=True, quieter="on", aliases=("passwords", "keys")),
        _s("privacy_contacts", 2, "Private: addresses and phone numbers",
           "Email and home addresses, phone numbers.",
           owner_choice=True, quieter="on", aliases=("addresses", "phone numbers")),
        _s("privacy_asked", 2, "Private: what somebody asks not to share",
           "\"Don't share this\", \"off the record\". The lines around it are shown to you, as they may be what was meant.",
           owner_choice=True, quieter="on", aliases=("off the record",)),
        _s("private_words", 3, "Your own private words",
           "Names of clients and projects, separated by commas or lines. A sentence with one of them is private, and none of "
           "them stands in a title or description. Kept on the server only.",
           own_words=True, longest=5000, lines=True, hidden=True,
           aliases=("private names", "client list", "own private words")),
        _s("privacy_margin_s", 2, "Seconds cut away around a private line",
           "0-2. The times of words are estimates; a little more on both sides makes sure no half word is left.",
           low=0, high=2, unit="seconds", advanced=True, quieter="higher", aliases=("margin around private lines",)),
    )),
    ("Private meetings", (
        _s("pull_back_days", 2, "Take down videos posted in the last (days)",
           "0-3650, 0 = no limit. A video of a meeting that is now on the never-post list, or of a team set to Never, is made "
           "private when it went up within this many days. An older one is listed at the top of the Autopilot panel for you to "
           "make private.",
           low=0, high=3650, unit="days", owner_choice=True, aliases=("take down", "make private again")),
    )),
    ("Teams", (
        _s("series_mode", 2, "Teams that post",
           "Allow list: a meeting from a team that isn't in the Teams list waits for you. Allow all: every team posts unless it "
           "is on the never-post list.",
           choices=(("allow_list", "Only teams on the list (recommended)"), ("allow_all", "Every team")), owner_choice=True,
           order=("allow_list", "allow_all"), own_words=True, aliases=("new teams", "all teams", "allow list")),
        _s("series_archive_privacy", 2, "Archive teams",
           "The full meeting uploaded unlisted (no Shorts, no topic cut, no playlists), or nothing processed at all.",
           choices=(("unlisted", "Upload unlisted"), ("skip", "Skip")), order=("skip", "unlisted"),
           aliases=("archive teams", "unlisted")),
    )),
    ("Checks", (
        _s("checks_on", 2, "Check every finished video",
           "It is looked at and listened to by the program before it can go out: black or still picture, missing sound, "
           "loudness, captions, cuts through a word, the kind of file.",
           owner_choice=True, quieter="on", aliases=("quality checks", "checks after rendering")),
        _s("check_failed_short", 2, "When a Short is faulty",
           "Black picture, empty first frame, missing sound, or (where pauses are shortened) a pause between two words over the "
           "limit below. It is always made once more in the new look first; this is what happens when that is faulty too.",
           choices=(("drop", "Throw it away and say so (recommended)"),
                    ("next", "Throw it away and try the next best moment (reels only)"), ("hold", "Keep it back for me"),
                    ("warn", "Post it, with a note")),
           owner_choice=True, order=("drop", "hold", "next", "warn"), aliases=("faulty short", "broken reel")),
        _s("check_failed_long", 2, "When a full or topic video is faulty",
           "Black picture or missing sound that the recording itself does not have, or a wrong kind of file. Anything smaller "
           "is only a note and never stops a video.",
           choices=(("hold", "Hold it for me (recommended)"), ("warn", "Post it, with a note")), owner_choice=True,
           order=("hold", "warn"), aliases=("faulty video", "broken video")),
        _s("check_black_s", 1, "Longest black picture (seconds)",
           "0.1-30. In a Short or topic video.",
           low=0.1, high=30, unit="seconds", advanced=True, aliases=("black picture",)),
        _s("check_full_black_s", 1, "Longest black picture in a full video (seconds)",
           "1-600. Only about every tenth second of it is looked at.",
           low=1, high=600, unit="seconds", advanced=True, aliases=("black picture in full videos",)),
        _s("check_frozen_s", 1, "Longest picture that does not move (seconds)",
           "1-60. Only a note; a slide that is being talked about in a long video does not count.",
           low=1, high=60, unit="seconds", advanced=True, aliases=("still picture", "frozen picture")),
        _s("check_gap_s", 1, "Longest time without a voice (seconds)",
           "0.5-30. A longer pause between two words of a Short is a fault when \"Shorten pauses\" is on; at its start or end, "
           "and in a long video, it is only a note.",
           low=0.5, high=30, unit="seconds", advanced=True, aliases=("silence", "missing sound")),
        _s("check_loudness_lu", 1, "How far a Short may be off the chosen loudness (LU)",
           "0.5-10.",
           low=0.5, high=10, unit="LU", advanced=True, aliases=("loudness limit",)),
        _s("check_loudness_long_lu", 1, "How far a full or topic video may be off (LU)",
           "0.5-20. They are levelled together, so a quiet topic may differ.",
           low=0.5, high=20, unit="LU", advanced=True, aliases=("loudness limit of full videos",)),
        _s("check_peak_db", 1, "Loudest peak allowed (dB)",
           "-6 to 3.",
           low=-6, high=3, unit="dB", advanced=True, aliases=("peak",)),
        _s("check_caption_min_s", 1, "Shortest time a caption shows (seconds)",
           "0.1-2. Shorter ones are first joined or held longer.",
           low=0.1, high=2, unit="seconds", advanced=True, aliases=("short captions",)),
        _s("check_caption_cps", 1, "Most characters a second in a caption",
           "10-60.",
           low=10, high=60, unit="characters a second", advanced=True, aliases=("fast captions",)),
        _s("check_caption_pct", 1, "Captions that may be quicker than that (%)",
           "0-100. Some people talk fast.",
           low=0, high=100, unit="%", advanced=True, aliases=("captions outside the limits",)),
        _s("check_split_words_pct", 1, "Cuts that may go through a word (%)",
           "0-100. More than this is noted.",
           low=0, high=100, unit="%", advanced=True, aliases=("split words",)),
    )),
    ("Second opinion on reels", (
        _s("critic_mode", 2, "A second AI that judges every reel before it is made",
           "It reads only what a stranger would hear and see. Advise: its verdict is shown beside the reel, nothing else "
           "happens. Decide: a reel it turns down is cut tighter or replaced by the next best moment, and a topic cut with a "
           "bad start is not made. Off: nobody asks it.",
           choices=(("advise", "Advise only (recommended to start with)"), ("decide", "Let it decide"), ("off", "Off")),
           owner_choice=True, aliases=("second opinion", "critic")),
        _s("critic_pass_pct", 2, "Marks a reel needs (%)",
           "0-100. The share of all marks, weighted as below.",
           low=0, high=100, unit="%", advanced=True, quieter="higher", aliases=("pass mark",)),
        _s("critic_min_part", 2, "Lowest mark for the opening, standing alone and the payoff",
           "0-4. Under this in one of the three it does not pass, whatever the total.",
           low=0, high=4, unit="points", advanced=True, quieter="higher", aliases=("lowest mark",)),
        _s("critic_weight_opening", 1, "Weight: the first two seconds",
           "0-100. How much each mark counts; only the proportions matter.",
           low=0, high=100, advanced=True, aliases=("critic weight",)),
        _s("critic_weight_alone", 1, "Weight: makes sense without the meeting",
           "0-100.",
           low=0, high=100, advanced=True, aliases=("critic weight",)),
        _s("critic_weight_payoff", 1, "Weight: gets to its point",
           "0-100.",
           low=0, high=100, advanced=True, aliases=("critic weight",)),
        _s("critic_weight_takeaway", 1, "Weight: something to take away",
           "0-100.",
           low=0, high=100, advanced=True, aliases=("critic weight",)),
        _s("critic_weight_concrete", 1, "Weight: an example, a number, an object",
           "0-100.",
           low=0, high=100, advanced=True, aliases=("critic weight",)),
        _s("critic_max_calls", 2, "Most second opinions per meeting",
           "Reels and topic cuts together. Each costs about a cent or less.",
           low=0, high=1000, unit="calls", advanced=True, quieter="lower", aliases=("critic calls",)),
    )),
    ("Your ratings of the reels", (
        _s("use_ratings", 1, "Show the AI which reels you liked",
           "The last reels you called good and not good go along when it picks the moments of a new meeting. Only from meetings "
           "that may be shared.",
           owner_choice=True, aliases=("learn from my ratings",)),
        _s("ratings_examples", 1, "How many of each",
           "0-10. Good ones and not good ones.",
           low=0, high=10, unit="reels", advanced=True, aliases=("example reels",)),
        _s("ratings_for_critic", 1, "Rated reels before the second opinion may be trusted",
           "5-500. From then on the page offers to let it decide, when it judges much like you.",
           low=5, high=500, unit="reels", advanced=True, aliases=("how many ratings",)),
        _s("ratings_agree_pct", 1, "Much like you means it agreed on (%)",
           "50-100. The share of the reels you rated.",
           low=50, high=100, unit="%", advanced=True, aliases=("agreement",)),
    )),
    ("Where the cuts are made", (
        _s("silence_cut_enabled", 1, "Shorten long pauses in the full video",
           "Stretches in which nobody speaks are cut down to about half a second.",
           aliases=("cut silences", "dead air")),
        _s("silence_min_s", 1, "A pause counts from (seconds)",
           "0.6-10. Shorter pauses stay as they are.",
           low=0.6, high=10, unit="seconds", advanced=True, aliases=("shortest pause that is cut",)),
        _s("cut_search_s", 1, "How far a cut may move to a quiet spot (seconds)",
           "0-1. The times in a transcript are estimates, so each cut looks for the quietest spot this near, and no word is cut "
           "in half. 0 = cut exactly at the transcript's times.",
           low=0, high=1, unit="seconds", advanced=True, aliases=("quiet spot",)),
        _s("cut_lead_in_s", 1, "Quiet kept before and after speech (seconds)",
           "0-0.4. A kept part starts this long before the voice and ends as long after it.",
           low=0, high=0.4, unit="seconds", advanced=True, aliases=("air around speech",)),
        _s("reel_cut_search_s", 1, "The same between two words inside a reel (seconds)",
           "0-0.3. Word times are measured there, so a cut needs to move less. 0 = not at all.",
           low=0, high=0.3, unit="seconds", advanced=True, aliases=("quiet spot in reels",)),
        _s("reel_cut_min_confidence", 1, "How sure a word's time must be to cut beside it",
           "0-1. Where the measurement is less sure, the cut goes to the end of the sentence.",
           low=0, high=1, unit="of 1", advanced=True, aliases=("sure of a word's time",)),
    )),
    ("What the AI may cost", (
        _s("ai_monthly_cap_on", 2, "Limit per month",
           "Off: no limit per month.",
           owner_choice=True, quieter="on", live=True, aliases=("monthly limit", "monthly budget")),
        _s("ai_monthly_cap_usd", 2, "AI limit per month ($)",
           "At the limit no new meeting is started until the next month; one that is being edited is finished. Raising it asks "
           "for a yes.",
           low=0, high=1000000, unit="$", owner_choice=True, quieter="lower", live=True,
           aliases=("monthly budget", "AI budget", "cost limit")),
        _s("ai_daily_cap_on", 2, "Limit per day",
           "Off: no limit per day.",
           owner_choice=True, quieter="on", live=True, aliases=("daily limit", "daily budget")),
        _s("ai_daily_cap_usd", 2, "AI limit per day ($)",
           "At the limit new meetings wait until midnight, the team's time.",
           low=0, high=1000000, unit="$", owner_choice=True, quieter="lower", live=True, aliases=("daily budget",)),
        _s("ai_meeting_cap_on", 2, "Limit per meeting",
           "Off: no limit per meeting.",
           owner_choice=True, quieter="on", live=True, aliases=("limit per meeting",)),
        _s("ai_meeting_cap_usd", 2, "AI limit per meeting ($)",
           "A meeting is always finished. Close to this limit it goes without the extras: first the second opinion, then "
           "designed thumbnail cards and translations, then long descriptions.",
           low=0, high=1000000, unit="$", owner_choice=True, quieter="lower", live=True, aliases=("budget per meeting",)),
        _s("ai_near_cap_pct", 1, "Extras stop from (% of a limit)",
           "0-100. At this share the second opinion stops; the other extras follow one by one until the limit.",
           low=0, high=100, unit="%", advanced=True, live=True, aliases=("extras stop",)),
        _s("ai_model", 2, "AI model that cuts the meetings",
           "It decides what is kept, finds what is private and chooses the moments: more than half of the cost. That is where "
           "a stronger model pays; a cheaper one misses more.",
           choices=_models("As set up on the server"), owner_choice=True,
           aliases=("anthropic_model", "Claude model", "main model")),
        _s("reel_model", 2, "AI model that plans the reels",
           "What to keep of a reel and what to draw. One short call per reel, so a cheaper model saves little here.",
           choices=_models("The same as above"), owner_choice=True, aliases=("reel planner model",)),
        _s("critic_model", 2, "AI model for the second opinion",
           "Another model than the one that chose sees other things. A cheaper one still finds a weak opening, but judges less "
           "surely whether a reel can be understood alone.",
           choices=_models("The same as the one that cuts"), owner_choice=True, aliases=("second opinion model",)),
        _s("texts_model", 2, "AI model for chapters, descriptions, cards and translations",
           "Used for the words a video is uploaded with, about a third of the cost. Code checks every line, so a cheaper one is "
           "worth a try: read the chapters and descriptions of two meetings before you keep it.",
           choices=_models("The same as the one that cuts"), owner_choice=True, aliases=("description model",)),
    )),
    ("Autopilot", (
        _s("autopilot_privacy", 2, "How the autopilot posts",
           "Who can see the videos it puts on YouTube. Public videos follow the release plan. It counts for new uploads only.",
           choices=(("public", "Public: everybody"), ("unlisted", "Unlisted: only with the link"),
                    ("private", "Private: only you")),
           order=("private", "unlisted", "public"), owner_choice=True,
           own_words=True, aliases=("visibility", "public or unlisted", "privacy of new videos")),
        _s("autopilot_check_minutes", 1, "Look for new recordings every (minutes)",
           "5-1440. Zoom also says so by itself when a recording is ready.",
           low=5, high=1440, unit="minutes", advanced=True, aliases=("check zoom", "how often")),
        _s("autopilot_transcript_wait_hours", 1, "Wait for Zoom's transcript (hours)",
           "0-72, counted from the end of the recording. After that the server writes the transcript itself, which takes hours.",
           low=0, high=72, unit="hours", advanced=True, aliases=("transcript wait",)),
        _s("autopilot_max_retries", 1, "Try a failed meeting again (times)",
           "0-10. After that it waits for you.",
           low=0, high=10, unit="times", advanced=True, aliases=("retries", "attempts")),
        _s("autopilot_retry_minutes", 1, "Waits between the tries (minutes)",
           "1 to 10 numbers separated by commas, each 1-10080. The last one is used for every further try.",
           low=1, high=10080, unit="minutes", most=10, advanced=True, aliases=("retry waits",)),
        _s("local_timezone", 2, "Time zone of the team",
           "Written like Asia/Karachi. Release hours, days, limits per day and the date in a video's name follow it.",
           longest=64, own_words=True, live=False, aliases=("clock", "local time", "timezone")),
    )),
    ("How long things are kept", (
        _s("job_retention_hours", 2, "Delete finished jobs after (hours)",
           "0-8760, 0 = never. The videos and the working files of a meeting nobody touched for this long. What is on YouTube "
           "stays there.",
           low=0, high=8760, unit="hours", own_words=True, aliases=("retention", "delete old jobs", "clean up")),
        _s("held_keep_days", 1, "Keep the videos of a meeting that waits for you (days)",
           "0-90. Its videos, and Shorts kept back for you, stay on the server this long whatever \"Delete finished jobs "
           "after\" says. 0 = no longer than any other finished job. Only a full disk removes them sooner, after everything "
           "else.",
           low=0, high=90, unit="days", advanced=True, aliases=("keep held meetings",)),
        _s("reel_keep_days", 1, "Keep every Short for other apps (days)",
           "1-120. Each Short, its captions and its version without the YouTube card stay on the server this long after the "
           "edit, also when the meeting's own files are deleted. After that the Social buddy can't fetch it any more.",
           low=1, high=120, unit="days", aliases=("keep reels", "shelf time")),
        _s("reel_shelf_gb", 1, "Most space for kept Shorts (GB)",
           "1-40. When they need more, the oldest ones another app already fetched go first.",
           low=1, high=40, unit="GB", advanced=True, aliases=("shelf size", "space for reels")),
        _s("backup_warn_hours", 1, "Warn when the last backup is older than (hours)",
           "0-336, 0 = never warn. A backup runs every night; it counts when it has left this server.",
           low=0, high=336, unit="hours", aliases=("backup warning", "old backup")),
        _s("autopilot_history_days", 1, "Days a finished meeting stays on the autopilot's list",
           "14-365. After that a posted or skipped meeting moves to a history file on the server.",
           low=14, high=365, unit="days", advanced=True, aliases=("history", "finished meetings")),
        _s("audit_keep_days", 1, "Keep the list of changes (days)",
           "30-3650. The list under What changed: who changed what, and when.",
           low=30, high=3650, unit="days", advanced=True, aliases=("audit log", "history of changes")),
    )),
    ("Upload fields", (
        _s("category_id", 1, "YouTube category",
           "Where YouTube files the videos.",
           choices=(("28", "Science & Technology"), ("27", "Education"), ("22", "People & Blogs"), ("24", "Entertainment"),
                    ("25", "News & Politics"), ("26", "Howto & Style"), ("20", "Gaming"), ("10", "Music"),
                    ("1", "Film & Animation"), ("2", "Autos & Vehicles"), ("15", "Pets & Animals"), ("17", "Sports"),
                    ("19", "Travel & Events"), ("23", "Comedy")),
           own_words=True, aliases=("category",)),
        _s("language", 1, "Language code",
           "For example en or en-GB.",
           own_words=True, aliases=("video language",)),
        _s("altered_content", 2, "Tell YouTube that videos hold altered or synthetic content",
           "YouTube asks for this when something realistic was made or changed by a computer. The app only cuts real meetings "
           "and draws simple pictures, so it says no. On: YouTube shows a label on every new video.",
           owner_choice=True, own_words=True, aliases=("synthetic media", "AI label", "altered content")),
        _s("made_for_kids", 2, "Videos are made for children",
           "YouTube asks this for every upload. On: comments and notifications are off for every new video.",
           advanced=True, own_words=True, aliases=("for kids", "children")),
    )),
    ("Playlists", (
        _s("playlists", 1, "Team playlists for full videos",
           "Each public full video is put into its team's playlist; the playlist is made the first time it is needed. Before "
           "this works, connect YouTube once more and allow the app to manage playlists and captions. Each video uses 50 of the "
           "day's YouTube allowance (see \"Daily quota\").",
           aliases=("team playlists",)),
        _s("playlist_shorts", 1, "Team Shorts playlists",
           "Also keep a Shorts playlist per team.",
           advanced=True, aliases=("shorts playlist",)),
        _s("playlist_cuts", 1, "Team topic-cut playlists",
           "Also keep a topic-cuts playlist per team.",
           advanced=True, aliases=("topic playlist",)),
        _s("playlist_full_template", 1, "Full-meetings playlist name",
           "Must contain {series} once (the team name); no < or >.",
           advanced=True, plain=True, own_words=True, aliases=("playlist name",)),
        _s("playlist_shorts_template", 1, "Shorts playlist name",
           "Must contain {series} once (the team name); no < or >.",
           advanced=True, plain=True, own_words=True, aliases=("shorts playlist name",)),
        _s("playlist_cuts_template", 1, "Topic-cuts playlist name",
           "Must contain {series} once (the team name); no < or >.",
           advanced=True, plain=True, own_words=True, aliases=("topic playlist name",)),
        _s("playlist_description", 1, "Description of new playlists",
           "Up to 500 characters, no < or >. Playlists that exist already keep theirs.",
           longest=500, plain=True, advanced=True, own_words=True, aliases=("playlist text",)),
    )),
    ("Caption tracks", (
        _s("captions_full", 1, "Caption track for full videos",
           "A subtitle track of our own, in the video's language, from what was kept of the transcript. Before this works, "
           "connect YouTube once more and allow the app to manage playlists and captions. Each track uses 400 of the day's "
           "YouTube allowance (see \"Daily quota\").",
           aliases=("captions", "subtitles")),
        _s("caption_track_name", 1, "Name of our caption track",
           "What a viewer sees in YouTube's list of subtitles. Change it when the language code changes.",
           longest=100, plain=True, own_words=True, needed=True, advanced=True, aliases=("caption name", "subtitle name")),
        _s("captions_shorts", 1, "Caption track for Shorts",
           "Shorts already show their words in the picture. On: they get a subtitle track too; each uses 400 of the day's "
           "YouTube allowance.",
           advanced=True, aliases=("captions on shorts",)),
    )),
    ("Translations", (
        _s("translations", 2, "Translate titles and descriptions",
           "Sent with the upload, one AI call per video, which costs about as much as cutting the meeting unless a cheap "
           "model writes the texts. YouTube's rules require your consent to add translations.",
           owner_choice=True, quieter="off", aliases=("translate", "other languages")),
        _s("translation_languages", 1, "Languages",
           "1-10 codes separated by commas (es, pt, hi, id, ja, de = Spanish, Portuguese, Hindi, Indonesian, Japanese, German); "
           "not the video's own language. After about 8 weeks look at the views by language and take off the ones nobody watches.",
           own_words=True, aliases=("languages",)),
    )),
    ("Views", (
        _s("views_pull", 1, "Read view counts daily",
           "Once a day, read the view, like and comment counts of the channel's videos (1 quota unit per 50 videos).",
           advanced=True, aliases=("read views", "view counts")),
        _s("views_include_other", 1, "Include older videos",
           "Also count videos the app didn't upload, so older hits show as a baseline.",
           advanced=True, aliases=("older videos",)),
        _s("views_watch_time", 1, "Watch time",
           "Engaged views, watch time and average view duration per video. Works after you reconnect YouTube with the analytics "
           "permission.",
           advanced=True, aliases=("watch time numbers",)),
        _s("views_reach", 1, "How often videos are shown and clicked",
           "Reads YouTube's daily bulk reports: how often the picture of each video was shown, and how many of those people "
           "clicked. YouTube starts to write them when this is switched on for the first time, with the 30 days before.",
           advanced=True, aliases=("impressions", "click rate", "times shown")),
        _s("views_search_terms", 1, "Where viewers come from",
           "The ways that led to each video (search, the Shorts feed, playlists ...), the words people had searched for, and "
           "how many viewers are subscribers.",
           advanced=True, aliases=("traffic sources", "search terms", "what people search for")),
        _s("views_retention_days", 1, "Days after which the viewing curve is read",
           "Up to 5 numbers from 0 to 90, separated by commas; 0 alone = never. The curve shows at which second people leave. "
           "With 3, 7, 28 it is read when a video has been public for that many days.",
           low=0, high=90, most=5, unit="days", advanced=True, aliases=("viewing curve", "retention", "where people leave")),
        _s("views_rankings", 2, "Rankings and suggestions",
           "Show which teams, topics, formats and Short styles do best. YouTube's rules allow such comparisons only once "
           "YouTube has agreed to them for our Google project; switch this on only then.",
           owner_choice=True, quieter="off",
           aliases=("worked-out numbers", "derived numbers", "raw numbers", "suggestions")),
    )),
    ("YouTube quota", (
        _s("quota_daily_units", 2, "Daily quota (units)",
           "1000-1000000: the Google Cloud project's daily YouTube quota (shared units, not the upload calls).",
           low=1000, high=1000000, unit="units", advanced=True, quieter="lower", aliases=("quota",)),
        _s("quota_reserve_units", 1, "Quota kept in reserve (units)",
           "0-9000 and below the daily quota. Kept free each day for checking that an upload arrived, for the look at the "
           "channel and for finishing cut-off uploads; thumbnails, captions and playlists stop when only this much is left.",
           low=0, high=9000, unit="units", advanced=True, aliases=("quota reserve",)),
        _s("extras_retry_days", 1, "Days a waiting extra keeps retrying",
           "1-30. How long a waiting thumbnail, caption track or playlist entry is tried again (or waits until YouTube is connected again) before it is "
           "shown as given up.",
           low=1, high=30, unit="days", advanced=True, aliases=("retry extras",)),
    )),
    ("Other programs", (
        _s("outside_allowed_keys", 2, "Settings another program may change",
           "For example the Growth buddy, when you let it apply its advice. Everything else it can only propose. Privacy, "
           "costs, models, teams and the never-post list can never be chosen here.",
           owner_choice=True, own_words=True, aliases=("auto apply", "what growth may change", "allowed settings")),
        _s("outside_tests", 2, "Let other programs run tests",
           "A test makes half of the next videos one way and half another way, to see what works better. Off: such a request is "
           "refused.",
           owner_choice=True, quieter="off", own_words=True, aliases=("experiments", "A/B tests")),
    )),
    ("Buddy hub", (
        _s("buddy_link_minutes", 1, "Reel download link lasts (minutes)",
           "1-60. How long the link the Social buddy gets for a reel keeps working.",
           low=1, high=60, unit="minutes", advanced=True, aliases=("download link",)),
        _s("buddy_excerpt_chars", 1, "Words sent with a reel (characters)",
           "100-1500. The most of what is said in the reel that goes along with it.",
           low=100, high=1500, unit="characters", advanced=True, aliases=("words sent along",)),
        _s("buddy_list_limit", 1, "Reels in a list",
           "1-100. How many reels a list answers with when the buddy names no number.",
           low=1, high=100, unit="reels", advanced=True, aliases=("list length",)),
        _s("buddy_register_minutes", 1, "Retry joining the hub every (minutes)",
           "1-120. While the hub is unreachable the Editor keeps working and tries again this often.",
           low=1, high=120, unit="minutes", advanced=True, aliases=("join the hub",)),
        _s("buddy_rejoin_minutes", 1, "Join the hub again every (minutes)",
           "5-1440. While it is joined the Editor says hello again this often, in case the hub lost its list.",
           low=5, high=1440, unit="minutes", advanced=True, aliases=("rejoin",)),
        _s("buddy_events_seconds", 1, "Send hub events every (seconds)",
           "1-300. How often the news that a reel went up is sent to the hub.",
           low=1, high=300, unit="seconds", advanced=True, aliases=("events",)),
        _s("buddy_accept_notes", 2, "Let other buddies leave notes for the AI",
           "When on, the Growth buddy can add a note that steers the edits (shown under Instructions for the AI, with its "
           "name). Off: such notes are refused.",
           owner_choice=True, quieter="off", aliases=("notes from other programs", "growth notes")),
        _s("buddy_notes_max", 1, "Most notes from other buddies kept",
           "1-100. When there are more, the oldest go first.",
           low=1, high=100, unit="notes", advanced=True, aliases=("notes kept",)),
        _s("buddy_stats_days", 1, "Days of daily numbers shared",
           "1-365. How many days of daily views the Growth buddy can read.",
           low=1, high=365, unit="days", advanced=True, aliases=("days shared",)),
        _s("buddy_stats_limit", 1, "Videos in a stats list",
           "1-500. How many videos a stats list answers with when the buddy names no number.",
           low=1, high=500, unit="videos", advanced=True, aliases=("stats list",)),
        _s("buddy_meeting_topics", 1, "Topics listed per meeting",
           "1-30. The most topics shared for one meeting.",
           low=1, high=30, unit="topics", advanced=True, aliases=("topics shared",)),
        _s("buddy_share_speaker_names", 2, "Share the names of the people who spoke",
           "Off: other buddies only learn how many people spoke, and no name is kept once the meeting's files are gone. On: the "
           "names go along, so the Growth buddy can show results by speaker.",
           owner_choice=True, quieter="off", aliases=("names of speakers", "who spoke")),
        _s("buddy_usage_minutes", 1, "Tell the hub what the AI cost every (minutes)",
           "1-1440. Only the model, the numbers and the job's id go along.",
           low=1, high=1440, unit="minutes", advanced=True, aliases=("cost reports",)),
        _s("buddy_share_archive_reels", 2, "Share the Shorts of Archive teams",
           "A team set to Archive goes on YouTube unlisted. Off: its Shorts are not given to the Social buddy, which posts in "
           "public. On: they are.",
           owner_choice=True, quieter="off", aliases=("shorts of archive teams",)),
    )),
    ("Chat", (
        _s("chat_enabled", 1, "Chat",
           "On: you can ask questions and change things in words, here and in the Command Center. Off: only the pages work.",
           aliases=("chatbot", "assistant")),
        _s("chat_model", 2, "Chat: model",
           "The AI model that answers. Claude Haiku 5.5 does well for looking things up and changing one setting; a dearer one "
           "understands long questions better and uses up the limit sooner.",
           choices=_models("")[1:], owner_choice=True, aliases=("which AI", "chat model")),
        _s("chat_daily_cap_on", 2, "Chat: limit per day on",
           "Off: no limit per day for the chat alone.",
           owner_choice=True, quieter="on", aliases=("chat daily limit",)),
        _s("chat_daily_cap_usd", 2, "Chat: limit per day",
           "The most the chat may cost in one day. At the limit it stops until tomorrow; everything else goes on. It counts "
           "towards the AI limits above too.",
           low=0, high=1000000, unit="$", owner_choice=True, quieter="lower", aliases=("chat daily budget",)),
        _s("chat_monthly_cap_on", 2, "Chat: limit per month on",
           "Off: no limit per month for the chat alone.",
           owner_choice=True, quieter="on", aliases=("chat monthly limit",)),
        _s("chat_monthly_cap_usd", 2, "Chat: limit per month",
           "The most the chat may cost in one month. At the limit it stops until the next month; everything else goes on.",
           low=0, high=1000000, unit="$", owner_choice=True, quieter="lower", aliases=("chat monthly budget",)),
        _s("chat_max_rounds", 1, "Chat: steps per question",
           "1-12. How often the AI may look something up before it has to answer.",
           low=1, high=12, unit="steps", advanced=True, aliases=("rounds",)),
        _s("chat_max_output_tokens", 1, "Chat: length of an answer",
           "200-4000. The longest answer in one step; 700 is about 500 words.",
           low=200, high=4000, unit="tokens", advanced=True, aliases=("answer length",)),
        _s("chat_history_turns", 1, "Chat: messages it remembers",
           "0-50. How many of the last messages the AI reads again. More costs more.",
           low=0, high=50, unit="messages", advanced=True, aliases=("chat memory",)),
        _s("chat_max_changes_message", 2, "Chat: changes per message",
           "1-50. The most changes one message may make. Pausing is never limited.",
           low=1, high=50, unit="changes", advanced=True, quieter="lower", aliases=("changes in one message",)),
        _s("chat_max_changes_hour", 2, "Chat: changes per hour",
           "1-500. The most changes the chat may make for one person in an hour. Pausing is never limited.",
           low=1, high=500, unit="changes", advanced=True, quieter="lower", aliases=("changes in an hour",)),
        _s("chat_confirm_minutes", 1, "Chat: how long a question waits",
           "1-10. After this time a yes no longer counts and you have to ask again.",
           low=1, high=10, unit="minutes", advanced=True, aliases=("time for a yes",)),
        _s("chat_keep_days", 1, "Chat: how long messages are kept",
           "1-3650. Older messages are deleted from the server.",
           low=1, high=3650, unit="days", advanced=True, aliases=("chat history",)),
    )),
)


def _finished() -> dict[str, Setting]:
    found = {}
    for group, settings in _GROUPS:
        for s in settings:
            found[s.key] = replace(s, group=group, live=group in LIVE_GROUPS if s.live is None else s.live,
                                   env=s.key.upper() if s.key in FROM_ENV else None)
    allowed = tuple((s.key, s.label) for s in found.values() if s.outside)
    found["outside_allowed_keys"] = replace(found["outside_allowed_keys"], choices=allowed)
    return found


GROUPS: tuple[str, ...] = tuple(name for name, _ in _GROUPS)
SETTINGS: dict[str, Setting] = _finished()


def is_quieter(s: Setting, old, new) -> bool:
    """Whether this change only makes things quieter, so nobody has to say yes to it."""
    if s.quieter == "on":
        return new is True
    if s.quieter == "off":
        return new is False
    if s.quieter in ("lower", "higher"):
        try:
            return new < old if s.quieter == "lower" else new > old
        except TypeError:
            return False
    if s.order and old in s.order and new in s.order:
        return s.order.index(new) < s.order.index(old)
    return False


def risk_of(s: Setting, old, new) -> int:
    """How careful this very change has to be: 1, 2 or 3."""
    return s.risk if s.risk > 2 or not is_quieter(s, old, new) else 1


_ADVICE = re.compile(r" \(recommended[^)]*\)$")


def say(s: Setting, value) -> str:
    """A value in words, for a person."""
    if s.hidden:
        return "a private list"
    if isinstance(value, (list, tuple)):
        labels = dict(s.choices)
        return ", ".join(str(labels.get(v, v)) for v in value) or "nothing"
    for v, label in s.choices:
        if v == value:
            return _ADVICE.sub("", label)
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)):
        if s.unit == "$":
            return f"${value:,.2f}"
        return f"{value:g} {s.unit}" if s.unit and s.unit != "of 1" else f"{value:g}"
    text = str(value)
    return f'"{text if len(text) <= 120 else text[:117] + "..."}"' if text else "nothing"


def say_change(s: Setting, old, new) -> str:
    """"Videos per day: 12 videos instead of 24 videos"."""
    if s.hidden:
        return f"{s.label}: changed"
    return f"{s.label}: {say(s, new)} instead of {say(s, old)}"
