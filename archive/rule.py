"""The one rule for what may leave the Editor, asked at the moment of every answer
to another program: the never-post list and the Teams list can change after a
meeting was edited, and what was fine yesterday may not be today."""

from __future__ import annotations

from dataclasses import dataclass

from core.logging import get_logger

logger = get_logger(__name__)

OK, NEVER_POST, TEAM_OFF, UNDECIDED = "ok", "never_post", "team_off", "undecided"


@dataclass(frozen=True)
class Verdict:
    reason: str  # ok | never_post | team_off | undecided
    # False: the check itself failed. The answer is no for now, but nothing may
    # be taken back because of it.
    certain: bool = True

    @property
    def ok(self) -> bool:
        return self.reason == OK


def allowed(topic: str | None, zoom_id: object = None, team: str | None = None, *, title: str | None = None,
            in_public: bool = False) -> Verdict:
    """May anything of this meeting be given to another program? `topic` is Zoom's
    name for it, `title` ours (both are looked at: a new name in one place must
    not hide the meeting), `team` the team key kept with it, for names that have
    no team in them. `in_public`: the other program posts it for everyone to see,
    so a team set to Archive counts as off, unless the owner shares those too.
    An error means no."""
    from autopilot import carry_over

    try:
        reason = _reason(topic, zoom_id, team, title, in_public)
        if reason == OK and carry_over.waiting():  # the list lacks the IDs that would say no
            return Verdict(UNDECIDED, certain=False)
        return Verdict(reason)
    except Exception:
        logger.exception("could not check whether a meeting may be shared: it is not")
        return Verdict(UNDECIDED, certain=False)


def _reason(topic: str | None, zoom_id: object, team: str | None, title: str | None, in_public: bool) -> str:
    from autopilot import never_post
    from publish import series
    from publish import settings as publishing

    names = [name for name in (topic, title) if name]
    listed = never_post.entries()
    if any(never_post.match(name, zoom_id, listed) is not None for name in names or [None]):
        return NEVER_POST
    cfg = publishing.current()
    named = next((name for name in names if series.series_key(name)), None)
    tier = series.tier_of(named, zoom_id) if named else "unknown"
    row = series.lookup_key(team) if team else None
    if not named and row is not None:
        tier = row.tier or "unknown"
    if tier == "never" or (row is not None and row.tier == "never"):
        return TEAM_OFF
    if tier == "unknown":
        if named and series.was_never(named):  # the team list was lost: what was said before still counts
            return TEAM_OFF
        return OK if cfg.series_mode == "allow_all" else UNDECIDED
    if tier == "archive" and in_public and not cfg.buddy_share_archive_reels:
        return TEAM_OFF
    return OK
