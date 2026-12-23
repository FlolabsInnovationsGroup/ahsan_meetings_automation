"""Once, at the first start of a release that no longer names them: the Zoom IDs of the
meetings that must never be posted, and the Zoom accounts, move from the code of the
release before into this server's own settings (state/prefs.json, state/emails.json).

They belong to the company, so they left this public code; but a server that ran with
them must not lose one of them by being updated. The server is a clone of the repo:
its history (mounted read-only, docker-compose.yml) still has the release that ran
before, and the values are read from there. Nothing is asked and nobody has to type
them. A new server has nothing to take over.

When it can't be done it is tried again at the next start. Until then nobody knows which
renamed meeting is one of those, so the answer is no: the autopilot starts and posts
nothing and no other program gets anything (waiting()), and the page says what to do
(problem()). NEVER_POST_ZOOM_IDS in .env ends that too, and so does a person who says on
the page that the list is complete (confirm()).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from core.config import get_settings
from core.logging import get_logger
from ledger import files, prefs

from . import emails, never_post

logger = get_logger(__name__)

_NEVER_POST, _CONFIG = "autopilot/never_post.py", "core/config.py"
_ID = re.compile(r'"(\d{9,12})"')
_DEFAULT = re.compile(r'^\s*zoom_default_email: str = "([^"\s]+@[^"\s]+)"', re.MULTILINE)
_OTHERS = re.compile(r"^\s*zoom_emails: list\[str\] = \[([^\]]+)\]", re.MULTILINE)
# a server that worked before has at least one of these
_USED = ("prefs.json", "autopilot.json", "posted.jsonl", "emails.json")

_failed = False


def _git(history: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "safe.directory=*", "--git-dir", str(history), *args],
                          check=True, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout


def _newest(history: Path, path: str, find):
    """What `find` sees in the newest release of `path` in which it sees something. When the
    history was rewritten since, the release is on no branch any more, but this server's own
    reflog still names every release that ran here."""
    seen = set()
    for where in (["HEAD"], ["--all", "--reflog"]):
        # --date-order: never an older release before one made from it, also when both carry the same time
        for commit in _git(history, "rev-list", "--date-order", *where, "--", path).split():
            if commit in seen:
                continue
            seen.add(commit)
            try:
                found = find(_git(history, "show", f"{commit}:{path}"))
            except subprocess.CalledProcessError:  # the file was deleted in that one
                continue
            if found:
                return found
    return None


def _from_history(history: Path) -> tuple[list[str], str, list[str]] | None:
    """(the IDs, the default account, the other accounts), or None when they aren't all there."""
    if not history.exists():
        return None
    try:
        ids = _newest(history, _NEVER_POST, _ID.findall)
        default = _newest(history, _CONFIG, _DEFAULT.search)
        others = _newest(history, _CONFIG, _OTHERS.search)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("carry over: the history of the releases can't be read (%s)", type(exc).__name__)
        return None
    if not ids or default is None:
        return None
    return ids, default.group(1), re.findall(r'"([^"]+)"', others.group(1)) if others else []


def run() -> bool:
    """True when there is nothing (more) to take over. Never raises: the app starts anyway."""
    global _failed
    _failed = False
    try:
        if prefs.carried_over():
            return True
        if not any((files.state_dir() / name).exists() for name in _USED):
            prefs.set_carried_over([])  # a new server
            return True
        settings = get_settings()
        found = _from_history(settings.release_history)
        if found is None:
            if _all_by_hand():  # .env says it all; not written down, so it is missed again when it goes from there
                return True
            _failed = True
            logger.error("carry over: the Zoom IDs and accounts of the release before were not found; see the page")
            return False
        ids, default, others = found
        # what .env says was in force before the code's own values
        emails.carry_over(default, settings.zoom_emails if "zoom_emails" in settings.model_fields_set else others)
        prefs.set_carried_over(ids)  # last: it also says that all of it is done
        logger.info("carry over: %d Zoom meeting ID(s) and the Zoom accounts are now in this server's settings", len(ids))
        return True
    except Exception:
        _failed = True
        logger.exception("carry over failed; it is tried again at the next start")
        return False


def _ids_in_env() -> bool:
    return any(never_post._as_zoom_id(entry) for entry in get_settings().never_post_zoom_ids)


def _all_by_hand() -> bool:
    return _ids_in_env() and bool(emails.list_emails())


def waiting() -> bool:
    """This server may not know every meeting that must never be posted: nothing goes out."""
    return _failed and not prefs.carried_over() and not _ids_in_env()


def confirm() -> None:
    """A person says that "Never post" and the accounts are complete as they are now."""
    if waiting():
        prefs.set_carried_over([])
        logger.warning("carry over: a person said on the page that the never-post list is complete")


def problem() -> str | None:
    """What a person has to do because it could not be taken over, in a few sentences."""
    if not _failed or prefs.carried_over() or _all_by_hand():
        return None
    if not waiting():
        return ("After the update this server no longer knows its Zoom accounts. Add them under \"From Zoom\", or the "
                "autopilot watches nobody.")
    return ("After the update this server could not take over the Zoom meeting IDs of the Operations, Project Management "
            "and Legal meetings, nor its Zoom accounts. A renamed one of these meetings would not be recognised, so the "
            "autopilot starts and posts nothing for now. Check that the Zoom meeting ID of each of these meetings is "
            "under \"Never post\" and that the accounts are under \"From Zoom\". Then press \"The list is complete\".")
