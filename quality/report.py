"""What the checks of a finished video found, and the job's quality.json.

A finding is a note ("the picture does not move for 4 s at 0:12") or a fault
(`fault`: a black picture, an empty first frame, missing sound, a wrong file). What a
fault leads to is the owner's choice (check_failed_short, check_failed_long). The notes
go to other programs too, so they hold nothing that was said in the meeting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from core.logging import get_logger
from core.timeline import fmt_clock

logger = get_logger(__name__)

FILE = "quality.json"
OFF = "switched off"  # the owner wants no checks: nothing to tell
_ORDER = ("", "pass", "warn", "hold")


@dataclass(frozen=True)
class Finding:
    check: str  # "black", "frozen", "gap", "sound", "loudness", "peak", "captions", "split", "first_frame", "file"
    note: str
    fault: bool = False
    at_s: float | None = None
    value: float | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    measured: dict = field(default_factory=dict)
    problem: str = ""  # why the video could not be checked at all

    @property
    def failed(self) -> bool:
        return any(f.fault for f in self.findings)

    @property
    def state(self) -> str:
        """"" (not checked), "pass" or "warn". A fault is "warn" here too: whether it holds
        the video is not this module's to say."""
        return "" if self.problem else "warn" if self.findings else "pass"

    def faults(self) -> str:
        return "; ".join(f.note for f in self.findings if f.fault)

    def notes(self) -> list[str]:
        unchecked = [f"it could not be checked: {self.problem}"] if self.problem and self.problem != OFF else []
        return unchecked + [f.note for f in self.findings]

    def add(self, check: str, note: str, *, fault: bool = False, at_s: float | None = None,
            value: float | None = None) -> None:
        at = f" at {fmt_clock(at_s)}" if at_s is not None else ""
        self.findings.append(Finding(check, note + at, fault, None if at_s is None else round(at_s, 2),
                                     None if value is None else round(value, 2)))

    def as_dict(self) -> dict:
        return {"state": self.state or "unchecked", **({"problem": self.problem} if self.problem else {}),
                "findings": [f.as_dict() for f in self.findings], "measured": self.measured}


def worst(*states: str) -> str:
    """The most serious of "", "pass", "warn" and "hold"."""
    return max(states, key=_ORDER.index)


def save(job_dir: Path, name: str, checks: dict) -> None:
    """Write one video's result into the job's quality.json. Never raises: the manifest and
    the archive have it as well."""
    path = Path(job_dir) / FILE
    try:
        found = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        found = {}
    found = found if isinstance(found, dict) else {}
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({**found, name: checks}, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.warning("could not save %s: %s", path, exc)
