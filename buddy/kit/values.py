"""Settings: what one looks like, which values it takes, how a value is said in words, and how risky a change is."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from .safety import is_secret_name, never_changeable, same

TYPES = ("bool", "int", "float", "str", "text", "choice", "time", "str_list", "int_list", "slots", "bool_map")
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
QUIETER = ("lower", "higher", "on", "off")
PLATFORM_NAMES = {"linkedin": "LinkedIn", "facebook": "Facebook", "instagram": "Instagram", "tiktok": "TikTok",
                  "youtube": "YouTube"}
_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
MAX_TEXT = 4000


@dataclass(frozen=True)
class SettingView:
    """One setting with its value of now, as `console_settings` gives it.

    `quieter` and `none_label` are the kit's own and are not sent:
    - `quieter`: the direction that is always safe (`lower`, `higher`, `on`, `off`). A change that way is risk 1, any other
      change has the setting's `risk`. A cap that is `lower` can be lowered at once and asks before it is raised.
    - `none_label`: the setting may be empty, and this is what that means ("no limit"). For `quieter="lower"` empty counts
      as the highest value, for `higher` as the lowest.
    """

    key: str
    label: str
    help: str
    group: str
    type: str
    value: Any
    default: Any
    platform: str | None = None
    choices: tuple[tuple[Any, str], ...] | None = None  # (value, label)
    min: float | None = None
    max: float | None = None
    unit: str | None = None
    advanced: bool = False
    aliases: tuple[str, ...] = ()
    risk: int | None = None  # none given means 2
    testable: bool = False
    changed: Mapping | None = None  # {at, by, old}
    owner_choice: bool = False  # a choice that is the owner's to make
    chosen: bool = False  # the owner saved or kept it once
    quieter: str | None = None
    none_label: str | None = None

    def level(self, more_never: tuple[str, ...] = ()) -> int:
        return 3 if never_changeable(self.key, more_never) else 2 if self.risk is None else self.risk

    def public(self, more_never: tuple[str, ...] = ()) -> dict:
        secret = is_secret_name(self.key)

        def shown(value: Any) -> Any:
            return ("set" if value else "not set") if secret else value

        changed = dict(self.changed) | {"old": None if secret else self.changed.get("old")} if self.changed else None
        out = {
            "key": self.key, "label": self.label, "help": self.help, "group": self.group, "platform": self.platform,
            "type": self.type, "value": shown(self.value), "default": None if secret else self.default,
            "choices": [{"value": v, "label": label} for v, label in self.choices] if self.choices else None,
            "min": self.min, "max": self.max, "unit": self.unit, "advanced": self.advanced,
            "aliases": list(self.aliases), "risk": self.level(more_never), "testable": self.testable, "changed": changed,
        }
        if self.none_label:  # the contract has no field that says a value may be empty
            out["help"] = f"{self.help} It may be empty: {self.none_label}."
        if self.owner_choice:
            out |= {"owner_choice": True, "chosen": self.chosen}
        return out


def platform_name(platform: str | None) -> str:
    return PLATFORM_NAMES.get(platform or "", (platform or "").capitalize())


def full_name(label: str, platform: str | None = None, entry: str | None = None) -> str:
    """How a setting is called where nobody sees the page around it: with its platform and its entry."""
    name = platform_name(platform)
    return (f"{label} ({name})" if name and name.lower() not in label.lower() else label) + (f", {entry}" if entry else "")


def _number(view: SettingView, value: Any, whole: bool) -> int | float:
    if isinstance(value, str):
        value = value.strip().removeprefix("$")
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError("a number is needed")
    try:
        out = float(value)
    except ValueError:
        raise ValueError("a number is needed") from None
    if not math.isfinite(out):
        raise ValueError("a number is needed")
    if whole:
        if not out.is_integer():
            raise ValueError("a whole number is needed")
        out = int(out)
    if view.min is not None and out < view.min:
        raise ValueError(f"it must be at least {view.min:g}")
    if view.max is not None and out > view.max:
        raise ValueError(f"it must be at most {view.max:g}")
    return out


def on_or_off(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    word = value.strip().lower() if isinstance(value, str) else ""
    if word in ("true", "yes", "on"):
        return True
    if word in ("false", "no", "off"):
        return False
    raise ValueError("it can only be on or off")


def _list(value: Any) -> list:
    if isinstance(value, str):
        value = [v for v in re.split(r"[,\n]", value) if v.strip()]
    if not isinstance(value, list | tuple):
        raise ValueError("a list is needed")
    return list(value)


def _slots(value: Any) -> list[dict]:
    out = []
    for slot in _list(value):
        day = str(slot.get("day", "")).strip().lower() if isinstance(slot, Mapping) else ""
        time = str(slot.get("time", "")).strip() if isinstance(slot, Mapping) else ""
        day = "daily" if day == "daily" else day[:3]
        if day != "daily" and day not in DAYS:
            raise ValueError("each time needs a day (mon to sun, or daily)")
        if not _TIME.fullmatch(time):
            raise ValueError("a time is written like 09:30")
        if {"day": day, "time": time} not in out:
            out.append({"day": day, "time": time})
    return out


def clean(view: SettingView, value: Any) -> Any:
    """The value as it is stored. ValueError with a reason that is safe to show."""
    if value is None:
        if view.none_label:
            return None
        raise ValueError("it cannot be empty")
    kind = view.type
    if kind == "bool":
        return on_or_off(value)
    if kind in ("int", "float"):
        out = _number(view, value, kind == "int")
        if view.choices and not any(same(out, v) for v, _ in view.choices):
            raise ValueError(f"it can be: {', '.join(label for _, label in view.choices)}")
        return out
    if kind == "choice":
        for v, label in view.choices or ():
            if same(v, value) or (isinstance(value, str) and value.strip().lower() in (str(v).lower(), label.lower())):
                return v
        raise ValueError(f"it can be: {', '.join(label for _, label in view.choices or ())}")
    if kind in ("str", "text", "time"):
        if not isinstance(value, str):
            raise ValueError("a text is needed")
        value = value.strip()
        if kind == "time" and not _TIME.fullmatch(value):
            raise ValueError("a time is written like 09:30")
        if len(value) > MAX_TEXT:
            raise ValueError(f"it is too long (at most {MAX_TEXT} characters)")
        return value
    if kind == "str_list":
        if not all(isinstance(v, str) for v in _list(value)):
            raise ValueError("a list of words is needed")
        return [v.strip() for v in _list(value) if v.strip()]
    if kind == "int_list":
        return [_number(view, v, True) for v in _list(value)]
    if kind == "slots":
        return _slots(value)
    if kind == "bool_map":
        if not isinstance(value, Mapping):
            raise ValueError("a list of names with on or off is needed")
        return {str(k): on_or_off(v) for k, v in value.items()}
    raise ValueError("it cannot be changed here")


def _entry(view: SettingView, value: Any) -> str:
    """One entry of a list, by the name that its choices give it."""
    return next((label for v, label in view.choices or () if same(v, value)), str(value))


def say(view: SettingView, value: Any) -> str:
    """A value in words, for a person."""
    if is_secret_name(view.key):
        return "set" if value else "not set"
    if value is None:
        return view.none_label or "nothing"
    for v, label in view.choices or ():
        if same(v, value):
            return label
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, int | float):
        number = f"{value:g}" if abs(value) < 1e6 else f"{value:,.0f}"
        if (view.unit or "").lower() in ("$", "usd", "dollars"):
            return f"${value:,.2f}".removesuffix(".00")
        return f"{number} {view.unit}" if view.unit else number
    if isinstance(value, str):
        return f'"{value if len(value) <= 120 else value[:117] + "..."}"' if value else "nothing"
    if isinstance(value, Mapping):
        return ", ".join(f"{_entry(view, k)} {'on' if v is True else 'off' if v is False else v}" for k, v in value.items()) or "nothing"
    if isinstance(value, list | tuple):
        parts = [f"{str(v.get('day', '')).capitalize()} {v.get('time', '')}".strip()
                 if isinstance(v, Mapping) and "time" in v else _entry(view, v) for v in value]
        return ", ".join(parts[:12]) + (f" and {len(parts) - 12} more" if len(parts) > 12 else "") or "nothing"
    return json.dumps(value, default=str)


def say_change(view: SettingView, old: Any, new: Any) -> str:
    """"3 posts instead of 1"."""
    numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (old, new))
    money = (view.unit or "").lower() in ("$", "usd", "dollars")
    return f"{say(view, new)} instead of {say(view if money or not numbers else replace(view, unit=None), old)}"


def is_quieter(view: SettingView, old: Any, new: Any) -> bool:
    """Whether this change only makes things quieter."""
    way = view.quieter
    if way == "on":
        return new is True
    if way == "off":
        return new is False
    if way not in ("lower", "higher"):
        return False

    def size(value: Any) -> float | None:
        if value is None:
            return math.inf if way == "lower" else -math.inf
        return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None

    a, b = size(old), size(new)
    return a is not None and b is not None and (b < a if way == "lower" else b > a)
