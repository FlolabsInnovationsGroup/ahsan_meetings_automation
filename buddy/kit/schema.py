"""A small check of JSON against a JSON Schema, for the inputs of console tools, actions and chat tools.

Only the words in `KNOWN` are understood. A schema that uses another one is refused when the program starts, so that no
rule is written down and then silently not checked.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from datetime import date, datetime
from typing import Any

KNOWN = {"type", "required", "properties", "additionalProperties", "items", "enum", "const", "minimum", "maximum",
         "minLength", "maxLength", "minItems", "maxItems", "pattern", "format"}
WORDS_ONLY = {"title", "description", "default", "examples"}  # for the reader; nothing to check
FORMATS = {"date-time", "date"}

_TYPES = {
    "object": lambda v: isinstance(v, Mapping),
    "array": lambda v: isinstance(v, list | tuple),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
    "integer": lambda v: isinstance(v, int | float) and not isinstance(v, bool) and float(v).is_integer(),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v),
}
_NAMES = {"object": "a group of fields", "array": "a list", "string": "text", "boolean": "yes or no", "null": "empty",
          "integer": "a whole number", "number": "a number"}


def unknown_words(schema: Any, path: str = "") -> list[str]:
    """What this module would not check, as `where: word`."""
    if not isinstance(schema, Mapping):
        return [f"{path or 'the schema'}: not a schema"]
    out = [f"{path or 'the schema'}: {word}" for word in schema
           if word not in KNOWN | WORDS_ONLY and not word.startswith("x-")]
    types = schema.get("type", [])
    out += [f"{path or 'the schema'}: type {t}" for t in ([types] if isinstance(types, str) else types)
            if t not in _TYPES]
    if schema.get("format", "date") not in FORMATS:
        out.append(f"{path or 'the schema'}: format {schema['format']}")
    if schema.get("additionalProperties", False) not in (True, False):
        out.append(f"{path or 'the schema'}: additionalProperties with a schema")
    for name, part in (schema.get("properties") or {}).items():
        out += unknown_words(part, f"{path}.{name}".lstrip("."))
    if "items" in schema:
        out += unknown_words(schema["items"], f"{path}[]")
    return out


def _same(a: Any, b: Any) -> bool:
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def _time(value: str, kind: str) -> bool:
    try:
        if kind == "date":
            date.fromisoformat(value)
            return True
        return "T" in value and datetime.fromisoformat(value.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def errors(schema: Mapping, value: Any, path: str = "") -> Iterator[str]:
    """Plain sentences, safe to show: they name the field and the rule, never the value."""
    name = path or "the input"
    types = schema.get("type")
    if types is not None:
        wanted = [types] if isinstance(types, str) else list(types)
        if not any(_TYPES[t](value) for t in wanted):
            yield f"{name} must be {' or '.join(_NAMES[t] for t in wanted)}"
            return
    if "const" in schema and not _same(value, schema["const"]):
        yield f"{name} must be {schema['const']}"
    if "enum" in schema and not any(_same(value, choice) for choice in schema["enum"]):
        yield f"{name} must be one of: {', '.join(map(str, schema['enum']))}"
    if isinstance(value, str):
        if len(value) > schema.get("maxLength", math.inf):
            yield f"{name} is too long (at most {schema['maxLength']} characters)"
        if len(value) < schema.get("minLength", 0):
            yield f"{name} must not be empty" if schema["minLength"] == 1 else \
                f"{name} is too short (at least {schema['minLength']} characters)"
        if "pattern" in schema and not re.search(schema["pattern"], value):
            yield f"{name} has the wrong form"
        if "format" in schema and not _time(value, schema["format"]):
            yield f"{name} must be a {'date' if schema['format'] == 'date' else 'time with its offset'}"
    if _TYPES["number"](value):
        if value < schema.get("minimum", -math.inf):
            yield f"{name} must be at least {schema['minimum']}"
        if value > schema.get("maximum", math.inf):
            yield f"{name} must be at most {schema['maximum']}"
    if isinstance(value, list | tuple):
        if len(value) > schema.get("maxItems", math.inf):
            yield f"{name} has too many entries (at most {schema['maxItems']})"
        if len(value) < schema.get("minItems", 0):
            yield f"{name} has too few entries (at least {schema['minItems']})"
        for i, entry in enumerate(value if "items" in schema else ()):
            yield from errors(schema["items"], entry, f"{path}[{i}]")
    if isinstance(value, Mapping):
        parts = schema.get("properties") or {}
        yield from (f"{field} is missing" for field in schema.get("required", ()) if field not in value)
        if schema.get("additionalProperties", True) is False:
            yield from (f"{field} is not a field here" for field in value if field not in parts)
        for field, part in parts.items():
            if field in value:
                yield from errors(part, value[field], f"{path}.{field}".lstrip("."))


def first_error(schema: Mapping, value: Any) -> str | None:
    return next(errors(schema, value), None)
