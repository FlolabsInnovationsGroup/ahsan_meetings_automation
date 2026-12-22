"""Checks an answer of the Editor against the hub's contract (contracts/interfaces/*.yaml)."""

from functools import lru_cache
from pathlib import Path

import yaml
from jsonschema import Draft202012Validator, FormatChecker

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"


@lru_cache
def _interface(name: str) -> dict:
    return yaml.safe_load((CONTRACTS / "interfaces" / f"{name}.yaml").read_text(encoding="utf-8"))


def tools_of(interface: str) -> dict[str, dict]:
    return {tool["name"]: tool for tool in _interface(interface)["tools"]}


def _check(schema: dict, value: object, what: str) -> None:
    found = [f"{'/'.join(map(str, e.path)) or '(top)'}: {e.message}"
             for e in Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(value)]
    assert not found, f"{what} does not fit the contract: {found[:5]}"


def check_input(interface: str, tool: str, value: dict) -> None:
    _check(tools_of(interface)[tool]["input"], value, f"the input of {tool}")


def check_output(interface: str, tool: str, value: dict) -> None:
    _check(tools_of(interface)[tool]["output"], value, f"the answer of {tool}")


def check_event(interface: str, event_type: str, data: dict) -> None:
    schema = next(e["data"] for e in _interface(interface)["events"] if e["type"] == event_type)
    _check(schema, data, f"the event {event_type}")
