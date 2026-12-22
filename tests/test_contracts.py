"""contracts/ is a copy of the buddy hub's interfaces (its scripts/sync_contracts.py writes it).
A local edit fails here: a change is made in the hub and copied again."""

import hashlib
from pathlib import Path

import pytest

from tests.contract_check import (
    CONTRACTS,
    check_event,
    check_input,
    check_output,
    tools_of,
)

MANIFEST = "CONTRACTS.sha256"
OURS = ("media.reels.v1", "media.stats.v1", "media.editing.v1")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_the_copy_is_the_hubs_and_nobody_edited_it():
    listed = dict(reversed(line.split("  ", 1))
                  for line in (CONTRACTS / MANIFEST).read_text(encoding="utf-8").splitlines() if line)
    there = {p.relative_to(CONTRACTS).as_posix(): _digest(p) for p in CONTRACTS.rglob("*") if p.is_file()}
    there.pop(MANIFEST)
    assert there == listed


@pytest.mark.parametrize("interface", OURS)
def test_the_examples_fit_the_schemas_this_check_uses(interface):
    import json

    for tool in tools_of(interface):
        path = CONTRACTS / "interfaces" / "examples" / interface / f"{tool}.json"
        for example in json.loads(path.read_text(encoding="utf-8")).values():
            check_input(interface, tool, example["input"])
            check_output(interface, tool, example["output"])


def test_the_check_refuses_what_does_not_fit():
    with pytest.raises(AssertionError):
        check_output("media.reels.v1", "check_reel", {"reel_id": "x", "allowed": True, "title": "a title"})
    with pytest.raises(AssertionError):
        check_event("media.reels.v1", "media.reel.withdrawn.v1", {"reel_id": "x", "reason_code": "because"})
