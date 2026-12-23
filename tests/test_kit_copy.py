"""buddy/kit is a copy of the hub's shared kit (python kit/sync.py --only editor, in the hub):
it is changed there and nowhere else."""

import hashlib
import re
from pathlib import Path

KIT = Path(__file__).resolve().parent.parent / "buddy" / "kit"


def test_the_kit_is_the_hubs_copy_unchanged():
    lines = (KIT / "KIT_VERSION").read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(r"flobrain_kit \d+\.\d+\.\d+", lines[0])
    listed = dict(reversed(line.split("  ", 1)) for line in lines[1:])
    here = {p.relative_to(KIT).as_posix(): p for p in KIT.rglob("*")
            if p.is_file() and p.name != "KIT_VERSION" and "__pycache__" not in p.parts}
    assert set(here) == set(listed)
    changed = [name for name, path in here.items()
               if hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != listed[name]]
    assert not changed, f"changed here instead of in the hub: {changed}"
