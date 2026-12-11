"""What a reel is made of. All times are SOURCE seconds (the meeting's own clock)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# flow     2-4 items joined by arrows; loop=True joins the last back to the first (a ring)
# hub      one item with side="center", 1-4 others wired to it
# compare  items with side="left" / "right"; the first of each side is its heading, the rest its points
# list     2-4 items, each ticked when it is said
# change   two items: the first turns into the second
# number   value (must be spoken), title under it, optionally one item for its icon
# quote    title = the words, optionally one item for its icon
# screen   the shared screen itself (real evidence); no items
KINDS = ("flow", "hub", "compare", "list", "change", "number", "quote", "screen")


@dataclass
class Item:
    label: str
    at: float  # when it is said: the item appears (or is ticked / lights up) then
    icon: str = ""  # a name from reel.icons.NAMES, "" = none
    side: str = ""  # "center" (hub), "left" / "right" (compare)


@dataclass
class Board:
    kind: str
    start: float  # on screen from here until the next board starts
    items: list[Item] = field(default_factory=list)
    title: str = ""
    value: str = ""
    loop: bool = False
    full: bool = False  # the whole screen, dark, without the speaker: for the one line that deserves it


@dataclass
class Storyboard:
    keep: list[tuple[float, float]]  # the spoken parts kept, in order; everything else in the window is cut
    boards: list[Board] = field(default_factory=list)
    hook: str = ""  # a few words on the first frame
    takeaway: str = ""  # a few words on the last

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Storyboard:
        boards = [Board(**{**b, "items": [Item(**i) for i in b.get("items", [])]}) for b in d.get("boards", [])]
        return cls(keep=[(float(a), float(b)) for a, b in d["keep"]], boards=boards,
                   hook=d.get("hook", ""), takeaway=d.get("takeaway", ""))
