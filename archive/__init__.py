"""What the Editor remembers about every meeting it finished, for good.

A job's folder is deleted a day or so after its videos went up. What other
programs and the page still need to know (the meeting, its Shorts, its videos
and their links) is written to state/archive.sqlite and never cleaned up.

- db.py    the database
- rule.py  allowed(): may anything of this meeting leave the Editor, right now
- keep.py  writes a finished job into it, and catches up on what it missed
- watch.py looks whether videos are public by now, and whether a Short that was
           handed out may still be used; tells the other buddies
"""

from .rule import Verdict, allowed

__all__ = ["Verdict", "allowed"]
