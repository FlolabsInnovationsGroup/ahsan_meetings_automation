"""For tests that need a never-post list of their own words only: as a person on
the page would, it takes the owner's groups off by typing each entry out."""

from autopilot import never_post

# the page's own calls name its address; a program's do not
FROM_THE_PAGE = {"Origin": "http://testserver"}


def list_only(entries: list[str]) -> list[str]:
    return never_post.set_entries(entries, typed=never_post.CORE_ENTRIES)


def page_body(entries: list[str]) -> dict:
    return {"entries": entries, "typed": list(never_post.CORE_ENTRIES)}
