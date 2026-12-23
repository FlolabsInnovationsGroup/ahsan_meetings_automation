# 1. What the Editor does differently from the platform's rules, and why

Status: accepted, 23 December 2026.

## Claude is called directly

The platform's rule is that a buddy asks for text through the platform's model gateway. The Editor calls Anthropic's API itself:

- `decide/` for editing a meeting, planning a reel, the second opinion, descriptions and translations,
- `buddy/chat_model.py` for the chat, and nowhere else in `buddy/`.

Why: a meeting needs dozens of long calls with one shared, cached transcript, and must be finished when the platform is
not there. The Editor works without the platform.

What holds in its place:

- The model of every job is the owner's setting, from a list of models with a known price.
- Every call is written into the cost meter with what it was for, and reported to the platform (`buddy/usage.py`).
- The limits per meeting, day and month, and the chat's own, are the owner's settings and are checked before each call.
- The API key is in `.env` on the server. It is in no log, no answer and no prompt.

## The Editor's own AI reads transcripts with names

To decide what to cut, the model gets the transcript of the meeting with the names of the speakers. In the chat it gets the
sentences of one reel, only when a person asks to change that reel (`read_reel`), and the names of meetings, teams and reels.

What never reaches a model through the chat or the console:

- the name of a meeting that must never be posted, or of a team that is set to Never: only how many there are,
- the name of a team or meeting nobody has decided about,
- the owner's list of private words, a line the privacy pass took out, account addresses and Zoom meeting IDs,
- anything that looks like a password, key or token: such a message is refused before it is stored.

What another program gets has no names of speakers unless the owner switches that on (`buddy_share_speaker_names`).

## When this ends

When the platform offers a model gateway with prompt caching and long timeouts, `buddy/chat_model.py` is the first to move:
one file with one call in it.
