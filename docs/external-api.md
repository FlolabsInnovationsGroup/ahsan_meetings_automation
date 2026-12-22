# Meetings API, guide for developers

## What this is

A read-only HTTP API that gives your server our edited team meetings: the full cleaned video, the vertical Shorts, the topic cuts, the transcript, and the YouTube links of everything we posted. It only reads; you can't change anything through it. Responses are JSON (`"api_version": 1` in every one).

You get **a key** and **a base URL** from us. The key belongs to your team. It only sees the teams we ticked for it, so some meetings will never show up for you: that is by design.

In this guide `BASE` is the base URL we gave you (for example `https://meetings.example.com`) and `KEY` is your key (it starts with `hc_`).

## Authentication

Send the key on every request, in either header:

```
Authorization: Bearer KEY
X-API-Key: KEY
```

```
curl -H "Authorization: Bearer $KEY" $BASE/api/v1/health
```

Keep the key secret and on your server (never in a browser or an app). If it leaks, tell us: we revoke it and give you a new one. A missing, wrong or revoked key gets `401`:

```
{"detail": {"error_code": "unauthorized", "message": "missing, wrong or revoked API key"}}
```

This guide itself, at `BASE/api/v1/docs`, needs no key.

## Quick start

```
# 1. is my key good?
curl -H "Authorization: Bearer $KEY" $BASE/api/v1/health

# 2. what meetings can I see?
curl -H "Authorization: Bearer $KEY" "$BASE/api/v1/meetings?limit=5"

# 3. download the full video of one (resumable)
curl -C - -L -H "Authorization: Bearer $KEY" -o meeting.mp4 \
  "$BASE/api/v1/meetings/MEETING_ID/files/final.mp4"
```

## Endpoints

All paths start with `/api/v1`. All are `GET`.

| Path | What it gives |
| --- | --- |
| `/health` | Your key is valid, plus the server version |
| `/meetings` | Finished meetings you may see, newest first |
| `/meetings/{id}` | Everything about one meeting |
| `/meetings/{id}/files/{name}` | One file (video, Short, topic cut, transcript, chapters, thumbnail) |
| `/meetings/{id}/transcript` | The cleaned transcript as `txt`, `json` or `srt` |
| `/youtube` | The YouTube links only, newest first |
| `/docs` | This guide (no key needed) |

### GET /health

```
curl -H "Authorization: Bearer $KEY" $BASE/api/v1/health
```

```
{"api_version": 1, "ok": true, "key": {"id": "3f9c1a7b2d10", "name": "Partner site"},
 "version": "2.0.0-dev", "git": "930e484"}
```

### GET /meetings

Parameters (all optional):

| Parameter | Meaning |
| --- | --- |
| `since` | ISO date or time; only meetings created at or after it, e.g. `2026-11-01` |
| `team` | A team key (the `team.key` you see in answers) |
| `limit` | 1 to 200, default 50 |
| `cursor` | The `next_cursor` of the previous page |

```
curl -H "Authorization: Bearer $KEY" "$BASE/api/v1/meetings?since=2026-11-01&limit=2"
```

```
{
  "api_version": 1,
  "meetings": [
    {
      "id": "b1f0c2d93a7e4c0f8a51d2e6c7b94a10",
      "title": "Internet of Things Meeting (2026-11-03)",
      "team": {"key": "internet of things", "label": "FloLabs Internet of Things"},
      "meeting_date": "2026-11-03",
      "duration_s": 1894.2,
      "created_at": "2026-11-03T15:02:11+00:00",
      "updated_at": "2026-11-03T16:40:52+00:00",
      "files_available": true,
      "counts": {"shorts": 3, "topics": 2},
      "youtube": {
        "full": "https://youtu.be/AbCdEfGhIjK",
        "shorts": [{"index": 1, "url": "https://youtube.com/shorts/Zx9Yw8Vv7Uu", "title": "Why sensors fail"}],
        "topics": [{"index": 1, "url": "https://youtu.be/QqWwEeRrTtY", "title": "Battery budget"}]
      }
    }
  ],
  "next_cursor": "MjAyNi0xMS0wM1QxNTowMjoxMSswMDowMABiMWYw..."
}
```

`youtube` holds only what is already posted (`full` is `null` and the lists are empty until then).

### GET /meetings/{id}

```
curl -H "Authorization: Bearer $KEY" $BASE/api/v1/meetings/b1f0c2d93a7e4c0f8a51d2e6c7b94a10
```

```
{
  "api_version": 1,
  "meeting": {
    "id": "b1f0c2d93a7e4c0f8a51d2e6c7b94a10",
    "title": "Internet of Things Meeting (2026-11-03)",
    "team": {"key": "internet of things", "label": "FloLabs Internet of Things"},
    "meeting_date": "2026-11-03",
    "duration_s": 1894.2,
    "files_available": true,
    "counts": {"shorts": 3, "topics": 2},
    "youtube_title": "Sensor batteries, explained | FloLabs IoT meeting",
    "youtube_description": "...",
    "chapters": [{"t": 0, "clock": "00:00", "title": "Highlights"}, {"t": 95, "clock": "01:35", "title": "Battery budget"}],
    "summary": null,
    "hooks": ["Why do sensors die in winter?"],
    "files": [
      {"name": "final.mp4", "kind": "full", "size": 412345678, "duration_s": 1894.2,
       "sha256": "9b1c...e0", "available": true,
       "url": "BASE/api/v1/meetings/b1f0.../files/final.mp4"},
      {"name": "shorts/short_01.mp4", "kind": "short", "size": 9123456, "duration_s": 41.5,
       "sha256": "77aa...2f", "available": true, "url": "BASE/api/v1/meetings/b1f0.../files/shorts/short_01.mp4"}
    ],
    "shorts": [{"index": 1, "file": "shorts/short_01.mp4", "title": "Why sensors fail", "hook": "...",
                "screen_hook": "...", "clip": {"start": 612.4, "end": 653.9}, "duration_s": 41.5,
                "length_type": "standard", "youtube_url": "https://youtube.com/shorts/Zx9Yw8Vv7Uu"}],
    "topics": [{"index": 1, "file": "topic/topic_01.mp4", "title": "Battery budget", "hook": "...",
                "duration_s": 312.0, "youtube_url": "https://youtu.be/QqWwEeRrTtY"}],
    "youtube_videos": [{"kind": "full", "short": null, "url": "https://youtu.be/AbCdEfGhIjK", "video_id": "AbCdEfGhIjK",
                        "title": "Sensor batteries, explained", "privacy": "public", "publish_at": null,
                        "scheduled": false, "posted_at": "2026-11-04T09:00:00+00:00", "meeting_id": "b1f0..."}],
    "files_note": null
  }
}
```

File `kind` is one of `full`, `highlights`, `short`, `topic`, `transcript`, `chapters`, `thumbnail`. `url` is `null` and `available` is `false` when the file is gone (see FAQ); the other fields stay, and `files_note` then explains it. `sha256` lets you check a download.

### GET /meetings/{id}/files/{name}

`name` is the `name` from the `files` list, e.g. `final.mp4`, `shorts/short_01.mp4`, `topic/topic_02.mp4`, `transcript_clean.txt`, `chapters.txt`, `thumbnails/...`.

```
# the full video
curl -L -H "Authorization: Bearer $KEY" -o full.mp4 "$BASE/api/v1/meetings/$ID/files/final.mp4"
# a Short
curl -L -H "Authorization: Bearer $KEY" -o short1.mp4 "$BASE/api/v1/meetings/$ID/files/shorts/short_01.mp4"
# a topic video
curl -L -H "Authorization: Bearer $KEY" -o topic2.mp4 "$BASE/api/v1/meetings/$ID/files/topic/topic_02.mp4"
# resume a broken download / read part of a file
curl -C - -L -H "Authorization: Bearer $KEY" -o full.mp4 "$BASE/api/v1/meetings/$ID/files/final.mp4"
curl -H "Authorization: Bearer $KEY" -H "Range: bytes=0-1048575" -o part.bin "$BASE/api/v1/meetings/$ID/files/final.mp4"
```

Files are streamed and support `Range` requests (answer `206 Partial Content`), so downloads can resume and video players can seek. The answer has the right `Content-Type` (`video/mp4`, `text/plain`, `image/jpeg` ...). A video is large (hundreds of MB): download it with a streaming client, not into memory.

### GET /meetings/{id}/transcript

`format` is `txt` (default), `json` or `srt`. It is the cleaned transcript: what the final video says, with times on the final video.

```
curl -H "Authorization: Bearer $KEY" "$BASE/api/v1/meetings/$ID/transcript?format=json"
```

```
{"api_version": 1, "meeting_id": "b1f0...", "timeline": "final", "meeting": "Internet of Things Meeting",
 "lines": [{"speaker": "Sam", "start": 12.4, "end": 18.9, "text": "Let's start with the battery budget."}]}
```

`txt` and `srt` come back as plain text.

### GET /youtube

Only the YouTube links, newest first, for every meeting you may see.

| Parameter | Meaning |
| --- | --- |
| `since` | ISO date or time of posting |
| `kind` | `full`, `short` or `topic` |
| `team` | A team key |
| `limit`, `cursor` | As for `/meetings` |

```
curl -H "Authorization: Bearer $KEY" "$BASE/api/v1/youtube?kind=short&limit=2"
```

```
{"api_version": 1,
 "videos": [{"kind": "short", "short": 1, "url": "https://youtube.com/shorts/Zx9Yw8Vv7Uu", "video_id": "Zx9Yw8Vv7Uu",
             "title": "Why sensors fail", "privacy": "public", "publish_at": null, "scheduled": false,
             "posted_at": "2026-11-04T10:00:00+00:00", "meeting_id": "b1f0...", "meeting_title": "Internet of Things Meeting (2026-11-03)",
             "team": {"key": "internet of things", "label": "FloLabs Internet of Things"}}],
 "next_cursor": null}
```

A video with `scheduled: true` is set to go public at `publish_at`; before that its link doesn't play for viewers.

## Limits

Every key has limits, so one runaway script can't hurt the service. The defaults:

| What | Default |
| --- | --- |
| JSON requests (everything except file downloads) | 60 per minute and 2,000 per day |
| File downloads | 20 per hour, 2 at the same time |
| Download volume | 50 GB per day, counted from the bytes really sent (a `Range` request counts only what it sends) |
| Wrong keys from one IP address | 20 in 10 minutes, then that address is blocked for 15 minutes (even with a good key) |

We can change the three per-key numbers (requests per minute, downloads per hour, GB per day) for your key, and restrict it to your server's IP addresses.

Every answer carries these headers:

- `X-RateLimit-Limit`: your limit for this kind of request (per minute for JSON, per hour for downloads)
- `X-RateLimit-Remaining`: how many are left right now
- `X-RateLimit-Reset`: seconds until the allowance is full again

When you go over, the answer is `429` with a `Retry-After` header (seconds) and a JSON body:

```
HTTP/1.1 429 Too Many Requests
Retry-After: 12
X-RateLimit-Remaining: 0

{"detail": {"error_code": "rate_limited", "message": "too many requests per minute"}}
```

`error_code` tells you which limit: `rate_limited` (per minute), `daily_limit`, `download_limit` (per hour), `too_many_downloads` (2 at once), `volume_limit` (GB per day), `too_many_failures` (blocked address).

How to behave:

- On `429`, stop and wait `Retry-After` seconds; don't retry in a tight loop. Back off longer if it happens again.
- Poll with `since=<last time you looked>` instead of reading everything, or use push notices.
- Download each file once, one or two at a time. Resume a broken download with `Range` instead of starting again.
- Answers are never cached by us (`Cache-Control: no-store`); downloads come as attachments.
- Calls from an address outside your key's allowlist get `403`.
- We keep an audit log of requests (time, key name, IP address, path, status, bytes) for 30 days. Your key itself is never logged.

If you think your key leaked, tell us; we replace it ("rotate") and the old one stops working immediately.

## Pagination

List answers hold at most `limit` items and a `next_cursor`. When it is not `null`, call again with `cursor=<that value>` and the same other parameters. Stop when `next_cursor` is `null`. Treat the cursor as opaque text.

## Errors

| Status | Meaning | What to do |
| --- | --- | --- |
| 401 | Key missing, wrong or revoked | Check the header; ask us for a new key |
| 404 `not_found` | No such meeting or file, **or you have no access to it** (we don't say which) | Check the id from `/meetings` |
| 404 `files_removed` | The files of that meeting were removed (retention); the message says so | Use the YouTube links from `/meetings/{id}` |
| 400 | Bad `since` or `cursor` | Fix the request |
| 403 `ip_not_allowed` | Your key is limited to certain IP addresses and this request came from another | Call from the allowed server, or ask us to change the list |
| 422 `bad_request` | A parameter is invalid (for example `limit=0`) | Fix the request |
| 429 | Rate limit hit | Wait the number of seconds in `Retry-After`, then retry |
| 500 `internal` | Our server had a problem (no details are sent) | Retry later with a pause |

Errors look like `{"detail": {"error_code": "files_removed", "message": "files removed by the retention policy; YouTube links are still in /api/v1/meetings/{id}"}}`.

Limits are described in the Limits section above.

## Push notices (optional)

Instead of polling, we can call your server. Tell us an `https://` URL; we give you a **signing secret** (starts with `whsec_`, shown once). When a meeting you may see is ready, or its full video is posted on YouTube, we send a `POST` with a JSON body:

```
{
  "event": "meeting.ready",
  "api_version": 1,
  "meeting_id": "b1f0c2d93a7e4c0f8a51d2e6c7b94a10",
  "title": "Internet of Things Meeting (2026-11-03)",
  "team": {"key": "internet of things", "label": "FloLabs Internet of Things"},
  "meeting_date": "2026-11-03",
  "duration_s": 1894.2,
  "links": {"meeting": "BASE/api/v1/meetings/b1f0...",
            "files": {"final.mp4": "BASE/api/v1/meetings/b1f0.../files/final.mp4"}},
  "youtube": {"full": null, "shorts": [], "topics": []}
}
```

Events: `meeting.ready` (editing finished), `meeting.youtube_posted` (the full video is on YouTube; same body with the link in `youtube.full`) and `test` (sent when we press "Send test"). Headers: `X-HC-Event` (the event) and `X-HC-Signature: sha256=<hex>`, the HMAC-SHA256 of the **raw body bytes** with your signing secret. Always verify it before trusting a notice, and compare in constant time.

Answer with any 2xx within 10 seconds. Otherwise we retry after 1 minute, 10 minutes, 1 hour and 6 hours, then give up (you can still list meetings). A notice that you answered is never sent again, but make your handler safe to run twice anyway. Only the meetings your key may see are sent. Your URL must be on the public internet.

Python:

```
import hashlib, hmac

def valid(secret: str, raw_body: bytes, header: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header or "")
```

Node:

```
const crypto = require("crypto");

function valid(secret, rawBody, header) {
  const expected = "sha256=" + crypto.createHmac("sha256", secret).update(rawBody).digest("hex");
  const a = Buffer.from(expected), b = Buffer.from(header || "");
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}
```

Use the raw request body, not a re-serialized JSON object.

## FAQ

**Why can't I download a meeting's video any more?** We keep the videos on our server for a limited time (the retention window). After that the files are removed, you get a `files_removed` answer, and `files_available` is `false`. The meeting stays in every list, and its title, texts and YouTube links stay forever (as long as the video is on YouTube). Only of a private meeting the texts (description and chapters) are not kept after that. Download what you need within the window, or use the links.

**Why don't I see a meeting I know exists?** Your key only sees the teams we ticked for it. A meeting you may not see answers `404`, same as a meeting that doesn't exist. Ask us to add the team.

**Do I see private meetings?** No, unless we turned that on for your key. Meetings of teams we don't post publicly, and meetings we keep off YouTube, are hidden.

**Is a meeting's id stable?** Yes. Use it as your key for the meeting.

**How do I check a download is intact?** Compare its SHA-256 with `sha256` in the `files` list.

**Can I change anything?** No, the API is read-only.
