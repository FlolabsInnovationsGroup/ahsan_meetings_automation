# Deploying Highlight Cutter on AWS

One EC2 instance running two containers:

```
Internet ──HTTPS──> Caddy (TLS certificate + password) ──> app (FastAPI, 1 worker)
                                                            │
                         EBS disk: data/ (videos, jobs) ────┘
                         Docker volume: model cache (WhisperX / pyannote weights)
```

No database server is needed: job state is JSON files under `data/jobs/`,
and what must outlive the jobs (the list of videos on YouTube, the uploads in
flight, the autopilot's meetings, the Zoom account list) is small text files
under `data/state/`, copied to `data/state-backup/` after every change and away
from the server once a day (see "Backup").

## What you need before starting

- An AWS account with permission to create EC2 instances, security groups and Elastic IPs.
- An LLM key for the keep/cut decisions: `ANTHROPIC_API_KEY` (default,
  `LLM_PROVIDER=anthropic`) or `GEMINI_API_KEY` (`LLM_PROVIDER=gemini`).
- `HF_TOKEN` (only if you will process recordings **without** an attached
  `.vtt`/`.srt` transcript; see README for the 3 gated models to accept).
- A domain or subdomain you can point at the server (for example
  `cutter.example.com`). No domain? Use the free `sslip.io` name
  for the server's IP (step 6).

## 1. Budget alarm (do this first)

AWS console > **Billing and Cost Management > Budgets > Create budget** >
"Monthly cost budget", set an amount, add your email. You get an email
before the bill surprises anyone.

## 2. Launch the instance

AWS console > **EC2 > Launch instance**:

| Setting | Value |
|---|---|
| Region | `eu-central-1` (Frankfurt) or whichever region the team already uses |
| Name | `highlight-cutter` |
| AMI | Ubuntu Server 24.04 LTS (x86_64) |
| Instance type | `t3.large` (2 vCPU, 8 GB RAM). `t3.medium` (4 GB) also works: the setup script adds swap, WhisperX just runs slower |
| Key pair | Create one, download the `.pem`, keep it safe |
| Storage | 30 GB **gp3**. Recordings are deleted once published, so the disk only holds the system, the Docker image, model weights and the meetings currently in progress. EBS volumes can be enlarged later without downtime, never shrunk |

Network settings > **Create security group** with these inbound rules:

| Type | Port | Source |
|---|---|---|
| SSH | 22 | **My IP** to start (see "Team SSH access" to open it safely for a team) |
| HTTP | 80 | Anywhere (needed for the certificate and the redirect to HTTPS) |
| HTTPS | 443 | Anywhere |

Note on `t3` instances: they are "burstable". Jobs that run WhisperX use a lot
of CPU for long stretches, which on `t3` costs extra CPU credits. If you
mostly upload Zoom recordings **with** their `.vtt` transcript, WhisperX is
skipped and CPU use stays low. If most jobs need WhisperX, consider `m7i.large`.

## 3. Give it a fixed IP

EC2 > **Elastic IPs > Allocate** > then **Associate** it with the instance.
Without this the IP changes every time the instance stops.

## 4. Point the domain

At your DNS provider, add an **A record**: `cutter` > the Elastic IP.
Wait until `nslookup cutter.yourdomain.com` returns that IP.

## 5. Install

The repo is private, so the server needs its own read-only key
(a GitHub "deploy key"; it can read this one repo and nothing else):

```bash
ssh -i your-key.pem ubuntu@ELASTIC_IP
ssh-keygen -t ed25519 -C "highlight-cutter-ec2" -N "" -f ~/.ssh/id_ed25519
cat ~/.ssh/id_ed25519.pub
```

On GitHub: repo **Settings > Deploy keys > Add deploy key**, paste the
output, leave "Allow write access" **unchecked**. Then on the server:

```bash
git clone git@github.com:FlolabsInnovationsGroup/ahsan_meetings_automation.git
cd ahsan_meetings_automation
sudo bash deploy/setup-ec2.sh
exit            # log out and back in so docker works without sudo
```

`setup-ec2.sh` installs Docker, adds swap if RAM < 8 GB, creates `data/`
owned by the container user, schedules a daily cleanup of loose uploads older
than 3 days (`sudo RETENTION_DAYS=7 bash deploy/setup-ec2.sh` to change it), and
turns on automatic security updates. Finished jobs are deleted by the app alone,
after the hours chosen on the page ("Delete finished jobs after").

## 6. Configure secrets

```bash
ssh -i your-key.pem ubuntu@ELASTIC_IP
cd ahsan_meetings_automation

cp .env.example .env
nano .env                       # LLM_PROVIDER + its key, HF_TOKEN, YouTube settings. Keep FFMPEG_BIN=ffmpeg
chmod 600 .env

cp deploy/caddy.env.example deploy/caddy.env
docker run --rm caddy:2.11.9 caddy hash-password --plaintext 'CHOOSE-A-STRONG-PASSWORD'
nano deploy/caddy.env           # DOMAIN, BASIC_AUTH_USER, paste the hash in single quotes
chmod 600 deploy/caddy.env
```

No domain yet: set `DOMAIN` to the IP with dashes plus `.sslip.io`, e.g.
`3-121-45-67.sslip.io`. Caddy still gets a real HTTPS certificate for it.

`.env` and `deploy/caddy.env` are gitignored. Never commit them.

## 7. Start

```bash
docker compose up -d --build    # first build: roughly 10-20 minutes
docker compose ps               # app should become "healthy"
docker compose logs -f caddy    # watch for "certificate obtained successfully"
```

Open `https://YOUR_DOMAIN`, log in with the user and password from step 6.

The first job that runs WhisperX downloads 1-2 GB of model weights; later
jobs reuse them from the `model-cache` volume.

## Publishing to YouTube

When a cut is done, the page shows **Publish to YouTube**. Choose the full
video, any of its shorts, or both; edit each title and description; pick the
visibility (Private by default). The shorts go up first, each saying where
its clip plays in the full video ("This clip starts at 01:50 in the full
video."), then the full video goes up with its chapters and a list of the
shorts with links. Shorts can also be posted alone.

"Remove the files from the server once everything is published" is on by
default: after the full video and every short are on the channel, the
recording, the cut, the shorts, the zip and the transcripts are deleted from
the server; only the small job record with the YouTube links stays. Nothing is
deleted while something is still to post or failed.

The server uploads with its own long-lived access to the company channel,
set up once. Anyone who knows the site password can publish to the channel,
so share that password only with people allowed to post.

### One-time setup (about 15 minutes)

Use the Google account that owns or manages the company YouTube channel.

1. **Google Cloud project.** console.cloud.google.com > project picker >
   **New project**, name it `flolabs-highlight-cutter`.
2. **Enable the API.** APIs & Services > Library > **YouTube Data API v3**
   > Enable.
3. **Consent screen.** Google Auth Platform (or "OAuth consent screen"):
   - If the channel's Google account belongs to your Google Workspace
     domain, choose **Internal**. No Google review needed.
   - Otherwise choose **External**, then set the publishing status to
     **In production**. Leave it in "Testing" and the connection silently
     expires every 7 days. Google shows an "unverified app" warning during
     the one-time sign-in; continue via "Advanced".
4. **OAuth client.** Credentials > Create credentials > **OAuth client ID**
   > Application type **Web application** > Authorized redirect URIs:
   `https://YOUR_DOMAIN/youtube/callback`. Copy the client ID and secret.
   Google needs a real domain here; an `sslip.io` name may be rejected.
5. **Server.** Add to `.env` and recreate the app container:
   ```bash
   YOUTUBE_CLIENT_ID=...apps.googleusercontent.com
   YOUTUBE_CLIENT_SECRET=...
   PUBLIC_BASE_URL=https://YOUR_DOMAIN
   ```
   ```bash
   docker compose up -d
   ```
6. **Connect.** Open the site, finish a cut, click **Connect YouTube
   channel**, sign in, pick the company channel if Google asks which one,
   and allow access. The page shows "Channel: ..." when it worked.

The access token is stored in `data/youtube_token.json` (readable only by
the app). "Disconnect" on the page removes it.

### Limits to know

- Google's quota allows roughly 100 uploads per day per project. A meeting is
  one upload for the full video plus one per short (4 by default), plenty.
- A short is an ordinary upload: YouTube treats a video as a Short when it is
  vertical or square and up to 3 minutes, and ours are 1080x1920 and at most
  60 seconds. Nothing else marks it.
- The app only asks Google for permission to upload (and to read the channel's
  name), so it cannot edit a video after uploading it. That is why the shorts
  go first: the full video's description is written once, with their links in
  it. A short posted after the full video is not in that list; the page shows
  the list to paste into the description in YouTube Studio.
- Links in a Short's own description are not clickable (YouTube turned that
  off in 2023). To give a Short a clickable link, set its "Related video" to
  the full video in YouTube Studio; the API cannot do that.
- Google used to lock videos uploaded through unaudited API projects to
  Private. Its current documentation says this no longer applies. Check the
  first upload: if YouTube Studio shows it locked to Private, request an API
  audit for the project (YouTube API Services > audit form).
- If uploads start failing with "connection expired", reconnect the channel
  from the page.

## Importing from Zoom

The "From Zoom" tab lists the cloud recordings of the company Zoom account and
imports one with its Zoom transcript (no WhisperX, low CPU).

1. marketplace.zoom.us > Develop > **Server-to-Server OAuth** app, activated.
2. Scopes: `cloud_recording:read:list_user_recordings:admin`,
   `cloud_recording:read:list_recording_files:admin` and
   `cloud_recording:read:recording:admin`; for the autopilot also
   `meeting:read:list_meetings:admin` (it reads the meeting schedule).
3. In `.env`: `ZOOM_ACCOUNT_ID`, `ZOOM_CLIENT_ID`, `ZOOM_CLIENT_SECRET`.
4. Check it from the repo folder: `python3 deploy/zoom-check.py`, then
   `docker compose up -d` to load the new values.

The Zoom tab's dropdown lists the accounts (the first one added, or
`ZOOM_DEFAULT_EMAIL` in `.env`, is the default; "Add a new email…" adds one for everyone). A meeting already on
YouTube has a green Process button with "Posted" (or "Partly posted" when
only some shorts are) under it. Turn on **Create audio transcript** under
Zoom Settings > Recording > Cloud recording so new meetings get one.
Nothing is deleted from Zoom; the copy on this server is removed after
publishing, like any other job.

## Autopilot

Every new recording of the accounts ticked **Autopilot** under the Zoom tab
(the default account, on a server that has one) is processed and posted without anyone pressing a button:

1. It waits for Zoom's own transcript, up to `AUTOPILOT_TRANSCRIPT_WAIT_HOURS`
   (10) after the meeting ends; after that the server transcribes it with
   WhisperX (needs `HF_TOKEN`; such a job may run `ASR_JOB_MAX_WALL_S`, 13 h).
2. It processes one meeting at a time, and never while another job runs.
3. It posts the shorts, then the full video (listing the shorts), as
   `AUTOPILOT_PRIVACY` (public), with the suggested titles and descriptions.
4. A failed meeting is tried again after about 30 min, 2 h and 6 h, then
   shows "needs attention" in the side panel with a Retry button. A retry
   carries the same job on: the download, the transcript and the AI's picks are
   not paid for twice. A job a restart cut off starts again at once and uses up
   no attempt (the first three times).
5. When YouTube can't be reached, or its quota or sign-in is the trouble,
   posting is tried again every hour for a day before a person is asked.

One bad meeting never holds up the others: whatever goes wrong with it is
written on it, and the next one gets its turn.

It finds new recordings three ways: Zoom's webhook (at once), Zoom's meeting
schedule (15 minutes after a scheduled meeting ends) and a look every
`AUTOPILOT_CHECK_MINUTES` (30) while no job runs. Meetings recorded before the
day it was switched on (or `AUTOPILOT_START_AFTER`) are never posted by it.
Setting `AUTOPILOT_START_AFTER` to a past day posts the older meetings too:
look on the channel first, because the app only knows videos whose job
records were still on the server when this version started.

**Some meetings are never posted.** The side panel's "Never post" list starts
with Operations (Ops), Project Management (PM), Legal, HR and 1-to-1 meetings
(the words, and the Zoom IDs of the repeating ones). The autopilot skips any
meeting whose title has one of those as whole words, or whose Zoom ID is
listed, and says why. "PM" also catches a title like "Demo at 5 PM". It holds
while the autopilot is paused too. The entries of those five groups are fixed:
the page asks a person to type each one that is to come off, and no other
program can take them off. To post a meeting after all, take its entry off the
list and press "Post it after all".

The IDs and the Zoom accounts are this server's own settings, never in the code: the
repo is public. A server that was updated from a release that still had them takes them
over at its first start (from its own copy of the repo's history, `autopilot/carry_over.py`),
and the page says so if that did not work. `NEVER_POST_ZOOM_IDS` in `.env` adds more fixed ones.
Until it worked the autopilot starts and posts nothing and other programs get nothing, because
a renamed meeting could not be recognised. That ends when the IDs are in `NEVER_POST_ZOOM_IDS`
(then restart the app), when a later start finds them, or when a person presses "The list is
complete" on the page.

**Before the repo's public history is cleaned** (rewritten, or cloned afresh or shallow on the
server): let the server start once with this release and see that the page shows no "could not
take over" problem, or put `NEVER_POST_ZOOM_IDS` and `ZOOM_DEFAULT_EMAIL` into `.env` first.

**What must not be on the channel comes down again.** Every five minutes the app
looks at the videos it posted. One whose meeting is now on the never-post list,
or whose team is set to Never, is made private and loses its time to go public,
whatever the publishing settings say (it needs the "change videos" permission of
the YouTube connection). It does this for videos posted in the last 30 days
(`pull_back_days`, Publishing panel; 0 = no limit); an older one is left as it
is and listed at the top of the side panel for a person to make private in
YouTube Studio. When a change can't be done, or YouTube does not show a new video
yet, the panel says so, with the reason, until it is done. The panel also lists
what the app made private; such a video stays private when the meeting is
allowed again.

**Settings.** Everything below is changed on the page, in the side panel under
"Publishing" ("Find a setting" looks through all of them; "All settings" also shows the
technical ones). Pressing Save sends only what you changed. When somebody else, the chat or
another program changed the same setting since you opened the page, nothing is saved and
the page says who and when. "Your choices" lists the decisions that are yours, the ones you
have not looked at first; until you choose, the recommended value counts. "What changed"
lists every change with who made it, and takes back settings, teams, notes and skipped
meetings with Undo; when that makes something public again or may cost more, it asks first.
A meeting that is being edited keeps the settings it started with, except for what is
private: there the newest choice always counts.

These used to be lines in `.env`. What stands there is still the starting value, so nothing
changes with the update; a value saved on the page wins over it:

| Setting | Default | `.env` | What it does |
|---|---|---|---|
| What is worth showing (`highlights_criteria`) | see the page | `HIGHLIGHTS_CRITERIA` | In your own words, for the AI that scores each moment |
| What makes a good Short (`shorts_criteria`) | see the page | `SHORTS_CRITERIA` | The same for Shorts |
| Kinds of moments Shorts are taken from first (`shorts_categories`) | concept, architecture, feature, insight | `SHORTS_CATEGORIES` | Others need a higher score |
| Shortest and longest Short (`shorts_min_s`, `shorts_max_s`) | 20 s (5-60), 60 s (15-180) | `SHORTS_MIN_S`, `SHORTS_MAX_S` | The end card counts |
| Length of the highlights (`highlights_target_s`) | 300 s (0-900) | `HIGHLIGHTS_TARGET_S` | The best moments at the start of the full video |
| Most of the meeting they may take (`highlights_max_fraction`) | 0.3 (0.05-1) | `HIGHLIGHTS_MAX_FRACTION` | |
| Fewest highlights (`highlights_min_s`) | 60 s (0-900) | `HIGHLIGHTS_MIN_S` | With less there are none |
| Lowest place a moment may have (`highlights_min_score`) | 5 (0-10) | `HIGHLIGHTS_MIN_SCORE` | By rank in its own meeting |
| Most of the highlights that may be funny (`highlights_max_funny_share`) | 0.34 (0-1) | `HIGHLIGHTS_MAX_FUNNY_SHARE` | |
| Also make the highlights as a file of their own (`highlights_file_enabled`) | on | `HIGHLIGHTS_FILE_ENABLED` | A few minutes of work more when the full video does not start with them |
| Intro and outro clips (`intro_outro_enabled`) | on | `INTRO_OUTRO_ENABLED` | The box on the upload form starts the same |
| Chapters (`chapters_enabled`) | on | `CHAPTERS_ENABLED` | |
| Title card after the highlights (`title_card_s`) | 2 s (0-10) | `TITLE_CARD_S` | 0 = none |
| Soft dissolves, and their length (`transitions_enabled`, `transition_target_s`) | on, 0.5 s (0.1-1.5) | `TRANSITIONS_ENABLED`, `TRANSITION_TARGET_S` | Off = hard cuts |
| Shorten long pauses, and from when (`silence_cut_enabled`, `silence_min_s`) | on, 1 s (0.6-10) | `SILENCE_CUT_ENABLED`, `SILENCE_MIN_S` | |
| Fewest words that make a meeting (`content_min_words`) | 200 (0-5000) | `CONTENT_MIN_WORDS` | Fewer = an empty room, never posted |
| How the autopilot posts (`autopilot_privacy`) | `public` | `AUTOPILOT_PRIVACY` | `public`, `unlisted` or `private`, for new uploads only |
| Look for new recordings every (`autopilot_check_minutes`) | 30 minutes (5-1440) | `AUTOPILOT_CHECK_MINUTES` | |
| Wait for Zoom's transcript (`autopilot_transcript_wait_hours`) | 10 hours (0-72) | `AUTOPILOT_TRANSCRIPT_WAIT_HOURS` | Then the server writes it itself |
| Try a failed meeting again (`autopilot_max_retries`) | 3 times (0-10) | `AUTOPILOT_MAX_RETRIES` | |
| Time zone of the team (`local_timezone`) | Asia/Karachi | `LOCAL_TIMEZONE` | Release hours, days and dates in names |
| Delete finished jobs after (`job_retention_hours`) | 30 hours (0-8760) | `JOB_RETENTION_HOURS` | 0 = never |

The AI model stays `ANTHROPIC_MODEL` as long as "AI model that cuts the meetings"
(`ai_model`) says "As set up on the server". Keys, folders, disk limits and the time limits
of the programs stay in `.env`.

These were fixed in the program:

| Setting | Default | What it does |
|---|---|---|
| Waits between the tries (`autopilot_retry_minutes`) | 30, 120, 360 minutes | The last one counts for every further try |
| Company name on the videos (`brand_name`) | FloLabs | Before the team in every title, on designed thumbnails and end cards, and the last search tag. Empty = none |
| The company's hashtag (`brand_hashtag`) | #FloLabs | Always the last one. Empty = none |
| Hashtags by field (`field_hashtags`) | 14 lines, such as `robotics, robot: #Robotics #Engineering` | The first line that fits a team's name counts; the line with `*` is for a team no line fits and that has no hashtags on the Teams page. A team's own hashtags come before these |
| Name of our caption track (`caption_track_name`) | English (FloLabs) | What a viewer sees in YouTube's list of subtitles |
| Lines of every description (`desc_meeting`, `desc_also`, `desc_from_meeting`, `desc_full_meeting`, `desc_from_full`, `desc_clip_starts`, `desc_whole_topic`, `desc_shorts_heading`) | "From the {team} team meeting of {day}." and so on | What stands in braces is filled in. Empty = the line is left out |
| The AI's descriptions: length, two headings, words to avoid (`ai_desc_length`, `ai_desc_covers`, `ai_desc_takeaways`, `ai_desc_avoid`) | `long`, "What we cover:", "Key takeaways:", eleven words | An empty heading leaves its list out |
| Sentence about the company in every description (`brand_line`) | "A real R&D team meeting from ..." | Empty = none |
| Description of new playlists (`playlist_description`) | "Real R&D team meetings from ..." | Playlists that exist keep theirs |
| Headline on the end card (`end_card_headline`) | Watch the full meeting | |
| Line under the arrow on the end card (`end_card_line`) | Full meeting on our channel | Empty = none. Promise no link unless you set the related video by hand in YouTube Studio |
| Tell YouTube that videos hold altered or synthetic content (`altered_content`) | off | On: YouTube labels every new video |
| Videos are made for children (`made_for_kids`) | off | |
| Settings another program may change (`outside_allowed_keys`) | 11 of them: title style, Shorts style, hook card, thumbnails, hashtags, two score bars, captions in a reel, what Shorts open on, what a full video starts with, where its intro plays | Everything else it can only propose. Privacy, costs, models, teams, visibility and the checks can never be put on this list |
| Let other programs run tests (`outside_tests`) | off | A test gives half of the next videos one value of a setting and half another. Only settings on the list above can be tested, one at a time for Shorts, topic videos and full videos. The page shows them under "Tests running", with Stop; changing the tested setting, taking it off the list or switching this off ends them. A video keeps the side it has |
| Keep the list of changes (`audit_keep_days`) | 730 days (30-3650) | `data/state/audit.jsonl`. Your private words are never written into it |

These say which numbers are read from YouTube once a day (they need the connection with every box ticked):

| Setting | Default | What it does |
|---|---|---|
| How often videos are shown and clicked (`views_reach`) | on | Orders YouTube's daily bulk reports once and reads the new files. The numbers begin on the day this is on for the first time, with the 30 days before. The YouTube Reporting API must be turned on in the Google Cloud project |
| Where viewers come from (`views_search_terms`) | on | The ways that led to each video, the words people had searched for (kept 30 days), subscribed or not, and the formats |
| Days after which the viewing curve is read (`views_retention_days`) | 3, 7, 28 (up to 5 numbers, 0-90) | At which second people leave. 0 alone = never |

When YouTube was disconnected or not read for 30 days its numbers are deleted, as its rules say.
What we wrote down ourselves about our videos (team, look, hook, title style, side of a test) stays.

How a video starts:

| Setting | Default | What it does |
|---|---|---|
| What a full video starts with (`full_opening`) | the highlights | Or only the best moment (15 to 30 seconds, then the title card, then the meeting), or nothing. No AI is asked for it |
| Longest best moment at the start (`full_opening_seconds`) | 30 s (15-30) | |
| Where the intro clip plays (`full_intro`) | first | Or after the opening, or not at all |
| What Shorts and topic videos open on (`reel_opening`) | auto: the line the AI scored best | Or a claim, or the question that is answered, when there is one |

How a reel looks. Under "Reel look" the page shows a sample as it is now, with the part shaded
that YouTube, Instagram, Facebook, TikTok or LinkedIn cover with their own buttons:

| Setting | Default | What it does |
|---|---|---|
| Part of the picture that is used (`reel_safe_area`) | safe in all five apps: nothing to read below 1248 of 1920 | `youtube` uses the picture down to 1440, which the other apps cover |
| Colours (`reel_colours`) | FloLabs: navy and orange | Or blue, green or plum, on white |
| Captions in a reel (`reel_caption_style`) | phrases | Or phrases with the spoken word in colour, or one to three large words. Where it is not sure when a word is said, it is always a phrase |
| Caption size and longest caption (`reel_caption_px`, `reel_caption_chars`) | 58 (40-76), 34 characters (16-44) | None is gone in less than 0.7 seconds: short ones join |
| Height of the speaker (`reel_speaker_height_px`) | 560 of 1920 (400-640) | A higher one leaves less room for the drawings |
| Most drawings in a reel (`reel_max_boards`) | 6 (1-8) | |
| How long the last line shows (`reel_takeaway_seconds`) | 2.4 s (0-5) | 0 = none |
| Most cuts in ten seconds (`reel_max_cuts_per_10s`) | 3 (1-10) | Above it the shortest pieces that were cut out go back in; never something private |
| Size of the speaker after a cut (`reel_cut_zoom_pct`) | 108% (100-120) | Hides the jump: the size changes at each cut and the head stays in place. 100 = never |

What is kept on the server, and how long (side panel):

| Setting | Default | What it does |
|---|---|---|
| Take down videos posted in the last (days) (`pull_back_days`) | 30 days | How far back a video of a private meeting is made private by itself; older ones are listed for you. 0 = no limit |
| Delete finished jobs after (`job_retention_hours`) | `JOB_RETENTION_HOURS` | The one rule for finished jobs; 0 = never. `deploy/cleanup.sh` deletes no jobs |
| Keep the videos of a meeting that waits for you (`held_keep_days`) | 14 days | Meetings that need attention and Shorts kept back for a person stay this long. Only a full disk removes them sooner, after everything else |
| Days a finished meeting stays on the autopilot's list (`autopilot_history_days`) | 60 days | Then it moves to `data/state/autopilot.history.jsonl` |
| Keep every Short for other apps (`reel_keep_days`) | 30 days (1-120) | Each Short, its captions and its version without the YouTube card stay in `data/reels/` this long after the edit, also when the job's own files are deleted |
| Most space for kept Shorts (`reel_shelf_gb`) | 8 GB (1-40) | Above it the oldest ones another app already fetched go first. An almost full disk takes Shorts off, too, before it touches a meeting that waits for you |
| Warn when the last backup is older than (`backup_warn_hours`) | 30 hours (0-336) | A backup counts when it has left this server. "The server" in the side panel then says so; 0 = never |
| Join the hub again every (`buddy_rejoin_minutes`) | 60 minutes | In case the hub lost its list |

**What is remembered for good.** Every finished meeting, its Shorts and its videos
with their links are written to `data/state/archive.sqlite`, which no clean-up
touches (a copy is made every day in `data/state-backup/`). At the first start it
is filled from the jobs that are still there, the upload list and the views
database. "All meetings so far" in the side panel searches every meeting that was
posted or skipped, with the reason. Of a meeting on the never-post list only the names,
dates and links are written down: no spoken words, topics, chapters or descriptions,
and what was kept before it came on the list is taken out.

**When a meeting gets a reel, and when it does not.** A moment becomes a Short only
when the AI itself scored it high enough; its rank among the meeting's other
moments only decides the order. The AI that plans the reel may still turn it down
(a stranger could not follow it, or it is only news about who did what): then the
next best moment is tried. "No reel this time" is a normal result. The reason is
shown in the job, in the autopilot's list, in "All meetings so far" and in the
report. A reel opens on words that stand on their own and ends on a full sentence,
and a number or a name that nobody said never gets onto the picture or into a
title. Publishing panel, "What is posted":

| Setting | Default | What it does |
|---|---|---|
| How strict the bar for a Short is (`shorts_min_own_score`) | 7 (0-10) | The score a moment needs. Lower = more Shorts, higher = fewer and better |
| How well a Short must make sense without the meeting (`shorts_min_stands_alone`) | 7 (0-10) | The AI's mark for whether a stranger can follow the moment. It counts beside the bar above; 0 = not looked at |
| The same for moments of other kinds (`shorts_min_stands_alone_other`) | 8 (0-10) | For example funny ones |
| Score a second reel needs (`second_reel_min_own_score`) | 8 (0-10) | A second reel is only made of a moment this good... |
| How well a second reel must make sense without the meeting (`second_reel_min_stands_alone`) | 8 (0-10) | |
| Score and mark a long Short needs (`shorts_long_min_score`) | 8 (0-10) | Group "Shorts look": both the score and the mark for making sense alone |
| How well the best moment of a topic cut must make sense without the meeting (`topic_min_stands_alone`) | 6 (0-10) | Group "Topic cuts" |
| Score a topic cut needs when its best moment is only for the team (`topic_outsider_min_score`) | 8 (0-10) | Group "Topic cuts" |
| How far the second reel may be behind the first (`second_reel_max_gap`) | 1 point (0-10) | ...and about as good as the first |
| When the AI says a meeting has no reel in it (`reel_no_plan`) | `skip` | `skip`: no reel, and the reason. `plain`: a reel of the best moment without drawings |
| Moments tried for one reel (`reel_max_tries`) | 3 (1-6) | One short AI call each |
| When a reel hardly shows its speaker (`reel_low_camera`) | `warn` | `warn`: posted, with a note. `hold`: it waits for a person, and other apps do not get it until it is on YouTube |
| Hardly shows its speaker means less than (`reel_min_on_camera_pct`) | 30 % (0-100) | The share of the reel in which the speaker can be seen; reels that show the shared screen don't count; 0 = never |
| Smallest camera box to show in a reel (`reel_min_face_px`) | 180 pixels (60-640) | A smaller one is not enlarged: the voice is drawn instead |
| Hold when the AI kept nothing (`hold_nothing_kept`) | on | The video is then the whole uncut recording, so a person looks first |
| Hold when more than this was cut out (`hold_over_removed_pct`) | 85 % (0-100) | The share of what was said; pauses don't count; 0 = never hold |

**Names and terms.** "Names and terms" in the side panel is a list of how a name is
heard and how it is written, for every team or for one. It is used on each new
transcript before anything is made from it. Words in published titles and Shorts
that look like names and that nobody has settled are listed there: press "Yes, it's
right" or correct them. The list is in `data/state/glossary.json`, never in git; a
meeting that was already edited keeps its words.

**Private things said aloud.** In every meeting the AI marks the lines a company
would not say in public, and rules look for amounts of money, passwords and keys,
addresses, phone numbers and your own private words. A marked line goes with the
rest of its sentence, out of the full video, the highlights, the Shorts, the topic
cut, the caption track, the titles and descriptions, and the words other programs
get. The job's page lists each one under "Private lines", with why. "This was fine"
or "Private: cut it out" counts for that meeting only; "Make the videos again with
your answers" uses what the AI already said, so it costs next to nothing. It works
until something of the meeting is on YouTube. After "Private: cut it out" nothing of
the meeting is posted, not by "Post it after all" and not by the Publish button,
until the videos are made again without the line or you take the answer back; what is
already on YouTube you take down there yourself. Only what is said is checked: a shared
screen can still show something private. Publishing panel, "Private things said aloud":

| Setting | Default | What it does |
|---|---|---|
| Lines a company would not say in public (`privacy_mode`) | `cut` | `cut`: taken out everywhere. `warn`: they stay in and are only listed. `off`: nobody looks |
| When a line may be private, but it is not sure (`privacy_unsure`) | `hold` | `hold`: the meeting waits for your answer, and the line stays out of the highlights and Shorts. `cut`: taken out too. `keep`: let through |
| Private: clients, money, pay, health, complaints, passwords, addresses, what somebody asks not to share (`privacy_clients`, `privacy_money`, `privacy_pay`, `privacy_health`, `privacy_people`, `privacy_logins`, `privacy_contacts`, `privacy_asked`) | on | One switch per kind. Money means every amount, also a public price |
| Your own private words (`private_words`) | empty | Names of clients and projects. Kept in `data/state`, never in git |
| Seconds cut away around a private line (`privacy_margin_s`) | 0.3 (0-2) | The times of words are estimates; the margin makes sure no half word is left |

**Second opinion on reels.** Before a reel is rendered another AI call reads only
what a stranger would hear and see, and marks it. The same is done for the first
minute of a topic cut. The verdict stands under the Short on the job's page. A call
that fails means "not asked", never a stop. Publishing panel:

| Setting | Default | What it does |
|---|---|---|
| A second AI that judges every reel (`critic_mode`) | `advise` | `advise`: only shown. `decide`: a reel it turns down is cut tighter or replaced by the next best moment, and a topic cut with a bad start is not made. `off`: nobody asks it |
| Marks a reel needs (`critic_pass_pct`) | 70 % (0-100) | The weighted share of all marks |
| Lowest mark for the opening, standing alone and the payoff (`critic_min_part`) | 3 (0-4) | Under it in one of the three it does not pass |
| Weights (`critic_weight_opening`, `_alone`, `_payoff`, `_takeaway`, `_concrete`) | 25, 25, 20, 15, 15 | Only the proportions matter |
| Most second opinions per meeting (`critic_max_calls`) | 4 | Reels and topic cuts together |

**Your ratings.** Under each Short on the job's page, and in "Your view of the reels" in
the side panel, say "Good" or "Not good" with a reason. It is kept with the reel for
good. The last few good and not good ones are shown to the AI when it picks the moments
of the next meetings, never one of a meeting that may not be shared. The panel says how
often the second opinion agreed with you, and after enough ratings offers to let it
decide. Publishing panel, "Your ratings of the reels":

| Setting | Default | What it does |
|---|---|---|
| Show the AI which reels you liked (`use_ratings`) | on | Off: the ratings are only kept |
| How many of each (`ratings_examples`) | 3 (0-10) | Good ones and not good ones |
| Rated reels before the second opinion may be trusted (`ratings_for_critic`) | 30 (5-500) | From then on the panel can offer to let it decide... |
| Much like you means it agreed on (`ratings_agree_pct`) | 75% (50-100) | ...when it agreed with you on this many of them |

**Where the cuts are made.** The times in a transcript are estimates, so every cut of
the full video, the topic cut and the Shorts moves to the quietest spot near it, and a
kept part starts a moment before the voice. A private line is only ever cut wider.
Publishing panel:

| Setting | Default | What it does |
|---|---|---|
| How far a cut may move (`cut_search_s`) | 0.4 s (0-1) | 0 = cut exactly at the transcript's times |
| Quiet kept before and after speech (`cut_lead_in_s`) | 0.12 s (0-0.4) | |
| The same between two words inside a reel (`reel_cut_search_s`) | 0.12 s (0-0.3) | Word times are measured there, so a cut moves less |
| How sure a word's time must be to cut beside it (`reel_cut_min_confidence`) | 0.3 (0-1) | Less sure: the cut goes to the end of the sentence |

**Checks of the finished videos.** Each Short and topic cut is looked at and listened to
once it is made; of the full video the key frames and the sound. A black picture, an empty first
frame, missing sound or a wrong kind of file is a fault, and so is a pause over the limit
between two words of a Short whose pauses are shortened; everything else is only a note. A Short
that starts or ends in a long pause is cut closer to the voice, not thrown away. A faulty Short
is made once more in the new look. What is black, still or silent in the recording itself is no
fault of a long video. A video that could not be checked goes out, with a note that says so. The
results are in the job's `quality.json` (its `state` is `pass`, `warn`, `hold`, `dropped` or
`unchecked`) and `manifest.json`, the notes on its page. Publishing panel, "Checks":

| Setting | Default | What it does |
|---|---|---|
| Check every finished video (`checks_on`) | on | |
| When a Short is faulty twice (`check_failed_short`) | `drop` | `drop`: thrown away, with the reason. `next`: the same, and the next best moment is tried (reels only; `reel_max_tries` at most). `hold`: it waits for a person. `warn`: posted, with a note |
| When a full or topic video is faulty (`check_failed_long`) | `hold` | `hold`: it waits for a person. `warn`: posted, with a note |
| Longest black picture (`check_black_s`; in a full video `check_full_black_s`) | 0.5 s (0.1-30); 10 s (1-600) | |
| Longest picture that does not move (`check_frozen_s`) | 3 s (1-60) | Only a note |
| Longest time without a voice (`check_gap_s`) | 1.2 s (0.5-30) | Longer between two words of a Short whose pauses are shortened: a fault. Everywhere else only a note |
| Off the chosen loudness (`check_loudness_lu`; full and topic videos `check_loudness_long_lu`) | 1 LU (0.5-10); 3 LU (0.5-20) | Only a note |
| Loudest peak (`check_peak_db`) | -1 dB (-6 to 3) | Only a note |
| Captions: shortest time, most characters a second, how many may be quicker (`check_caption_min_s`, `check_caption_cps`, `check_caption_pct`) | 0.7 s, 20, 10% | Only a note; captions are first joined or held longer |
| Cuts that may go through a word (`check_split_words_pct`) | 10% (0-100) | Only a note |

**What the AI may cost.** Three limits in dollars, each with its own switch; there is
no other limit in the program. Raising one or switching it off asks for a yes. Close
to a limit the extras stop one after the other: the second opinion, then designed
thumbnail cards and translations, then long descriptions. At the daily or monthly
limit no new meeting starts, and the page and the autopilot's list say why; a meeting
that is being edited is always finished. What was used stands in "AI costs". A model
without a price there cannot be counted, and the page says so. Publishing panel:

| Setting | Default | What it does |
|---|---|---|
| AI limit per month (`ai_monthly_cap_usd`, switch `ai_monthly_cap_on`) | $25, on | At the limit new meetings wait for the next month |
| AI limit per day (`ai_daily_cap_usd`, switch `ai_daily_cap_on`) | $4, on | At the limit new meetings wait until midnight, the team's time |
| AI limit per meeting (`ai_meeting_cap_usd`, switch `ai_meeting_cap_on`) | $1, on | Only stops the extras |
| Extras stop from (`ai_near_cap_pct`) | 70 % of a limit (0-100) | The second opinion stops here, the others follow until the limit |
| AI model that cuts the meetings (`ai_model`) | as in `.env` | The choices are Claude models with a known price; they count when `LLM_PROVIDER` is `anthropic` |
| AI model for reels, for the second opinion, for texts (`reel_model`, `critic_model`, `texts_model`) | the same | One model per job, if you like. The texts (chapters, descriptions, cards, translations) are a third of the cost, and code checks every line of them, so a cheap model is enough there |

The chat (the "Ask or change something" button on the page, and the Command Center's chat). It has a share
of the limits above, so asking questions never stops the videos. "Pause", yes, no and
the buttons work without the AI, also at the limit. Publishing panel, "Chat":

| Setting | Default | What it does |
|---|---|---|
| Chat (`chat_enabled`) | on | Off: only the pages work |
| Chat: model (`chat_model`) | Claude Sonnet 5.5 | One of the Claude models with a known price |
| Chat: limit per day (`chat_daily_cap_usd`, switch `chat_daily_cap_on`) | $0.50, on | At the limit the chat stops until tomorrow |
| Chat: limit per month (`chat_monthly_cap_usd`, switch `chat_monthly_cap_on`) | $5, on | At the limit the chat stops until the next month |
| Chat: steps per question (`chat_max_rounds`) | 6 (1-12) | How often it may look something up |
| Chat: length of an answer (`chat_max_output_tokens`) | 700 tokens (200-4000) | About 500 words |
| Chat: messages it remembers (`chat_history_turns`) | 12 (0-50) | What the AI reads again with each question |
| Chat: changes per message (`chat_max_changes_message`) | 5 (1-50) | Raising it asks for a yes |
| Chat: changes per hour (`chat_max_changes_hour`) | 30 (1-500) | Raising it asks for a yes |
| Chat: how long a question waits (`chat_confirm_minutes`) | 10 minutes (1-10) | Then a yes no longer counts |
| Chat: how long messages are kept (`chat_keep_days`) | 90 days (1-3650) | In `data/state/chat.json` |

What other apps in the buddy hub get (Publishing panel, "Buddy hub"):

| Setting | Default | What it does |
|---|---|---|
| Tell the hub what the AI cost every (`buddy_usage_minutes`) | 10 minutes (1-1440) | Only the model, the numbers and the job's id go along |
| Share the names of the people who spoke (`buddy_share_speaker_names`) | off | Off: only how many people spoke is shared, and no name stays in the archive. On: the names go along |
| Share the Shorts of Archive teams (`buddy_share_archive_reels`) | off | Off: Shorts of a team set to Archive (unlisted on YouTube) are not given to an app that posts in public |

Whether a Short may be used is checked again at every question and every
download. A Short counts as published only when YouTube itself says the video is
public, not when it is uploaded.

A row of `data/state/autopilot.json` that can't be read is set aside in
`autopilot.damaged.json`; the switch and every other meeting carry on.

**Nothing is posted twice.** Every upload is written down before it starts
(`data/state/uploads.jsonl`), with YouTube's upload link before the first
byte; one link can make only one video, so after a crash the upload is
finished through the same link instead of being sent again. A meeting has one
full video, and all its shorts come from one processing run. When the app
really can't tell whether a cut-off upload reached YouTube, it stops and asks
in the side panel ("It's on YouTube" / "Not there, upload again"). Pressing
Publish by hand goes through the same list, so a person can't double-post
either. `data/state/posted.jsonl` is the list of everything on the channel
(one line per video, readable in any text editor).

Turning it on:

1. In the Zoom app: add the `meeting:read:list_meetings:admin` scope. Under
   Feature > **Event Subscriptions** start a subscription with the endpoint
   `https://YOUR_DOMAIN/zoom/webhook` and the events "All recordings have
   completed" and "Recording transcript files have completed", and copy the
   app's **Secret Token** (don't press Validate yet).
2. In `.env`: `ZOOM_WEBHOOK_SECRET_TOKEN` (that token) and `HF_TOKEN` (for
   WhisperX). Leave
   `REQUIRE_NATIVE_TRANSCRIPT=true`: it still applies to jobs started by
   hand; the autopilot's own jobs may transcribe.
3. Load it: `docker compose up -d` (a plain `restart` doesn't re-read
   `.env`), and once, so Caddy lets Zoom reach the webhook without the site
   password: `docker compose up -d --force-recreate --no-deps caddy` (later
   updates do this by themselves when the Caddyfile changes).
4. Now press **Validate** in Zoom and save the subscription.
5. Press **Turn on** in the page's side panel (it asks to confirm). It then
   says "Autopilot is on", with the accounts it watches; Pause and Turn off
   are there too. The switch is saved on the server, so it stays on across
   restarts and updates.

Videos published before this version are added to the posted list at
startup from their job records; any whose job folder the daily cleanup had
already removed are not known to the app (look at the channel before
processing such an old meeting again).

## Backup

`deploy/backup-state.sh` runs every night. The databases (AI costs, views, the
archive) are copied with `python -m ledger.safe_copy`, which gives a whole copy
while the app writes. Where the copy goes:

- With the other services on the server, their backup does it: encrypted, with the
  keys and the `.env` files (`/opt/flobrain/buddy-hub/deploy/backup.sh`).
- On a server of its own: create a bucket, give the EC2 instance an IAM role
  allowing `s3:PutObject` on it, set `STATE_BACKUP_S3_URI=s3://BUCKET/highlight-cutter`
  in `.env`, and re-run `sudo bash deploy/setup-ec2.sh` once (it installs the AWS
  CLI and the cron job).
- Neither: the backup **fails**, and "The server" on the page says so.

Test it with `bash deploy/backup-state.sh`.

## The front door

Caddy (`deploy/Caddyfile`) is the front door of every service on this server and
waits for none of them. It asks for the password, and:

- tells the other services (`/hub`, `/social`, `/growth`) who is signed in. They
  believe it because of a secret, one for each: `FRONT_DOOR_SECRET_HUB`,
  `FRONT_DOOR_SECRET_SOCIAL` and `FRONT_DOOR_SECRET_GROWTH` in `deploy/caddy.env`, each the
  same value as `FRONT_DOOR_SECRET` in that service's own `.env`. Never use one value for
  two services: one of them could then pass itself off as a signed-in person at the other.
  Whatever name a browser sends is replaced, and the password stays here;
- takes at most 1 MB for them, 256 KB for Zoom's webhook and 4 GB for this app;
- writes who asked for what to `/data/access.log` (5 files of 20 MB), without sign-in
  codes and keys: `docker compose exec caddy tail -n 50 /data/access.log`.

After a change of `deploy/caddy.env`: `docker compose up -d --force-recreate --no-deps caddy`.

## Sharing the server's memory

When the processor is busy the app gives way to the other services, and when memory
runs out it is stopped before the databases are. Our own transcription runs in a
process of its own that goes first of all. A limit for the app is **off** until it is
measured, because one that is too low stops real jobs. "The server" on the page says
what the meetings of the last 30 days needed (`data/state/measured.jsonl`), and each
job says it under its result. After a long meeting with Zoom's transcript and one that
was transcribed here, set `EDITOR_MEM_LIMIT` a little above the most that was needed,
and `EDITOR_MEMSWAP_LIMIT` (memory and swap together), in `.env`; then `docker compose up -d`.

## How is it doing?

"The server" in the side panel says in words, and `GET /health` in numbers: when the
autopilot last looked at its list, when Zoom last answered, whether the YouTube
channel is connected, the free disk, and the last backup that left the server.
`status` in `/health` is `ok` as long as the app answers.

## Calling it from n8n or scripts

Same API as in the README, plus the password:

```bash
curl -u flolabs:PASSWORD -F file=@meeting.mp4 -F transcript=@meeting.vtt \
     -F mode=crosstalk https://YOUR_DOMAIN/jobs
```

In n8n: HTTP Request node > Authentication > Basic Auth.

## Automatic updates from GitHub

Every push to `main` updates the server once the tests pass: the `deploy` job
in `.github/workflows/tests.yml` SSHes in and runs `deploy/auto-update.sh`,
which waits (up to 45 min) for running jobs and YouTube uploads to finish
(`deploy/busy.sh` says what is running), pulls, rebuilds and waits for the app to be
healthy. Log: `~/ahsan_meetings_automation/auto-update.log`.

**It goes back by itself.** The image that runs is kept as `highlight-cutter:previous`.
When the new version doesn't build, its Caddyfile is not valid or the app does not
become healthy, the server returns to that image and its commit without building,
and the job on GitHub is red. Only the reason is printed (that log is public on
GitHub); the app's own lines are on the server in `auto-update.app.log`.

**One deploy at a time.** The other services on the server deploy by themselves; both
take the lock `/var/lib/flobrain-deploy/lock` first. While the file `hold` lies beside it
nobody deploys. The user who runs the script must be able to write in that folder, or the
update stops and says so.

**The same files everywhere.** The image and the tests install exactly what
`requirements.lock` and `requirements-ci.lock` list, with checksums. After a change of
`requirements.txt`, or to take newer versions, run `bash deploy/update-lock.sh` (its
first lines say how) and commit the result. Before a release GitHub also looks for keys
in the code (`.gitleaks.toml`) and for known holes in the packages
(`.github/accepted-advisories.txt` lists the ones without a fix, with the reason).

 The tests also run on
`development`; only `main` is deployed. The GitHub key is locked to
that script (`restrict,command=...`), so it can't open a shell.

One-time setup on the server:

```bash
ssh-keygen -t ed25519 -N "" -C "github-actions" -f ~/.ssh/github_actions_deploy
echo "restrict,command=\"$HOME/ahsan_meetings_automation/deploy/auto-update.sh\" $(cat ~/.ssh/github_actions_deploy.pub)" >> ~/.ssh/authorized_keys
echo "===== DEPLOY_SSH_KEY ====="; base64 -w0 ~/.ssh/github_actions_deploy; echo
echo "===== DEPLOY_HOST_KEY ====="; cut -d' ' -f1,2 /etc/ssh/ssh_host_ed25519_key.pub
```

Then in GitHub > Settings > Secrets and variables > Actions, add
`DEPLOY_SSH_KEY` (the one long base64 line) and
`DEPLOY_HOST_KEY` (the `ssh-ed25519 ...` line), and under **Variables** `DEPLOY_HOST`,
the server's address (it is not in the code: the repo is public). Without it the
deploy stops and says so. Afterwards delete the private
key from the server: `rm ~/.ssh/github_actions_deploy`.

Turn it off by deleting the `DEPLOY_SSH_KEY` secret, or on the server:
`sed -i '/ github-actions$/d' ~/.ssh/authorized_keys`. Update by hand any time
with `bash deploy/auto-update.sh`.

## Team SSH access

To let people in from anywhere without chasing their changing IPs, open SSH to
everyone and rely on keys: the server accepts no passwords. Never share the
`.pem`; each person gets their own key so access can be removed one by one.

Once:

1. On the server first (setup-ec2.sh turns off passwords and root login and
   installs fail2ban; safe to re-run):

```bash
cd ~/ahsan_meetings_automation && git pull
sudo bash deploy/setup-ec2.sh
sudo sshd -T | grep -E '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin) '   # all "no"
sudo fail2ban-client status sshd
```

2. Only then: EC2 > Security Groups > inbound SSH rule > Source **Anywhere-IPv4**.

Per person: they run `ssh-keygen -t ed25519 -C "<name>"` and send you the
`~/.ssh/id_ed25519.pub` line (public, safe to send). You add it with
`echo "<line>" >> ~/.ssh/authorized_keys`; they connect with
`ssh ubuntu@<ELASTIC_IP>`. List access: `cut -d' ' -f3- ~/.ssh/authorized_keys`.
Remove someone: `sed -i '/ <name>$/d' ~/.ssh/authorized_keys`.

## Day-to-day operations

| Task | Command (in the repo folder on the server) |
|---|---|
| Deploy a new version | automatic after each push to main; by hand: `bash deploy/auto-update.sh` |
| App logs | `docker compose logs -f app` |
| Restart | `docker compose restart app` |
| Disk usage | `df -h / && du -sh data/*` |
| Free space (each build leaves GBs of cache) | `docker image prune -f && docker builder prune -f && df -h /` |
| Cleanup log | `cat /var/log/highlight-cutter-cleanup.log` |
| What is on YouTube | `cat data/state/posted.jsonl` |
| Backup log | `cat /var/log/highlight-cutter-backup.log` |
| What it is doing now | `bash deploy/busy.sh` (`idle`, `rendering`, `uploading`) |
| Who asked for what | `docker compose exec caddy tail -n 50 /data/access.log` |
| Which ffmpeg the app uses (must say 9.0.1) | `docker compose exec app ffmpeg -version \| head -1` |

The image runs a pinned ffmpeg 9.0.1, the version the renderer is tested on;
Debian's own ffmpeg stays installed only for WhisperX's libraries. To upgrade
ffmpeg, change the tag and digest on the Dockerfile's `AS ffmpeg` line (CI
then runs the render tests on the new build before it is deployed).

Restarting or redeploying while a job is running abandons that job. On
startup the app marks such jobs as failed ("Interrupted by a server
restart"), so redeploy when nobody is processing a recording.

## Known limits of this setup

- **One job at a time is the realistic capacity.** Jobs run inside the API
  process (single worker). Several large WhisperX jobs at once can run out
  of memory. Moving to a real queue (Redis + worker) is the next step if
  usage grows; see section 7.4 of `Highlight_Cutter_System_Report.pdf`.
- **YouTube URLs may fail from AWS.** YouTube often blocks downloads from
  data-center IPs. Uploading files is not affected.
- **One shared password.** Fine for an internal tool. Per-user accounts
  would need an auth layer in the app or in front of it.
- **Only `data/state/` is backed up.** Recordings live on YouTube once
  published and are removed from the server. `data/state/` (what is on
  YouTube, uploads in flight, the autopilot's meetings) is copied to
  `data/state-backup/` after every change and away from the server daily. If the YouTube
  token file is lost, just reconnect the channel.
