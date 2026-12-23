import os
import threading
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# The repository folder: settings that name the owner's own files (the
# intro/outro clips) resolve against it, so starting the server from another
# folder can't silently lose them.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    hf_token: str = ""

    # --- LLM (decide: judge + re-rank; chapters) ----------------------------
    # "anthropic" (default), "openai" or "gemini" — switch with LLM_PROVIDER.
    llm_provider: str = "anthropic"
    anthropic_api_key: str = ""
    # Claude Sonnet 5.5 ($2 / 1M input, $10 / 1M output, cache reads $0.20,
    # Oct 2026), with thinking off: about $0.08 per 30 minutes of meeting.
    # Haiku 4.5 (claude-haiku-4-5, half the price) judged noticeably worse
    # and kept breaking the answer format.
    anthropic_model: str = "claude-sonnet-5-5"
    # Client-side limiter (Anthropic's usage tier 1 allows 50 requests/minute).
    anthropic_rpm: int = 45
    # Per-request HTTP timeout, so a stalled call can never wedge the worker.
    anthropic_request_timeout_s: float = 120.0
    # Hard cap per answer (Haiku 4.5 allows 64k); a 60-sentence judge answer
    # is ~1k tokens, the re-rank ~3k.
    anthropic_max_output_tokens: int = 16000
    openai_api_key: str = ""
    # OpenAI's budget model ($0.10 / 1M input, $0.50 / 1M output, Sept 2026).
    # Judging sentences keep/remove + a 0-10 score needs no big model: a
    # 98-minute meeting is ~100k input + ~15k output tokens, about $0.02.
    openai_model: str = "gpt-6-luna"
    # Reasoning tokens are billed as output and slow every call; the compact
    # one-line-per-sentence answers don't need them. Empty = model default.
    openai_reasoning_effort: str = "none"
    # Client-side limiter (usage tier 1 allows 500 requests/minute).
    openai_rpm: int = 450
    # Per-request HTTP timeout, so a stalled call can never wedge the worker.
    openai_request_timeout_s: float = 120.0
    # Hard cap per answer, so a runaway answer can't run up the bill; a
    # 60-sentence judge answer is ~1k tokens, the re-rank ~3k.
    openai_max_output_tokens: int = 16000
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    # Client-side limiter (the free tier allows 15 requests/minute).
    gemini_rpm: int = 14
    gemini_request_timeout_s: float = 120.0
    # The settings below apply to whichever provider is used; they keep their
    # historical gemini_ names because .env files already set them.
    # Sentences judged per call. The exchange is compact (numbered text lines
    # in, one short line per sentence out, ~15 output tokens each), so 60 fit
    # comfortably; fewer calls also means the system prompt is re-sent less
    # often. A truncated answer still splits the chunk automatically.
    gemini_max_segments_per_call: int = 60
    # Read-only neighbours shown on each side of a chunk so sentences at a
    # chunk edge are judged in context.
    gemini_context_segments: int = 3
    # The decide stage (all chunks + re-rank) must finish within this;
    # chapters (after rendering) get their own, smaller budget.
    decide_max_wall_s: float = 1800.0
    chapters_max_wall_s: float = 300.0
    # The reel plan (one short Claude call per reel, while the Shorts render)
    # gets this much time for each call; past it the Short is made in the
    # standard look.
    reels_max_wall_s: float = 180.0
    reels_max_output_tokens: int = 3000
    # A chunk whose kept sentences all score 0 is re-scored once (scores
    # sometimes collapse for a whole chunk); at most this many per job.
    gemini_max_rescores: int = 4

    # --- v2 highlights / shorts / chapters (plan D4, D6, D7, D10) ----------
    # What counts as "interesting" is the owner's call and will change; these
    # strings are injected verbatim into the prompts.
    # Owner (2026-09-25): highlights and shorts are mainly for LEARNING — new
    # things and clear explanations people would want to see; funny moments
    # only when they are really good.
    highlights_criteria: str = (
        "moments people can learn from or would find new and interesting: new architectures or system designs "
        "explained; new features announced or demoed; important concepts or how something works explained "
        "clearly; surprising insights, facts or numbers; decisions and the reasons behind them; new or trending "
        "ideas in tech, AI and science (like recursive self-improvement, moonshot projects, new AI models or "
        "frontier research), even when they come up as a side discussion. Genuinely funny "
        "moments are welcome too, but only when they are really good"
    )
    shorts_criteria: str = (
        "a self-contained moment someone outside the meeting can learn from — a clear explanation of a concept "
        "or of how something works, a new architecture or feature, a useful insight or lesson, a take on a new or "
        "trending idea in tech, AI or science (RSI, moonshots, new models) — or, less often, "
        "a genuinely funny moment that stands on its own"
    )
    # Highlight categories that shorts are drawn from first (then any other
    # moment the re-rank marked short-worthy — e.g. funny ones — by score).
    shorts_categories: list[str] = ["concept", "new_architecture", "new_feature", "insight"]
    highlights_target_s: float = 300.0
    # Short meetings: the reel is at most this fraction of the meeting.
    highlights_max_fraction: float = 0.3
    # Less than this much qualifying material -> no reel at all.
    highlights_min_s: float = 60.0
    # Reel clips shorter than this are widened with neighbouring sentences.
    highlights_min_moment_s: float = 12.0
    # Candidates are ranked by the re-rank's score and given a calibrated
    # 0-10 score from their rank (the model's own scores swing too much from
    # run to run to use as absolute thresholds). Moments below this calibrated
    # score (~the bottom half) never enter the reel or the shorts, and neither
    # does anything the re-rank itself scored below highlights_min_raw_score.
    highlights_min_score: float = 5.0
    highlights_min_raw_score: float = 2.0
    # No more than this share of the reel may come from any one stretch of
    # highlights_diversity_window_s of the meeting (relaxed if the reel would
    # otherwise stay short).
    highlights_max_share_per_window: float = 0.35
    highlights_diversity_window_s: float = 600.0
    # At most this share of the reel may be funny moments ("mostly things to
    # learn from, fun parts if they are good").
    highlights_max_funny_share: float = 0.34
    # Candidate moments: sentences scoring >= floor (funny ones from
    # funny_floor) joined across pauses <= join gap / <= 2 bridged lines.
    # Funny moments get no head start any more (was 2).
    highlights_candidate_floor: int = 3
    highlights_funny_floor: int = 3
    highlights_join_gap_s: float = 10.0
    rerank_max_candidates: int = 60
    rerank_context_segments: int = 3
    shorts_count: int = 4
    shorts_min_s: float = 20.0
    shorts_max_s: float = 60.0
    chapters_enabled: bool = True

    whisperx_model: str = "small"
    whisperx_device: str = "cpu"
    whisperx_compute_type: str = "int8"
    whisperx_diarize_model: str = "pyannote/speaker-diarization-3.1"

    storage_dir: Path = Path("./storage")

    # Publishing to the company YouTube channel (publish/youtube.py). Client
    # ID/secret come from a Google Cloud "Web application" OAuth client whose
    # authorized redirect URI is {public_base_url}/youtube/callback.
    youtube_client_id: str = ""
    youtube_client_secret: str = ""
    public_base_url: str = ""

    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # YouTube answers cloud IPs (Codespaces, EC2) with "Sign in to confirm
    # you're not a bot". A Netscape-format cookies.txt from a signed-in
    # browser, and/or a residential proxy URL, gets past it. Empty = unused.
    ytdlp_cookies_file: str = ""
    ytdlp_proxy: str = ""
    # Guards against a hung ffprobe/ffmpeg process wedging the single
    # background-task worker forever (e.g. a corrupt upload, a stalled network
    # stream, or a process that ends up waiting on stdin/stdout).
    ffprobe_timeout_seconds: float = 60.0
    ffmpeg_timeout_seconds: float = 1800.0
    # A job can't be longer than this (the owner's rule): a longer recording
    # fails before anything is downloaded or cut. No real meeting runs that
    # long; a 27-hour one is a broken file. 0 = no limit.
    max_video_hours: float = 8.0
    # Before any judging or rendering, check that someone actually speaks
    # (owner, 2026-11-01: some recordings are an hour of an empty room).
    # Fewer words than content_min_words in the whole transcript = empty,
    # kept on disk but never cut or posted. That many or more = a meeting,
    # always: no AI question (owner, 2026-11-04).
    content_check_enabled: bool = True
    content_min_words: int = 200

    # EDL tuning (spec section 3.4)
    min_gap_merge_seconds: float = 0.3
    min_segment_seconds: float = 0.5

    # --- silence cutting (slice/silence.py) ---------------------------------
    # Transcript timings can't show pauses (a caption cue stays on screen into
    # the next line), so dead air inside a kept sentence used to stay in the
    # video. The source audio is measured in 50 ms windows instead; a run
    # quieter than the recording's own threshold for >= silence_min_s is
    # taken out of the cleaned meeting and the highlights reel.
    silence_cut_enabled: bool = True
    silence_min_s: float = 1.0
    # Left in on each side of a cut, so a word's tail or a breath is never
    # clipped and a shortened pause is a natural ~0.55 s beat: after speech
    # stops (a trailing word fades out more slowly) / before it resumes.
    # Pauses up to ~1.1 s are left alone: what would be cut is shorter than a
    # dissolve can cross.
    silence_pad_after_s: float = 0.30
    silence_pad_before_s: float = 0.25
    # Threshold per recording (slice/silence.py; floor = p5 of the window
    # levels, speech = p95, R = speech - floor): range_fraction * R above
    # room tone, but never within speech_headroom of loud speech nor 10 dB of
    # typical speech (protects quiet talkers); less than min_margin above
    # room tone left = can't tell a pause from a quiet talker, nothing is cut.
    # Measured: -55.2 dBFS on a clean Zoom call, -51.6 on a quiet, noisy
    # room where -45 would cut speech.
    silence_min_margin_db: float = 6.0
    silence_range_fraction: float = 0.35
    silence_speech_headroom_db: float = 18.0

    # --- v2 rendering (plan §6) -------------------------------------------
    # Dissolve between kept parts. The fade is snapped to an EVEN number of
    # source frames (d = 2*round(F*target/2)) so the half-extension h = d/2 is
    # a whole frame count at every fps; 0.5 s -> 12 frames @25, 16 @30.
    transitions_enabled: bool = True
    transition_target_s: float = 0.5
    # Kept ranges separated by less than this are merged back (never shown as
    # a cut). The effective threshold is max(this, (d+1)/F).
    removed_video_min_gap_s: float = 1.0
    # A batch = one ffmpeg xfade graph. ~25 MB RAM + ~20 threads per input, so
    # cap the input count; cap the content too so one command never needs more
    # than the per-command timeout allows.
    xfade_batch_size: int = 20
    render_max_batch_content_s: float = 600.0
    # Per-command ffmpeg timeout = clamp(factor * content_seconds, floor, cap).
    ffmpeg_timeout_per_content_second: float = 3.0
    ffmpeg_timeout_floor_s: float = 120.0
    ffmpeg_timeout_cap_s: float = 7200.0
    audio_inputs_per_command: int = 100
    # drawtext/subtitles need an explicit font file (fontconfig lookups crash
    # the Windows ffmpeg build). Empty = auto-detect DejaVu/Arial.
    font_file: str = ""

    # --- v2 outputs (plan D8, D9, D12, D18) ---------------------------------
    # "<topic> / Full meeting" card between the highlights reel and the
    # cleaned meeting in final.mp4 (0 = none). Only used when there is a reel.
    title_card_s: float = 2.0
    # The owner's intro / outro clips at the very start / end of final.mp4
    # (nothing else gets them). Found in intro_outro_dir by file name ("...
    # Opening.mp4" / "... outro.mp4", see slice/intro_outro.py); intro_file /
    # outro_file name one explicitly. Relative paths are resolved against the
    # project folder, not the process's working directory. A missing folder
    # or file just means no intro / outro. Per job: options.intro_outro.
    intro_outro_enabled: bool = True
    intro_outro_dir: Path = Path("intro_outro")
    intro_file: str = ""
    outro_file: str = ""
    # Also ship the highlights reel on its own (it is the start of final.mp4).
    highlights_file_enabled: bool = True
    # final.mp4 already contains the cleaned meeting; a separate copy doubles
    # disk and upload size, so it is off by default.
    keep_cleaned_separately: bool = False
    shorts_width: int = 1080
    shorts_height: int = 1920
    # Burn captions (and the moment's title) into the shorts; an .srt is
    # shipped next to each short either way.
    shorts_burn_captions: bool = True
    report_enabled: bool = True
    # After bundle.zip is written: False = delete the individual files and keep
    # only the zip + manifest (EC2, where disk is tight); True = keep them so
    # the UI can play them (local).
    serve_individual_artifacts: bool = True
    # Delete the source recording when the job is done, if it lives inside the
    # job folder (Zoom downloads/uploads; never a file elsewhere). EC2: true.
    delete_source_when_done: bool = False

    # --- v2 Zoom ingest (plan D13, §10) ------------------------------------
    # Server-to-Server OAuth app (Zoom Marketplace, activated, with the scopes
    # cloud_recording:read:list_user_recordings:admin,
    # cloud_recording:read:list_recording_files:admin,
    # cloud_recording:read:recording:admin). Secrets live in .env only.
    zoom_account_id: str = ""
    zoom_client_id: str = ""
    zoom_client_secret: str = ""
    # Whose recordings the UI lists by default (S2S tokens can't use "me").
    zoom_host_email: str = ""
    zoom_api_base: str = "https://api.zoom.us/v2"
    zoom_oauth_url: str = "https://zoom.us/oauth/token"
    # Download redirects only get the Bearer token when their host ends with
    # one of these (never leak the token to a CDN or a foreign host).
    zoom_allowed_hosts: list[str] = ["zoom.us", "zoom.com", "zoomgov.com"]
    # Never transcribe ourselves: a job without a platform transcript fails
    # "transcript_not_ready" instead of running WhisperX. True on EC2 (no
    # WhisperX there); False locally so plain uploads still work.
    require_native_transcript: bool = False
    # POST /jobs/zoom answers 425 transcript_not_ready while Zoom is still
    # processing the transcript. Inside a job, wait up to this long for a
    # transcript that is still missing before failing (retryable) or, when
    # require_native_transcript is False, falling back to WhisperX.
    transcript_wait_max_s: float = 600.0
    transcript_poll_s: float = 60.0
    # The Zoom accounts in the page's dropdown when storage_dir/state/emails.json
    # doesn't exist yet (after that, the page adds and removes them). The
    # default one is always first, can't be removed and starts with the
    # autopilot on (owner, 2026-10-26: PM holds only team meetings). Empty = the
    # one saved in emails.json (the first account someone adds on the page).
    zoom_default_email: str = ""
    zoom_emails: list[str] = []
    # The Zoom meeting IDs of the Operations, Project Management, Legal, HR and 1-to-1
    # meetings, as a JSON list: never posted, also when somebody renames them. More can
    # be added on the page ("Never post"). They are the company's: never in the code.
    never_post_zoom_ids: list[str] = []
    # The history of the releases on this server, for autopilot/carry_over.py.
    release_history: Path = Path("/app-history")
    # Zoom's webhook secret token (the app's Event Subscriptions page). Empty =
    # /zoom/webhook refuses everything; the autopilot still checks Zoom on a timer.
    zoom_webhook_secret_token: str = ""
    # The team's time zone (IANA name). A meeting's day in the final video's
    # name is counted here when Zoom doesn't send the meeting's own zone, so a
    # 02:00 PKT meeting (21:00 UTC the day before) gets the Pakistan day.
    local_timezone: str = "Asia/Karachi"

    # --- v2 service / lifecycle (plan D14-D16) -----------------------------
    # X-API-Key for every route except /health and the static UI pages.
    # Empty = auth disabled (local dev only; set it on EC2).
    hc_api_token: str = ""
    # Jobs allowed in the system at once (running + waiting). 1 = one at a time.
    max_queue_depth: int = 1
    heartbeat_interval_s: float = 30.0
    stale_after_s: float = 600.0
    # A job that runs longer than this is stopped: only a backstop for a stuck
    # job (owner, 2026-11-01: 13 h; some meetings take 8-9 hours to process).
    job_max_wall_s: float = 46800.0
    # Refuse to start a job unless this much disk is free, and keep this much
    # spare beyond a Zoom download (owner, 2026-11-01: 3 GiB; the server has
    # little disk, and the low-disk cleanup keeps 4 GB free anyway).
    min_free_disk_bytes: int = 3 * 1024**3
    # Delete finished jobs nobody touched for this long: at startup and then
    # every few minutes (owner, 2026-10-30: 30 h). 0 = never. The side panel
    # can change it (saved in storage_dir/state/prefs.json, which wins over
    # this). Running, queued and uploading jobs, jobs the autopilot still
    # posts, and a folder with a `.keep` file are never deleted; what is on
    # YouTube stays in the posted list.
    job_retention_hours: float = 30.0
    # Below this much free disk, the oldest finished jobs are deleted (same
    # care as above) until there is this much again (owner, 2026-10-31: 4 GB).
    low_disk_cleanup_bytes: int = 4 * 1024**3
    # A job that may transcribe the meeting itself (WhisperX on the CPU is
    # slow) gets this wall clock instead of job_max_wall_s (13 h too).
    asr_job_max_wall_s: float = 46800.0

    # --- autopilot (autopilot/) -------------------------------------------
    # Every new recording of the accounts marked "autopilot" in the dropdown
    # is processed and posted: shorts first, then the full video. It is
    # switched on and off with the button in the page's side panel (saved in
    # storage_dir/state/autopilot.json), not here (owner, 2026-10-27); off
    # until someone presses it.
    # Visibility of what it posts. The app can only upload, so this can't be
    # changed afterwards except by hand in YouTube Studio.
    autopilot_privacy: Literal["private", "unlisted", "public"] = "public"
    # Wait this long after the recording ends for Zoom's own transcript, then
    # transcribe with WhisperX.
    autopilot_transcript_wait_hours: float = 10.0
    # Look for new recordings this often while no job is running (no checks
    # during a job). Zoom's webhook and its meeting schedule add checks.
    autopilot_check_minutes: float = 30.0
    # Only meetings recorded on or after this day (YYYY-MM-DD) are posted.
    # Empty = the day the autopilot first ran, so old recordings are never
    # posted in a batch when it is switched on.
    autopilot_start_after: str = ""
    # A meeting whose processing fails is tried again this many times (after
    # about 30 min, 2 h and 6 h), then waits for a person.
    autopilot_max_retries: int = 3

    @property
    def videos_dir(self) -> Path:
        return self.storage_dir / "videos"

    @property
    def jobs_dir(self) -> Path:
        return self.storage_dir / "jobs"

    @property
    def transcripts_dir(self) -> Path:
        return self.storage_dir / "transcripts"


_settings: Settings | None = None
_settings_lock = threading.RLock()


def get_settings() -> Settings:
    """The settings, read from the environment once. get_settings.cache_clear() forgets them:
    it waits for a read that is under way, so an old answer can't come back after it."""
    global _settings
    found = _settings
    if found is None:
        with _settings_lock:
            found = _settings = _settings or _read_settings()
    return found


def _forget_settings() -> None:
    global _settings
    with _settings_lock:
        _settings = None


get_settings.cache_clear = _forget_settings


def _read_settings() -> Settings:
    settings = Settings()
    settings.videos_dir.mkdir(parents=True, exist_ok=True)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    settings.transcripts_dir.mkdir(parents=True, exist_ok=True)
    _ensure_ffmpeg_on_path(settings)
    return settings


def _ensure_ffmpeg_on_path(settings: Settings) -> None:
    """Some libraries (WhisperX's internal audio loader) shell out to a bare
    "ffmpeg"/"ffprobe" they resolve via PATH, ignoring our FFMPEG_BIN setting.
    If FFMPEG_BIN/FFPROBE_BIN point at actual files, make sure their directory
    is on this process's PATH so those subprocess calls still find them.
    """
    for bin_path in (settings.ffmpeg_bin, settings.ffprobe_bin):
        path = Path(bin_path)
        if path.is_file():
            bin_dir = str(path.parent)
            if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
