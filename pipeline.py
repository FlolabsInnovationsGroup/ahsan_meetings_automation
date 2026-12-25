import bisect
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path

from core import ai_notes, disk
from core.config import get_settings
from core.errors import (
    InsufficientDisk,
    PipelineError,
    SourceUnsupported,
    classify,
    is_fatal,
)
from core.logging import get_logger
from core.models import (
    Decision,
    EditDecisionList,
    JobRecord,
    JobStatus,
    Moment,
    RemovedRange,
    Segment,
    Word,
)
from core.naming import final_video_name, meeting_date
from core.registry import SETTINGS
from core.timeline import fade_frames_for
from decide import build_segments, privacy
from decide.chapters import generate_chapters
from decide.content import check_content
from decide.gemini_client import (
    UNJUDGED,
    LazyCaller,
    judge_segments,
    rerank_moments,
)
from decide.prompts import REMOVAL_LABELS, rerank_prompt
from decide.repair import repair_fragments
from deliver import DeliverInputs, deliver
from edl import build_edl, complement
from edl.highlights import (
    SHORT_TAIL_PAD_S,
    calibrate_by_rank,
    candidate_moments,
    clips_by_opening,
    own_score,
    ranked_shorts,
    second_is_as_strong,
    select_highlights,
    why_no_short,
)
from edl.quiet import Quiet
from ingest import zoom
from ingest.store import title_from_filename
from ingest.validate import AVSyncError, check_length, validate_video
from ingest.youtube import download_youtube
from outputs import RenderInputs
from publish import experiments
from publish.settings import effective as effective_settings
from publish.settings import for_job as settings_for_job
from slice.intro_outro import find_intro_outro
from slice.profile import MediaInfo, probe_media
from slice.silence import (
    LEVELS_FILE,
    SilenceParams,
    find_silences,
    measured_levels,
    reach_end,
    trim_to_speech,
)
from transcribe import (
    fetch_youtube_transcript,
    flag_overlaps,
    glossary,
    load_uploaded_transcript,
    segments_to_words,
    transcribe,
)

logger = get_logger(__name__)

HIGHLIGHT_MIN_GAP_S = 2.0
SILENCE_LABEL = "silence (no one speaking)"
# A removed range this close to lying wholly inside detected silence is pure
# silence (its edges are snapped to frames; the silences to 50 ms windows).
PURE_SILENCE_SLACK_S = 0.05


def check_disk(min_free: int | None = None) -> None:
    settings = get_settings()
    min_free = settings.min_free_disk_bytes if min_free is None else min_free
    if min_free <= 0:
        return
    free = disk.free_bytes(settings.storage_dir, min_free)
    if free < min_free:
        raise InsufficientDisk(
            f"only {free / 1024**3:.1f} GiB free under {settings.storage_dir}, need {min_free / 1024**3:.1f} GiB"
        )


def _frozen(run):
    """The whole run uses the settings the job first started with (publish/settings.py for_job)."""

    @wraps(run)
    def wrapped(job: JobRecord, *args, **kw):
        with settings_for_job(get_settings().jobs_dir / job.job_id):
            return run(job, *args, **kw)

    return wrapped


@_frozen
def run_pipeline(job: JobRecord, update: "callable[[JobRecord], None]") -> None:
    """End-to-end pipeline: transcribe -> one AI pass (keep/remove + highlight
    score per sentence) -> re-rank the best moments -> EDL on the source frame
    grid + highlights/shorts selection -> [stop here if decide_only] ->
    deliver: final.mp4 (intro + reel + card + cleaned meeting + outro),
    removed.mp4, shorts, transcripts, chapters, report.pdf, manifest.json,
    bundle.zip.

    Mutates `job` and calls `update` after each stage so callers can
    persist/observe progress (and, under the job queue, cancel). Decisions,
    the re-rank and the transcript are saved as they are produced, so running
    the same job again (e.g. rendering a decide_only job) reuses them.
    """
    settings = effective_settings()
    opts = job.options
    source_path = Path(job.source_path)
    job_dir = settings.jobs_dir / job.job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job.warnings = []
    missing = (job.zoom_meeting or {}).get("segments_without_video") or 0
    if missing:
        # the output is shorter than the meeting; that must not go unnoticed
        job.warnings.append(f"{missing} Zoom recording segment(s) had no video file to cut and are not in the output")
    job.error = job.error_code = None
    job.retryable = False
    job.retry_after_s = None
    # a re-render must not serve the previous run's outputs if this one fails
    job.artifacts = {}
    job.bundle_path = job.bundle_sha256 = None
    job.bundle_bytes = None
    job.chapters_path = job.output_video_path = None
    job.final_offset_s = job.intro_s = job.intro_at_s = job.outro_s = 0.0
    job.opening = ""
    job.nothing_kept, job.removed_pct, job.no_short_reason = False, None, ""
    job.private_cut = job.private_open = 0
    job.quality_state, job.quality_notes = "", []

    try:
        check_disk()
        video_info = validate_video(source_path)
        media = probe_media(source_path)
        check_length(media.video_duration or video_info.duration)
    except AVSyncError as exc:
        logger.warning("job %s: %s", job.job_id, exc)
        _fail(job, update, exc, status=JobStatus.SKIPPED_DESYNC, code="source_unsupported")
        return
    except SourceUnsupported as exc:
        logger.warning("job %s: %s", job.job_id, exc)
        _fail(job, update, exc)
        return
    except Exception as exc:
        # ffprobe itself can fail in ways that aren't AVSyncError (corrupt/
        # truncated upload, missing ffprobe binary, a hung process past
        # ffprobe_timeout_seconds, unparsable output). Without this, those
        # exceptions escaped run_pipeline entirely and left the job stuck in
        # QUEUED forever since job.status was never updated.
        logger.exception("job %s: pre-flight validation failed", job.job_id)
        code, _, _ = classify(exc)
        _fail(job, update, exc, code="source_unsupported" if code == "internal" else None)
        return

    tests = experiments.for_job(job, job_dir)
    duration = media.video_duration or video_info.duration
    job.video_s = round(duration, 1)
    caller = LazyCaller()
    prior_usage = dict(job.llm_usage)  # a rendered decide_only job keeps its decide-run usage
    try:
        with _stage(job, "transcribing"):
            job.status = JobStatus.TRANSCRIBING
            update(job)
            words, segments = (_load_saved_transcript(job, job_dir)
                               or _with_glossary(job, *_transcribe(job, source_path, duration)))
            _write_json(job_dir / "transcript.json", [w.model_dump() for w in words])
            _write_json(job_dir / "segments.json", [s.model_dump() for s in segments])
            job.transcript_path = str(job_dir / "transcript.json")

        if settings.content_check_enabled:
            # only a word count: fewer than content_min_words is empty, more
            # is a meeting, always (no AI question)
            with _stage(job, "content_check"):
                found = check_content(segments, duration, settings.content_min_words,
                                      saved=job_dir / "content_check.json",
                                      sessions=int((job.zoom_meeting or {}).get("sessions") or 1))
            if not found.has_meeting:
                # kept on the server, never cut or posted (the autopilot skips it)
                logger.info("job %s: no meeting in this recording (%s)", job.job_id, found.reason)
                job.status = JobStatus.SKIPPED_EMPTY
                source = {"zoom_transcript": "Zoom's", "asr": "WhisperX", "uploaded_transcript": "uploaded",
                          "youtube_captions": "YouTube captions"}.get(job.transcript_source or "", "unknown")
                job.error = f"No meeting to post: {found.reason} (transcript: {source})."
                job.error_code = "no_content"
                update(job)
                return

        with _stage(job, "deciding"):
            job.status = JobStatus.DECIDING
            job.progress_current = 0
            job.progress_total = 0
            update(job)
            caller.start_stage("decide", settings.decide_max_wall_s)
            judgments = judge_segments(
                segments,
                caller=caller,
                highlights_criteria=opts.highlights_criteria or settings.highlights_criteria,
                on_progress=_progress_updater(job, update),
                persist_path=job_dir / "decisions.json",
                notes=opts.ai_notes,
            )
            unjudged = sum(j.reason == UNJUDGED for j in judgments)
            if unjudged:
                job.warnings.append(f"the AI gave no answer for {unjudged} line(s) of the transcript; they were kept in")
            found = _private_lines(job, job_dir, judgments)
            judgments = found.judgments
            if judgments and job.private_cut == len(judgments):
                job.status = JobStatus.SKIPPED_EMPTY
                job.error = "No meeting to post: everything that was said in it looks private (see Private lines)."
                job.error_code = "no_content"
                job.llm_usage = _add_usage(prior_usage, caller.usage.as_dict())
                update(job)
                return
            words = privacy.public_words(words, found.spans("cut"))  # from here on nothing is made from a private line
            judgments, repaired = repair_fragments(judgments)
            if repaired:
                logger.info("job %s: kept %d sentence fragment(s) that finish kept sentences", job.job_id, repaired)
            job.decisions_path = str(job_dir / "decisions.json")
            moments, rerank_note = _rerank(job_dir, judgments, caller, opts, settings, tests)
            moments = calibrate_by_rank(privacy.split_moments(moments, judgments), settings.highlights_min_raw_score)
            job.llm_usage = _add_usage(prior_usage, caller.usage.as_dict())
            if rerank_note:
                job.warnings.append(rerank_note)

        with _stage(job, "building_edl"):
            job.status = JobStatus.BUILDING_EDL
            job.progress_current = 0
            job.progress_total = 0
            update(job)
            transitions = settings.transitions_enabled if opts.transitions is None else opts.transitions
            fade = fade_frames_for(media.fps, settings.transition_target_s) if transitions else 0
            with _stage(job, "silence"):
                silences = _detect_silences(job, job_dir, source_path, media, duration, opts, settings, words)
                quiet = _quiet_spots(job, job_dir, source_path, media, duration)
            from publish.settings import current as publishing

            margin = publishing().privacy_margin_s
            never = privacy.widened(found.spans("cut"), margin)
            never_shown_off = privacy.widened(found.spans("cut", "hold"), margin)
            edl = build_edl(
                [j.to_decision() for j in judgments],
                words,
                duration,
                fps=media.fps,
                fade_frames=fade,
                total_frames=media.total_frames,
                silences=silences,
                never=never,
                quiet=quiet,
            )
            _write_json(job_dir / "edl.json", edl.model_dump())
            job.edl_path = str(job_dir / "edl.json")
            removed = complement(edl)
            label_removed(removed, judgments, words, silences)
            for r in removed:  # the video of the removed parts leaves the private ones out
                if any(a < r.end and r.start < b for a, b in found.spans("cut")):
                    r.tier = "transcript_only"
            _write_json(job_dir / "edl_removed.json", [r.model_dump() for r in removed])
            job.removed_edl_path = str(job_dir / "edl_removed.json")
            if silences is not None:
                logger.info("job %s: %d silence cut(s), %.1fs, taken out of the cleaned meeting", job.job_id,
                            len(edl.silence_cuts), sum(e - s for s, e in edl.silence_cuts))
            job.nothing_kept, job.removed_pct = edl.used_full_video_fallback, _removed_pct(judgments)
            if job.nothing_kept:
                # the video is the whole recording, for a person to look at; there is nothing to show off
                job.warnings.append("nothing was kept after filtering; the output is the full video")
                moments = []
            reel, reel_edl, shorts, spares = _select(job, job_dir, judgments, moments, words, media, fade, duration,
                                                     opts, settings, silences, never_shown_off, quiet)
            openings = _both_openings(tests, moments, judgments, settings, silences, never_shown_off, quiet, duration)

            def opened(cfg, on=job) -> _Opening:
                return _opening(on, cfg, opts, moments, judgments, edl, words, media, fade, duration, settings, silences,
                                never_shown_off, quiet)

            full_cfg = publishing()
            if not opts.decide_only:
                tests.give(experiments.LONG, 0, lambda key: _full_fits(key, job, full_cfg, opened, reel_edl, settings, opts))
                full_cfg = tests.cfg(experiments.LONG, 0, full_cfg)
            opening = opened(full_cfg)

        if opts.decide_only:
            job.status = JobStatus.DECIDED
            update(job)
            return

        texts = _side_calls(job, caller, settings, prior_usage, lambda: _texts_caller(caller, settings))

        def chapter_fn(clean_words: list[Word], cleaned_s: float):
            if job.transcript_source == "asr":  # one line per sentence, not per word
                clean_words = segments_to_words(build_segments(clean_words))

            def ask(rc):
                # chapters get their own time budget: the decide one is long gone
                # after rendering
                rc.start_stage("chapters", settings.chapters_max_wall_s)
                return generate_chapters(clean_words, cleaned_s, caller=rc, notes=opts.ai_notes,
                                         share=_description_follows(job, caller),
                                         persist_path=job_dir / "chapters_asked.json")

            return texts(f"chapters:{job.job_id}", ask)

        reel_plan = _reel_planner(job, caller, settings, prior_usage)
        critic = _critic(job, job_dir, caller, settings, prior_usage)

        # looked up per job, so a clip the owner swaps in is used by the next job
        clips = find_intro_outro(settings, opts.intro_outro)
        job.warnings.extend(clips.notes)
        title = job.title or title_from_filename(source_path.name)
        # stored before rendering, so a re-render names the video the same way
        job.meeting_date = meeting_date(job, title)
        deliver(job, update, DeliverInputs(
            render=RenderInputs(
                job_dir=job_dir,
                source=source_path,
                media=media,
                edl=edl,
                removed=removed,
                reel_edl=reel_edl,
                shorts=shorts,
                spares=spares,
                shorts_most=_most_shorts(opts),
                tests=tests,
                openings=openings,
                words=words,
                title=title,
                final_name=final_video_name(title, job.meeting_date),
                intro=None if full_cfg.full_intro == "off" else clips.intro,
                intro_after=full_cfg.full_intro == "after_opening",
                opening=opening.kind,
                opening_edl=opening.edl,
                opening_moment=opening.moment,
                outro=clips.outro,
                recording_type=(job.zoom_meeting or {}).get("recording_type"),
                job_id=job.job_id,
                reel_plan=reel_plan,
                critic=critic,
                private=never_shown_off,
                quiet=quiet,
            ),
            reel=reel,
            chapter_fn=chapter_fn if settings.chapters_enabled else None,
            moments=moments,
            segments=segments,
        ))
    except Exception as exc:
        logger.exception("job %s failed", job.job_id)
        job.llm_usage = _add_usage(prior_usage, caller.usage.as_dict())
        _fail(job, update, exc)


# ------------------------------------------------------------------ stages


def _reel_planner(job: JobRecord, caller, settings, prior_usage: dict):
    """The function the Shorts render calls to plan a reel: one short Claude
    Sonnet call, on its own time budget ("reels"). It uses the job's caller when
    that is already Anthropic; else a Sonnet caller of its own when an Anthropic
    key is set (made on first use, so a bad key only costs the reel look); else
    the job's caller.

    Cost: on the job's caller it is counted with the rest. On a caller of its
    own it is added to the job's usage when that runs on the same model, and
    otherwise recorded in the cost meter under its own model, so no call is
    priced at another model's rate."""
    from decide.gemini_client import model_of

    ask = _side_calls(job, caller, settings, prior_usage, lambda: _reel_caller(caller, settings))
    planned: dict[int, float] = {}  # Short number -> where the first moment planned for it starts

    def reel_plan(clip, words, word_times, max_s):
        from reel.storyboard import plan_reel

        key = f"reel:{job.job_id}:{clip.index}"
        if planned.setdefault(clip.index, clip.start) != clip.start:
            key += f":{clip.start:.0f}"  # the next best moment for the same Short is a call of its own
        return ask(key, lambda rc: plan_reel(clip, words, word_times, caller=rc, max_s=max_s,
                                             notes=job.options.ai_notes))

    # slice/pipeline.py puts these in the saved plan's key, so a changed note or model plans again
    reel_plan.notes_hash = ai_notes.digest(job.options.ai_notes)
    reel_plan.model = model_of("reel") if _has_claude(settings) else caller.model
    return reel_plan


def _description_follows(job: JobRecord, caller) -> bool:
    """Whether the long description of the full video is asked for right after the chapters
    (deliver.py), which Claude then reads the transcript for from its cache."""
    from autopilot import never_post
    from costs import budget
    from publish.settings import current as publishing

    return (publishing().ai_descriptions and _is_anthropic(get_settings()) and never_post.match_job(job) is None
            and budget.allows("description", live=budget.Live(job.job_id, job.llm_usage, caller.model)))


def _private_lines(job: JobRecord, job_dir: Path, judgments) -> privacy.Review:
    """The privacy pass (decide/privacy.py) over what the AI judged, written down for
    the page and on the job. An error here fails the job: a meeting nobody checked is
    not published."""
    from ledger.uploads import source_of
    from publish.settings import current as publishing

    found = privacy.review(judgments, publishing(), privacy.answers(source_of(job)))
    privacy.save(job_dir, found)
    job.private_cut, job.private_open = found.count("cut"), found.count("hold")
    listed = "see Private lines on the job's page"
    if job.private_cut:
        job.warnings.append(f"{job.private_cut} private line(s) were cut out ({listed})")
    if job.private_open:
        job.warnings.append(f"{job.private_open} line(s) may be private and wait for your answer ({listed})")
    if warned := found.count("warn"):
        job.warnings.append(f"{warned} line(s) look private and are in the video ({listed})")
    logger.info("job %s: privacy pass (%s): %d line(s) cut, %d to be answered, %d only noted", job.job_id, found.mode,
                job.private_cut, job.private_open, warned)
    return found


def _side_calls(job: JobRecord, caller, settings, prior_usage: dict, choose):
    """Runs the short AI calls made while rendering, `ask(key, fn(caller))`, on the
    caller `choose` gives (made on first use) and counts what each one cost."""
    made: dict = {}

    def ask(key: str, fn):
        if "caller" not in made:
            made["caller"], made["own"] = choose()
        rc = made["caller"]
        rc.start_stage("reels", settings.reels_max_wall_s)
        before = rc.usage.as_dict()
        try:
            return fn(rc)
        finally:
            used = {k: v - before.get(k, 0) for k, v in rc.usage.as_dict().items()}
            if not made["own"]:
                job.llm_usage = _add_usage(prior_usage, caller.usage.as_dict())
            elif used.get("calls"):
                from decide.gemini_client import llm_model

                if rc.model == llm_model(settings):
                    prior_usage.update(_add_usage(prior_usage, used))  # later stages start from it
                    job.llm_usage = _add_usage(prior_usage, caller.usage.as_dict())
                else:
                    from costs.record import record_call

                    record_call(f"ai:{key}", used, job_id=job.job_id, meeting=job.title, provider="anthropic",
                                model=rc.model, each=True)

    return ask


def _critic(job: JobRecord, job_dir: Path, caller, settings, prior_usage: dict):
    """The second opinion on this job's reels and topic cuts, None when it is switched off."""
    from costs import budget
    from decide.gemini_client import model_of
    from publish.settings import current as publishing
    from reel.critic import Critic

    cfg = publishing()
    if cfg.critic_mode == "off":
        return None
    ask = _side_calls(job, caller, settings, prior_usage, lambda: _reel_caller(caller, settings, "critic"))
    own = _has_claude(settings)
    return Critic(cfg, job_dir, model=model_of("critic") if own else caller.model,
                  call=lambda key, fn: ask(f"critic:{job.job_id}:{key}", fn),
                  allowed=lambda: budget.allows("critic", live=budget.Live(job.job_id, job.llm_usage, caller.model)))


def _is_anthropic(settings) -> bool:
    return (settings.llm_provider or "").strip().lower() == "anthropic"


def _has_claude(settings) -> bool:
    return _is_anthropic(settings) or bool((settings.anthropic_api_key or "").strip())


def _reel_caller(caller, settings, what: str = "reel"):
    """(the caller for reel plans, or for the critic; whether it is a separate one)."""
    from decide.gemini_client import model_of
    from publish.settings import current as publishing

    model, chosen = model_of(what), getattr(publishing(), f"{what}_model")
    if _is_anthropic(settings) and chosen in ("", caller.model):
        return caller, False
    if (settings.anthropic_api_key or "").strip():
        from decide.anthropic_client import AnthropicCaller
        from decide.gemini_client import _api_key

        return AnthropicCaller(
            _api_key(settings.anthropic_api_key, "ANTHROPIC_API_KEY"), model,
            settings.anthropic_rpm, settings.reels_max_wall_s, timeout_s=settings.anthropic_request_timeout_s,
            max_output_tokens=settings.reels_max_output_tokens), True
    return caller, False


def _texts_caller(caller, settings):
    """(the caller for the chapters, whether it is a separate one). They are made by the model for the texts, as
    the long description that reads the same transcript after them; with another provider by the job's own."""
    return _reel_caller(caller, settings, "texts") if _is_anthropic(settings) else (caller, False)


def _transcribe(job: JobRecord, source_path: Path, duration: float) -> tuple[list[Word], list[Segment]]:
    # Reuse a platform-provided transcript when we have one (Zoom's own VTT, a
    # user-supplied export for uploads, or YouTube's own captions) — skips the
    # WhisperX ASR/diarization pass entirely. Falls back to self-hosted
    # transcription whenever no transcript is available or it fails to parse,
    # unless the server has no WhisperX (require_native_transcript).
    native = None
    if job.native_transcript_path:
        # cues past the end of the media would become cuts with nothing to cut
        native = load_uploaded_transcript(Path(job.native_transcript_path), max_duration_s=duration)
        if native is not None:
            job.transcript_source = "zoom_transcript" if job.zoom_meeting_uuid else "uploaded_transcript"
    if native is None and job.source_url:
        native = fetch_youtube_transcript(job.source_url)
        if native is not None:
            job.transcript_source = "youtube_captions"

    if native is not None:
        _, segments = native
        # Work at sentence granularity throughout, not the original
        # per-cue granularity — a cue is a caption-display unit, not a
        # meaningful cut boundary (see transcribe.native for why), so
        # EDL snapping needs these finer, real sentence boundaries too.
        words = segments_to_words(segments)
        words = flag_overlaps(words)
        for seg, w in zip(segments, words, strict=True):
            seg.overlap_candidate = w.overlap_candidate
        return words, segments

    if get_settings().require_native_transcript and not job.options.allow_asr:
        # Only a Zoom transcript can still turn up later; captions or an
        # upload that aren't there now never will.
        retryable = job.zoom_meeting_uuid is not None
        raise PipelineError(
            "no usable platform transcript for this recording, and this server does not transcribe itself "
            "(REQUIRE_NATIVE_TRANSCRIPT=true)",
            code="transcript_not_ready",
            retryable=retryable,
            retry_after_s=zoom.NOT_READY_RETRY_AFTER_S if retryable else None,
        )
    if job.options.allow_asr and not get_settings().hf_token:
        # WhisperX checks the token only after hours of transcribing; say it now
        raise PipelineError(
            "HF_TOKEN is not set, and WhisperX needs it to tell the speakers apart (see .env.example)",
            code="internal",
        )
    job.transcript_source = "asr"
    words = transcribe(source_path)
    words = flag_overlaps(words)
    return words, build_segments(words)


def _with_glossary(job: JobRecord, words: list[Word], segments: list[Segment]) -> tuple[list[Word], list[Segment]]:
    """The transcript with the owner's names and terms written right
    (transcribe/glossary.py), before anything is made from it."""
    try:
        fixer = glossary.for_topic((job.zoom_meeting or {}).get("topic") or job.title)
        if not fixer:
            return words, segments
        if job.transcript_source == "asr":  # single words: a name of two of them becomes one
            words = fixer.words(words)
            return words, build_segments(words)
        return fixer.words(words), [s.model_copy(update={"text": fixer.text(s.text)}) for s in segments]
    except Exception:  # a list that can't be read must not cost the meeting
        logger.exception("job %s: the glossary could not be applied", job.job_id)
        job.warnings.append("the list of names and terms could not be applied to this meeting")
        return words, segments


def _load_saved_transcript(job: JobRecord, job_dir: Path):
    """A job that already transcribed (a decide_only job being rendered)
    reuses its transcript instead of transcribing again."""
    words_path, segments_path = job_dir / "transcript.json", job_dir / "segments.json"
    if not (job.transcript_path and words_path.exists() and segments_path.exists()):
        return None
    try:
        words = [Word.model_validate(w) for w in json.loads(words_path.read_text(encoding="utf-8"))]
        segments = [Segment.model_validate(s) for s in json.loads(segments_path.read_text(encoding="utf-8"))]
    except (OSError, ValueError):
        return None
    if not segments:
        return None
    logger.info("job %s: reusing saved transcript (%d segments)", job.job_id, len(segments))
    return words, segments


def _rerank(job_dir: Path, judgments, caller, opts, settings, tests=None) -> tuple[list[Moment], str]:
    candidates = candidate_moments(
        judgments,
        floor=settings.highlights_candidate_floor,
        funny_floor=settings.highlights_funny_floor,
        join_gap_s=settings.highlights_join_gap_s,
        max_candidates=settings.rerank_max_candidates,
    )
    if not candidates:
        return [], ""
    highlights_criteria = opts.highlights_criteria or settings.highlights_criteria
    shorts_criteria = opts.shorts_criteria or settings.shorts_criteria
    from publish.settings import current as publishing

    # asked for once for the whole meeting, so also when only some of its videos may open on it
    question = publishing().reel_opening == "question" or (tests is not None and any(
        tests.compares(kind, "reel_opening", "question") for kind in (experiments.SHORT, experiments.TOPIC)))
    fingerprint = hashlib.sha256(
        json.dumps({
            "model": caller.model,
            "prompt": rerank_prompt(highlights_criteria, shorts_criteria, question),
            "candidates": [m.model_dump() for m in candidates],
            "context": settings.rerank_context_segments,
            **({"notes": ai_notes.digest(opts.ai_notes)} if opts.ai_notes else {}),
            **({"private": walls} if (walls := [j.index for j in judgments if j.walled]) else {}),
        }, sort_keys=True).encode()
    ).hexdigest()
    saved = job_dir / "rerank.json"
    if saved.exists():
        try:
            data = json.loads(saved.read_text(encoding="utf-8"))
            # only a successful re-rank is reused; a failed one is retried
            if data.get("fingerprint") == fingerprint and data.get("ok"):
                return [Moment.model_validate(m) for m in data["moments"]], data.get("note", "")
        except (OSError, ValueError, KeyError):
            pass
    # not in the fingerprint: a new rating teaches the next meetings, it does not pick this one's moments again
    rated = _rated_examples()
    result = rerank_moments(candidates, judgments, caller=caller, highlights_criteria=highlights_criteria,
                            shorts_criteria=shorts_criteria, notes=opts.ai_notes, **({"examples": rated} if rated else {}),
                            **({"question": True} if question else {}))
    _write_json(saved, {"fingerprint": fingerprint, "ok": result.ok, "note": result.note,
                        "moments": [m.model_dump() for m in result.moments]})
    return result.moments, result.note


def _rated_examples() -> str:
    """The reels the owner rated, for the AI's pick; "" when they can't be read."""
    from archive import ratings

    try:
        return ratings.examples()
    except Exception:
        logger.exception("the owner's ratings could not be read; the moments are picked without them")
        return ""


def _detect_silences(job: JobRecord, job_dir: Path, source_path: Path, media: MediaInfo, duration: float, opts,
                     settings, words: list[Word]) -> list[tuple[float, float]] | None:
    """Stretches of the source where nobody is speaking (source seconds, a
    silence reaching the end of the audio runs to the end of the video), or
    None when silence cutting is off for this job or can't be done. The
    threshold is measured over the part the transcript covers (`words`).
    Cached in silences.json, so a re-render doesn't decode the audio again.
    Optional: a failure only means pauses are not shortened."""
    enabled = settings.silence_cut_enabled if opts.cut_silence is None else opts.cut_silence
    if not enabled or not media.has_audio:
        return None
    span = (min(w.start for w in words), max(w.end for w in words)) if words else None
    try:
        found = find_silences(source_path, job_dir / "silences.json", SilenceParams.from_settings(settings),
                              duration, span=span)
    except Exception as exc:
        if is_fatal(exc):
            raise
        logger.exception("job %s: silence detection failed", job.job_id)
        reason = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:200]
        job.warnings.append(f"silence detection failed, pauses were not shortened: {reason}")
        return None
    logger.info("job %s: silence threshold %s dBFS (room tone %s, speech %s loud / %s typical); %d silence(s) "
                ">= %.1fs, %.1fs%s", job.job_id, found.threshold_db, found.floor_db, found.speech_db, found.talk_db,
                len(found.ranges), settings.silence_min_s, found.total_s, f" — {found.note}" if found.note else "")
    if found.note:  # the owner would otherwise only see the pauses come back
        job.warnings.append(f"pauses were not shortened: {found.note}")
    return reach_end(found.ranges, found.audio_s, duration)


def _quiet_spots(job: JobRecord, job_dir: Path, source_path: Path, media: MediaInfo, duration: float) -> Quiet | None:
    """How loud the recording is, for moving every cut to a quiet spot (edl/quiet.py). None
    when the owner switched that off (cut_search_s 0) or it can't be measured: the
    cuts are then where the transcript says."""
    from publish.settings import current as publishing

    cfg = publishing()
    if cfg.cut_search_s <= 0 or not media.has_audio:
        return None
    try:
        levels = measured_levels(source_path, job_dir / LEVELS_FILE, duration)
    except Exception as exc:
        if is_fatal(exc):
            raise
        logger.exception("job %s: the sound could not be measured", job.job_id)
        job.warnings.append("the sound could not be measured, so cuts are where the transcript says and a word may be clipped")
        return None
    return Quiet(levels, cfg.cut_search_s, cfg.cut_lead_in_s) if len(levels) else None


def _select(job, job_dir, judgments, moments, words, media, fade, duration, opts, settings, silences=None,
            private=None, quiet: Quiet | None = None):
    """Choose the highlights reel and the shorts; write selection.json and
    edl_highlights.json. Returns (reel moments, reel EDL or None, shorts, spare
    shorts). Without a Short the reason goes on the job. `private`: stretches of the
    recording none of them may contain (decide/privacy.py).

    Silence is taken out of the reel too, in a second pass over the finished
    reel ranges with the normal (not the reel's 12 s / 2 s) minimums: with
    those, the short-keep rule widened the pieces straight back over the
    silences. A short is one continuous window, so only the silence at its
    edges is trimmed (down to the padding)."""
    target = settings.highlights_target_s if opts.highlights_target_s is None else opts.highlights_target_s
    reel = select_highlights(
        moments,
        duration_s=duration,
        target_s=target,
        max_fraction=settings.highlights_max_fraction,
        min_total_s=settings.highlights_min_s,
        min_moment_s=settings.highlights_min_moment_s,
        min_score=settings.highlights_min_score,
        max_share_per_window=settings.highlights_max_share_per_window,
        window_s=settings.highlights_diversity_window_s,
        max_funny_share=settings.highlights_max_funny_share,
        judgments=judgments,
    )
    reel_edl = None
    if reel:
        reel_edl = build_edl(
            [Decision(start=m.start, end=m.end, decision="keep") for m in reel],
            words,
            duration,
            fps=media.fps,
            fade_frames=fade,
            min_segment_s=settings.highlights_min_moment_s,
            full_video_fallback=False,
            total_frames=media.total_frames,
            min_gap_s=HIGHLIGHT_MIN_GAP_S,
            never=private,
            quiet=quiet,
        )
        if silences and reel_edl.ranges:
            reel_edl = build_edl(
                [Decision(start=r.start, end=r.end, decision="keep") for r in reel_edl.ranges],
                [],  # already snapped to sentences
                duration,
                fps=media.fps,
                fade_frames=fade,
                full_video_fallback=False,
                total_frames=media.total_frames,
                silences=silences,
                never=private,
            )
        if not reel_edl.ranges:
            reel_edl = None
    from publish.settings import current as publishing

    if reel_edl is not None:
        _write_json(job_dir / "edl_highlights.json", reel_edl.model_dump())
    elif publishing().full_opening == "highlights":
        job.warnings.append("not enough highlight-worthy material for a highlights reel")

    # The quality bar decides how many Shorts a meeting gets; the owner's
    # "Shorts per meeting" is the most to make (SHORTS_COUNT in .env no longer
    # caps it). Only a count asked for on this one job lowers it, and only
    # then is finding fewer worth a warning.
    asked = opts.shorts_count
    # the end card counts against the Shorts maximum: speech gets the rest
    card_s = publishing().shorts_end_card_seconds if publishing().shorts_end_card else 0.0
    count = _most_shorts(opts)
    shorts, spares = ranked_shorts(
        moments,
        judgments,
        count=count,
        min_s=settings.shorts_min_s,
        max_s=max(settings.shorts_min_s, settings.shorts_max_s - card_s),
        long_max_s=(publishing().shorts_long_max_seconds - card_s) if publishing().shorts_long else None,
        preferred_categories=settings.shorts_categories,
    )
    if asked and len(shorts) < count:
        job.warnings.append(f"found {len(shorts)} short-worthy moment(s), {count} requested")
    if count > 0 and not shorts:
        what = "reel" if publishing().shorts_style == "reel" else "Short"
        why = why_no_short(moments, settings.shorts_categories)
        job.no_short_reason = (f"No {what}: the AI kept nothing of the meeting." if job.nothing_kept
                               else f"No {what}: the best moment {why}." if why
                               else f"No {what}: nothing in the meeting stood out.")
    most = {"standard": max(settings.shorts_min_s, settings.shorts_max_s - card_s),
            "long": publishing().shorts_long_max_seconds - card_s}
    found = len(shorts)
    shorts, spares = (_finished(clips, silences, private, quiet, duration, most, settings) for clips in (shorts, spares))
    if private:
        if len(shorts) < found:
            shorts, spares = _fill_up(shorts, spares, count)
        shorts = [s.model_copy(update={"index": k}) for k, s in enumerate(shorts, 1)]
        if count > 0 and not shorts and not job.no_short_reason:
            job.no_short_reason = "No reel: something private is said in the middle of the best moment."

    reel_ids = {m.id for m in reel}
    short_ids = {s.moment_id for s in shorts}
    selection = {
        "moments": [
            {**m.model_dump(), "in_highlights": m.id in reel_ids, "in_shorts": m.id in short_ids} for m in moments
        ],
        "highlights": {
            "moment_ids": [m.id for m in reel],
            "total_s": round(sum(r.end - r.start for r in reel_edl.ranges), 2) if reel_edl else 0.0,
            "ranges": [{"start": r.start, "end": r.end} for r in reel_edl.ranges] if reel_edl else [],
        },
        "shorts": [s.model_dump() for s in shorts],
        "spares": [s.model_dump() for s in spares],
        "no_short_reason": getattr(job, "no_short_reason", ""),
    }
    _write_json(job_dir / "selection.json", selection)
    job.selection_path = str(job_dir / "selection.json")
    return reel, reel_edl, shorts, spares


@dataclass
class _Opening:
    """What the full video starts with (setting full_opening)."""

    kind: str
    moment: Moment | None = None
    edl: EditDecisionList | None = None


def _opening(job: JobRecord, cfg, opts, moments: list[Moment], judgments, edl, words, media, fade: int, duration: float,
             settings, silences=None, private=None, quiet: Quiet | None = None) -> _Opening:
    """The best moment to start the full video with, when the owner wants that: 15 seconds up to
    full_opening_seconds around the best thing said, from a moment as good as one of the highlights has to
    be. Never from the first seconds of the meeting, which follow right after it. No AI is asked."""
    from decide.topics import OPEN_MAX_S, OPEN_MIN_S, cold_open

    if cfg.full_opening != "best_moment":
        return _Opening(cfg.full_opening)
    if opts.highlights_target_s == 0 or not edl.ranges:  # this one job was to have no highlights
        return _Opening("none")
    good = [m for m in moments if m.score >= settings.highlights_min_score and m.category != "funny"]
    for m in sorted(good, key=lambda m: (-own_score(m), -(m.stands_alone or 0.0), m.start)):
        # both ends may still move to a quiet spot
        longest = max(OPEN_MIN_S, cfg.full_opening_seconds - 2 * cfg.cut_search_s)
        span = cold_open(m, edl.ranges[0].start, edl.ranges[-1].end, judgments, target_s=min(longest, OPEN_MAX_S), longest_s=longest)
        if span is not None and private:
            span = privacy.clear_of(*span, private)
        if span is None or span[1] - span[0] < OPEN_MIN_S:
            continue
        found = build_edl([Decision(start=span[0], end=span[1], decision="keep")], [], duration, fps=media.fps, fade_frames=fade,
                          full_video_fallback=False, total_frames=media.total_frames, silences=silences, never=private,
                          quiet=quiet)
        if sum(r.end - r.start for r in found.ranges) >= OPEN_MIN_S - 1.0:  # a pause or two were taken out
            return _Opening("best_moment", m, found)
    job.warnings.append("no moment was good and long enough to start the video with; it starts with the meeting")
    return _Opening("none")


def _full_fits(key: str, job: JobRecord, cfg, opened, reel_edl, settings, opts) -> bool:
    """Whether both values of a tested setting can be made of this full video (publish/experiments.py)."""
    def made(value: str) -> bool:
        if value == "highlights":
            return reel_edl is not None
        # its warnings are about this video as it is made, not about what could have been
        aside = job.model_copy(update={"warnings": []})
        return value == "none" or opened(replace(cfg, full_opening=value), aside).kind == value

    if key == "full_opening":
        return all(made(value) for value in SETTINGS[key].test_values)
    if key == "full_intro":
        return cfg.full_opening != "none" and made(cfg.full_opening) and find_intro_outro(settings, opts.intro_outro).intro is not None
    return True


def _both_openings(tests, moments: list[Moment], judgments, settings, silences, private, quiet: Quiet | None,
                   duration: float) -> dict[int, dict]:
    """For a test of what Shorts open on: each moment that has a line for both, opened in both ways. {} without one."""
    key = "reel_opening"
    if not tests.compares(experiments.SHORT, key):
        return {}
    from publish.settings import current as publishing

    card_s = publishing().shorts_end_card_seconds if publishing().shorts_end_card else 0.0
    most_s = max(settings.shorts_min_s, settings.shorts_max_s - card_s)
    out = {}
    for m in moments:
        ways = clips_by_opening(m, judgments, SETTINGS[key].test_values, min_s=settings.shorts_min_s, max_s=most_s)
        done = {way: clip for way, one in ways.items()
                for clip in _finished([one], silences, private, quiet, duration, {"standard": most_s}, settings)}
        if ways and len(done) == len(ways):
            out[m.id] = done
    return out


def _finished(clips: list, silences, private, quiet: Quiet | None, duration: float, most: dict[str, float], settings) -> list:
    """The clips with both ends where they belong: off the pauses, in a quiet spot, and off what is private
    (one with something private in its middle is left out). `most`: the longest each length may be."""
    if silences:
        clips = [s.model_copy(update=dict(zip(("start", "end"), trim_to_speech(
            s.start, s.end, silences, settings.silence_pad_after_s, settings.silence_pad_before_s, min_end=s.end), strict=True)))
            for s in clips]
    if quiet is not None:
        clips = [_at_quiet_ends(s, quiet, duration, most[s.length_type]) for s in clips]
    return _off_private(clips, private, quiet) if private else clips


def _at_quiet_ends(clip, quiet: Quiet, duration: float, most_s: float):
    """The clip with both ends in a quiet spot, no longer than `most_s` (or than it was)."""
    middle = (clip.start + clip.end) / 2
    start = quiet.start(clip.start, lo=0.0, hi=middle)
    longest = max(most_s, clip.end - clip.start)
    end = quiet.end(clip.end, lo=max(middle, clip.end - SHORT_TAIL_PAD_S), hi=min(duration, start + longest))
    return clip.model_copy(update={"start": round(start, 3), "end": round(min(end, start + longest), 3)})


def _off_private(clips: list, private, quiet: Quiet | None = None) -> list:
    """The clips with their ends moved off the private stretches (and on, away from
    them, to a quiet spot); one with a private stretch in the middle (two people
    talking at once) is left out."""
    kept = []
    for clip in clips:
        window = privacy.clear_of(clip.start, clip.end, private)
        if window is not None:
            start, end = window
            if quiet is not None and start != clip.start:
                start = quiet.start(start, lo=start, hi=(start + end) / 2)
            if quiet is not None and end != clip.end:
                end = quiet.end(end, lo=(start + end) / 2, hi=end)
            window = (start, end)
            kept.append(clip.model_copy(update={"start": window[0], "end": window[1]}))
    return kept


def _fill_up(shorts: list, spares: list, count: int) -> tuple[list, list]:
    """The next best moments in the place of those that fell out, by the rules of
    ranked_shorts: no overlap, and a second reel only when it is about as strong."""
    from publish.settings import current as publishing

    reel = publishing().shorts_style == "reel"
    shorts, left = list(shorts), []
    for clip in spares:
        fits = (len(shorts) < count and not (reel and shorts and not second_is_as_strong(shorts[0], clip))
                and not any(clip.start < s.end and s.start < clip.end for s in shorts))
        (shorts if fits else left).append(clip)
    return shorts, left


def _most_shorts(opts) -> int:
    """How many Shorts to make at most: the owner's setting, or fewer when this job asks for that."""
    from publish.settings import current as publishing

    cap = publishing().shorts_per_meeting
    return cap if opts.shorts_count is None else min(opts.shorts_count, cap)


def _removed_pct(judgments) -> float | None:
    """How much of what was said the AI took out, in percent (pauses are not said)."""
    said = sum(j.end - j.start for j in judgments)
    cut = sum(j.end - j.start for j in judgments if j.decision == "remove")
    return round(100 * cut / said, 1) if said > 0 else None


def label_removed(removed: list[RemovedRange], judgments, words: list[Word],
                  silences: list[tuple[float, float]] | None = None) -> None:
    """Give every removed range a readable reason.

    A range lying wholly inside detected silence is flagged `silence` and
    kept out of removed.mp4 (tier transcript_only): there is nothing to see
    or hear, and a meeting has dozens of shortened pauses. Any other range
    with a removed sentence in it gets the removal category covering most of
    it (e.g. "greetings / small talk"), however much pause was cut beside
    that sentence: the pause is only dead air around it, and "silence" burnt
    into a removed.mp4 clip in which someone speaks would be wrong. A range
    no removed sentence explains is "trimmed at a cut" if a word was cut
    there (its midpoint is in it and not in a detected silence), otherwise
    silence."""
    reasons = _removal_reasons(judgments)
    silences = silences or []
    for r in removed:
        quiet = _covered(r.start, r.end, silences)
        if quiet >= (r.end - r.start) / 2 and r.end - r.start - quiet <= PURE_SILENCE_SLACK_S:
            r.reason, r.silence, r.tier = SILENCE_LABEL, True, "transcript_only"
            continue
        # a frame-rounding sliver of a neighbouring sentence doesn't count
        weight = {k: v for k, v in _category_weights(r.start, r.end, reasons).items() if v > PURE_SILENCE_SLACK_S}
        if weight:
            top = max(weight, key=weight.get)
            r.reason = REMOVAL_LABELS.get(top, top.replace("_", " "))
            continue
        spoken = any(r.start <= m < r.end and not _covered(m, m + 1e-6, silences)
                     for m in ((w.start + w.end) / 2 for w in words))
        r.reason = "trimmed at a cut" if spoken else SILENCE_LABEL


def _removal_reasons(judgments) -> list[tuple[float, float, str]]:
    return [(j.start, j.end, j.removal_category) for j in judgments if j.decision == "remove"]


def _category_weights(start: float, end: float, reasons: list[tuple[float, float, str]]) -> dict[str, float]:
    """Seconds of [start, end] covered by each removal category."""
    weight: dict[str, float] = {}
    for s, e, category in reasons:
        overlap = min(e, end) - max(s, start)
        if overlap > 0:
            weight[category] = weight.get(category, 0.0) + overlap
    return weight


def _covered(start: float, end: float, spans: list[tuple[float, float]]) -> float:
    """Seconds of [start, end] inside the (sorted, non-overlapping) spans."""
    i = max(0, bisect.bisect_right([s for s, _ in spans], start) - 1)
    total = 0.0
    while i < len(spans) and spans[i][0] < end:
        total += max(0.0, min(end, spans[i][1]) - max(start, spans[i][0]))
        i += 1
    return total


# ------------------------------------------------------------------ helpers


def _add_usage(prior: dict, current: dict) -> dict:
    return {k: round(prior.get(k, 0) + current.get(k, 0), 1) for k in {*prior, *current}}


def _fail(job: JobRecord, update, exc: BaseException, status: JobStatus | None = None, code: str | None = None) -> None:
    err_code, retryable, retry_after = classify(exc)
    job.error_code = code or err_code
    job.retryable = retryable
    job.retry_after_s = retry_after
    job.status = status or (JobStatus.CANCELLED if job.error_code == "cancelled" else JobStatus.FAILED)
    job.error = str(exc)
    update(job)


@contextmanager
def _stage(job: JobRecord, name: str):
    t0 = time.monotonic()
    try:
        yield
    finally:
        job.stage_timings[name] = round(time.monotonic() - t0, 2)


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _progress_updater(job: JobRecord, update: "callable[[JobRecord], None]") -> "callable[[int, int], None]":
    def on_progress(current: int, total: int) -> None:
        job.progress_current = current
        job.progress_total = total
        update(job)

    return on_progress


@_frozen
def run_youtube_pipeline(job: JobRecord, update: "callable[[JobRecord], None]", url: str) -> None:
    """Download a YouTube URL first, then run the normal pipeline against the local file."""
    if not job.source_path or not Path(job.source_path).exists():
        job.status = JobStatus.DOWNLOADING
        update(job)
        try:
            download = download_youtube(url)
        except Exception as exc:  # noqa: BLE001
            # download_youtube wraps most failures as YoutubeDownloadError already,
            # but anything it doesn't catch (e.g. yt_dlp itself missing) must still
            # mark the job FAILED rather than escape and leave it stuck DOWNLOADING.
            logger.warning("job %s: youtube download failed: %s", job.job_id, exc)
            _fail(job, update, exc)
            return
        job.source_path = str(download.path)
        # the video's own title goes on the title card and the report, like a
        # Zoom meeting's topic (the storage name is a meaningless hex id)
        job.title = job.title or download.title[:120]
        # the day it was published names the final video (core/naming.py)
        job.meeting_date = job.meeting_date or download.upload_date or None
        update(job)
    run_pipeline(job, update)


@_frozen
def run_zoom_pipeline(job: JobRecord, update: "callable[[JobRecord], None]") -> None:
    """Fetch a Zoom cloud recording (MP4 + Zoom's own transcript) into the job
    folder as source.mp4/source.vtt, then run the normal pipeline on it. A
    re-render whose source was deleted after delivery (delete_source_when_done)
    downloads it again."""
    if not job.source_path or not Path(job.source_path).exists():
        try:
            _fetch_zoom_recording(job, update)
        except Exception as exc:  # noqa: BLE001 — any failure must end the job, not leave it DOWNLOADING
            logger.warning("job %s: Zoom download failed: %s", job.job_id, exc)
            _fail(job, update, exc)
            return
    run_pipeline(job, update)


class _Sessions:
    """The Zoom client, but asking for a meeting returns it joined with its other
    recording sessions (zoom.merge_sessions); everything else is the client's."""

    def __init__(self, client, extra_uuids: list[str]) -> None:
        self._client = client
        self._extra = extra_uuids

    def get_meeting(self, uuid: str) -> dict:
        lead = self._client.get_meeting(uuid)
        return zoom.merge_sessions(lead, [self._client.get_meeting(u) for u in self._extra])

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def _fetch_zoom_recording(job: JobRecord, update: "callable[[JobRecord], None]") -> None:
    settings = get_settings()
    job_dir = settings.jobs_dir / job.job_id
    client = zoom.get_client()
    uuid = job.zoom_meeting_uuid or ""
    if job.zoom_extra_uuids:  # Zoom recorded the meeting in several sessions: one recording
        client = _Sessions(client, job.zoom_extra_uuids)
    meeting = client.get_meeting(uuid)
    # before waiting or downloading: the autopilot retries a failed meeting,
    # and each retry must not fetch gigabytes just to refuse them again
    check_length(zoom.recorded_seconds(meeting))
    # a re-render reuses its saved transcript, so it never waits for one; nor
    # does an autopilot job that may transcribe itself (it waited before it
    # was queued, without holding the worker)
    need_transcript = not (job.transcript_path and (job_dir / "segments.json").exists())
    allow_asr = job.options.allow_asr
    if need_transcript and not allow_asr and zoom.readiness(meeting) == "transcript_not_ready":
        job.status = JobStatus.WAITING_TRANSCRIPT
        update(job)
        logger.info("job %s: waiting up to %.0fs for Zoom's transcript", job.job_id, settings.transcript_wait_max_s)
        meeting = zoom.wait_for_transcript(
            client, uuid, meeting, max_wait_s=settings.transcript_wait_max_s, poll_s=settings.transcript_poll_s,
            checkpoint=lambda: update(job),
        )
    status = zoom.readiness(meeting)
    if (need_transcript and settings.require_native_transcript and not allow_asr
            and status in ("transcript_not_ready", "no_transcript")):
        # fail before downloading gigabytes that could not be transcribed here
        raise zoom.not_ready_error(status)

    job.status = JobStatus.DOWNLOADING
    job.progress_current = job.progress_total = 0
    update(job)
    with _stage(job, "downloading"):
        source, vtt, info = zoom.download_meeting(
            uuid, job_dir, client=client, meeting=meeting, on_progress=_download_progress(job, update)
        )
    job.source_path = str(source)
    job.native_transcript_path = str(vtt) if vtt else None
    job.zoom_meeting = info
    if info.get("topic"):
        job.title = " ".join(info["topic"].split())[:120]
    if vtt is None and need_transcript:
        logger.info("job %s: no Zoom transcript for this recording; it will be transcribed here", job.job_id)
    job.progress_current = job.progress_total = 0
    update(job)


def _download_progress(job: JobRecord, update: "callable[[JobRecord], None]") -> "callable[[int, int], None]":
    """Download progress in MiB, persisted about once a second: often enough
    for the UI, the heartbeat and a cancel to land mid-download, without
    rewriting job.json for every chunk. Purely time-based: Zoom may omit a
    file's size, and a total that is 0 or too small must not turn every chunk
    into a write (the caller persists the end state itself)."""
    last = float("-inf")

    def on_progress(done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < 1.0:
            return
        last = now
        job.progress_current = done // 2**20
        job.progress_total = -(-total // 2**20)
        update(job)

    return on_progress
