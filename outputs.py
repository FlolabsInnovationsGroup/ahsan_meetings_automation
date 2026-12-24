"""Render every video deliverable of a job (plan §6.4, D6-D9, D18).

Order (chosen for disk and for "mandatory first"):
    audio.flac -> cleaned track -> highlights track (or the best moment) -> title card
    -> intro / outro tracks (the owner's clips, converted to the meeting's format)
    -> final.mp4 = intro + opening + card + cleaned + outro   (mandatory; the opening is the
       highlights, the best moment or nothing, and the intro may follow it: the settings
       full_opening and full_intro)
    -> highlights.mp4 / cleaned.mp4 (optional copies) -> tracks deleted
    -> removed.mp4 (optional) -> shorts (optional) -> audio.flac deleted

Only the cleaned track and final.mp4 are mandatory: anything else that fails
becomes a failed artifact plus a warning and the job still finishes
(partial-success contract, D18). The title card, intro and outro are only
ever left out of final.mp4 (with a warning), never the reason it fails.
Cancellation, the job wall clock and a full disk are never softened.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import publish.settings as publish_settings
from core import memory
from core.config import get_settings
from core.errors import RenderAssertError, is_fatal
from core.logging import get_logger
from core.models import (
    ArtifactInfo,
    EditDecisionList,
    EDLRange,
    JobStatus,
    Moment,
    RemovedRange,
    RenderManifest,
    ShortClip,
    Word,
)
from core.timeline import parse_rate, round_half_up
from edl.builder import validate_edl
from edl.highlights import second_is_as_strong
from publish.experiments import SHORT, JobTests
from quality import videos as checks
from quality.report import OFF, Report, worst
from reel.critic import STOPS as critic_stops
from reel.storyboard import NotForReel
from slice.ffmpeg_wrapper import (
    drawtext,
    extract_audio_flac,
    gain_to_target,
    measure_lufs,
)
from slice.fonts import find_font
from slice.pipeline import (
    ShortResult,
    Track,
    assemble,
    card_text,
    load_job_silences,
    pick_style,
    render_card,
    render_clip,
    render_removed,
    render_short_clip,
    render_track,
)
from slice.profile import MediaInfo, assert_concat_compatible

logger = get_logger(__name__)

GIVES_AWAY = critic_stops["private"]
StatusFn = Callable[[JobStatus], None]
ProgressFn = Callable[[int, int], None]


@dataclass
class RenderInputs:
    job_dir: Path
    source: Path
    media: MediaInfo
    edl: EditDecisionList  # the cleaned meeting
    removed: list[RemovedRange]
    reel_edl: EditDecisionList | None
    shorts: list[ShortClip]
    words: list[Word]  # source timeline (captions)
    title: str = ""
    # the final video's file name (Final_<Meeting>_<date>_Youtube.mp4,
    # core/naming.py); its key in the artifacts stays "final.mp4"
    final_name: str = "final.mp4"
    # the owner's clips for the start / end of final.mp4 (slice/intro_outro.py)
    intro: Path | None = None
    outro: Path | None = None
    intro_after: bool = False  # it plays after the opening, not before it
    # what final.mp4 starts with: "highlights" (reel_edl), "best_moment" (opening_edl, and which
    # moment that is) or "none"
    opening: str = "highlights"
    opening_edl: EditDecisionList | None = None
    opening_moment: Moment | None = None
    # Zoom's recording type (None for uploads) and the job id, for the Shorts look
    recording_type: str | None = None
    job_id: str = ""
    # (clip, words, word_times, max_s) -> a reel storyboard, or None; built by the
    # pipeline on a Claude caller (reel/storyboard.py). None = no reels.
    reel_plan: Callable | None = None
    # the second opinion on a reel's plan and on a topic cut's opening (reel/critic.Critic)
    critic: object | None = None
    # what neither a Short nor the opening of a topic cut may contain: private stretches
    # of the recording (source seconds, with their margin)
    private: list[tuple[float, float]] = field(default_factory=list)
    # how loud the recording is, for a cut that is made later (edl/quiet.Quiet); None = unknown
    quiet: object | None = None
    # moments that take the place of a Short whose plan says "this is no reel", best
    # first, and how many Shorts to make at most (None = as many as `shorts`)
    spares: list[ShortClip] = field(default_factory=list)
    shorts_most: int | None = None
    # the tests this job's videos take part in, and for a test of openings the same moment
    # opened in each way: moment id -> {value of reel_opening: its clip}
    tests: JobTests = field(default_factory=JobTests)
    openings: dict[int, dict[str, ShortClip]] = field(default_factory=dict)


@dataclass
class RenderOutputs:
    cleaned: RenderManifest  # the cleaned meeting's own timeline (starts at 0)
    final_path: Path
    final_frames: int
    final_duration_s: float
    # where the cleaned meeting starts in final.mp4 (intro + opening + card)
    final_offset_s: float
    # what final.mp4 opens with (RenderInputs.opening says which it is), and where in it that and the intro start
    highlights: RenderManifest | None = None
    opening: str = "highlights"
    opening_at_s: float = 0.0
    intro_at_s: float = 0.0
    card_s: float = 0.0
    # final.mp4 = intro_s + reel_s + cleaned + outro_s; reel_s is the opening + title
    # card (0 = no opening)
    intro_s: float = 0.0
    reel_s: float = 0.0
    outro_s: float = 0.0
    intro_name: str = ""
    outro_name: str = ""
    removed: RenderManifest | None = None
    shorts: list[ShortResult] = field(default_factory=list)
    # the moments the reel plan turned down: title, start, end, reason
    refused: list[dict] = field(default_factory=list)
    no_short_reason: str = ""  # one sentence, when they are why there is no Short
    artifacts: dict[str, ArtifactInfo] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    render_look: dict = field(default_factory=dict)  # the look choices this render used
    # full-video levelling: what the meeting measured, and the gain applied (None = left alone)
    loudness_measured_lufs: float | None = None
    loudness_gain_db: float | None = None
    full_hd: bool = False
    quality: Report = field(default_factory=lambda: Report(problem=OFF))  # of the final video


def _card_picture(job_dir: Path, source: Path, clip, work: Path) -> Path | None:
    """A picture of the meeting for the Short's end card: the full video's
    thumbnail frame when one was already made (thumbnails/base_full_*.jpg),
    else a frame from the middle of the Short. None (text-only card) when
    neither can be had."""
    try:
        found = sorted((job_dir / "thumbnails").glob("base_full*.jpg"))
        if found:
            return found[0]
        from publish.thumbframes import extract

        return extract(source, (clip.start + clip.end) / 2, None, work / f"card_frame_{clip.index:02d}.jpg")
    except Exception:  # noqa: BLE001 - the card is only decoration
        return None


def short_name(index: int) -> str:
    return f"shorts/short_{index:02d}.mp4"


def render_outputs(inp: RenderInputs, *, set_status: StatusFn, on_progress: ProgressFn | None = None) -> RenderOutputs:
    settings = publish_settings.effective()
    media = inp.media
    job_dir = inp.job_dir
    # everything temporary lives under tmp/, which startup reconciliation
    # wipes after a crash (the FLAC alone is ~0.5-1 GB for a long meeting)
    scratch = job_dir / "tmp"
    work = scratch / "render"
    flac = scratch / "audio.flac"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, ArtifactInfo] = {}
    warnings: list[str] = []
    timings: dict[str, float] = {}
    looks = publish_settings.looks()  # once per job: a snapshot
    look = looks.full
    font = find_font()
    bold_font = find_font(bold=True)
    if font is None:
        warnings.append("no font found: removed-part labels, the title card and burned-in captions are skipped")

    def soft_fail(name: str, what: str, exc: Exception, kind: str = "video") -> None:
        if is_fatal(exc):
            raise exc
        logger.exception("%s failed", what)
        artifacts[name] = ArtifactInfo(path=name, kind=kind, status="failed", reason=_short_reason(exc))
        warnings.append(f"{what} failed: {_short_reason(exc)}")

    tracks: list[Track] = []
    try:
        set_status(JobStatus.SLICING)
        t0 = time.monotonic()
        extract_audio_flac(inp.source, flac, media.audio_channels, media.duration)
        measured: float | None = None
        gain: float | None = None
        if look.loudness:
            # once, on the whole meeting (the gate ignores the silences); a nicety that never fails a render
            t_loud = time.monotonic()
            measured = measure_lufs(flac)
            gain = gain_to_target(measured, look.target_lufs)
            timings["loudness"] = round(time.monotonic() - t_loud, 2)
            if gain is None:
                warnings.append("sound level not adjusted: the meeting's loudness could not be measured")
        hd = look.hd
        cleaned = render_track(inp.source, flac, inp.edl, media, work / "cleaned", "cleaned", on_progress,
                               **_look_kwargs(hd, gain))
        tracks.append(cleaned)
        timings["cleaned"] = round(time.monotonic() - t0, 2)

        highlights: Track | None = None
        opener: Track | None = None  # what the video starts with

        def overlay(folder: Path) -> dict[int, str] | None:
            return _hook_overlay(inp.title, media, folder, bold_font) if look.hook_overlay and bold_font is not None else None

        if inp.reel_edl is not None and inp.reel_edl.ranges and (
                inp.opening == "highlights" or settings.highlights_file_enabled):
            set_status(JobStatus.RENDERING_HIGHLIGHTS)
            t0 = time.monotonic()
            try:
                overlays = overlay(work / "highlights") if inp.opening == "highlights" else None
                highlights = render_track(inp.source, flac, inp.reel_edl, media, work / "highlights", "highlights",
                                          on_progress, overlays, **_look_kwargs(hd, gain))
                tracks.append(highlights)
            except Exception as exc:  # noqa: BLE001 — optional artifact
                soft_fail("highlights.mp4", "highlights reel", exc)
            timings["highlights"] = round(time.monotonic() - t0, 2)
        else:
            artifacts["highlights.mp4"] = ArtifactInfo(
                path="highlights.mp4", status="skipped", reason="not enough highlight-worthy material" if not inp.reel_edl
                else "the video does not start with them, and no file of their own was wanted")
        if inp.opening == "highlights":
            opener = highlights
        elif inp.opening == "best_moment" and inp.opening_edl is not None and inp.opening_edl.ranges:
            t0 = time.monotonic()
            try:
                opener = render_track(inp.source, flac, inp.opening_edl, media, work / "opening", "opening", on_progress,
                                      overlay(work / "opening"), **_look_kwargs(hd, gain))
                tracks.append(opener)
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.exception("the best moment at the start failed")
                warnings.append(f"the video starts without its best moment: {_short_reason(exc)}")
            timings["opening"] = round(time.monotonic() - t0, 2)

        card: Track | None = None
        if opener is not None and settings.title_card_s > 0 and font is not None:
            try:
                card = render_card(inp.title, media, settings.title_card_s, work / "card", font, bold_font, **_look_kwargs(hd))
                tracks.append(card)
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.exception("title card failed")
                warnings.append(f"title card skipped: {_short_reason(exc)}")

        # ---- final.mp4 (mandatory)
        set_status(JobStatus.ASSEMBLING)

        def clip_track(kind: str, path: Path | None) -> Track | None:
            """The intro/outro track, or None. A clip that can't be converted,
            or whose encoding doesn't match the cleaned meeting's (checked
            here, header-only, so the warning names the right piece), is
            left out with a warning: like the title card, it must never
            cost the job."""
            if path is None:
                return None
            try:
                track = render_clip(path, media, work / kind, kind, **_look_kwargs(hd))
                tracks.append(track)
                assert_concat_compatible([cleaned.video, track.video])
                return track
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.exception("%s %s left out of final.mp4", kind, path.name)
                warnings.append(f"{kind} skipped: {path.name}: {_short_reason(exc)}")
                return None

        t0 = time.monotonic()
        intro, outro = clip_track("intro", inp.intro), clip_track("outro", inp.outro)
        if inp.intro or inp.outro:
            timings["intro_outro"] = round(time.monotonic() - t0, 2)
        t0 = time.monotonic()
        final_path = job_dir / inp.final_name
        start = (opener, intro) if inp.intro_after else (intro, opener)
        parts = [t for t in (*start, card, cleaned, outro) if t is not None]
        # if the joined file still fails its asserts, drop the generated
        # pieces one at a time and retry: the title card first (the clips
        # were already checked against the meeting), then the intro, the
        # outro. Never the reel or the meeting.
        droppable = [(t, label) for t, label in ((card, "title card"), (intro, "intro"), (outro, "outro"))
                     if t is not None]
        while True:
            try:
                header = assemble(parts, final_path, work / "final", "final")
                break
            except RenderAssertError:
                if not droppable:
                    raise
                dropped, label = droppable.pop(0)
                logger.exception("final.mp4 with the %s failed its asserts; retrying without it", label)
                warnings.append(f"{label} skipped: it did not match the meeting video's encoding")
                parts = [t for t in parts if t is not dropped]
        card, intro, outro = (t if any(p is t for p in parts) else None for t in (card, intro, outro))
        final_frames = sum(t.frames for t in parts)

        def frames_before(track: Track | None) -> int:
            at = next((i for i, t in enumerate(parts) if t is track), 0)
            return sum(t.frames for t in parts[:at])

        offset_frames = frames_before(cleaned)
        intro_frames = intro.frames if intro is not None else 0
        fps = media.fps
        artifacts["final.mp4"] = ArtifactInfo(path=inp.final_name, mandatory=True,
                                              duration_s=float(Fraction(final_frames) / fps))
        timings["final"] = round(time.monotonic() - t0, 2)
        cleaned.manifest.measured_frames = cleaned.frames
        cleaned.manifest.measured_duration_s = cleaned.duration_s

        if highlights is not None and settings.highlights_file_enabled:
            try:
                assemble([highlights], job_dir / "highlights.mp4", work / "hl_out", "highlights")
                artifacts["highlights.mp4"] = ArtifactInfo(path="highlights.mp4", duration_s=highlights.duration_s)
            except Exception as exc:  # noqa: BLE001
                soft_fail("highlights.mp4", "highlights.mp4", exc)
        if settings.keep_cleaned_separately:
            try:
                assemble([cleaned], job_dir / "cleaned.mp4", work / "cleaned_out", "cleaned")
                artifacts["cleaned.mp4"] = ArtifactInfo(path="cleaned.mp4", duration_s=cleaned.duration_s)
            except Exception as exc:  # noqa: BLE001
                soft_fail("cleaned.mp4", "cleaned.mp4", exc)
        out = RenderOutputs(
            cleaned=cleaned.manifest,
            final_path=final_path,
            final_frames=final_frames,
            final_duration_s=header.video_duration or float(Fraction(final_frames) / fps),
            final_offset_s=float(Fraction(offset_frames) / fps),
            highlights=opener.manifest if opener is not None else None,
            opening=inp.opening if opener is not None else "none",
            opening_at_s=float(Fraction(frames_before(opener)) / fps),
            intro_at_s=float(Fraction(frames_before(intro)) / fps),
            card_s=card.duration_s if card is not None else 0.0,
            intro_s=float(Fraction(intro_frames) / fps),
            reel_s=float(Fraction(offset_frames - intro_frames) / fps),
            outro_s=outro.duration_s if outro is not None else 0.0,
            intro_name=inp.intro.name if intro is not None and inp.intro else "",
            outro_name=inp.outro.name if outro is not None and inp.outro else "",
            artifacts=artifacts,
            warnings=warnings,
            timings=timings,
            render_look=looks.as_dict(),
            loudness_measured_lufs=measured,
            loudness_gain_db=gain,
            full_hd=hd,
        )
        inp.tests.after_full(out)
        for t in tracks:  # free the disk before the optional renders
            t.delete()
        cfg = publish_settings.current()
        if cfg.checks_on:
            t0 = time.monotonic()
            out.quality = checks.full(out, inp, look, cfg)
            warnings.extend(f"final video: {note}" for note in out.quality.notes())
            timings["check_final"] = round(time.monotonic() - t0, 2)
        shutil.rmtree(work, ignore_errors=True)

        # ---- removed.mp4 (optional)
        set_status(JobStatus.RENDERING_REMOVED)
        t0 = time.monotonic()
        try:
            out.removed = render_removed(inp.source, flac, inp.removed, media, job_dir / "removed.mp4",
                                         work / "removed", font, on_progress, **_look_kwargs(hd, gain))
            if out.removed is None:
                artifacts["removed.mp4"] = ArtifactInfo(path="removed.mp4", status="skipped",
                                                        reason="nothing removed was long enough to show")
            else:
                artifacts["removed.mp4"] = ArtifactInfo(path="removed.mp4",
                                                        duration_s=out.removed.measured_duration_s)
        except Exception as exc:  # noqa: BLE001
            soft_fail("removed.mp4", "removed-parts video", exc)
        timings["removed"] = round(time.monotonic() - t0, 2)

        # ---- shorts (optional, each on its own)
        if inp.shorts:
            set_status(JobStatus.RENDERING_SHORTS)
            t0 = time.monotonic()
            try:
                _render_shorts(inp, out, looks.shorts, flac, work, font, soft_fail, on_progress)
            finally:
                memory.release_models()  # the zip, the topic cut and the uploads don't need them
            timings["shorts"] = round(time.monotonic() - t0, 2)
            timings["shorts_analysis"] = round(sum(r.analysis_s for r in out.shorts), 2)
        inp.tests.after_shorts(out.shorts)
        return out
    finally:
        for t in tracks:
            t.delete()
        shutil.rmtree(scratch, ignore_errors=True)


def _render_shorts(inp: RenderInputs, out: RenderOutputs, look, flac: Path, work: Path, font: Path | None,
                   soft_fail: Callable, on_progress: ProgressFn | None) -> None:
    """The Shorts, best moment first. With the reel style the plan may say that a
    moment is no reel, and one whose video is faulty may give way (check_failed_short
    "next"): the next best one that fits takes its place, and after
    `reel_max_tries` of them there is none, which is a normal result with a
    reason (or, when the owner chose that, a reel of the best one without
    drawings)."""
    settings = get_settings()
    cfg = publish_settings.current()
    silences = load_job_silences(inp.job_dir)  # for trimming long pauses (new-style Shorts)
    taken: list[ShortClip] = []
    refused: list[tuple[ShortClip, str]] = []
    faulty: set[int] = set()  # the moments whose videos the checks threw away

    chosen = look

    def make(clip: ShortClip, plain_reason: str = "") -> None:
        name = short_name(clip.index)
        # its side of a running test, when there is one: another look, or another line to open on
        ways, look = inp.openings.get(clip.moment_id) or {}, chosen
        side = inp.tests.give(SHORT, clip.index, lambda key: key != "reel_opening" or bool(ways))
        if side is not None and side.key == "reel_opening":
            clip = ways[side.value].model_copy(update={"index": clip.index})
        elif side is not None:
            look = publish_settings.looks(inp.tests.cfg(SHORT, clip.index)).shorts

        def render(style: str, **kw) -> ShortResult:
            began = time.monotonic()
            result = render_short_clip(
                inp.source, flac, clip, inp.media, inp.words, inp.job_dir / name,
                inp.job_dir / name.replace(".mp4", ".srt"), work / f"short_{clip.index:02d}", font,
                width=settings.shorts_width, height=settings.shorts_height,
                burn_captions=settings.shorts_burn_captions,
                style=style, look=look,
                recording_type=inp.recording_type, job_id=inp.job_id, index=clip.index,
                silences=silences, card_title=inp.title,
                card_picture=_card_picture(inp.job_dir, inp.source, clip, work) if look.end_card else None, **kw)
            result.render_s = round(time.monotonic() - began, 2)
            return result

        def check(result: ShortResult) -> Report:
            if not cfg.checks_on:
                return Report(problem=OFF)
            return checks.short(result, look, silences, cfg, inp.job_dir, name,
                                (settings.shorts_width, settings.shorts_height))

        try:
            result = render(pick_style(look.style, inp.job_id, clip.index), reel_plan=inp.reel_plan,
                            **({"plain_reason": plain_reason} if plain_reason else {}),
                            **({"critic": inp.critic} if inp.critic is not None and not plain_reason else {}),
                            **({"private": inp.private} if inp.private else {}))
            found = check(result)
            if found.failed:
                why = found.faults()
                told, short_told = f"A check found a fault: {why}", f"was made, and {why}"
                # once more, in the look that has the least that can go wrong. Not when the second opinion
                # cut a part off: that look shows the whole moment
                if not result.critic.get("decided"):
                    logger.warning("short %d: %s: made once more in the new look", clip.index, why)
                    try:
                        again = render("new")
                    except Exception:
                        _throw_away(result)
                        raise
                    result = _made_again(result, again, why)
                    found = check(result)
                    told = f"It was made twice, and both times a check found a fault. First: {why}. Then: {found.faults()}"
                    short_told = f"was made twice, and both times {found.faults()}"
                if found.failed and cfg.check_failed_short in ("drop", "next"):
                    _throw_away(result)
                    checks.decided(inp.job_dir, name, found, "dropped")
                    out.artifacts[name] = ArtifactInfo(path=name, status="failed",
                                                       reason=f"a check found a fault: {found.faults()}"[:300])
                    out.warnings.append(f"short {clip.index} was thrown away. {told}")
                    if cfg.check_failed_short == "next" and not plain_reason:
                        faulty.add(clip.moment_id)
                        raise NotForReel(short_told)
                    out.no_short_reason = f"No Short: it {short_told}."
                    taken.append(clip)
                    return
            _low_camera(result, cfg)
            _judged(result, found, cfg)
            checks.decided(inp.job_dir, name, found, result.quality_state)
            out.shorts.append(result)
            out.artifacts[name] = ArtifactInfo(path=name, duration_s=result.duration_s)
            out.artifacts[name.replace(".mp4", ".srt")] = ArtifactInfo(path=name.replace(".mp4", ".srt"), kind="text")
            out.warnings.extend(f"short {clip.index}: {note}" for note in [*result.notes, *result.quality_notes])
        except NotForReel:
            raise
        except Exception as exc:  # noqa: BLE001
            soft_fail(name, f"short {clip.index}", exc)
        taken.append(clip)
        if on_progress:
            on_progress(len(taken), max(len(taken), len(inp.shorts)))

    most = len(inp.shorts) if inp.shorts_most is None else inp.shorts_most
    tries = 0  # moments turned down in a row
    reels = look.style == "reel" or inp.tests.compares(SHORT, "shorts_style", "reel")
    for clip in [*inp.shorts, *(inp.spares if reels else [])]:
        if len(taken) >= most or tries >= cfg.reel_max_tries:
            break
        if refused or clip.index == 0:  # the order of selection no longer holds: look again
            if taken and not second_is_as_strong(taken[0], clip):
                continue
            if any(clip.start < t.end and t.start < clip.end for t in taken):
                continue
            clip = clip.model_copy(update={"index": len(taken) + 1})
        try:
            make(clip)
            tries = 0
        except NotForReel as exc:
            logger.info("the moment at %.0fs is no reel: it %s", clip.start, exc)
            refused.append((clip, str(exc)))
            tries += 1
    out.refused = [{"title": c.title, "start": round(c.start, 3), "end": round(c.end, 3), "reason": why}
                   for c, why in refused]
    if taken or not refused:
        return
    _, why = refused[0]
    # one that gives something away is not made in any look, and a faulty one was made in two
    fit = next(((c, w) for c, w in refused if w != GIVES_AWAY and c.moment_id not in faulty), None)
    if cfg.reel_no_plan == "plain" and fit is not None:
        make(fit[0].model_copy(update={"index": 1}), plain_reason=fit[1])
        return
    out.no_short_reason = (f"No reel: the best moment {why}." if len(refused) == 1 else
                           f"No reel: {len(refused)} moments were tried. The best one {why}.")


def _made_again(first: ShortResult, second: ShortResult, why: str) -> ShortResult:
    """The second try, with what is still true of the first. What the critic said stays as a
    note; it is no verdict on this one, which also has the words the plan had cut out."""
    second.fell_back = why
    second.notes.append(f"made again in the standard look, because of the first: {why}")
    second.render_s = round(first.render_s + second.render_s, 2)
    if first.critic:
        second.critic = {"state": "not_checked", "reason": "it was made again with the whole moment in it"}
    if first.quality_state == "warn" and first.critic.get("state") in ("fix", "drop"):
        second.quality_state = "warn"
        second.quality_notes = [*first.quality_notes, *second.quality_notes]
    return second


def _throw_away(result: ShortResult) -> None:
    for path in (result.path, result.srt_path, result.clean_path):
        if path is not None:
            Path(path).unlink(missing_ok=True)


def _judged(result: ShortResult, found: Report, cfg) -> None:
    """Puts what the checks found on the Short. A fault that is still there after the
    second try waits for a person, or goes out with its note, as the owner chose."""
    state = "hold" if found.failed and cfg.check_failed_short == "hold" else found.state
    result.quality_state = worst(result.quality_state, state)
    result.quality_notes += found.notes()
    result.checks = found.as_dict()


def _low_camera(result: ShortResult, cfg) -> None:
    """Marks a reel that hardly shows who is talking, and no shared screen either:
    a warning, or a person has to look at it first (the owner's choice)."""
    share = result.layout_metrics.get("on_camera")
    if result.style != "reel" or share is None or result.layout_metrics.get("screen"):
        return
    if 100 * share < cfg.reel_min_on_camera_pct:
        result.quality_state = cfg.reel_low_camera if cfg.reel_low_camera == "hold" else result.quality_state or "warn"
        result.quality_notes.append(f"the speaker is to be seen for only {round(100 * share)}% of it")


def _look_kwargs(hd: bool, gain_db: float | None = None) -> dict:
    """The full-video look options, only when they differ from today's: with
    everything off the renderers are called exactly as before."""
    kw: dict = {}
    if hd:
        kw["hd"] = True
    if gain_db is not None:
        kw["gain_db"] = gain_db
    return kw


def _hook_overlay(title: str, media: MediaInfo, work_dir: Path, bold_font: Path) -> dict[int, str] | None:
    """The topic as a large line over the first 3 s of the highlights reel:
    the first reel range only (the time restarts at 0 after the trim). The
    same wording as the title card. None when the title has no text."""
    lines = card_text(title)
    if not lines:
        return None
    work_dir.mkdir(parents=True, exist_ok=True)
    textfile = work_dir / "hook_title.txt"
    textfile.write_text("\n".join(lines), encoding="utf-8")
    height, width = media.even_height, media.even_width
    size = max(12, min(round(height * 0.075), int(0.9 * width / (0.55 * max(len(x) for x in lines)))))
    return {0: drawtext(bold_font, textfile, size=size, y="h*0.12") + ":enable=lt(t\\,3)"}


def _short_reason(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()
    first = text[0] if text else type(exc).__name__
    return first[:300]


# ------------------------------------------------------------------ topic cut


@dataclass
class TopicRender:
    """What `render_topic_cut` made: the file and how it is built."""

    path: Path
    frames: int
    duration_s: float
    open_s: float  # the cold open (0 = none)
    card_s: float  # the title card (0 = none)
    body_s: float  # the topic itself
    outro_s: float
    notes: list[str] = field(default_factory=list)
    # which frames of the recording the topic and the cold open show, for the checks
    body: RenderManifest | None = None
    opening: RenderManifest | None = None


def _single_range_edl(edl: EditDecisionList, start_s: float, end_s: float) -> EditDecisionList | None:
    """A one-range EDL on the cleaned EDL's frame grid for source seconds
    [start_s, end_s], or None when it is empty."""
    if edl.fps is None:
        return None
    fps = parse_rate(edl.fps)
    a = round_half_up(Fraction(start_s).limit_denominator(1000) * fps)
    b = round_half_up(Fraction(end_s).limit_denominator(1000) * fps)
    if edl.total_frames:
        b = min(b, edl.total_frames)
    if b <= a:
        return None
    one = EditDecisionList(
        ranges=[EDLRange(start=float(Fraction(a) / fps), end=float(Fraction(b) / fps), start_frame=a, end_frame=b)],
        source_duration=edl.source_duration, fps=edl.fps, fade_frames=edl.fade_frames, total_frames=edl.total_frames)
    validate_edl(one)
    return one


def render_topic_cut(
    inp: RenderInputs,
    cut,
    title: str,
    subtitle: str,
    out_path: Path,
    work_dir: Path,
    font: Path | None,
    bold_font: Path | None,
    gain_db: float | None = None,
    hd: bool = False,
    on_progress: ProgressFn | None = None,
) -> TopicRender:
    """One topic cut as its own video: the cold open (the best 15-40 s), a title
    card, the topic from its start, then the owner's outro. Frame-exact, with
    the full video's profile, loudness gain and HD choice. `cut` is a
    decide.topics.TopicCut. The cold open, the card and the outro are only
    ever left out (with a note), never the reason the cut fails; an error in
    the topic itself is raised. Everything temporary lives in `work_dir`,
    which is removed at the end (it also holds its own audio.flac, because the
    meeting's is long gone by now)."""
    from edl.builder import slice_edl

    settings = publish_settings.effective()
    media = inp.media
    work_dir = Path(work_dir)
    notes: list[str] = []
    tracks: list[Track] = []
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        flac = work_dir / "audio.flac"
        extract_audio_flac(inp.source, flac, media.audio_channels, media.duration)
        kw = _look_kwargs(hd, gain_db)
        body_edl = slice_edl(inp.edl, cut.src_start_frame, cut.src_end_frame)
        body = render_track(inp.source, flac, body_edl, media, work_dir / "body", "topic", on_progress, **kw)
        tracks.append(body)

        opening: Track | None = None
        if cut.open_span is not None:
            try:
                one = _single_range_edl(inp.edl, cut.open_span[0], cut.open_span[1])
                if one is not None:
                    opening = render_track(inp.source, flac, one, media, work_dir / "open", "topic_open", **kw)
                    tracks.append(opening)
            except Exception as exc:  # the open is a nicety
                if is_fatal(exc):
                    raise
                logger.exception("topic cut: cold open left out")
                notes.append(f"cold open skipped: {_short_reason(exc)}")

        card: Track | None = None
        if settings.title_card_s > 0 and font is not None:
            try:
                card = render_card(title, media, settings.title_card_s, work_dir / "card", font, bold_font,
                                   subtitle=subtitle, **_look_kwargs(hd))
                tracks.append(card)
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.exception("topic cut: title card left out")
                notes.append(f"title card skipped: {_short_reason(exc)}")

        outro: Track | None = None
        if inp.outro is not None:
            try:
                outro = render_clip(inp.outro, media, work_dir / "outro", "outro", **_look_kwargs(hd))
                tracks.append(outro)
                assert_concat_compatible([body.video, outro.video])
            except Exception as exc:
                if is_fatal(exc):
                    raise
                logger.exception("topic cut: outro left out")
                notes.append(f"outro skipped: {_short_reason(exc)}")
                outro = None

        parts = [t for t in (opening, card, body, outro) if t is not None]
        droppable = [(t, label) for t, label in ((card, "title card"), (opening, "cold open"), (outro, "outro"))
                     if t is not None]
        while True:
            try:
                header = assemble(parts, out_path, work_dir / "out", "topic")
                break
            except RenderAssertError:
                if not droppable:
                    raise
                dropped, label = droppable.pop(0)
                logger.exception("topic cut with the %s failed its asserts; retrying without it", label)
                notes.append(f"{label} skipped: it did not match the meeting video's encoding")
                parts = [t for t in parts if t is not dropped]
        frames = sum(t.frames for t in parts)
        fps = media.fps

        def secs(t: Track | None) -> float:
            return t.duration_s if t is not None and any(p is t for p in parts) else 0.0

        return TopicRender(path=out_path, frames=frames,
                           duration_s=header.video_duration or float(Fraction(frames) / fps),
                           open_s=secs(opening), card_s=secs(card), body_s=body.duration_s, outro_s=secs(outro),
                           notes=notes, body=body.manifest, opening=opening.manifest if opening is not None else None)
    finally:
        for t in tracks:
            t.delete()
        shutil.rmtree(work_dir, ignore_errors=True)
