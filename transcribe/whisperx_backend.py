"""Our own transcription, for a recording without a transcript.

It runs in a process of its own (transcribe/whisperx_child.py): its three models take
gigabytes, and only the end of a process gives all of that back. When the server runs
out of memory the child is stopped, not the app with its page, its queue and the
other jobs' uploads. The words are the same either way; only where the work happens
differs.
"""

import gc
import json
import sys
import tempfile
from pathlib import Path

from core.config import get_settings
from core.errors import InsufficientDisk
from core.logging import get_logger
from core.models import Word
from core.proc import MediaCommandError, run_checked

logger = get_logger(__name__)

CHILD = Path(__file__).with_name("whisperx_child.py")
KILLED = (-9, 137)  # what the system's "out of memory" stop looks like


def transcribe(path: Path) -> list[Word]:
    """The words of a recording, with speakers. While the child works the job shows signs
    of life and can be cancelled, like during a render (core/proc.py)."""
    with tempfile.TemporaryDirectory(prefix="whisperx-") as folder:
        out = Path(folder) / "words.json"
        try:
            run_checked([sys.executable, str(CHILD), str(path), str(out)])
        except MediaCommandError as exc:
            if exc.returncode in KILLED:
                raise RuntimeError("the transcription was stopped by the system: the server ran out of memory") from exc
            raise
        answer = json.loads(out.read_text(encoding="utf-8"))
    if "error" in answer:
        raise (InsufficientDisk if answer.get("disk_full") else RuntimeError)(answer["error"])
    return [Word.model_validate(w) for w in answer["words"]]


def transcribe_here(path: Path) -> list[Word]:
    """Run WhisperX transcription + forced alignment + pyannote diarization, in this process.

    Self-hosted and free (section 5) — the only external dependency is the HF
    token needed to pull the gated pyannote diarization models. Imports are
    lazy so the rest of the service can run/test without torch installed.
    """
    import whisperx

    settings = get_settings()
    device = settings.whisperx_device
    compute_type = settings.whisperx_compute_type

    audio = whisperx.load_audio(str(path))

    model = whisperx.load_model(settings.whisperx_model, device, compute_type=compute_type)
    result = model.transcribe(audio, batch_size=16)
    del model  # one model at a time: each is only needed for its own step
    gc.collect()

    align_model, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], align_model, metadata, audio, device, return_char_alignments=False)
    del align_model
    gc.collect()

    if not settings.hf_token:
        raise RuntimeError(
            "HF_TOKEN is not set — a Hugging Face token is required to load the "
            "gated pyannote diarization models used by WhisperX."
        )

    diarize_model = whisperx.diarize.DiarizationPipeline(
        model_name=settings.whisperx_diarize_model, token=settings.hf_token, device=device
    )
    diarize_segments = diarize_model(audio)
    result = whisperx.assign_word_speakers(diarize_segments, result)

    words: list[Word] = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            if "start" not in w or "end" not in w:
                # Punctuation-only tokens sometimes fail forced alignment; skip them.
                continue
            words.append(
                Word(
                    word=w["word"],
                    start=float(w["start"]),
                    end=float(w["end"]),
                    speaker=w.get("speaker", "UNKNOWN"),
                )
            )

    words.sort(key=lambda w: w.start)
    return words
