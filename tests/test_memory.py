"""What a job may hold in memory, and how much it needed: the transcription in a process of its
own with the same words, the models let go after the Shorts, and the numbers kept."""

import os
import sys
import threading
import time

import pytest

from core import memory
from core.config import get_settings
from core.errors import InsufficientDisk, JobCancelled
from core.models import JobRecord, JobStatus
from core.proc import set_poll_hook
from transcribe import whisperx_backend as backend

# A WhisperX that makes its words out of the file it is given, with awkward numbers, a word without
# times and one without a speaker. It fails or hangs when the recording says so.
FAKE = '''
import os, time
from . import diarize
log = os.environ["FAKE_WHISPERX_LOG"]
def note(text):
    with open(log, "a") as f:
        f.write(text + "\\n")
class Model:
    def __init__(self, name):
        self.name = name
        note("load " + name)
    def __del__(self):
        try:
            note("gone " + self.name)
        except Exception:
            pass
    def transcribe(self, audio, batch_size):
        assert batch_size == 16
        return {"language": "en", "segments": [{"text": t} for t in audio]}
def load_audio(path):
    text = open(path, encoding="utf-8").read()
    if text == "boom":
        raise RuntimeError("the audio can't be read")
    if text == "full":
        raise OSError(28, "No space left on device")
    if text == "hang":
        time.sleep(60)
    if text == "killed":
        os._exit(137)
    note(f"process {os.getpid()}")
    return text.split(".")
def load_model(name, device, compute_type):
    return Model("asr")
def load_align_model(language_code, device):
    return Model("align"), {"language": language_code}
def align(segments, model, meta, audio, device, return_char_alignments):
    out, t = [], 0.1
    for s in segments:
        words = []
        for w in s["text"].split():
            words.append({"word": w, "start": t, "end": t + 1 / 3, "score": 0.1 if w == "mumbled" else 0.9}
                         if w != "-" else {"word": w})
            t += 0.7
        out.append({"words": words})
    return {"segments": out if "start" in segments[0] else out[::-1]}  # a Short's lines come with their times
def assign_word_speakers(who, result):
    for i, s in enumerate(result["segments"]):
        for w in s["words"][1:]:
            w["speaker"] = f"SPEAKER_{i:02d}"
    return result
'''


@pytest.fixture
def whisperx(tmp_path, monkeypatch):
    package = tmp_path / "fake" / "whisperx"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(FAKE)
    (package / "diarize.py").write_text(
        "class DiarizationPipeline:\n    def __init__(self, model_name, token, device):\n        assert token == 'hf'\n"
        "    def __call__(self, audio):\n        return []\n")
    log = tmp_path / "log"
    log.write_text("")
    monkeypatch.setenv("FAKE_WHISPERX_LOG", str(log))
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.syspath_prepend(str(package.parent))
    monkeypatch.setenv("HF_TOKEN", "hf")
    get_settings.cache_clear()
    yield log
    for name in [m for m in sys.modules if m.split(".")[0] == "whisperx"]:
        del sys.modules[name]


def recording(tmp_path, text: str):
    path = tmp_path / "meeting one.mp4"
    path.write_text(text, encoding="utf-8")
    return path


# ------------------------------------------------------------------ the child process


def test_the_child_process_gives_the_same_words_as_before(whisperx, tmp_path):
    path = recording(tmp_path, "We moved the café store - to Redis. It took “two” days. Done")
    here, child = backend.transcribe_here(path), backend.transcribe(path)
    assert child == here and len(child) == 12
    assert [w.start for w in child] == sorted(w.start for w in child) and "UNKNOWN" in {w.speaker for w in child}
    pids = [line for line in whisperx.read_text().splitlines() if line.startswith("process")]
    assert pids[0] == f"process {os.getpid()}" and pids[1] != pids[0]


def test_how_sure_the_aligner_is_of_a_word_is_known_after_the_child_process(whisperx, tmp_path, monkeypatch):
    """The words come out of the child. The Short's own aligner says how sure it is of each of them,
    also after its model was let go: a plain dict would count every word as sure."""
    from slice import align

    words = backend.transcribe(recording(tmp_path, "We mumbled it"))
    assert [w.word for w in words] == ["We", "mumbled", "it"]
    processes = [line for line in whisperx.read_text().splitlines() if line.startswith("process")]
    assert processes and f"process {os.getpid()}" not in processes  # none of it was done in here
    monkeypatch.setattr(align, "_load_audio", lambda *a: None)
    for _ in range(2):
        got = align.align_clip(tmp_path / "audio.flac", words, 0.0, 3.0)
        assert isinstance(got, align.WordTimes)
        assert got.scores == {id(words[0]): [0.9], id(words[1]): [0.1], id(words[2]): [0.9]}
        assert [align.sure_words(got, w, 0.3) for w in words] == [[True], [False], [True]]
        memory.release_models()


def test_only_one_model_is_held_at_a_time(whisperx, tmp_path):
    backend.transcribe(recording(tmp_path, "One. Two"))
    steps = [line for line in whisperx.read_text().splitlines() if not line.startswith("process")]
    assert steps == ["load asr", "gone asr", "load align", "gone align"]


def test_what_whisperx_says_reaches_the_job(whisperx, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="^the audio can't be read$"):
        backend.transcribe(recording(tmp_path, "boom"))
    with pytest.raises(InsufficientDisk):  # tried again later, as before
        backend.transcribe(recording(tmp_path, "full"))
    with pytest.raises(RuntimeError, match="the server ran out of memory"):
        backend.transcribe(recording(tmp_path, "killed"))


def test_a_transcription_can_be_cancelled(whisperx, tmp_path):
    def cancelled():
        raise JobCancelled("stopped by a person")

    set_poll_hook(cancelled, 0.5)
    started = time.monotonic()
    try:
        with pytest.raises(JobCancelled):
            backend.transcribe(recording(tmp_path, "hang"))
    finally:
        set_poll_hook(None)
    assert time.monotonic() - started < 30


# ------------------------------------------------------------------ the models of the Shorts


def test_the_models_are_let_go_after_the_shorts(monkeypatch, tmp_path):
    import types

    from reel import speaker
    from slice import align

    loads = []
    monkeypatch.setitem(sys.modules, "whisperx", types.SimpleNamespace(
        load_align_model=lambda language_code, device: (loads.append(language_code), {})))
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", types.SimpleNamespace(
        RapidOCR=lambda intra_op_num_threads: loads.append("names")))
    memory.release_models()
    align._model("en"), align._model("en"), speaker._reader()
    assert loads == ["en", "names"]  # kept between the Shorts of a meeting
    memory.release_models()
    assert align._model.cache_info().currsize == 0 == speaker._reader.cache_info().currsize
    align._model("en")
    assert loads == ["en", "names", "en"]
    memory.release_models()


def test_a_render_lets_the_models_go_before_the_zip_is_made(monkeypatch):
    import deliver
    import outputs
    import pipeline
    from tests.test_reel_wiring import _make_job, _scored_meeting

    calls: list = []
    _scored_meeting(monkeypatch, calls)
    order = []
    short, bundle, release = outputs.render_short_clip, deliver.write_bundle, memory.release_models
    monkeypatch.setattr(outputs, "render_short_clip", lambda *a, **k: (order.append("short"), short(*a, **k))[1])
    monkeypatch.setattr(memory, "release_models", lambda: (order.append("released"), release())[1])
    monkeypatch.setattr(deliver, "write_bundle", lambda *a, **k: (order.append("zip"), bundle(*a, **k))[1])
    job = _make_job("job-memory", native_transcript_path="t.vtt")
    pipeline.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    assert order[0] == "short" and order[-2:] == ["released", "zip"]
    assert job.video_s == 600.0


# ------------------------------------------------------------------ measuring


def test_memory_is_what_the_processes_hold_and_what_was_swapped(tmp_path):
    (tmp_path / "memory.stat").write_text("anon 1000\nfile 99999\nshmem 10\n")
    assert memory.used_bytes(tmp_path) == 1010
    (tmp_path / "memory.swap.current").write_text("500\n")
    assert memory.used_bytes(tmp_path) == 1510
    assert memory.used_bytes(tmp_path / "none") is None
    (tmp_path / "memory.max").write_text("max\n")
    assert memory.limit_bytes(tmp_path) is None
    (tmp_path / "memory.max").write_text("2411724800\n")
    assert memory.limit_bytes(tmp_path) == 2411724800


def test_the_meter_keeps_the_most():
    values = iter([100, 900, 300])
    seen = threading.Event()

    def read():
        value = next(values, None)
        if value is None:
            seen.set()
            return 200 * memory.MB
        return value * memory.MB

    meter = memory.Meter(read, every_s=0.01).start()
    assert seen.wait(5)
    meter.stop()
    assert meter.peak_mb == 900


def test_a_job_remembers_what_it_needed_after_it_is_deleted(monkeypatch):
    from api.jobs import JobStore
    from api.queue import JobQueue

    monkeypatch.setattr(memory.Meter, "__init__", _fixed_meter(1500))
    store = JobStore()
    queue = JobQueue(store)
    job = JobRecord(job_id="abc")
    store.create(job)
    update = queue.make_updater("abc")

    def work():
        job.status = JobStatus.DOWNLOADING
        update(job)
        time.sleep(0.3)  # waiting for Zoom is not counted
        job.status = JobStatus.TRANSCRIBING
        job.video_s = 0.5
        update(job)
        time.sleep(0.2)
        job.status = JobStatus.DONE
        update(job)

    queue.submit("abc", work)
    assert queue.wait_idle()
    kept = store.get("abc")
    assert kept.peak_memory_mb == 1500 and 0.1 <= kept.work_s < 0.45
    found = memory.summary()
    assert found["jobs"] == 1 and found["peak_mb"] == 1500 == found["peak_transcribing_mb"]
    assert found["per_video_second"] == memory.per_video_second(kept.work_s, 0.5)


def _fixed_meter(mb: int):
    real = memory.Meter.__init__
    return lambda self: real(self, read=lambda: mb * memory.MB)
