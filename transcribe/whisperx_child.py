"""The process that transcribes (see whisperx_backend.py):

    python transcribe/whisperx_child.py RECORDING WORDS.json

Writes {"words": [...]}, or {"error": "...", "disk_full": bool} when it can't.
"""

import json
import sys
from pathlib import Path

# started as a file: this folder's modules must not hide installed ones, the app's must be found
sys.path[0] = str(Path(__file__).resolve().parent.parent)


def stop_me_first() -> None:
    """When memory runs out, the system stops this process before the app (Linux)."""
    try:
        Path("/proc/self/oom_score_adj").write_text("900")
    except OSError:
        pass


def main(recording: str, out: str) -> int:
    stop_me_first()
    from transcribe.whisperx_backend import transcribe_here

    try:
        answer = {"words": [w.model_dump() for w in transcribe_here(Path(recording))]}
    except Exception as exc:  # noqa: BLE001 - said on the job, as if it had happened in the app
        from core.errors import is_disk_full

        answer = {"error": str(exc) or type(exc).__name__, "disk_full": is_disk_full(exc)}
    Path(out).write_text(json.dumps(answer), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
