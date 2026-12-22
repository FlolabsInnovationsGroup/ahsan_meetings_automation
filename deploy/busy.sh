#!/usr/bin/env bash
# What the app is doing now, in one line: "idle", or "rendering" and "uploading".
# Every deploy on this server asks before it restarts the app or builds beside it
# (deploy/auto-update.sh, and the deploy of the other services). No answer counts
# as busy.
#
# A job is over once it reaches one of the `finished` statuses (core/models.py
# TERMINAL_STATUSES; a test keeps the two lists equal), so a stage added later
# is waited for without editing this. A job only waiting for Zoom's transcript
# is not waited for (owner, 2026-11-01): the restart marks it interrupted, to be
# run again (the autopilot retries its meetings itself).
set -euo pipefail
# shellcheck source=deploy/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

jobs="$(editor_data_dir "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)")/jobs"
python3 - "$jobs" "${STALE_MINUTES:-90}" <<'PY'
import json, pathlib, sys, time
finished = {"done", "failed", "skipped_desync", "skipped_empty", "cancelled", "decided"}
not_waited_for = {"waiting_transcript"}
uploading = {"queued", "uploading"}
# A job whose record hasn't changed for this long is stuck (a working job
# writes its progress far more often): it must not block every update
# (2026-11-27: one stuck job held two deploys for 45 minutes each).
stale_after = float(sys.argv[2]) * 60
words = set()
for path in pathlib.Path(sys.argv[1]).glob("*/job.json"):
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
        age = time.time() - path.stat().st_mtime
    except (OSError, ValueError):
        continue
    if age > stale_after or not isinstance(job, dict):
        continue
    uploads = [job.get("youtube_status")]
    for kind in ("youtube_shorts", "youtube_topics"):
        uploads += [u.get("status") for u in (job.get(kind) or {}).values() if isinstance(u, dict)]
    if uploading.intersection(uploads):
        words.add("uploading")
    status = job.get("status")
    if status and status not in finished and status not in not_waited_for:
        words.add("rendering")
print(" ".join(sorted(words)) or "idle")
PY
