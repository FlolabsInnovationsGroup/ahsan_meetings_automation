#!/usr/bin/env bash
# Deletes loose uploads and transcripts older than RETENTION_DAYS. Installed as
# a daily cron job by deploy/setup-ec2.sh.
#
# It never touches the job folders ($DATA_DIR/jobs): how long a job is kept is
# decided in one place, the app ("Delete finished jobs after" on the page, see
# api/main.py sweep_old_jobs), which knows what waits for a person, what is
# still uploading and what must be kept.
set -euo pipefail

DATA_DIR="${DATA_DIR:?DATA_DIR must be set}"
RETENTION_DAYS="${RETENTION_DAYS:-3}"

echo "$(date -Is) pruning files older than ${RETENTION_DAYS} days in ${DATA_DIR}"

for sub in videos transcripts; do
  if [[ -d "$DATA_DIR/$sub" ]]; then
    find "$DATA_DIR/$sub" -type f ! -name .gitkeep -mtime +"$RETENTION_DAYS" -print -delete
  fi
done
