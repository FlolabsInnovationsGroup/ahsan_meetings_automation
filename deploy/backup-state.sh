#!/usr/bin/env bash
# Copies the app's memory (data/state: the list of what is on YouTube, the
# upload journal, the autopilot's meetings, the archive, the settings) away from
# this server. Installed as a daily cron job by deploy/setup-ec2.sh; safe to run
# by hand: bash deploy/backup-state.sh
#
# On a server with the other services their backup does it: encrypted, and with the
# keys (/opt/flobrain/buddy-hub/deploy/backup.sh). On a server of its own the copy goes
# to the bucket in STATE_BACKUP_S3_URI in the repo's .env, one folder per day, e.g.
#   STATE_BACKUP_S3_URI=s3://example-backups/highlight-cutter
# Permission comes from the EC2 machine's IAM role (s3:PutObject on that
# bucket), so no AWS keys are stored on the server.
#
# Without either there is no backup, and that is an error: this ends with 1, and
# the page and GET /health say so. (The second copy in data/state-backup is on
# the same disk.)
set -euo pipefail
# the snap AWS CLI lives in /snap/bin, which cron's PATH doesn't have
export PATH="$PATH:/snap/bin:/usr/local/bin"
# shellcheck source=deploy/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$(editor_data_dir "$REPO_DIR")"

say() { echo "$(date -Is) $*"; }

# safe_copy <arguments>, in the app's container as the owner of the files; when the
# app is down, with the server's own Python. The folder named must be under /data.
safe_copy() {
  if [[ -n "$(cd "$REPO_DIR" && docker compose ps -q --status running app 2>/dev/null || true)" ]]; then
    (cd "$REPO_DIR" && docker compose exec -T app python -m ledger.safe_copy "$@" </dev/null)
  else
    STORAGE_DIR="$DATA_DIR" python3 "$REPO_DIR/ledger/safe_copy.py" "${@/#\/data\//$DATA_DIR/}"
  fi
}

fail() {
  say "BACKUP FAILED: $1" >&2
  [[ ! -d "$DATA_DIR/state" ]] || safe_copy --failed "$1" || true
  exit 1
}

script="${FLOBRAIN_DIR:-/opt/flobrain}/buddy-hub/deploy/backup.sh"
if [[ -f "$script" ]]; then
  code=0
  bash "$script" --reason "daily copy of the Editor" editor || code=$?
  case "$code" in
    0) ;;
    3) fail "the copy exists only on this server" ;;
    *) fail "the backup script ended with $code" ;;
  esac
  safe_copy --away
  say "done"
  exit 0
fi

target="${STATE_BACKUP_S3_URI:-$(env_value "$REPO_DIR/.env" STATE_BACKUP_S3_URI)}"
[[ -n "$target" ]] || fail "no place to copy to (STATE_BACKUP_S3_URI in .env is empty)"
[[ -d "$DATA_DIR/state" ]] || fail "$DATA_DIR/state does not exist"
command -v aws >/dev/null 2>&1 || fail "the AWS command line is missing: sudo snap install aws-cli --classic"

copies="$DATA_DIR/backup-tmp"
trap 'rm -rf "${copies:?}"' EXIT
safe_copy /data/backup-tmp || fail "a database could not be copied"

to="${target%/}/$(date -u +%F)"
say "copying $DATA_DIR/state to $to/"
aws s3 cp --recursive --only-show-errors --exclude "*.sqlite*" --exclude "*.tmp" "$DATA_DIR/state" "$to/" \
  || fail "the copy did not arrive"
aws s3 cp --recursive --only-show-errors "$copies" "$to/" || fail "the copy of the databases did not arrive"
safe_copy --away
say "done"
