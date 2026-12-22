#!/usr/bin/env bash
# Pull the latest main and rebuild, waiting for running jobs to finish first.
#
# GitHub Actions runs this after the tests pass on a push to main (see
# .github/workflows/tests.yml). Its SSH key is locked to this script in
# ~/.ssh/authorized_keys, so it can't open a shell. It also works by hand:
#   bash deploy/auto-update.sh
#
# Settings: WAIT_MINUTES (default 45) is how long to wait for busy jobs.
set -euo pipefail

# Everything runs inside main(): bash reads the whole function before it
# starts, so "git reset" replacing this file mid-run can't break it.
main() {
  local repo_dir data_dir wait_minutes log
  repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  data_dir="${DATA_DIR:-$repo_dir/data}"
  wait_minutes="${WAIT_MINUTES:-45}"
  log="$repo_dir/auto-update.log"
  cd "$repo_dir"

  # GitHub may hand over a new Claude key on stdin (never as an argument, which
  # every process on the machine could read, and never printed).
  local new_key
  new_key="$(incoming_key)"
  exec </dev/null

  # One update at a time.
  exec 9>"$repo_dir/.auto-update.lock"
  if ! flock -n 9; then
    echo "Another update is already running." >&2
    exit 1
  fi

  exec > >(tee -a "$log") 2>&1
  echo "=== $(date -u +%FT%TZ) update requested"

  # While this file is there the autopilot starts no new job or upload (it
  # ignores one older than 2 h), so nothing begins that the restart would cut
  # off. It goes away however this script ends.
  deploy_flag="$data_dir/state/.deploying"
  if mkdir -p "$data_dir/state" && date -u +%FT%TZ > "$deploy_flag"; then
    trap 'rm -f "$deploy_flag"' EXIT
  else
    echo "Could not write $deploy_flag; the autopilot may start work during the update."
  fi

  # A restart kills any meeting being cut or uploaded, so wait for them.
  local waited=0
  while true; do
    local busy
    busy="$(busy_jobs "$data_dir/jobs")"
    [[ "$busy" == "0" ]] && break
    if (( waited >= wait_minutes )); then
      echo "Still $busy job(s) running after $wait_minutes min. Not updating."
      echo "Update by hand later: bash deploy/auto-update.sh"
      exit 1
    fi
    echo "$busy job(s) running, waiting (${waited}/${wait_minutes} min)"
    sleep 60
    waited=$((waited + 1))
  done

  echo "==> Pulling main"
  local before after
  before="$(git rev-parse --short HEAD)"
  git fetch --quiet origin main
  # The server never has its own code changes; .env, deploy/caddy.env and
  # data/ are ignored by git, so this keeps them.
  git reset --quiet --hard origin/main
  after="$(git rev-parse --short HEAD)"
  echo "$before -> $after"

  if [[ -n "$new_key" ]]; then
    set_claude_key "$new_key"
  fi

  # Every build leaves layers in Docker's build cache, and the image is large
  # (torch, WhisperX): the cache filled the disk once (2026-11-24, "no space
  # left on device" mid-build). Below MIN_FREE_GB free, clear old images and
  # the whole build cache first; the build is slower, but it finishes.
  local free_gb
  free_gb="$(df -BG --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -dc '0-9')"
  if [[ -n "$free_gb" ]] && (( free_gb < ${MIN_FREE_GB:-15} )); then
    echo "==> Only ${free_gb} GB free: clearing old images and the build cache"
    docker image prune -af >/dev/null || true
    docker builder prune -af >/dev/null || true
    free_gb="$(df -BG --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -dc '0-9')"
    echo "Now ${free_gb:-?} GB free"
  fi

  echo "==> Rebuilding"
  # The buddies' shared network (buddy-hub makes it too); Caddy joins it to reach them.
  docker network inspect flobrain >/dev/null 2>&1 || docker network create flobrain >/dev/null
  docker compose up -d --build --remove-orphans
  # Caddy reads its config from a mounted file and compose doesn't notice a
  # changed file: recreate Caddy whenever the Caddyfile isn't the one it was
  # last started with (remembered in .caddyfile.sha, ignored by git).
  local caddy_sum
  caddy_sum="$(sha256sum deploy/Caddyfile | cut -d' ' -f1)"
  if [[ "$(cat .caddyfile.sha 2>/dev/null || true)" != "$caddy_sum" ]]; then
    echo "==> The Caddyfile changed: recreating Caddy"
    docker compose up -d --force-recreate --no-deps caddy
    echo "$caddy_sum" > .caddyfile.sha
  fi

  echo "==> Waiting for the app to be healthy"
  local i
  for i in $(seq 1 60); do
    if docker compose ps app 2>/dev/null | grep -q "(healthy)"; then
      echo "Healthy after ~$((i * 5))s"
      # owner, 2026-11-27: after a good update, keep only the running image:
      # every older image and the whole build cache go (the next build is
      # slower, but the disk never fills up again)
      docker image prune -af >/dev/null || true
      docker builder prune -af >/dev/null || true
      echo "$(df -BG --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -dc '0-9') GB free after cleanup"
      echo "=== done: $after"
      return 0
    fi
    sleep 5
  done
  # This script's output is a public CI log: only why the container is not
  # healthy goes there. The app's own lines (meeting names, people) stay here.
  docker compose logs --no-color --tail 200 app > "$repo_dir/auto-update.app.log" 2>&1 || true
  chmod 600 "$repo_dir/auto-update.app.log" || true
  echo "The app didn't become healthy within 5 minutes: $(exit_reason)."
  echo "Its log lines are on the server, in auto-update.app.log."
  exit 1
}

# Why the app's container is not healthy, in a few words that name nothing private.
exit_reason() {
  local id
  id="$(docker compose ps -aq app 2>/dev/null | head -n 1)"
  if [[ -z "$id" ]]; then
    echo "there is no container"
    return 0
  fi
  docker inspect --format \
    '{{.State.Status}}, exit code {{.State.ExitCode}}, out of memory {{.State.OOMKilled}}, restarts {{.RestartCount}}' \
    "$id" 2>/dev/null || echo "its state can't be read"
}

# The Claude key GitHub sent: one line on stdin, ANTHROPIC_API_KEY=<key>.
# Nothing when the script is run by hand or no key was sent.
incoming_key() {
  local line=""
  if [[ -t 0 ]]; then
    return 0
  fi
  IFS= read -r -t 10 line || true
  line="${line%$'\r'}"
  if [[ "$line" == ANTHROPIC_API_KEY=* ]]; then
    printf '%s' "${line#ANTHROPIC_API_KEY=}"
  fi
}

# Puts a new Claude key in .env (the container picks it up when it is started
# again below). A key Claude doesn't accept never replaces the one in use. The
# key itself is never printed: this script's output is a public CI log.
set_claude_key() {
  local key="$1" code tmp
  if [[ ! "$key" =~ ^sk-ant-[A-Za-z0-9_-]{20,}$ ]]; then
    echo "==> Claude key: what GitHub sent doesn't look like a key. Keeping the current one."
    return 0
  fi
  if [[ ! -f .env ]]; then
    echo "==> Claude key: there is no .env on this server. Not changed."
    return 0
  fi
  if grep -qxF -f <(printf 'ANTHROPIC_API_KEY=%s\n' "$key") .env; then
    echo "==> Claude key: already the one in use."
    return 0
  fi
  # curl reads the header from stdin, so the key isn't in the process list
  code="$(printf 'header = "x-api-key: %s"\n' "$key" \
    | curl -sS -m 20 -o /dev/null -w '%{http_code}' -K - \
        -H 'anthropic-version: 2023-06-01' https://api.anthropic.com/v1/models 2>/dev/null || true)"
  if [[ "$code" != "200" ]]; then
    echo "==> Claude key: Claude didn't accept the new key (HTTP ${code:-none}). Keeping the current one."
    return 0
  fi
  tmp="$(umask 077; mktemp .env.XXXXXX)"
  {
    grep -vE '^[[:space:]]*(export[[:space:]]+)?ANTHROPIC_API_KEY[[:space:]]*=' .env || true
    printf 'ANTHROPIC_API_KEY=%s\n' "$key"
  } > "$tmp"
  chmod --reference=.env "$tmp"
  mv -f "$tmp" .env
  echo "==> Claude key: the new key works and is now in place."
}

# Prints how many jobs are still being processed, waiting in the queue, or
# uploading to YouTube (the full video or any of its shorts). A job is done
# with once it reaches one of the `finished` statuses (core/models.py
# TERMINAL_STATUSES; a test keeps the two lists equal), so a stage added later
# is waited for without editing this. A job only waiting for Zoom's
# transcript is not waited for (owner, 2026-11-01): the restart marks it
# interrupted, to be run again (the autopilot retries its meetings itself).
busy_jobs() {
  python3 - "$1" "${STALE_MINUTES:-90}" <<'PY'
import json, pathlib, sys, time
finished = {"done", "failed", "skipped_desync", "skipped_empty", "cancelled", "decided"}
not_waited_for = {"waiting_transcript"}
uploading = {"queued", "uploading"}
# A job whose record hasn't changed for this long is stuck (a working job
# writes its progress far more often): it must not block every update
# (2026-11-27: one stuck job held two deploys for 45 minutes each).
stale_after = float(sys.argv[2] if len(sys.argv) > 2 else 90) * 60
count = 0
for path in pathlib.Path(sys.argv[1]).glob("*/job.json"):
    try:
        job = json.loads(path.read_text())
        age = time.time() - path.stat().st_mtime
    except (OSError, ValueError):
        continue
    if age > stale_after:
        continue
    shorts = job.get("youtube_shorts") or {}
    busy_upload = job.get("youtube_status") in uploading or any(
        isinstance(s, dict) and s.get("status") in uploading for s in shorts.values()
    )
    status = job.get("status")
    if (status and status not in finished and status not in not_waited_for) or busy_upload:
        count += 1
print(count)
PY
}

main "$@"
exit
