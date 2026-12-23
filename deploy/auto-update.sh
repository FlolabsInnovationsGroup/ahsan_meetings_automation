#!/usr/bin/env bash
# Pull the latest main and rebuild, waiting for running jobs to finish first.
#
# GitHub Actions runs this after the tests pass on a push to main (see
# .github/workflows/tests.yml). Its SSH key is locked to this script in
# ~/.ssh/authorized_keys, so it can't open a shell. It also works by hand:
#   bash deploy/auto-update.sh
#
# The image that runs now is kept as highlight-cutter:previous. When the new one
# doesn't build or doesn't become healthy, the server goes back to it and to its
# commit, without building anything.
#
# The other services on this server have a deploy of their own. Two builds at once
# don't fit in its memory, so whoever builds holds one shared lock
# (/var/lib/flobrain-deploy/lock); a file "hold" beside it stops every deploy.
#
# Settings: WAIT_MINUTES (default 45) is how long to wait for busy jobs,
# LOCK_WAIT_S (1800) how long for another deploy.
set -euo pipefail
# shellcheck source=deploy/common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

IMAGE=highlight-cutter
LABEL=com.flolabs.highlight-cutter=true
LOCK_DIR="${FLOBRAIN_STATE_DIR:-/var/lib/flobrain-deploy}"

# Everything runs inside main(): bash reads the whole function before it
# starts, so "git reset" replacing this file mid-run can't break it.
main() {
  local wait_minutes log
  repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  data_dir="$(editor_data_dir "$repo_dir")"
  wait_minutes="${WAIT_MINUTES:-45}"
  log="$repo_dir/auto-update.log"
  cd "$repo_dir"

  # GitHub may hand over a new Claude key on stdin (never as an argument, which
  # every process on the machine could read, and never printed).
  local new_key
  new_key="$(incoming_key)"
  exec </dev/null

  # One update at a time.
  exec 8>"$repo_dir/.auto-update.lock"
  if ! flock -n 8; then
    echo "Another update is already running." >&2
    exit 1
  fi

  exec > >(tee -a "$log") 2>&1
  echo "=== $(date -u +%FT%TZ) update requested"
  started=$SECONDS
  check_lock_folder
  stop_when_on_hold

  # While this file is there the autopilot starts no new job or upload (it
  # ignores one older than 2 h), so nothing begins that the restart would cut
  # off. It goes away however this script ends.
  deploy_flag="$data_dir/state/.deploying"
  flag_mark="editor $$ $(date -u +%FT%TZ)"
  trap lower_flag EXIT
  raise_flag

  # A restart kills any meeting being cut or uploaded, so wait for them, and
  # never with the shared lock in hand: the other services deploy meanwhile.
  local waited=0 busy
  while true; do
    busy="$(working)"
    if [[ "$busy" == idle ]]; then
      take_shared_lock
      stop_when_on_hold
      busy="$(working)"
      [[ "$busy" == idle ]] && break
      exec 9>&-
    fi
    if (( waited >= wait_minutes )); then
      echo "Still $busy after $wait_minutes min. Not updating."
      echo "Update by hand later: bash deploy/auto-update.sh"
      report waiting "reason=still $busy"
      exit 1
    fi
    echo "$busy, waiting (${waited}/${wait_minutes} min)"
    sleep "${WAIT_STEP_S:-60}"
    waited=$((waited + 1))
    raise_flag
  done
  # what is there now is ours or was left behind: whoever builds holds the lock
  echo "$flag_mark" > "$deploy_flag" || echo "Could not write $deploy_flag; the autopilot may start work during the update."

  echo "==> Pulling main"
  before="$(git rev-parse HEAD)"
  after="$before"
  if ! git fetch --quiet origin main; then
    echo "GitHub can't be reached. Nothing was changed."
    report failed "reason=no connection to GitHub" "version=${before:0:12}"
    exit 1
  fi
  keep_running_image
  # The server never has its own code changes; .env, deploy/caddy.env and
  # data/ are ignored by git, so this keeps them.
  git reset --quiet --hard origin/main
  after="$(git rev-parse HEAD)"
  echo "${before:0:7} -> ${after:0:7}"

  if [[ -n "$new_key" ]]; then
    set_claude_key "$new_key"
  fi

  make_room

  echo "==> Rebuilding"
  # The buddies' shared network (buddy-hub makes it too); Caddy joins it to reach them.
  docker network inspect flobrain >/dev/null 2>&1 || docker network create flobrain >/dev/null
  if ! docker compose build app; then
    echo "The new version doesn't build. The running one was not touched."
    git reset --quiet --hard "$good_commit"
    report failed "reason=does not build" "version=${after:0:12}" "seconds=$((SECONDS - started))"
    exit 1
  fi
  if ! caddyfile_is_valid; then
    go_back "caddyfile not valid" "the front door's settings (deploy/Caddyfile) are not valid"
  fi
  if ! docker compose up -d --no-build --remove-orphans; then
    go_back "containers did not start" "the containers could not be started"
  fi

  echo "==> Waiting for the app to be healthy"
  if ! wait_healthy; then
    # This script's output is a public CI log: only why the container is not
    # healthy goes there. The app's own lines (meeting names, people) stay here.
    docker compose logs --no-color --tail 200 app > "$repo_dir/auto-update.app.log" 2>&1 || true
    chmod 600 "$repo_dir/auto-update.app.log" || true
    echo "Its log lines are on the server, in auto-update.app.log."
    go_back "not healthy" "the app didn't become healthy ($(exit_reason))"
  fi
  if ! renew_caddy; then
    go_back "front door did not start" "the front door didn't start"
  fi

  # The previous image stays, to go back to; older ones of this app go, and so do
  # the leftovers of builds nothing used for two days (the disk filled up once,
  # 2026-11-27). Images of the other services are theirs to clear.
  prune_own_images
  docker builder prune -af --filter until=48h >/dev/null || true
  echo "$(free_gb) GB free after cleanup"
  report ok "version=${after:0:12}" "seconds=$((SECONDS - started))"
  echo "=== done: ${after:0:7}"
}

# ------------------------------------------------------------------ waiting

working() { # what the app is doing now; no answer counts as work
  local words
  words="$(bash "$repo_dir/deploy/busy.sh" 2>/dev/null | tail -n 1)" || words=""
  echo "${words:-unknown}"
}

raise_flag() { # ours, unless another deploy's flag is there already
  mkdir -p "$data_dir/state" || true
  if [[ "$(cat "$deploy_flag" 2>/dev/null || true)" == "$flag_mark" ]]; then
    touch "$deploy_flag" || true
  elif ! (set -C; echo "$flag_mark" > "$deploy_flag") 2>/dev/null; then
    [[ -e "$deploy_flag" ]] || echo "Could not write $deploy_flag; the autopilot may start work during the update."
  fi
}

# shellcheck disable=SC2317,SC2329  # the trap calls it
lower_flag() { # only the one this run wrote
  if [[ "$(cat "$deploy_flag" 2>/dev/null || true)" == "$flag_mark" ]]; then rm -f "$deploy_flag"; fi
}

# A folder that is there but shut to this user hides both the lock and "hold": then
# another service may be building or a restore running, so nothing starts.
check_lock_folder() {
  if [[ -e "$LOCK_DIR" ]] && ! { : >> "$LOCK_DIR/lock"; } 2>/dev/null; then
    echo "The deploy lock in $LOCK_DIR cannot be used by $(id -un). Nothing was changed."
    report failed "reason=deploy lock cannot be used"
    exit 1
  fi
}

take_shared_lock() {
  if [[ ! -e "$LOCK_DIR" ]]; then
    return 0 # a server without the other services: this script's own lock is enough
  fi
  check_lock_folder
  exec 9>>"$LOCK_DIR/lock"
  if ! flock -w "${LOCK_WAIT_S:-1800}" 9; then
    echo "Another service is still being deployed after $(( ${LOCK_WAIT_S:-1800} / 60 )) min. Not updating."
    exec 9>&-
    report waiting "reason=another deploy"
    exit 1
  fi
}

stop_when_on_hold() {
  if [[ -e "$LOCK_DIR/hold" ]]; then
    echo "Deploys are on hold on this server ($LOCK_DIR/hold says why). Not updating."
    report waiting "reason=on hold"
    exit 1
  fi
}

report() { # report <ok|waiting|rolled_back|failed> [key=value ...]: to the Command Center, when there is one
  local script="${FLOBRAIN_DIR:-/opt/flobrain}/buddy-hub/deploy/report-result.sh"
  [[ -f "$script" ]] || return 0
  bash "$script" deploy-editor "$@" >/dev/null 2>&1 8>&- 9>&- || echo "The Command Center could not be told."
}

# ------------------------------------------------------------------ images

image_id() { docker image inspect --format '{{.Id}}' "$1" 2>/dev/null || true; }

app_container() { docker compose ps -aq app 2>/dev/null | head -n 1; }

is_healthy() {
  local id
  id="$(app_container)"
  [[ -n "$id" ]] \
    && [[ "$(docker inspect --format '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{end}}' "$id" 2>/dev/null)" == "running healthy" ]]
}

wait_healthy() { # about 5 minutes
  local i
  for i in $(seq 1 "${HEALTH_TRIES:-60}"); do
    if is_healthy; then
      echo "Healthy after ~$((i * 5))s"
      return 0
    fi
    sleep "${HEALTH_STEP_S:-5}"
  done
  return 1
}

keep_running_image() { # what runs now is what to go back to, when it runs well
  local running older
  running="$(docker inspect --format '{{.Image}}' "$(app_container)" 2>/dev/null || true)"
  good_commit="$(cat .last-good 2>/dev/null || echo "$before")"
  if [[ -n "$running" ]] && is_healthy; then
    older="$(image_id "$IMAGE:previous")"
    docker tag "$running" "$IMAGE:previous"
    good_commit="$before"
    echo "$before" > .last-good
    if [[ -n "$older" && "$older" != "$running" ]]; then docker image rm "$older" >/dev/null 2>&1 || true; fi
  fi
}

# go_back <why, for the Command Center> <why, in a sentence>: the image and the commit
# that ran before, without building; never returns
go_back() {
  local bad previous why="$1"
  echo "Not updated: $2."
  previous="$(image_id "$IMAGE:previous")"
  if [[ -z "$previous" ]]; then
    echo "There is no earlier image to go back to."
    report failed "reason=$why, nothing to go back to" "version=${after:0:12}" "seconds=$((SECONDS - started))"
    exit 1
  fi
  echo "==> Going back to ${good_commit:0:7}"
  bad="$(image_id "$IMAGE:latest")"
  docker tag "$previous" "$IMAGE:latest"
  git reset --quiet --hard "$good_commit"
  if docker compose up -d --no-build --remove-orphans && wait_healthy && renew_caddy; then
    if [[ -n "$bad" && "$bad" != "$previous" ]]; then docker image rm "$bad" >/dev/null 2>&1 || true; fi
    echo "Back on ${good_commit:0:7}. ${after:0:7} is not live."
    report rolled_back "reason=$why" "version=${after:0:12}" "before=${good_commit:0:12}" "seconds=$((SECONDS - started))"
  else
    echo "The earlier version isn't healthy either: $(exit_reason). Someone has to look at the server."
    report failed "reason=$why, the earlier version is not healthy either" "version=${after:0:12}" "seconds=$((SECONDS - started))"
  fi
  exit 1
}

free_gb() {
  df -BG --output=avail /var/lib/docker 2>/dev/null | tail -1 | tr -dc '0-9' || true
}

prune_own_images() { docker image prune -f --filter "label=$LABEL" >/dev/null || true; }

# Every build leaves layers in Docker's build cache, and the image is large
# (torch, WhisperX): the cache filled the disk once (2026-11-24, "no space
# left on device" mid-build). Below MIN_FREE_GB free, clear our unused images and
# the build cache first; the build is slower, but it finishes.
make_room() {
  local free
  free="$(free_gb)"
  if [[ -n "$free" ]] && (( free < ${MIN_FREE_GB:-15} )); then
    echo "==> Only ${free} GB free: clearing old images and the build cache"
    prune_own_images
    docker builder prune -af >/dev/null || true
    echo "Now $(free_gb) GB free"
  fi
}

# ------------------------------------------------------------------ the front door

caddyfile_sum() { sha256sum deploy/Caddyfile | cut -d' ' -f1; }

caddyfile_is_new() { [[ "$(cat .caddyfile.sha 2>/dev/null || true)" != "$(caddyfile_sum)" ]]; }

caddyfile_is_valid() { # what is wrong with it stays on the server: it names our addresses
  caddyfile_is_new || return 0
  docker compose run --rm --no-deps -T caddy caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile \
    > "$repo_dir/auto-update.app.log" 2>&1
}

# Caddy reads its config from a mounted file and compose doesn't notice a
# changed file: recreate Caddy whenever the Caddyfile isn't the one it was
# last started with (remembered in .caddyfile.sha, ignored by git).
renew_caddy() {
  if caddyfile_is_new; then
    echo "==> The Caddyfile changed: recreating Caddy"
    docker compose up -d --force-recreate --no-deps caddy || return 1
    caddyfile_sum > .caddyfile.sha
    sleep "${HEALTH_STEP_S:-5}"
  fi
  [[ "$(docker inspect --format '{{.State.Status}}' "$(docker compose ps -aq caddy 2>/dev/null | head -n 1)" 2>/dev/null)" == running ]]
}

# Why the app's container is not healthy, in a few words that name nothing private.
exit_reason() {
  local id
  id="$(app_container)"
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

main "$@"
exit
