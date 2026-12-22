# shellcheck shell=bash
# Shared by the scripts beside it; it does nothing by itself.

env_value() { # env_value <file> <name>: one line of a .env file; the file is never run
  [[ -f "$1" ]] || return 0
  { grep -E "^[[:space:]]*(export[[:space:]]+)?$2[[:space:]]*=" "$1" || true; } | tail -n 1 | cut -d= -f2- \
    | sed -E "s/^[[:space:]]+//; s/[[:space:]]+\$//; s/^\"(.*)\"\$/\1/; s/^'(.*)'\$/\1/"
}

editor_data_dir() { # editor_data_dir <repo folder>: where docker-compose.yml keeps the data, seen from the server
  local dir="${DATA_DIR:-}"
  [[ -n "$dir" ]] || dir="$(env_value "$1/.env" DATA_DIR)"
  case "$dir" in
    '') echo "$1/data" ;;
    /*) echo "$dir" ;;
    *) echo "$1/${dir#./}" ;;
  esac
}
