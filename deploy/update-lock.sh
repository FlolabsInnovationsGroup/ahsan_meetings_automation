#!/usr/bin/env bash
# Writes requirements.lock (what the Docker image installs) and
# requirements-ci.lock (what the tests install) from requirements.txt and
# requirements-ci.txt: every package at one version, with its checksums, so a
# rebuild gets the same files or stops. Run it on any computer, then run the
# tests and look at the difference before committing:
#   bash deploy/update-lock.sh                        after changing a requirements file
#   bash deploy/update-lock.sh --upgrade              everything to its newest version
#   bash deploy/update-lock.sh --upgrade-package anthropic
#
# Needs uv (python -m pip install uv); UV says where it is when it isn't on PATH.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv="${UV:-uv}"
common=(--python-version 3.12 --generate-hashes --allow-unsafe --quiet --no-annotate
  --custom-compile-command "bash deploy/update-lock.sh")

# --no-sources: WhisperX names a CUDA build of torch for itself; the server has
# no graphics card. yt-dlp and WhisperX come from GitHub at the commits in
# requirements.txt, which pip can't check with a checksum: the Dockerfile
# installs those two on their own.
"$uv" pip compile requirements.txt "${common[@]}" "$@" \
  --python-platform x86_64-manylinux_2_40 --torch-backend cpu --no-sources \
  --no-emit-package yt-dlp --no-emit-package whisperx \
  -o requirements.lock

# The tests run on the same versions ("+cpu" names torch's own build, which the
# tests don't install).
versions="$(mktemp)"
trap 'rm -f "$versions"' EXIT
sed -n 's/^\([A-Za-z0-9][A-Za-z0-9._-]*==[^ +]*\).*/\1/p' requirements.lock > "$versions"
"$uv" pip compile requirements-ci.txt -c "$versions" "${common[@]}" "$@" \
  --python-platform x86_64-manylinux_2_39 \
  -o requirements-ci.lock
