# Highlight Cutter API image (CPU-only).
#
# Build:  docker compose build
# The first build takes a while: torch + WhisperX + pyannote are large.

# The ffmpeg and ffprobe the app runs: 9.0.1, the version the renderer is
# written and tested on. Distro builds broke it: Debian 12's 5.1 (no title
# card, short audio in the shorts, a 27-hour final video) and Debian 13's 7.1
# (xfade refused every job with dissolves: "current rate of 1/0 is invalid").
# A static build pinned by digest, so every rebuild gets the same binaries.
# CI's render tests run on this same image (.github/workflows/tests.yml reads
# this line). To upgrade: change the tag and digest here, nowhere else.
FROM mwader/static-ffmpeg:9.0.1@sha256:54e55b0cb8f672870fc38ceb2e6c411855cb3b39c505f5f3b2505ee01ed5f2b7 AS ffmpeg

# Debian 13 (trixie). Switching the base rebuilds every layer: the server
# needs room for two images at once (prune Docker's build cache first:
# DEPLOY.md, Day-to-day). One exact version, so a rebuild months later starts
# from the same system. To upgrade: change the tag and the digest together.
FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14

# deploy/auto-update.sh clears away only images that carry this
LABEL com.flolabs.highlight-cutter="true"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ffmpeg: Debian's 7.1, only for its shared libraries. WhisperX pins
# torchcodec < 0.8, which loads ffmpeg 4-7 libraries (pyannote reads audio
# files with it). The ffmpeg/ffprobe commands are the 9.0.1 build below.
# git: requirements.txt installs WhisperX and yt-dlp from GitHub, and the first
# start after an update reads old releases with it (autopilot/carry_over.py).
# libgl1 to libfontconfig1: the reel's drawing library (skia) loads them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git ca-certificates \
        libgl1 libegl1 libexpat1 libfontconfig1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements.lock requirements-reader.txt ./

# Every package at the version and checksum in requirements.lock
# (deploy/update-lock.sh writes it): a file that differs stops the build, and
# the running app stays up. The extra index has the CPU-only torch; PyPI's pulls
# in several GB of NVIDIA libraries that a CPU instance never uses.
RUN pip install --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

# yt-dlp and WhisperX come from GitHub, each at the one commit named in
# requirements.txt. What they need is installed above, and so is what builds them.
RUN grep -E '^(yt-dlp|whisperx)[[ ].*@[0-9a-f]{40}$' requirements.txt > /tmp/from-github.txt \
    && [ "$(wc -l < /tmp/from-github.txt)" = 2 ] \
    && pip install --no-deps --no-build-isolation -r /tmp/from-github.txt \
    && rm /tmp/from-github.txt

# Reads the names on the camera boxes, for the reels (see the file for why alone).
RUN pip install --no-deps --require-hashes -r requirements-reader.txt

# Cuts the speaker out of their background, for the reels (Robust Video Matting,
# mobile size, 14 MB). A wrong or missing file stops the build; the running app
# stays up.
ADD --checksum=sha256:88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828 --chmod=644 \
    https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx \
    /opt/models/rvm_mobilenetv3_fp32.onnx

# ADD made the folder as unreadable as the file (644: no way in), so the app,
# which doesn't run as root, could not open the model and every reel fell back.
RUN chmod 755 /opt/models && chmod 644 /opt/models/rvm_mobilenetv3_fp32.onnx

# The pinned ffmpeg/ffprobe 9.0.1 (static: no libraries needed). /usr/local/bin
# comes before Debian's /usr/bin on PATH, so the app (FFMPEG_BIN=ffmpeg) and
# WhisperX (it runs "ffmpeg" to read audio) both get 9.0.1. Copied after the
# big pip layers, so a rebuild can reuse them from Docker's cache. The build
# stops if the commands found on PATH aren't these.
COPY --from=ffmpeg /ffmpeg /ffprobe /usr/local/bin/
RUN [ "$(command -v ffmpeg)" = /usr/local/bin/ffmpeg ] \
    && [ "$(command -v ffprobe)" = /usr/local/bin/ffprobe ] \
    && ffmpeg -hide_banner -version | head -n 1

# Run as an unprivileged user. Model weights (Hugging Face, torch hub, nltk)
# are cached under /home/app/.cache, which compose mounts as a volume so they
# survive rebuilds and restarts instead of re-downloading every time.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data /home/app/.cache \
    && chown -R app:app /data /home/app/.cache

COPY --chown=app:app . .

# The thumbnail font (Montserrat, SIL OFL: assets/fonts/) comes in with the COPY
# above. .dockerignore must not exclude it; the build stops if a file is missing
# (the thumbnails would fall back to a thinner font).
RUN test -f assets/fonts/Montserrat-ExtraBold.ttf \
    && test -f assets/fonts/Montserrat-SemiBold.ttf \
    && test -f assets/fonts/OFL.txt

USER app

# The build stops if the reel's parts can't be loaded, checked as the user the
# app runs as (a check as root once passed while the app was locked out).
RUN python -c "import skia, cv2, onnxruntime; from rapidocr_onnxruntime import RapidOCR; RapidOCR(); \
    onnxruntime.InferenceSession('/opt/models/rvm_mobilenetv3_fp32.onnx', providers=['CPUExecutionProvider'])"
ENV STORAGE_DIR=/data \
    HF_HOME=/home/app/.cache/huggingface \
    TORCH_HOME=/home/app/.cache/torch \
    NLTK_DATA=/home/app/.cache/nltk_data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# Exactly ONE worker: jobs run as in-process background tasks and the job
# store keeps an in-memory cache, so multiple workers would not see each
# other's jobs.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
