"""Drawn speech for tests: words are bursts of a buzzing voice with soft edges, pauses are
room noise. Where each word lies is known exactly, so a cut can be judged by the numbers."""

import wave

import numpy as np

RATE = 48000


def speech(words, seconds, *, pitch=130.0, level=0.2, room_db=-62.0, seed=1):
    """Mono float sound. `words`: (start, end) in seconds."""
    rng = np.random.default_rng(seed)
    out = rng.normal(0, 10 ** (room_db / 20), round(seconds * RATE))
    for start, end in words:
        a, b = round(start * RATE), min(len(out), round(end * RATE))
        t = np.arange(b - a) / RATE
        voice = sum(np.sin(2 * np.pi * pitch * k * t + k) / k for k in range(1, 12))
        edge = np.clip(np.minimum(t, (b - a) / RATE - t) / 0.015, 0, 1)
        out[a:b] += level * voice / 2 * edge * (0.85 + 0.15 * np.sin(2 * np.pi * 5 * t))
    return np.clip(out, -1, 1)


def words_of(seconds, *, first=0.15, word=0.32, gap=0.09, sentence=6, pause=0.45, seed=1):
    """Words at a natural pace: short gaps, a longer pause after each sentence."""
    rng = np.random.default_rng(seed)
    out, t = [], first
    while True:
        length = word * rng.uniform(0.7, 1.4)
        if t + length > seconds - 0.12:
            return out
        out.append((round(t, 3), round(t + length, 3)))
        t += length + (pause if len(out) % sentence == 0 else gap) * rng.uniform(0.8, 1.2)


def save_wav(path, sound):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
    return path
