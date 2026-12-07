"""Style Layer / AI Style Converter.

Analyse an imported track, detect tempo + beat grid, then layer genre-appropriate
kicks, rolls and processing so the track feels Hardstyle, Gabber, Uptempo, etc.

This is advanced beat-synchronous layering + processing, not a neural generative model.
The original audio is kept (optionally ducked) and new kicks are placed on its grid.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft, resample_poly, butter, sosfilt
from math import gcd

from audio_engine import ensure_stereo, DEFAULT_SR
from kick_generator import KickParams, STYLE_PRESETS, render_kick, style_kick, style_effects
from effects import EffectsSettings, process_chain

ANALYSIS_SR = 22050
HOP = 256
MIN_BPM, MAX_BPM = 100.0, 350.0


# High-level target styles the "AI" can convert into
TARGET_STYLES = {
    "Hardstyle": {
        "preset": "Hardstyle Euphoric",
        "steps": [0, 4, 8, 12],
        "density": 0.22,
        "roll": True,
        "kick_gain": 0.95,
        "track_gain": 0.75,
        "duck": 0.45,
        "drive_boost": 0.15,
        "sat_boost": 0.1,
    },
    "Rawstyle": {
        "preset": "Rawstyle Zaag",
        "steps": [0, 6, 8, 14],
        "density": 0.32,
        "roll": True,
        "kick_gain": 1.0,
        "track_gain": 0.7,
        "duck": 0.5,
        "drive_boost": 0.25,
        "sat_boost": 0.2,
    },
    "Gabber": {
        "preset": "Gabber",
        "steps": [0, 2, 4, 6, 8, 10, 12, 14],
        "density": 0.15,
        "roll": False,
        "kick_gain": 1.05,
        "track_gain": 0.65,
        "duck": 0.55,
        "drive_boost": 0.35,
        "sat_boost": 0.3,
    },
    "Uptempo": {
        "preset": "Uptempo Classic",
        "steps": [0, 2, 4, 6, 8, 10, 12, 14],
        "density": 0.28,
        "roll": True,
        "kick_gain": 1.0,
        "track_gain": 0.7,
        "duck": 0.5,
        "drive_boost": 0.2,
        "sat_boost": 0.15,
    },
    "Frenchcore": {
        "preset": "Frenchcore Classic",
        "steps": [0, 2, 4, 6, 8, 10, 12, 14],
        "density": 0.4,
        "roll": True,
        "kick_gain": 1.05,
        "track_gain": 0.65,
        "duck": 0.55,
        "drive_boost": 0.3,
        "sat_boost": 0.25,
    },
    "Hardcore": {
        "preset": "Hardcore",
        "steps": [0, 3, 8, 11],
        "density": 0.3,
        "roll": True,
        "kick_gain": 1.0,
        "track_gain": 0.7,
        "duck": 0.5,
        "drive_boost": 0.3,
        "sat_boost": 0.25,
    },
    "Hard Techno": {
        "preset": "Hard Techno Fast",
        "steps": [0, 4, 8, 12],
        "density": 0.18,
        "roll": False,
        "kick_gain": 0.9,
        "track_gain": 0.8,
        "duck": 0.4,
        "drive_boost": 0.2,
        "sat_boost": 0.15,
    },
    "Lekker Hardstyle": {
        "preset": "Lekker Classic",
        "steps": [0, 4, 8, 12],
        "density": 0.22,
        "roll": True,
        "kick_gain": 0.95,
        "track_gain": 0.75,
        "duck": 0.45,
        "drive_boost": 0.18,
        "sat_boost": 0.12,
    },
}


def load_track(path: str, target_sr: int = DEFAULT_SR) -> np.ndarray:
    """Load MP3, WAV, FLAC or OGG as float32 stereo at target_sr."""
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    g = gcd(sr, target_sr)
    if sr != target_sr:
        data = resample_poly(data, target_sr // g, sr // g, axis=0).astype(np.float32)
    return ensure_stereo(data)


def detect_tempo_and_phase(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (bpm, first_beat_seconds). BPM searched in 100–350."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != ANALYSIS_SR:
        g = gcd(sr, ANALYSIS_SR)
        mono = resample_poly(mono, ANALYSIS_SR // g, sr // g).astype(np.float32)
    _, _, Z = stft(mono, fs=ANALYSIS_SR, nperseg=1024, noverlap=1024 - HOP)
    mag = np.abs(Z)
    flux = np.maximum(np.diff(mag, axis=1), 0).sum(axis=0)
    flux = np.concatenate([[0.0], flux])
    flux = flux - flux.mean()
    flux = np.maximum(flux, 0)
    frame_rate = ANALYSIS_SR / HOP

    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1:]
    lo = int(frame_rate * 60.0 / MAX_BPM)
    hi = int(frame_rate * 60.0 / MIN_BPM) + 1
    hi = min(hi, len(ac) - 1)
    lags = np.arange(lo, hi)
    best_lag = lags[np.argmax(ac[lo:hi])]
    bpm = 60.0 * frame_rate / best_lag
    while bpm < MIN_BPM:
        bpm *= 2
    while bpm > MAX_BPM:
        bpm /= 2

    frame_times = np.arange(len(flux)) / frame_rate
    duration = frame_times[-1]
    best = (-1.0, bpm, 0.0)
    for cand in np.arange(bpm - 3.0, bpm + 3.0 + 1e-9, 0.1):
        if not (MIN_BPM <= cand <= MAX_BPM):
            continue
        period_s = 60.0 / cand
        for off in np.linspace(0.0, period_s, 64, endpoint=False):
            times = np.arange(off, duration, period_s)
            score = np.interp(times, frame_times, flux).sum()
            if score > best[0]:
                best = (score, float(cand), float(off))
    _, bpm, first_beat = best
    return float(bpm), float(first_beat)


def suggest_style(bpm: float) -> str:
    """Pick a sensible target style from detected BPM."""
    if bpm >= 210:
        return "Frenchcore"
    if bpm >= 185:
        return "Uptempo"
    if bpm >= 170:
        return "Gabber"
    if bpm >= 155:
        return "Rawstyle"
    if bpm >= 145:
        return "Hardstyle"
    if bpm >= 135:
        return "Lekker Hardstyle"
    return "Hard Techno"


def _duck_envelope(n: int, sr: int, hit_times: list[float], amount: float, release: float = 0.18) -> np.ndarray:
    """Simple per-hit ducking envelope (0 = full duck, 1 = no duck)."""
    env = np.ones(n, dtype=np.float32)
    if amount <= 0.01:
        return env
    depth = float(np.clip(amount, 0.0, 0.95))
    rel_samples = max(1, int(release * sr))
    for t in hit_times:
        i = int(t * sr)
        if i >= n:
            continue
        # instant dip then exponential-ish return
        end = min(n, i + rel_samples)
        length = end - i
        if length <= 0:
            continue
        ramp = np.linspace(1.0 - depth, 1.0, length, dtype=np.float32)
        env[i:end] = np.minimum(env[i:end], ramp)
    return env


def _add(buf: np.ndarray, clip: np.ndarray, t: float, sr: int, gain: float) -> None:
    i = int(t * sr)
    if i >= len(buf):
        return
    seg = clip[: len(buf) - i] * gain
    buf[i:i + len(seg)] += seg


def layer_style(
    track: np.ndarray,
    sr: int,
    bpm: float,
    first_beat: float,
    kick: KickParams,
    fx: EffectsSettings,
    steps: list[int],
    kick_gain: float = 0.95,
    track_gain: float = 0.75,
    roll_bar_end: bool = True,
    duck: float = 0.45,
    seed: int = 3,
    extra_drive: float = 0.0,
    extra_sat: float = 0.0,
) -> np.ndarray:
    """Layer kicks on the beat grid and optionally duck + process the original track."""
    track = ensure_stereo(track.copy())
    n = len(track)

    # Optional extra grit on the original track for gabber / raw styles
    if extra_drive > 0.01 or extra_sat > 0.01:
        from effects import EffectsSettings as ES
        grit = ES(
            drive=min(1.0, float(extra_drive)),
            saturation=min(1.0, float(extra_sat)),
            clip=0.92,
        )
        track = process_chain(track, sr, grit)

    kick_audio = render_kick(kick, fx, sr, seed=seed)
    sixteenth = 60.0 / bpm / 4.0
    hits = np.zeros((n, 2), dtype=np.float32)
    hit_times: list[float] = []

    step_index = 0
    while True:
        t = first_beat + step_index * sixteenth
        if t * sr >= n:
            break
        bar_step = step_index % 16
        place = bar_step in steps
        # suppress the main hit when a roll will replace it
        if roll_bar_end and bar_step == 12 and (step_index // 16) % 2 == 1:
            place = False
        if place:
            _add(hits, kick_audio, t, sr, 1.0)
            hit_times.append(t)
        if roll_bar_end and bar_step == 12 and (step_index // 16) % 4 == 3:
            for k in range(8):
                tt = t + k * sixteenth / 2
                _add(hits, kick_audio, tt, sr, 0.45 + 0.55 * k / 7)
                hit_times.append(tt)
        step_index += 1

    # Duck original track under the new kicks
    duck_env = _duck_envelope(n, sr, hit_times, duck)
    ducked = track * duck_env[:, None]

    mix = ducked * track_gain + hits * kick_gain
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix *= 0.98 / peak
    return mix.astype(np.float32)


# Backwards-compatible alias
def layer_hardstyle(track, sr, bpm, first_beat, kick, fx, steps,
                    kick_gain=0.9, track_gain=0.8, roll_bar_end=True, seed=3):
    return layer_style(track, sr, bpm, first_beat, kick, fx, steps,
                       kick_gain=kick_gain, track_gain=track_gain,
                       roll_bar_end=roll_bar_end, seed=seed)


def style_steps(name: str) -> list[int]:
    if name in STYLE_PRESETS:
        return list(STYLE_PRESETS[name]["steps"])
    return [0, 4, 8, 12]
