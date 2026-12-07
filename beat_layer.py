"""Hardstyle layer: analyse an imported track (MP3 or WAV), find its tempo and beat grid,
and layer kicks, rolls and sub onto that grid.

This is beat detection plus kick layering, not generative AI: the original audio is
kept and hardstyle kicks are placed on its beats."""
from __future__ import annotations

import numpy as np
from scipy.signal import stft, resample_poly
from math import gcd

from audio_engine import ensure_stereo, DEFAULT_SR
from kick_generator import KickParams, STYLE_PRESETS, render_kick, style_kick, style_effects
from effects import EffectsSettings

ANALYSIS_SR = 22050
HOP = 256
MIN_BPM, MAX_BPM = 100.0, 300.0


def load_track(path: str, target_sr: int = DEFAULT_SR) -> np.ndarray:
    """Load MP3, WAV, FLAC or OGG as float32 stereo at target_sr.

    MP3 needs a libsndfile build with MP3 support (soundfile >= 0.12 on Windows wheels)."""
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    g = gcd(sr, target_sr)
    if sr != target_sr:
        data = resample_poly(data, target_sr // g, sr // g, axis=0).astype(np.float32)
    return ensure_stereo(data)


def detect_tempo_and_phase(audio: np.ndarray, sr: int) -> tuple[float, float]:
    """Return (bpm, first_beat_seconds) for a track. BPM is searched in 100–300."""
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

    # Tempo: autocorrelation of the onset envelope, restricted to plausible beat lags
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

    # Refine tempo and phase jointly on the onset envelope (fractional beat periods)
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



def layer_hardstyle(track: np.ndarray, sr: int, bpm: float, first_beat: float,
                    kick: KickParams, fx: EffectsSettings, steps: list[int],
                    kick_gain: float = 0.9, track_gain: float = 0.8,
                    roll_bar_end: bool = True, seed: int = 3) -> np.ndarray:
    """Mix the track with kicks placed on its beat grid. Returns float32 stereo."""
    track = ensure_stereo(track)
    kick_audio = render_kick(kick, fx, sr, seed=seed)
    sixteenth = 60.0 / bpm / 4.0
    n = len(track)
    hits = np.zeros((n, 2), dtype=np.float32)
    step_index = 0
    while True:
        t = first_beat + step_index * sixteenth
        if t * sr >= n:
            break
        bar_step = step_index % 16
        if bar_step in steps and not (roll_bar_end and bar_step == 12 and (step_index // 16) % 2 == 1):
            _add(hits, kick_audio, t, sr, 1.0)
        if roll_bar_end and bar_step == 12 and (step_index // 16) % 4 == 3:
            for k in range(8):
                _add(hits, kick_audio, t + k * sixteenth / 2, sr, 0.45 + 0.55 * k / 7)
        step_index += 1

    mix = track * track_gain + hits * kick_gain
    peak = float(np.max(np.abs(mix)))
    if peak > 0.98:
        mix *= 0.98 / peak
    return mix.astype(np.float32)


def _add(buf: np.ndarray, clip: np.ndarray, t: float, sr: int, gain: float) -> None:
    i = int(t * sr)
    if i >= len(buf):
        return
    seg = clip[: len(buf) - i] * gain
    buf[i:i + len(seg)] += seg


def style_steps(name: str) -> list[int]:
    return list(STYLE_PRESETS[name]["steps"])
