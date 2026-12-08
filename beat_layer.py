"""Hardstyle layer: analyse an imported track (MP3 or WAV), find its tempo and beat grid,
and layer kicks, rolls and sub onto that grid.

This is beat detection plus kick layering, not generative AI: the original audio is
kept and hardstyle kicks are placed on its beats."""
from __future__ import annotations

import numpy as np
from scipy.signal import stft, resample_poly, lfilter
from math import gcd

from audio_engine import ensure_stereo, DEFAULT_SR
from kick_generator import KickParams, STYLE_PRESETS, render_kick, style_kick, style_effects
from effects import EffectsSettings

ANALYSIS_SR = 22050
HOP = 256
MIN_BPM, MAX_BPM = 100.0, 350.0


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
    """Return (bpm, first_beat_seconds) for a track. BPM is searched in 100–350."""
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
                    roll_bar_end: bool = True, duck: float = 0.3, seed: int = 3) -> np.ndarray:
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

    # Sidechain-style duck: the track dips under each kick and recovers
    mono_hits = np.abs(hits).max(axis=1)
    a_att = np.exp(-1.0 / max(sr * 0.002, 1))
    a_rel = np.exp(-1.0 / max(sr * 0.12, 1))
    env = np.maximum(lfilter([1 - a_att], [1, -a_att], mono_hits),
                     lfilter([1 - a_rel], [1, -a_rel], mono_hits))
    duck_gain = 1.0 - duck * np.clip(env * 2.0, 0.0, 1.0)
    mix = track * (track_gain * duck_gain[:, None]).astype(np.float32) + hits * kick_gain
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


def _phase_vocoder_stretch(y: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Time-stretch one channel by `rate` (>1 = faster/shorter) without changing pitch."""
    if rate == 1.0 or len(y) < n_fft * 2:
        return y.astype(np.float32)
    win = np.hanning(n_fft)
    bins = np.arange(n_fft // 2 + 1)
    positions = np.arange(0, len(y) - n_fft, hop * rate)
    n_frames = len(positions)
    out = np.zeros(n_frames * hop + n_fft)
    norm = np.zeros_like(out)
    last_ph = None
    prev_pos = 0.0
    acc = None
    for i, pos in enumerate(positions):
        p = int(pos)
        spec = np.fft.rfft(y[p:p + n_fft] * win)
        mag, ph = np.abs(spec), np.angle(spec)
        if acc is None:
            acc = ph.copy()
        else:
            dphi = ph - last_ph - 2 * np.pi * bins * (pos - prev_pos) / n_fft
            dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
            acc = acc + 2 * np.pi * bins * hop / n_fft + dphi
            # identity phase locking: bins between two spectral peaks follow the peak's phase,
            # which keeps transients (kicks, clicks) sharp
            is_peak = np.zeros(len(mag), dtype=bool)
            is_peak[1:-1] = (mag[1:-1] > mag[:-2]) & (mag[1:-1] >= mag[2:])
            owner = np.maximum.accumulate(np.where(is_peak, bins, 0))
            acc = acc[owner] + (ph - ph[owner])
        last_ph, prev_pos = ph, pos
        frame = np.fft.irfft(mag * np.exp(1j * acc), n_fft) * win
        out[i * hop:i * hop + n_fft] += frame
        norm[i * hop:i * hop + n_fft] += win ** 2
    good = norm > 1e-6
    out[good] /= norm[good]
    return out.astype(np.float32)


def retime_track(track: np.ndarray, from_bpm: float, to_bpm: float, first_beat: float) -> tuple[np.ndarray, float]:
    """Stretch a track from from_bpm to to_bpm, keeping pitch. Returns (track, new_first_beat)."""
    rate = to_bpm / from_bpm
    track = ensure_stereo(track)
    chans = [_phase_vocoder_stretch(track[:, c], rate) for c in range(2)]
    n = min(len(c) for c in chans)
    stretched = np.column_stack([c[:n] for c in chans]).astype(np.float32)
    return stretched, first_beat / rate
