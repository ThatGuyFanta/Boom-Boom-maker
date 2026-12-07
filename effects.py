"""Effects chain: distortion, saturation, bitcrusher, EQ, compressor, transient shaper,
delay and reverb. Every effect takes and returns float32 stereo (N, 2) arrays."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from math import pi, sin, cos, sqrt

import numpy as np
from scipy.signal import lfilter, fftconvolve

from audio_engine import ensure_stereo


def _sr_ok(x):
    return ensure_stereo(x)


def distortion(x, drive: float = 0.0, clip: float = 1.0) -> np.ndarray:
    """Hard-ish clipper: drive pushes into a tanh curve, clip caps the output level."""
    x = _sr_ok(x)
    if drive <= 0:
        return np.clip(x, -clip, clip)
    k = 1.0 + drive * 12.0
    y = np.tanh(x * k) / np.tanh(k)
    return np.clip(y * clip, -1.0, 1.0)


def saturation(x, amount: float = 0.0) -> np.ndarray:
    """Asymmetric tanh saturation adds even harmonics (warmth/grit)."""
    x = _sr_ok(x)
    if amount <= 0:
        return x
    bias = 0.12 * amount
    k = 1.0 + 4.0 * amount
    y = np.tanh(k * (x + bias)) - np.tanh(k * bias)
    return (y / max(np.max(np.abs(y)), 1e-9) * np.max(np.abs(x))).astype(np.float32)


def bitcrush(x, bits: int = 16, downsample: int = 1) -> np.ndarray:
    x = _sr_ok(x)
    if downsample > 1:
        held = np.repeat(x[::downsample], downsample, axis=0)[: len(x)]
        if len(held) < len(x):
            held = np.pad(held, ((0, len(x) - len(held)), (0, 0)), mode="edge")
        x = held
    if bits < 16:
        steps = 2.0 ** (bits - 1)
        x = np.round(x * steps) / steps
    return x.astype(np.float32)


def _peaking_coeffs(sr, freq, gain_db, q):
    a_lin = 10 ** (gain_db / 40)
    w0 = 2 * pi * freq / sr
    alpha = sin(w0) / (2 * q)
    b = np.array([1 + alpha * a_lin, -2 * cos(w0), 1 - alpha * a_lin])
    a = np.array([1 + alpha / a_lin, -2 * cos(w0), 1 - alpha / a_lin])
    return b / a[0], a / a[0]


def _lowshelf_coeffs(sr, freq, gain_db):
    a_lin = 10 ** (gain_db / 40)
    w0 = 2 * pi * freq / sr
    alpha = sin(w0) / 2 * sqrt(2)
    cw = cos(w0)
    sq = 2 * sqrt(a_lin) * alpha
    b0 = a_lin * ((a_lin + 1) - (a_lin - 1) * cw + sq)
    b1 = 2 * a_lin * ((a_lin - 1) - (a_lin + 1) * cw)
    b2 = a_lin * ((a_lin + 1) - (a_lin - 1) * cw - sq)
    a0 = (a_lin + 1) + (a_lin - 1) * cw + sq
    a1 = -2 * ((a_lin - 1) + (a_lin + 1) * cw)
    a2 = (a_lin + 1) + (a_lin - 1) * cw - sq
    return np.array([b0, b1, b2]) / a0, np.array([1, a1 / a0, a2 / a0])


def eq3(x, sr: int, low_db: float = 0.0, mid_db: float = 0.0, high_db: float = 0.0,
        mid_freq: float = 1200.0) -> np.ndarray:
    """Three-band EQ: low shelf at 100 Hz, peaking mid band, high shelf-ish at 8 kHz."""
    x = _sr_ok(x).astype(np.float64)
    if abs(low_db) > 0.01:
        b, a = _lowshelf_coeffs(sr, 100.0, low_db)
        x = lfilter(b, a, x, axis=0)
    if abs(mid_db) > 0.01:
        b, a = _peaking_coeffs(sr, mid_freq, mid_db, 0.9)
        x = lfilter(b, a, x, axis=0)
    if abs(high_db) > 0.01:
        b, a = _peaking_coeffs(sr, 8000.0, high_db, 0.7)
        x = lfilter(b, a, x, axis=0)
    return x.astype(np.float32)


def compressor(x, sr: int, threshold_db: float = -12.0, ratio: float = 4.0,
               attack_ms: float = 2.0, release_ms: float = 80.0, makeup_db: float = 0.0) -> np.ndarray:
    """Feed-forward peak compressor with one-pole attack/release smoothing (vectorised)."""
    x = _sr_ok(x).astype(np.float64)
    level = np.max(np.abs(x), axis=1)
    a_att = np.exp(-1.0 / max(sr * attack_ms / 1000.0, 1))
    a_rel = np.exp(-1.0 / max(sr * release_ms / 1000.0, 1))
    # Attack/release: smooth with the faster coefficient when rising, slower when falling.
    # Vectorised approximation: smooth with release, then take the maximum with an attack-smoothed copy.
    env_rel = lfilter([1 - a_rel], [1, -a_rel], level)
    env_att = lfilter([1 - a_att], [1, -a_att], level)
    env = np.maximum(env_att, env_rel)
    env_db = 20 * np.log10(np.maximum(env, 1e-9))
    over = np.maximum(env_db - threshold_db, 0.0)
    gain_db = -over * (1 - 1 / max(ratio, 1.0)) + makeup_db
    gain = 10 ** (gain_db / 20)
    return (x * gain[:, None]).astype(np.float32)


def transient_shaper(x, sr: int, attack: float = 0.0, sustain: float = 0.0) -> np.ndarray:
    """Boosts or cuts the attack (fast env vs slow env) and the tail (slow env)."""
    x = _sr_ok(x).astype(np.float64)
    level = np.abs(x).max(axis=1) + 1e-9
    fast = lfilter([1 - np.exp(-1 / (sr * 0.001))], [1, -np.exp(-1 / (sr * 0.001))], level)
    slow = lfilter([1 - np.exp(-1 / (sr * 0.060))], [1, -np.exp(-1 / (sr * 0.060))], level)
    diff = np.clip((fast - slow) / (fast + 1e-9), -1, 1)
    gain = 1.0 + attack * np.clip(diff, 0, 1) * 2.0 + sustain * (slow / (slow.max() + 1e-9)) * 0.8
    gain = np.maximum(gain, 0.0)
    return (x * gain[:, None]).astype(np.float32)


def delay(x, sr: int, time_ms: float = 250.0, feedback: float = 0.3, mix: float = 0.0,
          repeats: int = 6) -> np.ndarray:
    """Feedback-style echo, computed as a vectorised sum of decaying taps."""
    x = _sr_ok(x)
    if mix <= 0 or feedback <= 0:
        return x
    d = max(int(sr * time_ms / 1000.0), 1)
    wet = np.zeros_like(x)
    for k in range(1, repeats + 1):
        off = d * k
        if off >= len(x):
            break
        wet[off:] += x[: len(x) - off] * (feedback ** k)
    return (x * (1 - mix) + wet * mix).astype(np.float32)


def reverb(x, sr: int, size: float = 0.3, decay: float = 0.5, mix: float = 0.0, seed: int = 7) -> np.ndarray:
    """Convolution reverb with a synthetic exponentially decaying noise impulse response."""
    x = _sr_ok(x)
    if mix <= 0:
        return x
    rng = np.random.default_rng(seed)
    ir_len = int(sr * (0.05 + size * 1.5))
    t = np.arange(ir_len) / sr
    tau = 0.05 + decay * 0.8
    ir = rng.standard_normal((ir_len, 2)) * np.exp(-t / tau)[:, None]
    ir[0] = 1.0
    ir /= np.sqrt(np.sum(ir ** 2)) + 1e-9
    wet = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
    peak = max(np.max(np.abs(wet)), 1e-9)
    wet = wet / peak * np.max(np.abs(x) + 1e-9)
    return (x * (1 - mix) + wet * mix).astype(np.float32)


@dataclass
class EffectsSettings:
    """All effect parameters. Stored in presets and project JSON."""
    drive: float = 0.25
    clip: float = 0.95
    saturation: float = 0.2
    bits: int = 16
    downsample: int = 1
    eq_low: float = 3.0
    eq_mid: float = -2.0
    eq_high: float = 1.5
    eq_mid_freq: float = 1200.0
    comp_threshold: float = -14.0
    comp_ratio: float = 4.0
    comp_attack: float = 2.0
    comp_release: float = 90.0
    comp_makeup: float = 3.0
    transient_attack: float = 0.3
    transient_sustain: float = 0.0
    delay_time: float = 250.0
    delay_feedback: float = 0.0
    delay_mix: float = 0.0
    reverb_size: float = 0.2
    reverb_decay: float = 0.3
    reverb_mix: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "EffectsSettings":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def process_chain(x, sr: int, s: EffectsSettings) -> np.ndarray:
    """Apply the full effects chain in a sensible musical order."""
    y = transient_shaper(x, sr, s.transient_attack, s.transient_sustain)
    y = eq3(y, sr, s.eq_low, s.eq_mid, s.eq_high, s.eq_mid_freq)
    y = saturation(y, s.saturation)
    y = distortion(y, s.drive, s.clip)
    y = bitcrush(y, s.bits, s.downsample)
    y = compressor(y, sr, s.comp_threshold, s.comp_ratio, s.comp_attack, s.comp_release, s.comp_makeup)
    y = delay(y, sr, s.delay_time, s.delay_feedback, s.delay_mix)
    y = reverb(y, sr, s.reverb_size, s.reverb_decay, s.reverb_mix)
    peak = np.max(np.abs(y))
    if peak > 1.0:
        y = y / peak
    return np.clip(y, -1.0, 1.0).astype(np.float32)
