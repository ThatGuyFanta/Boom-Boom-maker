"""Kick synthesis, style presets and the Boom Boom pattern generator."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

from audio_engine import ensure_stereo, DEFAULT_SR
from effects import EffectsSettings, process_chain


@dataclass
class KickParams:
    """Everything that shapes one kick. All times in seconds, frequencies in Hz."""
    name: str = "Custom Kick"
    start_freq: float = 1100.0     # pitch envelope start
    end_freq: float = 52.0         # pitch envelope end (the kick's body note)
    pitch_time: float = 0.03       # pitch drop time constant
    length: float = 0.9            # total rendered length
    attack_ms: float = 0.5
    tail: float = 0.3              # amplitude decay time constant = tail length
    sub_level: float = 0.0         # octave-down sine
    saw_mix: float = 0.0           # 0 = sine, 1 = saw (rawstyle "zaag")
    zaag_grit: float = 0.0         # hard-clip grit on the saw body (0 = clean, 1 = very raw)
    fm_amount: float = 0.0         # metallic FM index
    fm_ratio: float = 3.5
    click_level: float = 0.3       # transient click
    click_freq: float = 3000.0
    noise_level: float = 0.0       # noise burst
    tok_level: float = 0.0         # short mid "tok" tone
    gain: float = 0.9
    pitch_points: list | None = None   # custom pitch envelope: [[t_norm 0..1, hz], ...]
    volume_points: list | None = None  # custom volume envelope: [[t_norm 0..1, gain], ...]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "KickParams":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def pitch_curve(p: KickParams, t: np.ndarray) -> np.ndarray:
    tn = t / max(p.length, 1e-6)
    if p.pitch_points and len(p.pitch_points) >= 2:
        pts = sorted(p.pitch_points)
        return np.interp(tn, [q[0] for q in pts], [q[1] for q in pts])
    return p.end_freq + (p.start_freq - p.end_freq) * np.exp(-t / max(p.pitch_time, 1e-4))


def volume_curve(p: KickParams, t: np.ndarray, attack_s: float) -> np.ndarray:
    if p.volume_points and len(p.volume_points) >= 2:
        pts = sorted(p.volume_points)
        return np.interp(t / max(p.length, 1e-6), [q[0] for q in pts], [q[1] for q in pts])
    return np.minimum(t / attack_s, 1.0) * np.exp(-t / max(p.tail, 1e-3))


def _zaag_saw(p: KickParams, t: np.ndarray, freq: np.ndarray, sr: int) -> np.ndarray:
    """Saw body for the zaag: rendered at 4x and decimated so the harmonics do not alias,
    then driven through a hard clip for the rawstyle bite."""
    os_ = 4
    n = len(t)
    tt = np.arange(n * os_) / (sr * os_)
    f = np.interp(tt, t, freq) if n > 1 else np.full(n * os_, freq[0])
    ph = 2 * np.pi * np.cumsum(f) / (sr * os_)
    saw = 2.0 * np.mod(ph / (2 * np.pi), 1.0) - 1.0
    if p.zaag_grit > 0:
        k = 1.0 + 9.0 * p.zaag_grit
        saw = np.tanh(k * saw) / np.tanh(k)
    from scipy.signal import resample_poly
    return resample_poly(saw, 1, os_)[:n].astype(np.float64)


def synthesize_kick(p: KickParams, sr: int = DEFAULT_SR, seed: int = 1) -> np.ndarray:
    """Raw kick (no effects) as mono float array."""
    n = max(int(p.length * sr), 1)
    t = np.arange(n) / sr
    freq = pitch_curve(p, t)
    phase = 2 * np.pi * np.cumsum(freq) / sr

    body = np.sin(phase)
    if p.fm_amount > 0:
        body = np.sin(phase + p.fm_amount * np.sin(phase * p.fm_ratio))
    if p.saw_mix > 0:
        body = (1 - p.saw_mix) * body + p.saw_mix * _zaag_saw(p, t, freq, sr)
    if p.sub_level > 0:
        body = body + p.sub_level * np.sin(0.5 * phase)

    env = volume_curve(p, t, max(p.attack_ms / 1000.0, 1.0 / sr))
    y = body * env

    rng = np.random.default_rng(seed)
    if p.noise_level > 0:
        y += p.noise_level * rng.standard_normal(n) * np.exp(-t / 0.012)
    if p.click_level > 0:
        y += p.click_level * np.sin(2 * np.pi * p.click_freq * t) * np.exp(-t / 0.004)
    if p.tok_level > 0:
        y += p.tok_level * np.sin(2 * np.pi * 1800.0 * t) * np.exp(-t / 0.012)

    return (y * p.gain).astype(np.float32)


def render_kick(p: KickParams, fx: EffectsSettings, sr: int = DEFAULT_SR, seed: int = 1) -> np.ndarray:
    """Synthesize a kick and run it through the effects chain. Returns float32 stereo."""
    raw = synthesize_kick(p, sr, seed)
    return process_chain(ensure_stereo(raw), sr, fx)


# ---------------------------------------------------------------------------
# Style presets
# ---------------------------------------------------------------------------
STYLE_PRESETS: dict[str, dict] = {
    "Hardstyle Euphoric": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.25,
        "kick": dict(start_freq=1100, end_freq=50, pitch_time=0.028, tail=0.32, click_level=0.35, attack_ms=0.4),
        "fx": dict(drive=0.45, clip=0.9, saturation=0.25, bits=16, comp_ratio=5.0, eq_low=3.5, eq_mid=-2.5),
    },
    "Rawstyle Zaag": {
        "bpm": 150, "steps": [0, 6, 8, 14], "density": 0.35,
        "kick": dict(start_freq=1000, end_freq=48, pitch_time=0.045, length=0.8, tail=0.45, saw_mix=1.0,
                     zaag_grit=0.6, sub_level=0.35, click_level=0.2, attack_ms=0.8),
        "fx": dict(drive=0.7, clip=0.88, saturation=0.45, bits=14, eq_mid=1.5, eq_high=3.0),
    },
    "Uptempo": {
        "bpm": 190, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.2,
        "kick": dict(start_freq=1200, end_freq=60, pitch_time=0.02, tail=0.18, click_level=0.3),
        "fx": dict(drive=0.3, clip=0.92, saturation=0.15, comp_ratio=6.0),
    },
    "Hardcore": {
        "bpm": 200, "steps": [0, 3, 8, 11], "density": 0.3,
        "kick": dict(start_freq=1400, end_freq=65, pitch_time=0.015, tail=0.14, saw_mix=0.3, click_level=0.4),
        "fx": dict(drive=0.9, clip=0.85, saturation=0.5, bits=12, eq_high=2.5),
    },
    "Deep Sub": {
        "bpm": 150, "steps": [0, 8], "density": 0.1,
        "kick": dict(start_freq=300, end_freq=42, pitch_time=0.08, tail=0.6, sub_level=0.8, click_level=0.1),
        "fx": dict(drive=0.1, clip=0.95, saturation=0.1, eq_low=5.0, eq_high=-1.0),
    },
    "Metallic": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.2,
        "kick": dict(start_freq=1500, end_freq=70, pitch_time=0.025, tail=0.2, fm_amount=1.2, fm_ratio=3.5),
        "fx": dict(drive=0.5, clip=0.9, saturation=0.3, eq_mid=3.0, eq_mid_freq=2500),
    },
    "Tok": {
        "bpm": 160, "steps": [0, 6, 8, 14], "density": 0.4,
        "kick": dict(start_freq=2200, end_freq=180, pitch_time=0.008, tail=0.06, length=0.25,
                     click_level=0.6, tok_level=0.4),
        "fx": dict(drive=0.3, clip=0.9, eq_high=2.0, comp_ratio=3.0),
    },
    "Tok-Tok": {
        "bpm": 170, "steps": [0, 3, 8, 11], "density": 0.3,
        "kick": dict(start_freq=2400, end_freq=200, pitch_time=0.012, tail=0.09, length=0.3,
                     click_level=0.5, tok_level=0.6),
        "fx": dict(drive=0.35, clip=0.9, eq_high=2.5),
    },
    "Distorted Crunch": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.25,
        "kick": dict(start_freq=1000, end_freq=55, pitch_time=0.03, tail=0.25, noise_level=0.15, saw_mix=0.2),
        "fx": dict(drive=0.9, clip=0.85, saturation=0.6, bits=10, downsample=2, eq_mid=2.0),
    },
}


# More styles: gabber, frenchcore, uptempo and bouncy hardstyle
STYLE_PRESETS.update({
    "Gabber": {
        "bpm": 180, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.15,
        "kick": dict(start_freq=1600, end_freq=80, pitch_time=0.012, tail=0.10, saw_mix=0.4, click_level=0.3),
        "fx": dict(drive=0.95, clip=0.85, saturation=0.5, bits=10, eq_low=2.0, eq_high=2.0),
    },
    "Frenchcore": {
        "bpm": 220, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.4,
        "kick": dict(start_freq=1800, end_freq=90, pitch_time=0.01, tail=0.08, click_level=0.5, tok_level=0.3),
        "fx": dict(drive=0.9, clip=0.85, saturation=0.45, bits=12, eq_high=3.0),
    },
    "Euphoric Uptempo": {
        "bpm": 190, "steps": [0, 4, 6, 8, 12, 14], "density": 0.3,
        "kick": dict(start_freq=1200, end_freq=58, pitch_time=0.022, tail=0.2, click_level=0.3),
        "fx": dict(drive=0.4, clip=0.9, saturation=0.2, reverb_size=0.3, reverb_mix=0.08),
    },
    "Hardstyle Bounce": {
        "bpm": 150, "steps": [0, 3, 8, 11, 14], "density": 0.3,
        "kick": dict(start_freq=1000, end_freq=50, pitch_time=0.03, tail=0.3, click_level=0.3, sub_level=0.2),
        "fx": dict(drive=0.5, clip=0.9, saturation=0.3, eq_low=4.0),
    },
    "Rawstyle Tok": {
        "bpm": 160, "steps": [0, 6, 8, 14], "density": 0.35,
        "kick": dict(start_freq=1800, end_freq=150, pitch_time=0.009, tail=0.1, length=0.35,
                     saw_mix=0.5, tok_level=0.5, click_level=0.4),
        "fx": dict(drive=0.75, clip=0.88, saturation=0.4, bits=12),
    },
})



# Batch 2: slowtempo, raw/zaag, hardcore and uptempo variants
STYLE_PRESETS.update({
    "Slowtempo": {
        "bpm": 135, "steps": [0, 8], "density": 0.1,
        "kick": dict(start_freq=900, end_freq=45, pitch_time=0.05, tail=0.45, click_level=0.25, sub_level=0.4),
        "fx": dict(drive=0.35, clip=0.92, saturation=0.25, eq_low=4.5, eq_high=0.5, reverb_size=0.25, reverb_mix=0.06),
    },
    "Slowtempo Raw": {
        "bpm": 140, "steps": [0, 6, 8], "density": 0.2,
        "kick": dict(start_freq=850, end_freq=48, pitch_time=0.04, tail=0.35, saw_mix=0.5, sub_level=0.3),
        "fx": dict(drive=0.7, clip=0.9, saturation=0.45, bits=14, eq_mid=2.0),
    },
    "Raw Zaag Heavy": {
        "bpm": 150, "steps": [0, 4, 8, 12, 14], "density": 0.3,
        "kick": dict(start_freq=800, end_freq=50, pitch_time=0.035, tail=0.25, saw_mix=0.85, fm_amount=0.3),
        "fx": dict(drive=0.85, clip=0.85, saturation=0.55, bits=12, eq_mid=3.0, eq_high=2.0),
    },
    "Raw Uptempo": {
        "bpm": 175, "steps": [0, 2, 6, 8, 10, 14], "density": 0.35,
        "kick": dict(start_freq=1000, end_freq=62, pitch_time=0.02, tail=0.16, saw_mix=0.6, click_level=0.35),
        "fx": dict(drive=0.8, clip=0.88, saturation=0.4, bits=12, eq_high=2.5),
    },
    "Hardcore Zaag": {
        "bpm": 210, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.3,
        "kick": dict(start_freq=1500, end_freq=70, pitch_time=0.014, tail=0.12, saw_mix=0.8, click_level=0.4),
        "fx": dict(drive=0.95, clip=0.85, saturation=0.55, bits=10, eq_high=3.0),
    },
    "Hardcore Raw": {
        "bpm": 200, "steps": [0, 3, 6, 8, 11, 14], "density": 0.35,
        "kick": dict(start_freq=1400, end_freq=65, pitch_time=0.015, tail=0.13, saw_mix=0.5, fm_amount=0.5),
        "fx": dict(drive=0.9, clip=0.86, saturation=0.5, bits=11, eq_mid=2.5),
    },
    "Uptempo Zaag": {
        "bpm": 185, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.25,
        "kick": dict(start_freq=1150, end_freq=60, pitch_time=0.018, tail=0.17, saw_mix=0.7, click_level=0.3),
        "fx": dict(drive=0.7, clip=0.9, saturation=0.35, bits=13),
    },
    "Uptempo Tok": {
        "bpm": 180, "steps": [0, 3, 6, 8, 11, 14], "density": 0.4,
        "kick": dict(start_freq=2000, end_freq=170, pitch_time=0.009, tail=0.08, length=0.3,
                     click_level=0.5, tok_level=0.5),
        "fx": dict(drive=0.4, clip=0.9, eq_high=2.5, comp_ratio=4.0),
    },
    "Hardcore Tok": {
        "bpm": 215, "steps": [0, 2, 5, 8, 10, 13], "density": 0.4,
        "kick": dict(start_freq=2200, end_freq=190, pitch_time=0.008, tail=0.06, length=0.25,
                     click_level=0.6, tok_level=0.6),
        "fx": dict(drive=0.6, clip=0.88, eq_high=3.0),
    },
    "Metal Hardstyle": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.2,
        "kick": dict(start_freq=1400, end_freq=55, pitch_time=0.025, tail=0.22, fm_amount=2.0, fm_ratio=5.5),
        "fx": dict(drive=0.6, clip=0.88, saturation=0.35, eq_mid=4.0, eq_mid_freq=3000),
    },
})



def style_kick(name: str) -> KickParams:
    data = STYLE_PRESETS[name]["kick"]
    return KickParams(name=name, **data)


def style_effects(name: str) -> EffectsSettings:
    return EffectsSettings(**STYLE_PRESETS[name]["fx"])


# ---------------------------------------------------------------------------
# Boom Boom pattern generator
# ---------------------------------------------------------------------------
@dataclass
class PatternSpec:
    style: str = "Hardstyle Euphoric"
    bpm: float = 150.0          # 100..350
    bars: int = 4
    density: float = 0.25       # chance of ghost hits between template steps
    roll_chance: float = 0.5    # chance a bar ends with an accelerating kick roll
    randomness: float = 0.2     # drops + velocity jitter
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PatternSpec":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


def pattern_events(spec: PatternSpec) -> list[tuple[float, float]]:
    """Return (time_seconds, velocity) for every kick in the pattern."""
    rng = np.random.default_rng(spec.seed)
    step = 60.0 / spec.bpm / 4.0          # one 16th note
    template = STYLE_PRESETS[spec.style]["steps"]
    events: list[tuple[float, float]] = []

    for bar in range(spec.bars):
        base = bar * 16
        do_roll = rng.random() < spec.roll_chance
        for s in template:
            if do_roll and s == 12:
                continue  # the roll replaces the last-beat hit
            if rng.random() < spec.randomness * 0.2:
                continue  # random drop
            vel = 1.0 - 0.2 * spec.randomness * rng.random()
            events.append(((base + s) * step, vel))
        for s in range(16):
            if s in template or (do_roll and s >= 12):
                continue
            if rng.random() < spec.density * 0.25:
                events.append(((base + s) * step, 0.5 + 0.2 * rng.random()))
        if do_roll:
            hits = 8
            roll_start = (base + 12) * step
            spacing = 4 * step / hits
            for k in range(hits):
                events.append((roll_start + k * spacing, 0.45 + 0.55 * k / (hits - 1)))
    events.sort(key=lambda e: e[0])
    return events


def render_pattern(spec: PatternSpec, kick: np.ndarray, sr: int = DEFAULT_SR) -> np.ndarray:
    """Mix a rendered kick at every event position. Returns float32 stereo, peak-normalised."""
    events = pattern_events(spec)
    kick = ensure_stereo(kick)
    last = events[-1][0] if events else 0.0
    total = int((last * sr) + len(kick)) + 1
    out = np.zeros((total, 2), dtype=np.float32)
    for t, vel in events:
        i = int(t * sr)
        seg = kick[: total - i] * vel
        out[i:i + len(seg)] += seg
    peak = np.max(np.abs(out))
    if peak > 0:
        out *= 0.98 / peak
    return out


def bar_seconds(bpm: float) -> float:
    return 4 * 60.0 / bpm
