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
        saw = 2.0 * np.mod(phase / (2 * np.pi), 1.0) - 1.0
        body = (1 - p.saw_mix) * body + p.saw_mix * saw
    if p.sub_level > 0:
        body = body + p.sub_level * np.sin(0.5 * phase)

    env = volume_curve(p, t, max(p.attack_ms / 1000.0, 1.0 / sr))
    y = body * env

    rng = np.random.default_rng(seed)
    if p.noise_level > 0:
        # Very short filtered-feeling noise burst adds attack without a long hiss.
        noise_env = np.exp(-t / 0.009)
        noise = rng.standard_normal(n)
        noise = np.concatenate(([noise[0]], np.diff(noise)))
        y += p.noise_level * noise * noise_env * 0.35

    if p.click_level > 0:
        click_env = np.exp(-t / 0.0035)
        click = np.sin(2 * np.pi * p.click_freq * t)
        # A little upper harmonic makes the transient read on small speakers.
        click += 0.22 * np.sin(2 * np.pi * min(p.click_freq * 1.9, sr * 0.45) * t)
        y += p.click_level * click * click_env

    if p.tok_level > 0:
        # Short downward pitch movement gives the tok layer more impact.
        tok_freq = 2600.0 * np.exp(-t / 0.006) + 900.0
        tok_phase = 2.0 * np.pi * np.cumsum(tok_freq) / sr
        y += p.tok_level * np.sin(tok_phase) * np.exp(-t / 0.010)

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
        "kick": dict(start_freq=900, end_freq=55, pitch_time=0.032, tail=0.22, saw_mix=0.6, fm_amount=0.15,
                     click_level=0.25),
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
STYLE_PRESETS.update({
    "Hardstyle 01": {
        "bpm": 143, "steps": [0, 4, 8, 12], "density": 0.32,
        "kick": dict(start_freq=871, end_freq=43, pitch_time=0.021, tail=0.38, click_level=0.31, attack_ms=0.5),
        "fx": dict(drive=0.5, clip=0.9, saturation=0.36, eq_low=1.5),
    },
    "Hardstyle 02": {
        "bpm": 140, "steps": [0, 3, 8, 11], "density": 0.31,
        "kick": dict(start_freq=938, end_freq=43, pitch_time=0.044, tail=0.27, click_level=0.18, attack_ms=0.5, fm_amount=0.98, fm_ratio=4.3, length=0.43),
        "fx": dict(drive=0.49, clip=0.9, saturation=0.4, eq_low=4.2, eq_high=2.5),
    },
    "Hardstyle 03": {
        "bpm": 147, "steps": [0, 4, 6, 8, 12, 14], "density": 0.4,
        "kick": dict(start_freq=1298, end_freq=61, pitch_time=0.028, tail=0.3, click_level=0.4, attack_ms=0.5),
        "fx": dict(drive=0.32, clip=0.9, saturation=0.34, eq_low=0.5),
    },
    "Hardstyle 04": {
        "bpm": 147, "steps": [0, 4, 6, 8, 12, 14], "density": 0.35,
        "kick": dict(start_freq=1243, end_freq=45, pitch_time=0.019, tail=0.27, click_level=0.23, attack_ms=0.5, fm_amount=1.34, fm_ratio=2.6, length=0.48),
        "fx": dict(drive=0.39, clip=0.9, saturation=0.22, eq_low=0.6, eq_high=3.5),
    },
    "Hardstyle 05": {
        "bpm": 147, "steps": [0, 3, 8, 11], "density": 0.25,
        "kick": dict(start_freq=763, end_freq=41, pitch_time=0.021, tail=0.35, click_level=0.39, attack_ms=0.5, noise_level=0.13, length=0.72),
        "fx": dict(drive=0.3, clip=0.9, saturation=0.37, eq_low=2.2, bits=8),
    },
    "Hardstyle 06": {
        "bpm": 149, "steps": [0, 8], "density": 0.15,
        "kick": dict(start_freq=702, end_freq=58, pitch_time=0.037, tail=0.44, click_level=0.38, attack_ms=0.5),
        "fx": dict(drive=0.37, clip=0.9, saturation=0.26, eq_low=3.0, eq_high=3.6, bits=16),
    },
    "Hardstyle 07": {
        "bpm": 150, "steps": [0, 8], "density": 0.11,
        "kick": dict(start_freq=1350, end_freq=61, pitch_time=0.04, tail=0.26, click_level=0.17, attack_ms=0.5, sub_level=0.67, length=0.66),
        "fx": dict(drive=0.34, clip=0.9, saturation=0.29, eq_low=0.6, eq_high=1.1),
    },
    "Hardstyle 08": {
        "bpm": 146, "steps": [0, 4, 6, 8, 12, 14], "density": 0.22,
        "kick": dict(start_freq=1170, end_freq=49, pitch_time=0.042, tail=0.3, click_level=0.22, attack_ms=0.5),
        "fx": dict(drive=0.55, clip=0.9, saturation=0.17, eq_low=3.0),
    },
    "Hardstyle 09": {
        "bpm": 147, "steps": [0, 4, 6, 8, 12, 14], "density": 0.3,
        "kick": dict(start_freq=849, end_freq=43, pitch_time=0.043, tail=0.33, click_level=0.29, attack_ms=0.5, sub_level=0.58),
        "fx": dict(drive=0.46, clip=0.9, saturation=0.37, eq_low=4.9),
    },
    "Hardstyle 10": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.17,
        "kick": dict(start_freq=833, end_freq=51, pitch_time=0.029, tail=0.26, click_level=0.22, attack_ms=0.5, sub_level=0.37, fm_amount=0.92, fm_ratio=1.7, tok_level=0.53, noise_level=0.19, length=0.3),
        "fx": dict(drive=0.47, clip=0.9, saturation=0.21, eq_low=3.0),
    },
    "Hardstyle 11": {
        "bpm": 152, "steps": [0, 4, 6, 8, 12, 14], "density": 0.38,
        "kick": dict(start_freq=1249, end_freq=47, pitch_time=0.037, tail=0.38, click_level=0.39, attack_ms=0.5, sub_level=0.39, length=0.24),
        "fx": dict(drive=0.41, clip=0.9, saturation=0.17, eq_low=3.0, eq_high=1.7),
    },
    "Hardstyle 12": {
        "bpm": 142, "steps": [0, 3, 8, 11], "density": 0.12,
        "kick": dict(start_freq=747, end_freq=61, pitch_time=0.029, tail=0.43, click_level=0.32, attack_ms=0.5),
        "fx": dict(drive=0.41, clip=0.9, saturation=0.23, eq_low=0.9),
    },
    "Hardstyle 13": {
        "bpm": 149, "steps": [0, 8], "density": 0.19,
        "kick": dict(start_freq=1226, end_freq=41, pitch_time=0.03, tail=0.45, click_level=0.45, attack_ms=0.5, noise_level=0.18, length=0.42),
        "fx": dict(drive=0.36, clip=0.9, saturation=0.4, eq_low=2.7, eq_high=2.3),
    },
    "Rawstyle 01": {
        "bpm": 158, "steps": [0, 4, 8, 12], "density": 0.38,
        "kick": dict(start_freq=695, end_freq=68, pitch_time=0.025, tail=0.28, saw_mix=0.62, click_level=0.16, length=0.5),
        "fx": dict(drive=0.54, clip=0.88, saturation=0.56, bits=14, eq_high=3.1),
    },
    "Rawstyle 02": {
        "bpm": 155, "steps": [0, 6, 8, 14], "density": 0.29,
        "kick": dict(start_freq=795, end_freq=64, pitch_time=0.033, tail=0.2, saw_mix=0.25, click_level=0.14, sub_level=0.64, tok_level=0.43),
        "fx": dict(drive=0.57, clip=0.88, saturation=0.56, bits=14, eq_high=0.1, eq_low=4.2),
    },
    "Rawstyle 03": {
        "bpm": 151, "steps": [0, 4, 8, 12], "density": 0.33,
        "kick": dict(start_freq=1187, end_freq=55, pitch_time=0.035, tail=0.15, saw_mix=0.71, click_level=0.34, sub_level=0.59, fm_amount=0.23, fm_ratio=4.1, noise_level=0.17, length=0.69),
        "fx": dict(drive=0.55, clip=0.88, saturation=0.51, bits=14, eq_high=3.3),
    },
    "Rawstyle 04": {
        "bpm": 157, "steps": [0, 4, 8, 12], "density": 0.19,
        "kick": dict(start_freq=1131, end_freq=50, pitch_time=0.019, tail=0.15, saw_mix=0.41, click_level=0.34, sub_level=0.27, noise_level=0.13, length=0.27),
        "fx": dict(drive=0.9, clip=0.88, saturation=0.27, bits=14, eq_high=2.5, eq_low=0.6),
    },
    "Rawstyle 05": {
        "bpm": 155, "steps": [0, 4, 8, 12], "density": 0.28,
        "kick": dict(start_freq=952, end_freq=54, pitch_time=0.034, tail=0.17, saw_mix=0.6, click_level=0.13, sub_level=0.42, fm_amount=1.16, fm_ratio=3.8),
        "fx": dict(drive=0.58, clip=0.88, saturation=0.33, bits=14, eq_high=2.5, eq_low=3.3),
    },
    "Rawstyle 06": {
        "bpm": 156, "steps": [0, 4, 8, 12], "density": 0.22,
        "kick": dict(start_freq=816, end_freq=47, pitch_time=0.029, tail=0.29, saw_mix=0.59, click_level=0.35, sub_level=0.28),
        "fx": dict(drive=0.7, clip=0.88, saturation=0.46, bits=14, eq_high=2.5),
    },
    "Rawstyle 07": {
        "bpm": 157, "steps": [0, 3, 8, 11, 14], "density": 0.15,
        "kick": dict(start_freq=683, end_freq=58, pitch_time=0.035, tail=0.18, saw_mix=0.66, click_level=0.31, sub_level=0.23),
        "fx": dict(drive=0.84, clip=0.88, saturation=0.23, bits=14, eq_high=-0.0),
    },
    "Rawstyle 08": {
        "bpm": 156, "steps": [0, 6, 8, 14], "density": 0.14,
        "kick": dict(start_freq=1063, end_freq=68, pitch_time=0.041, tail=0.28, saw_mix=0.64, click_level=0.18, sub_level=0.52, noise_level=0.07),
        "fx": dict(drive=0.65, clip=0.88, saturation=0.41, bits=16, eq_high=1.2, eq_low=0.9),
    },
    "Rawstyle 09": {
        "bpm": 156, "steps": [0, 3, 8, 11, 14], "density": 0.23,
        "kick": dict(start_freq=730, end_freq=67, pitch_time=0.03, tail=0.26, saw_mix=0.67, click_level=0.19, sub_level=0.39),
        "fx": dict(drive=0.58, clip=0.88, saturation=0.56, bits=14, eq_high=2.5),
    },
    "Rawstyle 10": {
        "bpm": 152, "steps": [0, 3, 8, 11, 14], "density": 0.16,
        "kick": dict(start_freq=891, end_freq=53, pitch_time=0.031, tail=0.13, saw_mix=0.67, click_level=0.22, sub_level=0.67, tok_level=0.43, length=0.38),
        "fx": dict(drive=0.61, clip=0.88, saturation=0.56, bits=14, eq_high=3.0, eq_low=2.2),
    },
    "Rawstyle 11": {
        "bpm": 153, "steps": [0, 4, 8, 12], "density": 0.23,
        "kick": dict(start_freq=648, end_freq=53, pitch_time=0.036, tail=0.19, saw_mix=0.33, click_level=0.24),
        "fx": dict(drive=0.43, clip=0.88, saturation=0.46, bits=14, eq_high=2.5),
    },
    "Rawstyle 12": {
        "bpm": 156, "steps": [0, 4, 8, 12], "density": 0.16,
        "kick": dict(start_freq=835, end_freq=64, pitch_time=0.028, tail=0.26, saw_mix=0.67, click_level=0.19, noise_level=0.1),
        "fx": dict(drive=0.8, clip=0.88, saturation=0.46, bits=14, eq_high=2.5, eq_low=4.7),
    },
    "Rawstyle 13": {
        "bpm": 152, "steps": [0, 6, 8, 14], "density": 0.14,
        "kick": dict(start_freq=1051, end_freq=59, pitch_time=0.024, tail=0.25, saw_mix=0.63, click_level=0.17, sub_level=0.55, tok_level=0.59),
        "fx": dict(drive=0.57, clip=0.88, saturation=0.47, bits=10, eq_high=-0.6, eq_low=1.4),
    },
    "Hardcore 01": {
        "bpm": 186, "steps": [0, 4, 8, 12], "density": 0.33,
        "kick": dict(start_freq=1813, end_freq=77, pitch_time=0.011, tail=0.18, click_level=0.34, saw_mix=0.26, length=0.69),
        "fx": dict(drive=0.57, clip=0.85, saturation=0.73, bits=12, eq_high=1.2, eq_low=4.0),
    },
    "Hardcore 02": {
        "bpm": 219, "steps": [0, 4, 8, 12], "density": 0.33,
        "kick": dict(start_freq=1435, end_freq=84, pitch_time=0.017, tail=0.11, click_level=0.57, saw_mix=0.15),
        "fx": dict(drive=0.71, clip=0.85, saturation=0.5, bits=12, eq_high=2.0),
    },
    "Hardcore 03": {
        "bpm": 196, "steps": [0, 3, 8, 11], "density": 0.18,
        "kick": dict(start_freq=1564, end_freq=86, pitch_time=0.017, tail=0.13, click_level=0.3, saw_mix=0.14, length=0.47),
        "fx": dict(drive=0.52, clip=0.85, saturation=0.4, bits=12, eq_high=2.0),
    },
    "Hardcore 04": {
        "bpm": 210, "steps": [0, 4, 8, 12], "density": 0.26,
        "kick": dict(start_freq=1396, end_freq=82, pitch_time=0.013, tail=0.15, click_level=0.3, saw_mix=0.15, length=0.31),
        "fx": dict(drive=0.64, clip=0.85, saturation=0.49, bits=12, eq_high=0.4, eq_low=4.9),
    },
    "Hardcore 05": {
        "bpm": 192, "steps": [0, 3, 8, 11], "density": 0.17,
        "kick": dict(start_freq=1155, end_freq=56, pitch_time=0.016, tail=0.1, click_level=0.42, saw_mix=0.29, sub_level=0.18, fm_amount=0.84, fm_ratio=4.6),
        "fx": dict(drive=0.62, clip=0.85, saturation=0.28, bits=12, eq_high=1.0, eq_low=1.9),
    },
    "Hardcore 06": {
        "bpm": 220, "steps": [0, 4, 8, 12], "density": 0.12,
        "kick": dict(start_freq=1126, end_freq=75, pitch_time=0.013, tail=0.18, click_level=0.51, saw_mix=0.12, sub_level=0.57),
        "fx": dict(drive=1.0, clip=0.85, saturation=0.75, bits=10, eq_high=2.0),
    },
    "Hardcore 07": {
        "bpm": 220, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.18,
        "kick": dict(start_freq=1059, end_freq=64, pitch_time=0.016, tail=0.09, click_level=0.48, saw_mix=0.18, length=0.24),
        "fx": dict(drive=0.65, clip=0.85, saturation=0.38, bits=12, eq_high=-0.0, eq_low=2.5),
    },
    "Hardcore 08": {
        "bpm": 194, "steps": [0, 4, 8, 12], "density": 0.14,
        "kick": dict(start_freq=1240, end_freq=60, pitch_time=0.01, tail=0.16, click_level=0.53, saw_mix=0.22, sub_level=0.36),
        "fx": dict(drive=0.83, clip=0.85, saturation=0.47, bits=12, eq_high=2.0, eq_low=4.3),
    },
    "Hardcore 09": {
        "bpm": 194, "steps": [0, 4, 8, 12], "density": 0.35,
        "kick": dict(start_freq=1543, end_freq=89, pitch_time=0.022, tail=0.14, click_level=0.22, saw_mix=0.15, sub_level=0.38, tok_level=0.27),
        "fx": dict(drive=0.8, clip=0.85, saturation=0.3, bits=10, eq_high=2.0),
    },
    "Hardcore 10": {
        "bpm": 201, "steps": [0, 3, 8, 11], "density": 0.31,
        "kick": dict(start_freq=1262, end_freq=89, pitch_time=0.02, tail=0.13, click_level=0.33, saw_mix=0.19, fm_amount=0.73, fm_ratio=3.3, tok_level=0.46),
        "fx": dict(drive=0.62, clip=0.85, saturation=0.43, bits=12, eq_high=0.0, eq_low=2.8),
    },
    "Hardcore 11": {
        "bpm": 198, "steps": [0, 3, 8, 11], "density": 0.36,
        "kick": dict(start_freq=1455, end_freq=57, pitch_time=0.018, tail=0.16, click_level=0.32, saw_mix=0.24),
        "fx": dict(drive=1.0, clip=0.85, saturation=0.57, bits=14, eq_high=0.5),
    },
    "Hardcore 12": {
        "bpm": 210, "steps": [0, 3, 8, 11], "density": 0.17,
        "kick": dict(start_freq=1520, end_freq=69, pitch_time=0.021, tail=0.13, click_level=0.55, saw_mix=0.28, fm_amount=0.74, fm_ratio=4.8),
        "fx": dict(drive=0.69, clip=0.85, saturation=0.54, bits=12, eq_high=2.0, eq_low=1.9),
    },
    "Hardcore 13": {
        "bpm": 202, "steps": [0, 3, 8, 11], "density": 0.27,
        "kick": dict(start_freq=1512, end_freq=71, pitch_time=0.013, tail=0.09, click_level=0.43, saw_mix=0.24, fm_amount=0.26, fm_ratio=4.1),
        "fx": dict(drive=0.9, clip=0.85, saturation=0.66, bits=12, eq_high=2.0, eq_low=2.0),
    },
    "Hard Techno 01": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.36,
        "kick": dict(start_freq=806, end_freq=47, pitch_time=0.04, tail=0.5, sub_level=0.19, click_level=0.18, tok_level=0.34),
        "fx": dict(drive=0.48, clip=0.92, saturation=0.27, eq_low=1.3, bits=14),
    },
    "Hard Techno 02": {
        "bpm": 141, "steps": [0, 3, 6, 8, 11, 14], "density": 0.12,
        "kick": dict(start_freq=913, end_freq=56, pitch_time=0.06, tail=0.51, sub_level=0.4, click_level=0.19, tok_level=0.38, length=0.23),
        "fx": dict(drive=0.46, clip=0.92, saturation=0.16, eq_low=4.0, bits=16),
    },
    "Hard Techno 03": {
        "bpm": 145, "steps": [0, 4, 8, 12], "density": 0.15,
        "kick": dict(start_freq=901, end_freq=44, pitch_time=0.049, tail=0.42, sub_level=0.4, click_level=0.22, length=0.48),
        "fx": dict(drive=0.32, clip=0.92, saturation=0.21, eq_low=4.0, bits=16, eq_high=3.9),
    },
    "Hard Techno 04": {
        "bpm": 153, "steps": [0, 3, 6, 8, 11, 14], "density": 0.18,
        "kick": dict(start_freq=1033, end_freq=40, pitch_time=0.038, tail=0.41, sub_level=0.4, click_level=0.15, tok_level=0.32, noise_level=0.15),
        "fx": dict(drive=0.4, clip=0.92, saturation=0.24, eq_low=-0.7, bits=12, eq_high=1.5),
    },
    "Hard Techno 05": {
        "bpm": 147, "steps": [0, 3, 6, 8, 11, 14], "density": 0.34,
        "kick": dict(start_freq=682, end_freq=40, pitch_time=0.033, tail=0.51, sub_level=0.18, click_level=0.25, length=0.22),
        "fx": dict(drive=0.34, clip=0.92, saturation=0.13, eq_low=1.0, bits=16),
    },
    "Hard Techno 06": {
        "bpm": 151, "steps": [0, 3, 6, 8, 11, 14], "density": 0.25,
        "kick": dict(start_freq=712, end_freq=39, pitch_time=0.057, tail=0.58, sub_level=0.4, click_level=0.29, fm_amount=1.25, fm_ratio=3.1),
        "fx": dict(drive=0.43, clip=0.92, saturation=0.23, eq_low=4.0, bits=16, eq_high=1.8),
    },
    "Hard Techno 07": {
        "bpm": 152, "steps": [0, 4, 8, 12], "density": 0.18,
        "kick": dict(start_freq=629, end_freq=44, pitch_time=0.051, tail=0.33, sub_level=0.32, click_level=0.18, length=0.4),
        "fx": dict(drive=0.41, clip=0.92, saturation=0.23, eq_low=1.8, bits=16, eq_high=2.2),
    },
    "Hard Techno 08": {
        "bpm": 141, "steps": [0, 4, 8, 12], "density": 0.19,
        "kick": dict(start_freq=835, end_freq=38, pitch_time=0.056, tail=0.29, sub_level=0.55, click_level=0.19, fm_amount=0.74, fm_ratio=4.1),
        "fx": dict(drive=0.38, clip=0.92, saturation=0.18, eq_low=-0.8, bits=16),
    },
    "Hard Techno 09": {
        "bpm": 147, "steps": [0, 8], "density": 0.13,
        "kick": dict(start_freq=943, end_freq=48, pitch_time=0.059, tail=0.37, sub_level=0.4, click_level=0.18, tok_level=0.38),
        "fx": dict(drive=0.41, clip=0.92, saturation=0.1, eq_low=0.5, bits=16),
    },
    "Hard Techno 10": {
        "bpm": 142, "steps": [0, 3, 6, 8, 11, 14], "density": 0.16,
        "kick": dict(start_freq=680, end_freq=55, pitch_time=0.036, tail=0.29, sub_level=0.4, click_level=0.28, fm_amount=0.39, fm_ratio=2.0),
        "fx": dict(drive=0.25, clip=0.92, saturation=0.1, eq_low=0.4, bits=16),
    },
    "Hard Techno 11": {
        "bpm": 141, "steps": [0, 4, 8, 12], "density": 0.32,
        "kick": dict(start_freq=854, end_freq=52, pitch_time=0.041, tail=0.52, sub_level=0.4, click_level=0.2, tok_level=0.22, length=0.51),
        "fx": dict(drive=0.37, clip=0.92, saturation=0.29, eq_low=4.0, bits=16),
    },
    "Hard Techno 12": {
        "bpm": 143, "steps": [0, 8], "density": 0.31,
        "kick": dict(start_freq=808, end_freq=56, pitch_time=0.036, tail=0.29, sub_level=0.45, click_level=0.13, fm_amount=0.7, fm_ratio=3.6),
        "fx": dict(drive=0.46, clip=0.92, saturation=0.12, eq_low=4.3, bits=16, eq_high=3.3),
    },
    "Hard Techno 13": {
        "bpm": 147, "steps": [0, 8], "density": 0.2,
        "kick": dict(start_freq=813, end_freq=45, pitch_time=0.027, tail=0.39, sub_level=0.4, click_level=0.23, tok_level=0.23),
        "fx": dict(drive=0.27, clip=0.92, saturation=0.25, eq_low=2.3, bits=16, eq_high=1.8),
    },
})

# Extra Slow-tempo + Uptempo presets
STYLE_PRESETS.update({
    "Slow Hardstyle": {
        "bpm": 135, "steps": [0, 4, 8, 12], "density": 0.15,
        "kick": dict(start_freq=850, end_freq=42, pitch_time=0.045, tail=0.55, sub_level=0.7, click_level=0.2, attack_ms=1.2),
        "fx": dict(drive=0.35, clip=0.92, saturation=0.2, eq_low=5.0, eq_high=-1.5, reverb_size=0.25, reverb_mix=0.06),
    },
    "Deep Industrial": {
        "bpm": 128, "steps": [0, 8], "density": 0.1,
        "kick": dict(start_freq=600, end_freq=38, pitch_time=0.07, tail=0.7, sub_level=0.85, noise_level=0.12, click_level=0.15),
        "fx": dict(drive=0.25, clip=0.94, saturation=0.15, eq_low=6.0, bits=14, reverb_size=0.35, reverb_mix=0.1),
    },
    "Early Hardstyle": {
        "bpm": 140, "steps": [0, 4, 8, 12], "density": 0.2,
        "kick": dict(start_freq=950, end_freq=48, pitch_time=0.04, tail=0.45, click_level=0.28, sub_level=0.4),
        "fx": dict(drive=0.4, clip=0.9, saturation=0.25, eq_low=4.0, eq_mid=-1.5),
    },
    "Slow Raw": {
        "bpm": 138, "steps": [0, 6, 8, 14], "density": 0.25,
        "kick": dict(start_freq=780, end_freq=50, pitch_time=0.05, tail=0.4, saw_mix=0.45, click_level=0.22, sub_level=0.3),
        "fx": dict(drive=0.55, clip=0.9, saturation=0.35, bits=14, eq_low=3.5, eq_high=1.5),
    },
    "Heavy Sub Kick": {
        "bpm": 130, "steps": [0, 8], "density": 0.08,
        "kick": dict(start_freq=420, end_freq=36, pitch_time=0.09, tail=0.85, sub_level=0.95, click_level=0.08, length=1.1),
        "fx": dict(drive=0.15, clip=0.96, saturation=0.1, eq_low=7.0, eq_high=-2.0),
    },
    "Doomstyle": {
        "bpm": 125, "steps": [0, 4, 8, 12], "density": 0.12,
        "kick": dict(start_freq=700, end_freq=40, pitch_time=0.06, tail=0.65, sub_level=0.75, noise_level=0.18, fm_amount=0.4),
        "fx": dict(drive=0.5, clip=0.88, saturation=0.4, eq_low=4.5, bits=12, reverb_mix=0.08),
    },
    "Uptempo Classic": {
        "bpm": 200, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.25,
        "kick": dict(start_freq=1300, end_freq=62, pitch_time=0.018, tail=0.16, click_level=0.35, attack_ms=0.3),
        "fx": dict(drive=0.45, clip=0.9, saturation=0.25, comp_ratio=5.5, eq_high=1.5),
    },
    "Euphoric Uptempo 2": {
        "bpm": 195, "steps": [0, 4, 6, 8, 12, 14], "density": 0.3,
        "kick": dict(start_freq=1150, end_freq=55, pitch_time=0.022, tail=0.22, click_level=0.32, sub_level=0.15),
        "fx": dict(drive=0.4, clip=0.91, saturation=0.22, reverb_size=0.28, reverb_mix=0.07, eq_low=2.5),
    },
    "Raw Uptempo": {
        "bpm": 205, "steps": [0, 3, 6, 8, 11, 14], "density": 0.35,
        "kick": dict(start_freq=1100, end_freq=58, pitch_time=0.02, tail=0.15, saw_mix=0.55, click_level=0.3, fm_amount=0.2),
        "fx": dict(drive=0.7, clip=0.87, saturation=0.45, bits=13, eq_high=2.8),
    },
    "Frenchcore Classic": {
        "bpm": 210, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.4,
        "kick": dict(start_freq=1600, end_freq=85, pitch_time=0.012, tail=0.09, click_level=0.45, tok_level=0.25),
        "fx": dict(drive=0.85, clip=0.86, saturation=0.5, bits=12, eq_high=3.0),
    },
    "Speedcore Edge": {
        "bpm": 230, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.45,
        "kick": dict(start_freq=1800, end_freq=95, pitch_time=0.009, tail=0.07, click_level=0.5, tok_level=0.35, length=0.22),
        "fx": dict(drive=0.95, clip=0.84, saturation=0.55, bits=10, eq_high=3.5),
    },
    "Happy Uptempo": {
        "bpm": 190, "steps": [0, 4, 8, 12], "density": 0.2,
        "kick": dict(start_freq=1250, end_freq=60, pitch_time=0.02, tail=0.2, click_level=0.28, sub_level=0.1),
        "fx": dict(drive=0.35, clip=0.92, saturation=0.18, reverb_size=0.3, reverb_mix=0.09, eq_low=2.0),
    },
    "Industrial Uptempo": {
        "bpm": 185, "steps": [0, 3, 8, 11], "density": 0.28,
        "kick": dict(start_freq=1050, end_freq=52, pitch_time=0.025, tail=0.18, saw_mix=0.3, noise_level=0.15, click_level=0.25),
        "fx": dict(drive=0.65, clip=0.88, saturation=0.4, bits=12, eq_mid=1.5, eq_high=2.0),
    },
    "Tok Uptempo": {
        "bpm": 200, "steps": [0, 4, 6, 8, 12, 14], "density": 0.35,
        "kick": dict(start_freq=2000, end_freq=160, pitch_time=0.01, tail=0.1, length=0.28, tok_level=0.55, click_level=0.4),
        "fx": dict(drive=0.5, clip=0.9, eq_high=2.8, bits=14),
    },
    "Hard Techno Fast": {
        "bpm": 155, "steps": [0, 4, 8, 12], "density": 0.18,
        "kick": dict(start_freq=900, end_freq=48, pitch_time=0.035, tail=0.35, sub_level=0.5, click_level=0.22),
        "fx": dict(drive=0.45, clip=0.91, saturation=0.25, eq_low=4.5, bits=15),
    },
    "Slow Techno Kick": {
        "bpm": 132, "steps": [0, 8], "density": 0.1,
        "kick": dict(start_freq=550, end_freq=40, pitch_time=0.065, tail=0.6, sub_level=0.8, click_level=0.12, noise_level=0.08),
        "fx": dict(drive=0.3, clip=0.93, saturation=0.18, eq_low=5.5, reverb_size=0.2, reverb_mix=0.05),
    },
})

# Lekker / Faces / Yokshiko inspired presets
STYLE_PRESETS.update({
    "Lekker Classic": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.22,
        "kick": dict(start_freq=1050, end_freq=48, pitch_time=0.032, tail=0.38, click_level=0.32, sub_level=0.35, attack_ms=0.6),
        "fx": dict(drive=0.48, clip=0.9, saturation=0.28, eq_low=4.0, eq_mid=-1.8, comp_ratio=4.5),
    },
    "Lekker Bounce": {
        "bpm": 152, "steps": [0, 3, 8, 11], "density": 0.28,
        "kick": dict(start_freq=980, end_freq=50, pitch_time=0.035, tail=0.34, click_level=0.3, sub_level=0.4, attack_ms=0.8),
        "fx": dict(drive=0.42, clip=0.91, saturation=0.25, eq_low=4.5, reverb_size=0.18, reverb_mix=0.04),
    },
    "Lekker Heavy": {
        "bpm": 148, "steps": [0, 4, 8, 12], "density": 0.18,
        "kick": dict(start_freq=920, end_freq=44, pitch_time=0.04, tail=0.48, sub_level=0.55, click_level=0.25, attack_ms=1.0),
        "fx": dict(drive=0.55, clip=0.89, saturation=0.32, eq_low=5.0, eq_mid=-2.0, bits=15),
    },
    "Lekker Reverse": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.2,
        "kick": dict(start_freq=1100, end_freq=52, pitch_time=0.028, tail=0.3, click_level=0.38, sub_level=0.25, saw_mix=0.15),
        "fx": dict(drive=0.5, clip=0.9, saturation=0.3, eq_low=3.5, eq_high=1.2),
    },
    "Faces Raw": {
        "bpm": 155, "steps": [0, 6, 8, 14], "density": 0.32,
        "kick": dict(start_freq=880, end_freq=55, pitch_time=0.03, tail=0.22, saw_mix=0.55, click_level=0.28, noise_level=0.12, fm_amount=0.25),
        "fx": dict(drive=0.75, clip=0.86, saturation=0.48, bits=12, eq_mid=2.0, eq_high=2.5),
    },
    "Faces Industrial": {
        "bpm": 150, "steps": [0, 4, 8, 12], "density": 0.25,
        "kick": dict(start_freq=950, end_freq=50, pitch_time=0.033, tail=0.26, saw_mix=0.4, noise_level=0.18, click_level=0.3, fm_amount=0.5),
        "fx": dict(drive=0.8, clip=0.85, saturation=0.5, bits=11, eq_low=2.5, eq_high=2.8),
    },
    "Faces Distorted": {
        "bpm": 158, "steps": [0, 3, 8, 11], "density": 0.3,
        "kick": dict(start_freq=1000, end_freq=58, pitch_time=0.025, tail=0.2, saw_mix=0.6, click_level=0.35, tok_level=0.15),
        "fx": dict(drive=0.88, clip=0.84, saturation=0.55, bits=10, downsample=2, eq_high=3.0),
    },
    "Faces Hard": {
        "bpm": 160, "steps": [0, 4, 8, 12], "density": 0.28,
        "kick": dict(start_freq=1150, end_freq=60, pitch_time=0.022, tail=0.18, saw_mix=0.45, click_level=0.4, sub_level=0.15),
        "fx": dict(drive=0.7, clip=0.87, saturation=0.42, bits=13, eq_mid=1.8, eq_high=2.2),
    },
    "Yokshiko Sharp": {
        "bpm": 155, "steps": [0, 6, 8, 14], "density": 0.35,
        "kick": dict(start_freq=1250, end_freq=62, pitch_time=0.02, tail=0.16, saw_mix=0.65, click_level=0.4, fm_amount=0.35, tok_level=0.2),
        "fx": dict(drive=0.72, clip=0.87, saturation=0.45, bits=13, eq_high=3.5, eq_mid=2.2),
    },
    "Yokshiko Screech": {
        "bpm": 160, "steps": [0, 4, 8, 12], "density": 0.3,
        "kick": dict(start_freq=1400, end_freq=70, pitch_time=0.018, tail=0.14, saw_mix=0.7, fm_amount=0.8, fm_ratio=3.2, click_level=0.35),
        "fx": dict(drive=0.8, clip=0.85, saturation=0.5, bits=12, eq_high=4.0, eq_mid=2.5),
    },
    "Yokshiko Raw": {
        "bpm": 152, "steps": [0, 6, 8, 14], "density": 0.33,
        "kick": dict(start_freq=1100, end_freq=55, pitch_time=0.024, tail=0.19, saw_mix=0.6, click_level=0.32, noise_level=0.1, fm_amount=0.4),
        "fx": dict(drive=0.78, clip=0.86, saturation=0.48, bits=12, eq_mid=1.8, eq_high=3.0),
    },
    "Yokshiko Uptempo": {
        "bpm": 200, "steps": [0, 2, 4, 6, 8, 10, 12, 14], "density": 0.38,
        "kick": dict(start_freq=1350, end_freq=75, pitch_time=0.015, tail=0.11, saw_mix=0.55, click_level=0.42, tok_level=0.25),
        "fx": dict(drive=0.75, clip=0.86, saturation=0.45, bits=12, eq_high=3.2),
    },
    "Yokshiko Metallic": {
        "bpm": 155, "steps": [0, 4, 8, 12], "density": 0.28,
        "kick": dict(start_freq=1500, end_freq=68, pitch_time=0.019, tail=0.15, fm_amount=1.1, fm_ratio=3.8, saw_mix=0.35, click_level=0.3),
        "fx": dict(drive=0.65, clip=0.88, saturation=0.4, eq_mid=3.0, eq_mid_freq=2800, eq_high=2.5),
    },
})
