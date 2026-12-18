"""Generative hardcore / uptempo / raw track maker (procedural, not ML)."""

from __future__ import annotations
import numpy as np
from .kicks import load_kick_bank, place_kick, _normalize
from .audio_io import save_wav, save_mp3


def _hat(sr: int, decay: float = 0.03, bright: float = 0.7) -> np.ndarray:
    n = int(0.08 * sr)
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, n)
    # crude HP
    x = np.diff(x, prepend=0)
    t = np.arange(n) / sr
    env = np.exp(-t / decay)
    y = x * env * bright
    return _normalize(y) * 0.5


def _bass_note(sr: int, freq: float, length_ms: float, drive: float = 2.0) -> np.ndarray:
    n = int(length_ms * sr / 1000)
    t = np.arange(n) / sr
    env = np.exp(-t / (length_ms / 1000 * 0.7))
    # slight pitch drop
    f = freq * (1.0 + 0.08 * np.exp(-t / 0.03))
    phase = 2 * np.pi * np.cumsum(f) / sr
    y = np.sin(phase) * env
    y = np.tanh(y * drive)
    return y * 0.7


def _noise_riser(sr: int, length_ms: float) -> np.ndarray:
    n = int(length_ms * sr / 1000)
    rng = np.random.default_rng(9)
    x = rng.uniform(-1, 1, n)
    t = np.arange(n) / sr
    env = (t / (t.max() + 1e-9)) ** 2
    return _normalize(x * env) * 0.35


def generate_hardcore_track(
    bpm: float = 180.0,
    bars: int = 16,
    style: str = "hardcore",  # hardcore | uptempo | raw | zaag
    sr: int = 44100,
    seed: int = 42,
) -> np.ndarray:
    """
    Build a short hardcore-style track:
    kick pattern + offbeat hats + simple bass + fills.
    Uses your reference kicks when available.
    """
    rng = np.random.default_rng(seed)
    bank = load_kick_bank(sr)

    def pick(*keys):
        for k in keys:
            if k in bank:
                return bank[k]
        return next(iter(bank.values()))

    if style == "zaag":
        kick = pick("zaag", "zaag_single", "hc")
        secondary = pick("fired", "zaag", "hc")
    elif style == "uptempo":
        kick = pick("fired", "newera", "hc")
        secondary = pick("newera", "fired", "hc")
        bpm = max(bpm, 190)
    elif style == "raw":
        kick = pick("raw", "hc")
        secondary = pick("hc", "raw")
    else:
        kick = pick("hc", "raw")
        secondary = pick("raw", "hc")

    beat = 60.0 / bpm
    steps_per_bar = 16  # 16th notes
    step = beat / 4.0
    total_steps = bars * steps_per_bar
    total_samples = int(total_steps * step * sr) + len(kick)
    track = np.zeros(total_samples)

    hat = _hat(sr, decay=0.025 if style != "uptempo" else 0.018, bright=0.8)
    open_hat = _hat(sr, decay=0.08, bright=0.55)

    # Bass root pattern (minor feel)
    roots = [55.0, 55.0, 58.3, 51.9]  # A1-ish variants in Hz

    for step_i in range(total_steps):
        pos = int(step_i * step * sr)
        bar = step_i // steps_per_bar
        s = step_i % steps_per_bar

        # Kick on 1, and style-dependent
        if style == "uptempo":
            # 4-on-floor + extra
            if s % 4 == 0:
                k = kick if s == 0 else secondary
                place_kick(track, k, pos, level=1.0 if s == 0 else 0.85)
            if s == 6 and rng.random() > 0.4:
                place_kick(track, secondary, pos, level=0.55)
        elif style == "zaag":
            if s in (0, 8):
                place_kick(track, kick, pos, level=1.0)
            if s in (4, 12) and bar % 2 == 1:
                place_kick(track, secondary, pos, level=0.7)
        else:  # hardcore / raw — driving 4/4 with variations
            if s % 4 == 0:
                place_kick(track, kick if s == 0 else secondary, pos, level=0.95)
            if s == 10 and bar % 4 == 3:
                place_kick(track, kick, pos, level=0.6)

        # Hats
        if s % 2 == 1:
            place_kick(track, hat, pos, level=0.35)
        if s == 14:
            place_kick(track, open_hat, pos, level=0.4)

        # Bass every quarter
        if s % 4 == 0:
            root = roots[(bar // 2) % len(roots)]
            note = _bass_note(sr, root, length_ms=step * 1000 * 3.2, drive=2.4)
            place_kick(track, note, pos, level=0.45)

    # Intro riser into drop (bar 4→5)
    if bars >= 8:
        riser_start = int(4 * steps_per_bar * step * sr)
        riser = _noise_riser(sr, length_ms=beat * 4 * 1000)
        place_kick(track, riser, riser_start, level=0.5)

    # Soft clip / limit
    track = np.tanh(track * 1.25)
    track = _normalize(track, 0.98)
    # fade edges
    fade = int(0.01 * sr)
    track[:fade] *= np.linspace(0, 1, fade)
    track[-fade:] *= np.linspace(1, 0, fade)
    return track.astype(np.float32)


def generate_and_save(
    out_path: str,
    bpm: float = 180.0,
    bars: int = 16,
    style: str = "hardcore",
    mp3: bool = False,
) -> str:
    audio = generate_hardcore_track(bpm=bpm, bars=bars, style=style)
    if mp3 or str(out_path).lower().endswith(".mp3"):
        if not str(out_path).lower().endswith(".mp3"):
            out_path = str(out_path) + ".mp3"
        save_mp3(out_path, audio, 44100)
    else:
        if not str(out_path).lower().endswith(".wav"):
            out_path = str(out_path) + ".wav"
        save_wav(out_path, audio, 44100)
    return out_path