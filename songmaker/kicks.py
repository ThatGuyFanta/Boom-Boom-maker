"""Load reference kicks and simple synthetic layers."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from .audio_io import load_audio, save_wav

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = Path("/home/workdir/attachments")
OUT_DIR = ROOT / "output"


def _find_ref(name: str) -> Path | None:
    for base in (REF_DIR, OUT_DIR, ROOT / "output"):
        p = base / name
        if p.is_file():
            return p
    return None


def load_kick_bank(sr: int = 44100) -> dict[str, np.ndarray]:
    files = {
        "zaag": "zaag-kick-loop_200bpm.wav",
        "zaag_single": "zaag_from_refs.wav",
        "raw": "raw-kick-hardcore_155bpm_A_minor.wav",
        "hc": "hardcore-kick-overused.wav",
        "fired": "fired-up-kick_D.wav",
        "newera": "new-era-kick_160bpm.wav",
    }
    bank = {}
    for key, name in files.items():
        path = _find_ref(name)
        if path is None and key == "zaag_single":
            path = _find_ref("zaag_ref_single.wav")
        if path is None:
            continue
        audio, file_sr = load_audio(path, sr)
        if key == "zaag":
            # extract one hit from loop
            audio = _extract_onset(audio, file_sr, bpm=200)
        bank[key] = _normalize(audio)
    if not bank:
        # fallback synth kick
        bank["hc"] = _synth_kick(sr, kind="hc")
        bank["zaag"] = _synth_kick(sr, kind="zaag")
        bank["fired"] = _synth_kick(sr, kind="up")
    return bank


def _extract_onset(d: np.ndarray, sr: int, bpm: float = 200) -> np.ndarray:
    win = max(1, int(0.01 * sr))
    energy = np.array([np.sum(d[i : i + win] ** 2) for i in range(0, max(1, len(d) - win), win)])
    if len(energy) == 0:
        return d[: int(0.3 * sr)]
    thr = energy.max() * 0.45
    idx = int(np.argmax(energy > thr))
    start = max(0, idx * win - int(0.002 * sr))
    length = int(60.0 / bpm * sr * 0.9)
    return d[start : start + length]


def _normalize(x: np.ndarray, peak: float = 0.99) -> np.ndarray:
    return x / (np.max(np.abs(x)) + 1e-12) * peak


def _synth_kick(sr: int, kind: str = "hc") -> np.ndarray:
    n = int(0.35 * sr)
    t = np.arange(n) / sr
    if kind == "zaag":
        f0, f1, drop = 280.0, 48.0, 0.06
    elif kind == "up":
        f0, f1, drop = 260.0, 50.0, 0.04
    else:
        f0, f1, drop = 160.0, 42.0, 0.07
    freq = f1 + (f0 - f1) * np.exp(-t / drop)
    phase = 2 * np.pi * np.cumsum(freq) / sr
    amp = np.exp(-t / 0.18)
    kick = np.sin(phase) * amp
    # click
    click = np.exp(-t / 0.008) * np.sin(2 * np.pi * 2000 * t)
    y = kick + 0.3 * click
    return _normalize(np.tanh(y * 2.5))


def place_kick(track: np.ndarray, kick: np.ndarray, position: int, level: float = 1.0) -> None:
    end = min(len(track), position + len(kick))
    n = end - position
    if n <= 0 or position < 0:
        return
    track[position:end] += kick[:n] * level