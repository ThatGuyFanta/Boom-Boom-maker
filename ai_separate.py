"""Local AI stem separation with Demucs (htdemucs).

Splits a song into drums, bass, vocals and other. The model runs on this PC.
The first use downloads the model weights once (cached afterwards); the build can
bundle them so the app then needs no internet at all.

NOTE: not yet tested on a real machine; see README."""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from audio_engine import DEFAULT_SR

MODEL_NAME = "htdemucs"
_separator = None


def _get_separator():
    global _separator
    if _separator is None:
        from demucs.api import Separator  # imported lazily so the app starts without torch
        _separator = Separator(model=MODEL_NAME, progress=False)
    return _separator


def separate_stems(path: str, target_sr: int = DEFAULT_SR) -> dict[str, np.ndarray]:
    """Return stems as float32 stereo arrays (samples, 2) keyed by name:
    drums, bass, vocals, other."""
    sep = _get_separator()
    _, stems = sep.separate_audio_file(path)
    out: dict[str, np.ndarray] = {}
    for name, tensor in stems.items():
        arr = tensor.detach().cpu().numpy().T.astype(np.float32)  # (samples, 2)
        src_sr = sep.samplerate
        if src_sr != target_sr:
            g = gcd(src_sr, target_sr)
            arr = resample_poly(arr, target_sr // g, src_sr // g, axis=0).astype(np.float32)
        out[name] = arr
    return out


def without_drums(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Mix every stem except the drums back together."""
    keep = [v for k, v in stems.items() if k != "drums"]
    n = min(len(v) for v in keep)
    return sum(v[:n] for v in keep).astype(np.float32)
