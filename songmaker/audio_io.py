"""Load / save WAV and MP3 via scipy + ffmpeg."""

from __future__ import annotations
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile


def load_audio(path: str | Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext == ".wav":
        sr, data = wavfile.read(str(path))
        audio = _to_float_mono(data)
        if sr != target_sr:
            audio = _resample(audio, sr, target_sr)
            sr = target_sr
        return audio, sr
    if ext in (".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"):
        return _load_via_ffmpeg(path, target_sr)
    raise ValueError(f"Unsupported format: {ext}")


def save_wav(path: str | Path, audio: np.ndarray, sr: int = 44100) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(np.asarray(audio, dtype=np.float64), -1.0, 1.0)
    wavfile.write(str(path), sr, (x * 32767.0).astype(np.int16))


def save_mp3(path: str | Path, audio: np.ndarray, sr: int = 44100, bitrate: str = "320k") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        save_wav(tmp_path, audio, sr)
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", tmp_path, "-codec:a", "libmp3lame", "-b:a", bitrate,
            str(path),
        ]
        subprocess.run(cmd, check=True)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _to_float_mono(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    else:
        x = data.astype(np.float64)
        peak = np.max(np.abs(x)) + 1e-12
        if peak > 1.5:
            x = x / peak
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g)


def _load_via_ffmpeg(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-ac", "1", "-ar", str(target_sr),
            tmp_path,
        ]
        subprocess.run(cmd, check=True)
        sr, data = wavfile.read(tmp_path)
        return _to_float_mono(data), int(sr)
    finally:
        Path(tmp_path).unlink(missing_ok=True)