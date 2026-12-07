"""Audio engine: low-latency playback, WAV load/export and resampling."""
from __future__ import annotations

import struct
import threading
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

try:  # sounddevice needs PortAudio; keep the rest of the app importable without it
    import sounddevice as sd
except OSError:  # pragma: no cover - depends on the machine
    sd = None

DEFAULT_SR = 44100
EXPORT_RATES = (44100, 48000)
BIT_DEPTHS = (16, 24, 32)  # 32 = 32-bit IEEE float


def ensure_stereo(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return np.ascontiguousarray(np.column_stack([x, x]))
    if x.shape[1] == 1:
        return np.ascontiguousarray(np.repeat(x, 2, axis=1))
    return np.ascontiguousarray(x[:, :2])


def to_mono(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x


def resample(x, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return np.asarray(x, dtype=np.float32)
    g = gcd(src_sr, dst_sr)
    return resample_poly(x, dst_sr // g, src_sr // g, axis=0).astype(np.float32)


def load_audio(path: str, target_sr: int = DEFAULT_SR) -> np.ndarray:
    """Load a WAV file as float32 stereo at target_sr (used for importing samples into songs)."""
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)
    return ensure_stereo(resample(ensure_stereo(data), sr, target_sr))


def write_wav(path: str, audio, sample_rate: int, bit_depth: int = 24) -> None:
    """Write a WAV file (PCM 16/24-bit or IEEE float 32-bit) with no extra dependencies."""
    audio = np.clip(ensure_stereo(audio), -1.0, 1.0)
    channels = audio.shape[1]
    if bit_depth == 16:
        fmt, bps = 1, 2
        raw = (audio * 32767.0).astype("<i2").tobytes()
    elif bit_depth == 24:
        fmt, bps = 1, 3
        ints = np.ascontiguousarray((audio * 8388607.0).astype("<i4"))
        raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    elif bit_depth == 32:
        fmt, bps = 3, 4
        raw = audio.astype("<f4").tobytes()
    else:
        raise ValueError(f"Unsupported bit depth: {bit_depth}")

    block = channels * bps
    data_size = len(raw)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_size, b"WAVE",
        b"fmt ", 16, fmt, channels, sample_rate, sample_rate * block, block, bps * 8,
        b"data", data_size,
    )
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(raw)


def write_mp3(path: str, audio, sample_rate: int, bitrate: str = "192k") -> None:
    """Write MP3 via temporary WAV + ffmpeg (requires ffmpeg on PATH)."""
    import subprocess
    import tempfile
    import os
    audio = np.clip(ensure_stereo(audio), -1.0, 1.0)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        write_wav(tmp_path, audio, sample_rate, bit_depth=16)
        cmd = [
            "ffmpeg", "-y", "-i", tmp_path,
            "-codec:a", "libmp3lame", "-b:a", bitrate,
            path,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[-500:] if r.stderr else r.stdout}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def write_audio(path: str, audio, sample_rate: int, bit_depth: int = 24) -> None:
    """Dispatch to WAV or MP3 based on extension."""
    lower = path.lower()
    if lower.endswith(".mp3"):
        write_mp3(path, audio, sample_rate)
    else:
        write_wav(path, audio, sample_rate, bit_depth)


class AudioEngine:
    """Streams a finished buffer to the default output device with low latency."""

    def __init__(self):
        self._stream = None
        self._stream_sr = None
        self._buffer = np.zeros((0, 2), dtype=np.float32)
        self._pos = 0
        self._playing = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return sd is not None

    def play(self, audio, sample_rate: int = DEFAULT_SR) -> None:
        if sd is None:
            raise RuntimeError("Audio output unavailable (PortAudio not found).")
        buf = ensure_stereo(audio)
        self._ensure_stream(sample_rate)
        with self._lock:
            self._buffer = buf
            self._pos = 0
            self._playing = len(buf) > 0

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pos = 0

    def is_playing(self) -> bool:
        return self._playing

    def progress(self) -> float:
        """Playback position as a 0..1 fraction (used to animate the playhead)."""
        n = len(self._buffer)
        return min(self._pos / n, 1.0) if n else 0.0

    def _ensure_stream(self, sr: int) -> None:
        if self._stream is not None and self._stream_sr == sr:
            return
        self._close_stream()
        self._stream = sd.OutputStream(
            samplerate=sr,
            channels=2,
            dtype="float32",
            blocksize=256,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        self._stream_sr = sr

    def _callback(self, outdata, frames, _time_info, _status):
        with self._lock:
            if not self._playing:
                outdata.fill(0)
                return
            end = self._pos + frames
            chunk = self._buffer[self._pos:end]
            n = len(chunk)
            outdata[:n] = chunk
            outdata[n:] = 0
            self._pos = end
            if self._pos >= len(self._buffer):
                self._playing = False

    def _close_stream(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
            self._stream_sr = None

    def close(self) -> None:
        self.stop()
        self._close_stream()
