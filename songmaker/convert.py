"""Convert any song (MP3/WAV) into a hardcore-style version."""

from __future__ import annotations
import numpy as np
from scipy.signal import butter, sosfilt, stft, istft
from .audio_io import load_audio, save_wav, save_mp3
from .kicks import load_kick_bank, place_kick, _normalize


def _estimate_bpm(audio: np.ndarray, sr: int) -> float:
    """Rough BPM from onset strength autocorrelation (60–220)."""
    # energy envelope
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    env = []
    for i in range(0, len(audio) - win, hop):
        env.append(np.sqrt(np.mean(audio[i : i + win] ** 2)))
    env = np.array(env, dtype=np.float64)
    env = env - env.mean()
    if len(env) < 32:
        return 150.0
    # autocorr
    corr = np.correlate(env, env, mode="full")
    corr = corr[len(corr) // 2 :]
    # lag range for 60..220 bpm
    min_lag = int((60.0 / 220.0) / (hop / sr))
    max_lag = int((60.0 / 60.0) / (hop / sr))
    max_lag = min(max_lag, len(corr) - 1)
    if max_lag <= min_lag + 2:
        return 150.0
    region = corr[min_lag:max_lag]
    lag = min_lag + int(np.argmax(region))
    period = lag * hop / sr
    bpm = 60.0 / max(period, 1e-6)
    return float(np.clip(bpm, 90.0, 220.0))


def _distort_band(audio: np.ndarray, sr: int, drive: float = 3.0) -> np.ndarray:
    """Multi-band style drive: keep sub, crush mids."""
    def bp(lo, hi):
        sos = butter(2, [lo / (sr * 0.5), hi / (sr * 0.5)], btype="band", output="sos")
        return sosfilt(sos, audio)

    sub = sosfilt(butter(2, 120 / (sr * 0.5), btype="low", output="sos"), audio)
    mid = bp(120, 2800)
    high = sosfilt(butter(2, 2800 / (sr * 0.5), btype="high", output="sos"), audio)
    mid = np.tanh(mid * drive)
    high = np.tanh(high * (drive * 0.7))
    sub = np.tanh(sub * 1.2)
    return sub + mid + high


def _speed_up(audio: np.ndarray, sr: int, factor: float) -> tuple[np.ndarray, int]:
    """Simple speed-up by resampling (raises pitch too — hardcore vibe)."""
    if abs(factor - 1.0) < 0.02:
        return audio, sr
    from math import gcd
    from scipy.signal import resample_poly
    # new length ≈ len/factor → play faster
    up = 100
    down = max(1, int(round(100 * factor)))
    y = resample_poly(audio, up, down)
    return y, sr


def convert_to_hardcore(
    input_path: str,
    output_path: str | None = None,
    target_bpm: float | None = 180.0,
    intensity: float = 0.75,
    style: str = "hardcore",
    inject_kicks: bool = True,
    mp3: bool = False,
    sr: int = 44100,
) -> str:
    """
    Take a song (mp3/wav) and hardcore-ify it:
    - optional speed toward target BPM
    - multi-band distortion
    - inject hardcore/zaag kicks on beats
    - heavy limiting
    """
    audio, file_sr = load_audio(input_path, sr)
    sr = file_sr

    # Trim silence edges lightly
    energy = np.abs(audio)
    thr = energy.max() * 0.02
    nz = np.where(energy > thr)[0]
    if len(nz) > 0:
        audio = audio[nz[0] : nz[-1] + 1]

    # BPM + speed
    bpm_est = _estimate_bpm(audio, sr)
    if target_bpm and target_bpm > 0:
        factor = float(np.clip(target_bpm / max(bpm_est, 1.0), 0.85, 1.6))
        # blend with intensity
        factor = 1.0 + (factor - 1.0) * intensity
        audio, sr = _speed_up(audio, sr, factor)
        bpm_used = bpm_est * factor
    else:
        bpm_used = bpm_est

    # Distortion
    drive = 1.5 + intensity * 3.5
    audio = _distort_band(audio, sr, drive=drive)

    # Inject kicks
    if inject_kicks:
        bank = load_kick_bank(sr)
        def pick(*keys):
            for k in keys:
                if k in bank:
                    return bank[k]
            return next(iter(bank.values()))
        if style == "zaag":
            kick = pick("zaag", "zaag_single", "hc")
        elif style == "uptempo":
            kick = pick("fired", "newera", "hc")
        else:
            kick = pick("hc", "raw")
        beat = 60.0 / max(bpm_used, 1.0)
        pos = 0
        level = 0.35 + intensity * 0.45
        while pos + len(kick) < len(audio):
            place_kick(audio, kick, int(pos), level=level)
            pos += beat * sr

    # Sidechain-ish duck: already mixed by addition; limit
    audio = np.tanh(audio * (1.1 + intensity * 0.5))
    audio = _normalize(audio, 0.98)

    if output_path is None:
        from pathlib import Path
        stem = Path(input_path).stem
        output_path = str(Path(input_path).with_name(f"{stem}_hardcore"))

    if mp3 or str(output_path).lower().endswith(".mp3"):
        if not str(output_path).lower().endswith(".mp3"):
            output_path = str(output_path) + ".mp3"
        save_mp3(output_path, audio, sr)
    else:
        if not str(output_path).lower().endswith(".wav"):
            output_path = str(output_path) + ".wav"
        save_wav(output_path, audio, sr)
    return output_path