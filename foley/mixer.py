"""Multi-layer Foley mixing, mastering, post-processing, and audio export."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import soundfile as sf
from scipy import signal


def db_to_linear(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if orig_sr == target_sr or audio.size == 0:
        return audio
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    return signal.resample_poly(audio, up, down, axis=0).astype(np.float32)


def apply_highpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float = 30.0) -> np.ndarray:
    """Gentle 2nd-order Butterworth high-pass filter to remove DC & sub-audible rumble."""
    if audio.shape[0] < 64 or sample_rate <= cutoff_hz * 2.5:
        return audio
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    return signal.sosfiltfilt(sos, audio, axis=0).astype(np.float32)


def apply_fade(audio: np.ndarray, sample_rate: int, fade_in_ms: float = 20.0, fade_out_ms: float = 50.0) -> np.ndarray:
    out = audio.copy()
    n = out.shape[0]
    fade_in = min(int(sample_rate * fade_in_ms / 1000.0), n // 4)
    fade_out = min(int(sample_rate * fade_out_ms / 1000.0), n // 4)

    if fade_in > 1:
        curve = np.sin(np.linspace(0.0, np.pi / 2.0, fade_in, dtype=np.float32)) ** 2
        if out.ndim == 2:
            out[:fade_in] *= curve[:, None]
        else:
            out[:fade_in] *= curve

    if fade_out > 1:
        curve = np.cos(np.linspace(0.0, np.pi / 2.0, fade_out, dtype=np.float32)) ** 2
        if out.ndim == 2:
            out[-fade_out:] *= curve[:, None]
        else:
            out[-fade_out:] *= curve

    return out


def soft_limit_and_normalize(
    audio: np.ndarray,
    sample_rate: int,
    target_rms_dbfs: float = -18.0,
    max_peak: float = 0.92,
) -> np.ndarray:
    """Loudness-aware normalization with transparent soft limiting to prevent clipping."""
    out = np.asarray(audio, dtype=np.float32)
    if out.size == 0:
        return out

    out = out - np.mean(out, axis=0, keepdims=True)
    out = apply_highpass(out, sample_rate)

    rms = float(np.sqrt(np.mean(out ** 2)))
    if rms > 1e-6:
        target_rms = db_to_linear(target_rms_dbfs)
        gain = min(target_rms / rms, 12.0)  # Cap excessive boost on quiet ambient clips
        out = out * gain

    # Soft knee limiter above 0.80 so transients stay punchy without harsh clipping
    threshold = 0.80
    abs_val = np.abs(out)
    over = abs_val > threshold
    if np.any(over):
        sign = np.sign(out[over])
        excess = abs_val[over] - threshold
        headroom = max_peak - threshold
        out[over] = sign * (threshold + headroom * np.tanh(excess / headroom))

    peak = float(np.max(np.abs(out)))
    if peak > max_peak:
        out = out / peak * max_peak

    return apply_fade(out, sample_rate)


def pan_mono_to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Equal-power stereo panning from mono array (-1.0 left .. +1.0 right)."""
    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    pan = float(np.clip(pan, -1.0, 1.0))
    angle = (pan + 1.0) * (np.pi / 4.0)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.stack([left, right], axis=1).astype(np.float32)


def mix_layers(
    layer_tracks: Sequence[tuple[np.ndarray, float, float]],
    sample_rate: int,
    target_duration_s: float,
    channels: int = 2,
) -> np.ndarray:
    """Mixes `(mono_track, gain_db, pan)` layers to exact duration and channels."""
    target_samples = max(1, int(round(target_duration_s * sample_rate)))
    if channels not in (1, 2):
        raise ValueError("channels must be 1 (Mono) or 2 (Stereo).")

    mix = np.zeros((target_samples, channels), dtype=np.float32)

    for track, gain_db, pan in layer_tracks:
        mono = np.asarray(track, dtype=np.float32)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        mono = mono.reshape(-1)

        if mono.shape[0] < target_samples:
            padded = np.zeros(target_samples, dtype=np.float32)
            padded[: mono.shape[0]] = mono
            mono = padded
        elif mono.shape[0] > target_samples:
            mono = mono[:target_samples]

        scaled = mono * db_to_linear(gain_db)
        if channels == 2:
            mix += pan_mono_to_stereo(scaled, pan)
        else:
            mix[:, 0] += scaled

    mastered = soft_limit_and_normalize(mix, sample_rate)
    if channels == 1:
        mastered = mastered[:, 0]

    return (np.clip(mastered, -1.0, 1.0) * 32767.0).astype(np.int16)


def export_audio(
    audio_int16: np.ndarray,
    sample_rate: int,
    output_path: str,
    output_format: str = "WAV",
) -> str:
    fmt = output_format.upper().strip()
    if fmt not in ("WAV", "MP3"):
        raise ValueError(f"Unsupported audio format '{output_format}'. Use WAV or MP3.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if fmt == "WAV":
        sf.write(output_path, audio_int16, sample_rate, subtype="PCM_16", format="WAV")
    else:
        audio_f32 = audio_int16.astype(np.float32) / 32767.0
        sf.write(output_path, audio_f32, sample_rate, format="MP3")
    return output_path
