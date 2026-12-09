"""Lightweight signal integrity checks for generated audio (zero extra model RAM)."""

from __future__ import annotations

import numpy as np

from foley.config import IntegrityReport


def check_audio_integrity(
    audio: np.ndarray,
    sample_rate: int,
    target_duration_s: float,
) -> IntegrityReport:
    """Validates finite waveform, exact duration, loudness, clipping, and silence."""
    arr = np.asarray(audio)
    channels = arr.shape[1] if arr.ndim == 2 else 1

    if np.issubdtype(arr.dtype, np.integer):
        mono = arr.astype(np.float32) / 32767.0
    else:
        mono = arr.astype(np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1)
    mono = mono.reshape(-1)

    warnings: list[str] = []
    if mono.size == 0 or not np.all(np.isfinite(mono)):
        return IntegrityReport(
            duration_s=0.0,
            target_duration_s=target_duration_s,
            duration_error_s=target_duration_s,
            sample_rate=sample_rate,
            channels=channels,
            rms_dbfs=-120.0,
            peak_dbfs=-120.0,
            clipped_ratio=0.0,
            silent_window_ratio=1.0,
            warnings=["Generated waveform is empty or contains invalid values."],
            passed=False,
        )

    duration_s = float(mono.size / sample_rate)
    duration_error_s = abs(duration_s - target_duration_s)
    if duration_error_s > 0.25:
        warnings.append(f"Duration mismatch: got {duration_s:.2f}s vs target {target_duration_s:.2f}s.")

    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-9)))
    peak_dbfs = float(20.0 * np.log10(max(peak, 1e-9)))
    clipped_ratio = float(np.mean(np.abs(mono) >= 0.99))

    win_len = max(1, sample_rate)
    n_wins = max(1, mono.size // win_len)
    win_rms = [
        float(np.sqrt(np.mean(mono[i * win_len : (i + 1) * win_len] ** 2)))
        for i in range(n_wins)
    ]
    silent_window_ratio = float(np.mean([r < 1e-4 for r in win_rms]))

    if rms_dbfs < -55.0:
        warnings.append(f"Audio is near-silent ({rms_dbfs:.1f} dBFS).")
    if clipped_ratio > 0.01:
        warnings.append(f"Clipping detected ({clipped_ratio * 100:.2f}% samples >= 0.99).")

    passed = duration_error_s <= 0.25 and rms_dbfs >= -55.0 and clipped_ratio <= 0.01
    return IntegrityReport(
        duration_s=duration_s,
        target_duration_s=target_duration_s,
        duration_error_s=duration_error_s,
        sample_rate=sample_rate,
        channels=channels,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clipped_ratio=clipped_ratio,
        silent_window_ratio=silent_window_ratio,
        warnings=warnings,
        passed=passed,
    )
