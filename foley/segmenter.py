"""Segmented AudioLDM synthesis for 3s to 10-minute Foley soundscapes."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from foley.config import (
    AUDIOLDM_DEFAULT_STEPS,
    AUDIOLDM_GUIDANCE_SCALE,
    AUDIOLDM_NATIVE_MAX_S,
    AUDIOLDM_SAMPLE_RATE,
    AudioLayer,
)
from foley.model_loader import AudioLDMManager


ProgressCallback = Callable[[float | None, str], None]


def equal_power_crossfade(seg_a: np.ndarray, seg_b: np.ndarray, overlap_samples: int) -> np.ndarray:
    """Joins two 1D float32 arrays with an equal-power sin/cos crossfade."""
    a = np.asarray(seg_a, dtype=np.float32).reshape(-1)
    b = np.asarray(seg_b, dtype=np.float32).reshape(-1)
    if overlap_samples <= 0 or a.size <= overlap_samples or b.size <= overlap_samples:
        return np.concatenate([a, b])

    t = np.linspace(0.0, np.pi / 2.0, overlap_samples, dtype=np.float32)
    tail = a[-overlap_samples:] * np.cos(t) + b[:overlap_samples] * np.sin(t)
    return np.concatenate([a[:-overlap_samples], tail, b[overlap_samples:]])


def assemble_continuous_segments(
    unique_segments: list[np.ndarray],
    sample_rate: int,
    target_duration_s: float,
    overlap_s: float = 1.2,
    seed: int = 42,
) -> np.ndarray:
    """Stitches segments into a seamless continuous track without abrupt cuts or exact loops."""
    target_samples = max(1, int(round(target_duration_s * sample_rate)))
    if not unique_segments:
        return np.zeros(target_samples, dtype=np.float32)

    rng = np.random.default_rng(seed)
    clean_segs = []
    for seg in unique_segments:
        s = np.asarray(seg, dtype=np.float32).reshape(-1)
        if s.size > 0:
            clean_segs.append(s - float(np.mean(s)))

    if not clean_segs:
        return np.zeros(target_samples, dtype=np.float32)

    min_seg_len = min(s.size for s in clean_segs)
    overlap_samples = min(int(round(overlap_s * sample_rate)), max(0, min_seg_len // 3))

    assembled = clean_segs[0].copy()
    last_idx = 0
    step_num = 1

    while assembled.size < target_samples + overlap_samples:
        if len(clean_segs) > 1:
            choices = [i for i in range(len(clean_segs)) if i != last_idx]
            idx = int(rng.choice(choices))
        else:
            idx = 0

        nxt = clean_segs[idx].copy()
        if step_num >= len(clean_segs):
            nxt = nxt * float(rng.uniform(0.88, 1.08))
            max_trim = min(int(0.12 * nxt.size), max(0, nxt.size - overlap_samples * 2 - 16))
            if max_trim > 32:
                nxt = nxt[int(rng.integers(0, max_trim)) :]

        assembled = equal_power_crossfade(assembled, nxt, overlap_samples)
        last_idx = idx
        step_num += 1

    return assembled[:target_samples]


def extract_isolated_events(
    audio: np.ndarray,
    sample_rate: int,
    min_event_s: float = 0.25,
    max_event_s: float = 4.5,
) -> list[np.ndarray]:
    """Extracts discrete acoustic events from a generated clip using RMS envelope detection."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size < int(0.1 * sample_rate):
        return [wav] if wav.size > 0 else []

    hop = max(1, int(0.02 * sample_rate))
    n_frames = max(1, wav.size // hop)
    trimmed = wav[: n_frames * hop].reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
    peak_rms = float(np.max(frame_rms))
    if peak_rms < 1e-5:
        return [wav]

    active = frame_rms > max(peak_rms * 0.14, 1e-4)
    bridge_frames = max(1, int(0.12 / 0.02))
    filled = active.copy()
    i = 0
    while i < len(filled):
        if not filled[i]:
            j = i
            while j < len(filled) and not filled[j]:
                j += 1
            if i > 0 and j < len(filled) and (j - i) <= bridge_frames:
                filled[i:j] = True
            i = j
        else:
            i += 1

    events: list[np.ndarray] = []
    min_frames = max(1, int(min_event_s / 0.02))
    max_samples = int(max_event_s * sample_rate)
    pad_samples = int(0.04 * sample_rate)

    idx = 0
    while idx < len(filled):
        if filled[idx]:
            end = idx
            while end < len(filled) and filled[end]:
                end += 1
            if (end - idx) >= min_frames:
                s = max(0, idx * hop - pad_samples)
                e = min(wav.size, end * hop + pad_samples)
                snippet = wav[s:e].copy()
                if snippet.size > max_samples:
                    snippet = snippet[:max_samples]
                fade = min(int(0.02 * sample_rate), snippet.size // 4)
                if fade > 1:
                    snippet[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    snippet[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                events.append(snippet)
            idx = end
        else:
            idx += 1

    return events if events else [wav]


def assemble_event_timeline(
    event_snippets: list[np.ndarray],
    sample_rate: int,
    target_duration_s: float,
    min_interval_s: float,
    max_interval_s: float,
    periodic: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Places isolated events along a timeline with organic spacing and subtle gain variation."""
    target_samples = max(1, int(round(target_duration_s * sample_rate)))
    timeline = np.zeros(target_samples, dtype=np.float32)
    if not event_snippets:
        return timeline

    rng = np.random.default_rng(seed)
    cursor_s = float(rng.uniform(0.15, min(1.5, max(0.2, min_interval_s * 0.6))))
    step_count = 0

    while cursor_s < target_duration_s - 0.15:
        clip = event_snippets[int(rng.integers(0, len(event_snippets)))].copy()
        clip = clip * float(rng.uniform(0.75, 1.05))

        start_idx = int(round(cursor_s * sample_rate))
        end_idx = min(target_samples, start_idx + clip.size)
        if end_idx > start_idx:
            avail = end_idx - start_idx
            seg = clip[:avail]
            if avail < clip.size:
                fade = min(int(0.04 * sample_rate), avail // 2)
                if fade > 1:
                    seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            timeline[start_idx:end_idx] += seg

        step_count += 1
        gap = float(rng.uniform(min_interval_s, max_interval_s))
        if periodic and step_count % int(rng.integers(10, 17)) == 0:
            gap += float(rng.uniform(0.8, 2.2))
        cursor_s += gap

    return timeline


class SegmentedAudioLDMGenerator:
    """Fast, memory-conscious segmented AudioLDM generator."""

    def __init__(self, manager: AudioLDMManager) -> None:
        self.manager = manager

    def _synthesize_clip(
        self,
        prompt: str,
        clip_duration_s: float,
        steps: int,
        seed: int,
        progress_cb: ProgressCallback | None,
        base_frac: float,
        span_frac: float,
        stage_label: str,
    ) -> np.ndarray:
        pipe = self.manager.get_pipeline()
        prompt_embeds, neg_embeds = self.manager.encode_prompt_pair(prompt)
        gen = torch.Generator(device=self.manager.hardware.device).manual_seed(int(seed))

        def on_step(step: int, timestep: int, latents: torch.Tensor) -> None:
            if progress_cb is not None:
                frac = base_frac + span_frac * ((step + 1) / max(1, steps))
                progress_cb(frac, f"{stage_label} — step {step + 1}/{steps}")

        with torch.inference_mode():
            out = pipe(
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=neg_embeds,
                num_inference_steps=steps,
                guidance_scale=AUDIOLDM_GUIDANCE_SCALE,
                audio_length_in_s=float(clip_duration_s),
                generator=gen,
                callback=on_step,
                callback_steps=1,
            )
        return np.asarray(out.audios[0], dtype=np.float32).reshape(-1)

    def generate_layer(
        self,
        layer: AudioLayer,
        target_duration_s: float,
        seed: int,
        steps: int = AUDIOLDM_DEFAULT_STEPS,
        progress_cb: ProgressCallback | None = None,
        base_frac: float = 0.0,
        span_frac: float = 1.0,
        is_multi_layer_scene: bool = False,
    ) -> np.ndarray:
        sr = AUDIOLDM_SAMPLE_RATE
        is_cuda = self.manager.hardware.device == "cuda"

        # Event layers in multi-layer scenes or long durations use isolated event hits spaced organically
        if is_multi_layer_scene and layer.role in ("periodic_event", "occasional_event"):
            n_takes = 2 if is_cuda else 1
            raw_takes = [
                self._synthesize_clip(
                    prompt=layer.prompt,
                    clip_duration_s=5.0,
                    steps=steps,
                    seed=seed + i * 17,
                    progress_cb=progress_cb,
                    base_frac=base_frac + span_frac * (i / n_takes),
                    span_frac=span_frac / n_takes,
                    stage_label=f"Synthesizing {layer.name}",
                )
                for i in range(n_takes)
            ]
            snippets: list[np.ndarray] = []
            for take in raw_takes:
                snippets.extend(extract_isolated_events(take, sr))
            return assemble_event_timeline(
                snippets,
                sr,
                target_duration_s=target_duration_s,
                min_interval_s=layer.min_interval_s,
                max_interval_s=layer.max_interval_s,
                periodic=(layer.role == "periodic_event"),
                seed=seed,
            )

        # Up to 15s: benchmark proved 1 direct native pass is faster than 2x8s and seamless
        if target_duration_s <= AUDIOLDM_NATIVE_MAX_S:
            return self._synthesize_clip(
                prompt=layer.prompt,
                clip_duration_s=target_duration_s,
                steps=steps,
                seed=seed,
                progress_cb=progress_cb,
                base_frac=base_frac,
                span_frac=span_frac,
                stage_label="Generating audio",
            )

        # > 15s (30s to 10 min): generate distinct ~10.8s segments and stitch with equal-power crossfades
        seg_len_s = 10.8
        overlap_s = 1.2
        effective_step = seg_len_s - overlap_s
        needed = int(np.ceil(max(1.0, target_duration_s - overlap_s) / effective_step))
        max_unique = 6 if is_cuda else 3
        n_unique = max(2, min(needed, max_unique))

        unique_segs = [
            self._synthesize_clip(
                prompt=layer.prompt,
                clip_duration_s=seg_len_s,
                steps=steps,
                seed=seed + i * 31,
                progress_cb=progress_cb,
                base_frac=base_frac + span_frac * (i / n_unique),
                span_frac=span_frac / n_unique,
                stage_label=f"Generating segment {i + 1}/{n_unique}",
            )
            for i in range(n_unique)
        ]
        return assemble_continuous_segments(
            unique_segs,
            sample_rate=sr,
            target_duration_s=target_duration_s,
            overlap_s=overlap_s,
            seed=seed,
        )
