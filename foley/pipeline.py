"""End-to-end AudioLDM Foley generation pipeline and persistent history store."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime

import numpy as np

from foley.config import (
    AUDIOLDM_DEFAULT_STEPS,
    AUDIOLDM_SAMPLE_RATE,
    MAX_DURATION_SECONDS,
    MIN_DURATION_SECONDS,
    SUPPORTED_FORMATS,
    GenerationRequest,
    GenerationResult,
)
from foley.evaluator import check_audio_integrity
from foley.mixer import export_audio, mix_layers
from foley.model_loader import AudioLDMManager, get_audioldm_manager
from foley.prompt_processor import PromptProcessor
from foley.segmenter import ProgressCallback, SegmentedAudioLDMGenerator


def _make_title(prompt: str) -> str:
    clean = " ".join(prompt.strip().split())
    words = clean.split()
    short = " ".join(words[:7]) + ("..." if len(words) > 7 else "")
    return short[:1].upper() + short[1:] if short else "Generated Foley"


class HistoryStore:
    """Persists recent generation records to JSON cleanly."""

    def __init__(self, history_path: str) -> None:
        self.history_path = history_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)

    def load(self) -> list[dict]:
        with self._lock:
            if not os.path.exists(self.history_path):
                return []
            try:
                with open(self.history_path, "r", encoding="utf-8") as f:
                    items = json.load(f)
                return [item for item in items if os.path.exists(item.get("audio_path", ""))]
            except Exception:
                return []

    def add(self, entry: dict) -> list[dict]:
        with self._lock:
            items = []
            if os.path.exists(self.history_path):
                try:
                    with open(self.history_path, "r", encoding="utf-8") as f:
                        items = json.load(f)
                except Exception:
                    items = []
            items = [i for i in items if os.path.exists(i.get("audio_path", ""))]
            items.insert(0, entry)
            items = items[:50]
            with open(self.history_path, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2)
            return items


class FoleyPipeline:
    """Thread-safe AudioLDM orchestration with duplicate-request protection."""

    def __init__(
        self,
        manager: AudioLDMManager | None = None,
        output_dir: str = "demo/generated_outputs",
    ) -> None:
        self.manager = manager or get_audioldm_manager()
        self.prompt_processor = PromptProcessor()
        self.segmenter = SegmentedAudioLDMGenerator(self.manager)
        self.output_dir = output_dir
        self._gen_lock = threading.Lock()
        os.makedirs(self.output_dir, exist_ok=True)
        self.history = HistoryStore(os.path.join(self.output_dir, "history.json"))

    def is_busy(self) -> bool:
        return self._gen_lock.locked()

    def generate(
        self,
        request: GenerationRequest,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        if request.duration_s < MIN_DURATION_SECONDS or request.duration_s > MAX_DURATION_SECONDS:
            raise ValueError(
                f"Duration must be between {int(MIN_DURATION_SECONDS)}s and {int(MAX_DURATION_SECONDS)}s."
            )

        fmt = request.output_format.upper().strip()
        if fmt not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported audio format '{request.output_format}'. Choose WAV or MP3.")

        if request.channels not in (1, 2):
            raise ValueError("Channels must be 1 (Mono) or 2 (Stereo).")

        if not self._gen_lock.acquire(blocking=False):
            raise RuntimeError("A generation is already in progress. Please wait for it to finish.")

        try:
            t0 = time.time()
            if progress_cb:
                progress_cb(None, "Analyzing prompt...")

            analysis = self.prompt_processor.analyze(request.prompt, allow_scene_layering=True)
            base_seed = (
                int(request.seed)
                if (request.seed is not None and request.seed >= 0)
                else int(np.random.default_rng().integers(0, 1_000_000))
            )

            if progress_cb:
                status = "Using cached AudioLDM..." if self.manager.is_loaded else "Loading cached AudioLDM..."
                progress_cb(None, status)
            self.manager.get_pipeline()

            n_layers = len(analysis.layers)
            is_multi = n_layers > 1
            layer_tracks: list[tuple[np.ndarray, float, float]] = []

            for idx, layer in enumerate(analysis.layers):
                b = 0.05 + 0.85 * (idx / max(1, n_layers))
                s = 0.85 / max(1, n_layers)
                track = self.segmenter.generate_layer(
                    layer=layer,
                    target_duration_s=float(request.duration_s),
                    seed=base_seed + idx * 101,
                    steps=AUDIOLDM_DEFAULT_STEPS,
                    progress_cb=progress_cb,
                    base_frac=b,
                    span_frac=s,
                    is_multi_layer_scene=is_multi,
                )
                layer_tracks.append((track, layer.gain_db, layer.pan))

            if progress_cb:
                progress_cb(0.92, "Mixing & mastering audio...")

            mastered_int16 = mix_layers(
                layer_tracks=layer_tracks,
                sample_rate=AUDIOLDM_SAMPLE_RATE,
                target_duration_s=float(request.duration_s),
                channels=request.channels,
            )

            ext = "wav" if fmt == "WAV" else "mp3"
            filename = f"foley_{int(request.duration_s)}s_{uuid.uuid4().hex[:8]}.{ext}"
            out_path = os.path.join(self.output_dir, filename)

            if progress_cb:
                progress_cb(0.96, f"Saving {fmt} file...")
            export_audio(mastered_int16, AUDIOLDM_SAMPLE_RATE, out_path, output_format=fmt)

            integrity = check_audio_integrity(
                mastered_int16, AUDIOLDM_SAMPLE_RATE, float(request.duration_s)
            )
            elapsed_s = round(time.time() - t0, 2)
            title = _make_title(request.prompt)

            self.history.add(
                {
                    "title": title,
                    "filename": filename,
                    "prompt": request.prompt.strip(),
                    "description": analysis.description,
                    "duration_s": round(integrity.duration_s, 1),
                    "format": fmt,
                    "channels": "Stereo" if request.channels == 2 else "Mono",
                    "elapsed_s": elapsed_s,
                    "audio_path": out_path,
                    "created_at": datetime.now().strftime("%H:%M:%S"),
                }
            )

            if progress_cb:
                progress_cb(1.0, f"Done in {elapsed_s:.1f}s")

            return GenerationResult(
                title=title,
                description=analysis.description,
                audio_path=out_path,
                sample_rate=AUDIOLDM_SAMPLE_RATE,
                duration_s=integrity.duration_s,
                output_format=fmt,
                channels=request.channels,
                analysis=analysis,
                integrity=integrity,
                elapsed_s=elapsed_s,
                metadata={
                    "device": self.manager.hardware.device,
                    "rss_gb": self.manager.current_rss_gb(),
                    "load_time_s": self.manager.load_time_s,
                    "layers": [l.prompt for l in analysis.layers],
                },
            )
        finally:
            self._gen_lock.release()
