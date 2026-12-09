"""Hardware-aware AudioLDM model loader, memory manager, and embedding cache."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import psutil
import torch
from diffusers import AudioLDMPipeline, DPMSolverMultistepScheduler
from transformers import RobertaTokenizer

from foley.config import AUDIOLDM_MODEL_ID, select_negative_prompt


@dataclass(frozen=True)
class HardwareProfile:
    device: str
    dtype: torch.dtype
    cpu_count: int
    total_ram_gb: float
    available_ram_gb: float
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None

    def status_label(self) -> str:
        if self.device == "cuda" and self.gpu_name:
            return f"GPU · {self.gpu_name}"
        return f"CPU · {self.cpu_count} cores"


def detect_hardware() -> HardwareProfile:
    vm = psutil.virtual_memory()
    cpu_count = os.cpu_count() or 4
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return HardwareProfile(
            device="cuda",
            dtype=torch.float16,
            cpu_count=cpu_count,
            total_ram_gb=round(vm.total / 1e9, 1),
            available_ram_gb=round(vm.available / 1e9, 1),
            gpu_name=props.name,
            gpu_vram_gb=round(props.total_memory / 1e9, 1),
        )

    torch.set_num_threads(cpu_count)
    return HardwareProfile(
        device="cpu",
        dtype=torch.float32,
        cpu_count=cpu_count,
        total_ram_gb=round(vm.total / 1e9, 1),
        available_ram_gb=round(vm.available / 1e9, 1),
    )


class AudioLDMManager:
    """Singleton loader and prompt-embedding cache for cached local AudioLDM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe: AudioLDMPipeline | None = None
        self._load_time_s: float | None = None
        self._neg_embed_cache: dict[str, torch.Tensor] = {}
        self._prompt_embed_cache: dict[str, torch.Tensor] = {}
        self.hardware = detect_hardware()

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def load_time_s(self) -> float | None:
        return self._load_time_s

    def current_rss_gb(self) -> float:
        return round(psutil.Process(os.getpid()).memory_info().rss / 1e9, 2)

    def get_pipeline(self) -> AudioLDMPipeline:
        """Loads cached local AudioLDM once and reuses it across all requests."""
        with self._lock:
            if self._pipe is not None:
                return self._pipe

            t0 = time.time()
            try:
                pipe = AudioLDMPipeline.from_pretrained(
                    AUDIOLDM_MODEL_ID,
                    dtype=self.hardware.dtype,
                    local_files_only=True,
                )
                # transformers 5.x RobertaTokenizerFast breaks BPE merges on AudioLDM;
                # load the slow RobertaTokenizer so prompts tokenize accurately.
                pipe.tokenizer = RobertaTokenizer.from_pretrained(
                    AUDIOLDM_MODEL_ID,
                    subfolder="tokenizer",
                    local_files_only=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Cached AudioLDM model '{AUDIOLDM_MODEL_ID}' could not be loaded locally. "
                    "Ensure the model is cached in HuggingFace cache (~1.69 GB)."
                ) from exc

            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            # Attention slicing reduces peak RSS to ~2.0 GB and improves CPU L3 cache locality.
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()

            pipe = pipe.to(self.hardware.device)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)

            self._pipe = pipe
            self._load_time_s = round(time.time() - t0, 2)
            return self._pipe

    def encode_prompt_pair(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Caches CLAP embeddings for repeated segments and context-aware negative prompts."""
        pipe = self.get_pipeline()
        neg_prompt = select_negative_prompt(prompt)
        with torch.inference_mode():
            if neg_prompt not in self._neg_embed_cache:
                self._neg_embed_cache[neg_prompt] = pipe._encode_prompt(
                    neg_prompt,
                    self.hardware.device,
                    1,
                    False,
                    None,
                )

            if prompt not in self._prompt_embed_cache:
                if len(self._prompt_embed_cache) > 64:
                    self._prompt_embed_cache.clear()
                self._prompt_embed_cache[prompt] = pipe._encode_prompt(
                    prompt,
                    self.hardware.device,
                    1,
                    False,
                    None,
                )

            return self._prompt_embed_cache[prompt], self._neg_embed_cache[neg_prompt]

    def preload_async(self) -> None:
        """Pre-warms the model in a background thread so the UI starts immediately."""
        def _bg() -> None:
            try:
                self.get_pipeline()
            except Exception:
                pass

        threading.Thread(target=_bg, daemon=True).start()


_MANAGER: AudioLDMManager | None = None


def get_audioldm_manager() -> AudioLDMManager:
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = AudioLDMManager()
    return _MANAGER
