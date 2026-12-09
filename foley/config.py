"""Configuration, AudioLDM specification, and shared data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DURATION_PRESETS: dict[str, float | None] = {
    "3 seconds": 3.0,
    "5 seconds": 5.0,
    "10 seconds": 10.0,
    "15 seconds": 15.0,
    "30 seconds": 30.0,
    "1 minute": 60.0,
    "2 minutes": 120.0,
    "5 minutes": 300.0,
    "10 minutes": 600.0,
    "Custom": None,
}

MIN_DURATION_SECONDS = 3.0
MAX_DURATION_SECONDS = 600.0
MAX_PROMPT_CHARS = 500

SUPPORTED_FORMATS = ("WAV", "MP3")

AUDIOLDM_MODEL_ID = "cvssp/audioldm-s-full-v2"
AUDIOLDM_SAMPLE_RATE = 16000
AUDIOLDM_NATIVE_MAX_S = 15.0
AUDIOLDM_DEFAULT_STEPS = 18
AUDIOLDM_GUIDANCE_SCALE = 3.0

DEFAULT_NEGATIVE_PROMPT = (
    "music, singing, human speech, talking, radio, static, hiss, "
    "harsh distortion, utensils clanking, low quality, muffled"
)

VOCAL_SAFE_NEGATIVE_PROMPT = (
    "music, radio, static, white noise, hiss, harsh distortion, "
    "metallic buzzing, low quality, muffled"
)


def select_negative_prompt(prompt: str) -> str:
    """Avoids suppressing human vocalizations when the user requests laugh/voice/crowd sounds."""
    lower = (prompt or "").lower()
    vocal_terms = (
        "laugh", "laughing", "laughter", "giggle", "chuckle", "scream", "yell",
        "cry", "crying", "cough", "sneeze", "whisper", "voice", "ghost", "monster",
        "crowd", "cheering", "applause", "baby", "child", "sing", "singing",
    )
    if any(term in lower for term in vocal_terms):
        return VOCAL_SAFE_NEGATIVE_PROMPT
    return DEFAULT_NEGATIVE_PROMPT


@dataclass
class AudioLayer:
    """Represents one semantic layer extracted from a natural-language Foley prompt."""

    name: str
    prompt: str
    role: str  # "ambience", "periodic_event", "occasional_event", "single"
    gain_db: float = 0.0
    min_interval_s: float = 0.6
    max_interval_s: float = 1.4
    pan: float = 0.0


@dataclass
class PromptAnalysis:
    """Structured prompt parsing result and generated human description."""

    original_prompt: str
    normalized_prompt: str
    detected_language: str
    translation_applied: bool
    description: str
    warnings: list[str] = field(default_factory=list)
    layers: list[AudioLayer] = field(default_factory=list)


@dataclass
class IntegrityReport:
    """Fast pure-signal integrity metrics for generated audio (zero extra model RAM)."""

    duration_s: float
    target_duration_s: float
    duration_error_s: float
    sample_rate: int
    channels: int
    rms_dbfs: float
    peak_dbfs: float
    clipped_ratio: float
    silent_window_ratio: float
    warnings: list[str] = field(default_factory=list)
    passed: bool = True


@dataclass
class GenerationRequest:
    """Validated user request for Foley audio synthesis."""

    prompt: str
    duration_s: float = 15.0
    output_format: str = "WAV"
    channels: int = 2  # 1 = Mono, 2 = Stereo
    seed: int | None = None


@dataclass
class GenerationResult:
    """Complete output returned by FoleyPipeline.generate()."""

    title: str
    description: str
    audio_path: str
    sample_rate: int
    duration_s: float
    output_format: str
    channels: int
    analysis: PromptAnalysis
    integrity: IntegrityReport
    elapsed_s: float
    metadata: dict[str, Any] = field(default_factory=dict)
