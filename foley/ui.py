"""Compact single-screen purple studio dashboard with live frequency-reactive audio player."""

from __future__ import annotations

import html
import json
import os
import time
from urllib.parse import quote

import gradio as gr
import numpy as np
import soundfile as sf

from foley.config import (
    DURATION_PRESETS,
    MAX_DURATION_SECONDS,
    MAX_PROMPT_CHARS,
    MIN_DURATION_SECONDS,
    SUPPORTED_FORMATS,
    GenerationRequest,
)
from foley.model_loader import get_audioldm_manager
from foley.pipeline import FoleyPipeline

_PIPELINE: FoleyPipeline | None = None
OUTPUT_DIR = os.path.abspath("demo/generated_outputs")


def get_pipeline() -> FoleyPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = FoleyPipeline(output_dir=OUTPUT_DIR)
    return _PIPELINE


EXAMPLE_PROMPTS: dict[str, str] = {
    "Custom prompt (type below)": "",
    "Dog barking outdoors": "A dog barking repeatedly and loudly outdoors",
    "Human laughing naturally": "A person laughing out loud naturally, clear human laughter",
    "Ghost / spooky laughing": "A creepy eerie person laughing loudly with echo",
    "Rainy street walk (multi-layer scene)": (
        "A person walking on a wet road during heavy rain, with distant thunder and occasional water splashes."
    ),
    "Glass window shattering": "A glass window shattering and breaking into pieces",
    "Footsteps on gravel": "Steady footsteps walking on gravel",
    "Footsteps on wooden floor": "Footsteps walking on a wooden floor",
    "Footsteps on snow or dry leaves": "Footsteps crunching heavily on dry autumn leaves",
    "Heavy rain on tin roof": "Heavy rain falling on a tin roof",
    "Rain tapping on glass window": "Steady rain tapping on a glass window",
    "Deep rolling thunder": "Deep rolling thunder rumbling during a storm",
    "Wooden door creaking & slamming": "An old wooden door creaking open slowly and slamming shut",
    "Door knocking three times": "Someone knocking firmly on a wooden door",
    "Campfire crackling": "A campfire crackling and popping in the forest",
    "Ocean waves crashing": "Ocean waves crashing steadily onto a rocky shore",
    "Strong wind through trees": "Strong wind blowing and howling through trees",
    "Water splashes in puddle": "Water splashing loudly in a puddle",
    "Crowd applause and cheering": "An audience clapping and cheering enthusiastically",
    "Clock ticking steadily": "An old mechanical clock ticking steadily in a quiet room",
    "Mechanical keyboard typing": "Fast typing on a mechanical computer keyboard",
    "Forest birds chirping": "Multiple birds chirping and singing in a forest",
    "Distant siren passing": "A police siren wailing and passing in the distance",
}


def _resolve_duration_seconds(preset_label: str, custom_val: float | None, custom_unit: str) -> float:
    preset_s = DURATION_PRESETS.get(preset_label)
    if preset_s is not None:
        return float(preset_s)
    if custom_val is None:
        raise ValueError("Please enter a custom duration.")
    val = float(custom_val)
    return val * 60.0 if custom_unit == "Minutes" else val


def _format_mmss(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60:02d}:{total % 60:02d}"


def _compute_frequency_profile(audio_path: str, n_bars: int = 16) -> tuple[list[int], dict[str, int], str]:
    """Computes static 16-band frequency silhouette + Low/Mid/High energy percentages."""
    try:
        data, sr = sf.read(audio_path, dtype="float32")
        if data.ndim == 2:
            data = data.mean(axis=1)
        mono = data.reshape(-1)
        if mono.size < 256:
            raise ValueError("short")

        # Analyze representative window (up to 10s)
        max_n = min(mono.size, sr * 10)
        seg = mono[:max_n]
        window = np.hanning(seg.size)
        mag = np.abs(np.fft.rfft(seg * window))
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)

        # Low (< 400 Hz), Mid (400 - 2500 Hz), High (> 2500 Hz)
        low_e = float(np.sum(mag[freqs < 400.0] ** 2))
        mid_e = float(np.sum(mag[(freqs >= 400.0) & (freqs < 2500.0)] ** 2))
        high_e = float(np.sum(mag[freqs >= 2500.0] ** 2))
        total_e = max(low_e + mid_e + high_e, 1e-12)

        low_pct = int(round(100 * low_e / total_e))
        mid_pct = int(round(100 * mid_e / total_e))
        high_pct = max(0, 100 - low_pct - mid_pct)

        if high_pct >= 42:
            character = "High-Frequency Crisp"
        elif low_pct >= 48:
            character = "Low-Frequency Deep"
        elif mid_pct >= 48:
            character = "Mid-Range Focused"
        else:
            character = "Balanced Spectrum"

        # Log-spaced bands from 50 Hz up to Nyquist for initial bar heights (12..100%)
        f_edges = np.geomspace(50.0, max(200.0, sr / 2.0), n_bars + 1)
        bands = []
        for i in range(n_bars):
            mask = (freqs >= f_edges[i]) & (freqs < f_edges[i + 1])
            val = float(np.mean(mag[mask])) if np.any(mask) else 0.0
            bands.append(val)
        mx = max(bands) if max(bands) > 1e-9 else 1.0
        heights = [int(np.clip(14 + 84 * ((b / mx) ** 0.55), 14, 98)) for b in bands]
        return heights, {"low": low_pct, "mid": mid_pct, "high": high_pct}, character
    except Exception:
        default_bars = [24, 38, 56, 72, 84, 62, 48, 34, 68, 78, 54, 42, 60, 46, 30, 22]
        return default_bars, {"low": 34, "mid": 42, "high": 24}, "Balanced Spectrum"


def _render_player_html(
    audio_path: str | None = None,
    duration_s: float = 0.0,
    title: str = "Ready to generate",
) -> str:
    if not audio_path or not os.path.exists(audio_path):
        bars = [18, 28, 42, 56, 70, 50, 36, 24, 32, 48, 64, 52, 38, 28, 20, 16]
        left_bars = "".join(f'<span class="fbar" style="height:{h}%;"></span>' for h in reversed(bars))
        right_bars = "".join(f'<span class="fbar" style="height:{h}%;"></span>' for h in bars)
        return f"""
        <div class="fp-shell fp-empty" id="foley-player-root" data-audio-url="">
          <div class="fp-top-row">
            <span class="fp-title">{html.escape(title)}</span>
            <span class="fp-freq-pill">Low / Mid / High Spectrum Ready</span>
          </div>
          <div class="fp-stage">
            <div class="fp-bars fp-bars-left">{left_bars}</div>
            <button type="button" class="fp-play-btn" disabled aria-label="Play">
              <svg viewBox="0 0 24 24" width="24" height="24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
            </button>
            <div class="fp-bars fp-bars-right">{right_bars}</div>
          </div>
          <div class="fp-controls">
            <div class="fp-timeline-wrap">
              <input type="range" class="fp-seek" min="0" max="100" value="0" disabled />
              <div class="fp-times"><span>00:00</span><span>00:00</span></div>
            </div>
            <div class="fp-vol-wrap">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02z"/></svg>
              <input type="range" class="fp-vol" min="0" max="1" step="0.02" value="0.9" disabled />
            </div>
          </div>
        </div>
        """

    abs_norm = os.path.abspath(audio_path).replace("\\", "/")
    file_url = "/gradio_api/file=" + quote(abs_norm)
    bars, pcts, character = _compute_frequency_profile(audio_path, n_bars=16)
    # Mirror low->high outward on both sides of the central play button
    left_bars = "".join(
        f'<span class="fbar" data-band="{idx}" data-base="{h}" style="height:{h}%;"></span>'
        for idx, h in reversed(list(enumerate(bars)))
    )
    right_bars = "".join(
        f'<span class="fbar" data-band="{idx}" data-base="{h}" style="height:{h}%;"></span>'
        for idx, h in enumerate(bars)
    )
    dur_label = _format_mmss(duration_s)
    bars_json = html.escape(json.dumps(bars))
    uid = f"fp-{int(time.time() * 1000)}"

    return f"""
    <div class="fp-shell" id="foley-player-root" data-uid="{uid}" data-audio-url="{html.escape(file_url)}" data-bars="{bars_json}">
      <div class="fp-top-row">
        <span class="fp-title">{html.escape(title)}</span>
        <span class="fp-freq-pill">{html.escape(character)} · Low {pcts['low']}% · Mid {pcts['mid']}% · High {pcts['high']}%</span>
      </div>
      <div class="fp-stage">
        <div class="fp-bars fp-bars-left">{left_bars}</div>
        <button type="button" class="fp-play-btn" aria-label="Play or Pause">
          <svg class="icon-play" viewBox="0 0 24 24" width="24" height="24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
          <svg class="icon-pause" viewBox="0 0 24 24" width="24" height="24" fill="currentColor" style="display:none;"><path d="M6 5h4v14H6zm8 0h4v14h-4z"/></svg>
        </button>
        <div class="fp-bars fp-bars-right">{right_bars}</div>
      </div>
      <div class="fp-controls">
        <div class="fp-timeline-wrap">
          <input type="range" class="fp-seek" min="0" max="100" step="0.1" value="0" />
          <div class="fp-times"><span class="fp-curr">00:00</span><span class="fp-dur">{dur_label}</span></div>
        </div>
        <div class="fp-vol-wrap">
          <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02z"/></svg>
          <input type="range" class="fp-vol" min="0" max="1" step="0.02" value="0.9" />
        </div>
      </div>
    </div>
    """


PLAYER_JS_ON_LOAD = """
(() => {
  if (element.__foleyBound) return;
  element.__foleyBound = true;

  // Single persistent Audio + Web Audio Analyser across all generations in this tab
  const audio = new Audio();
  audio.preload = "auto";
  audio.volume = 0.9;

  let ctx = null;
  let analyser = null;
  let freqData = null;
  let rafId = null;
  let activeCleanup = null;
  let lastUid = "";

  function fmt(sec) {
    if (!isFinite(sec) || sec < 0) return "00:00";
    const s = Math.floor(sec);
    const m = Math.floor(s / 60);
    const r = s % 60;
    return String(m).padStart(2, "0") + ":" + String(r).padStart(2, "0");
  }

  function ensureAnalyser() {
    if (analyser) {
      if (ctx && ctx.state === "suspended") ctx.resume().catch(() => {});
      return;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    try {
      ctx = new AudioCtx();
      const src = ctx.createMediaElementSource(audio);
      analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      analyser.smoothingTimeConstant = 0.72;
      src.connect(analyser);
      analyser.connect(ctx.destination);
      freqData = new Uint8Array(analyser.frequencyBinCount);
    } catch (e) {
      analyser = null;
    }
  }

  function bindCurrentDOM() {
    if (activeCleanup) {
      activeCleanup();
      activeCleanup = null;
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    audio.pause();

    const root = element.querySelector("#foley-player-root");
    if (!root) return;
    const url = root.getAttribute("data-audio-url") || "";
    const playBtn = root.querySelector(".fp-play-btn");
    const iconPlay = root.querySelector(".icon-play");
    const iconPause = root.querySelector(".icon-pause");
    const seek = root.querySelector(".fp-seek");
    const vol = root.querySelector(".fp-vol");
    const currEl = root.querySelector(".fp-curr");
    const durEl = root.querySelector(".fp-dur");
    const allBars = Array.from(root.querySelectorAll(".fbar"));

    if (!url || !playBtn) {
      audio.removeAttribute("src");
      return;
    }

    audio.src = url;
    audio.load();
    audio.volume = parseFloat(vol?.value || "0.9");

    function resetBars() {
      allBars.forEach((bar) => {
        const base = bar.getAttribute("data-base") || "24";
        bar.style.height = base + "%";
      });
    }

    function setPlayingUI(playing) {
      if (iconPlay && iconPause) {
        iconPlay.style.display = playing ? "none" : "block";
        iconPause.style.display = playing ? "block" : "none";
      }
      root.classList.toggle("is-playing", playing);
    }

    function animate() {
      if (audio.paused || audio.ended) {
        rafId = null;
        return;
      }
      if (analyser && freqData) {
        analyser.getByteFrequencyData(freqData);
        const bins = freqData.length;
        allBars.forEach((bar) => {
          const band = parseInt(bar.getAttribute("data-band") || "0", 10);
          const idx = Math.min(bins - 1, Math.floor((band / 16) * (bins * 0.75)));
          const val = freqData[idx] || 0;
          const h = Math.max(12, Math.min(98, Math.round(12 + (val / 255) * 86)));
          bar.style.height = h + "%";
        });
      }
      rafId = requestAnimationFrame(animate);
    }

    const onPlayClick = async () => {
      ensureAnalyser();
      if (audio.paused) {
        try {
          await audio.play();
          setPlayingUI(true);
          if (!rafId) animate();
        } catch (err) {}
      } else {
        audio.pause();
        setPlayingUI(false);
        resetBars();
      }
    };

    const onLoadedMeta = () => {
      if (isFinite(audio.duration) && audio.duration > 0 && durEl && seek) {
        durEl.textContent = fmt(audio.duration);
        seek.max = audio.duration;
      }
    };

    const onTimeUpdate = () => {
      if (isFinite(audio.duration) && audio.duration > 0 && seek) {
        seek.max = audio.duration;
        seek.value = audio.currentTime;
      }
      if (currEl) currEl.textContent = fmt(audio.currentTime);
    };

    const onEnded = () => {
      setPlayingUI(false);
      resetBars();
      if (seek) seek.value = 0;
      if (currEl) currEl.textContent = "00:00";
    };

    const onSeek = () => {
      if (seek) audio.currentTime = parseFloat(seek.value || "0");
    };

    const onVol = () => {
      if (vol) audio.volume = parseFloat(vol.value || "0.9");
    };

    setPlayingUI(false);
    resetBars();
    if (seek) seek.value = 0;
    if (currEl) currEl.textContent = "00:00";

    playBtn.addEventListener("click", onPlayClick);
    audio.addEventListener("loadedmetadata", onLoadedMeta);
    audio.addEventListener("timeupdate", onTimeUpdate);
    audio.addEventListener("ended", onEnded);
    if (seek) seek.addEventListener("input", onSeek);
    if (vol) vol.addEventListener("input", onVol);

    activeCleanup = () => {
      playBtn.removeEventListener("click", onPlayClick);
      audio.removeEventListener("loadedmetadata", onLoadedMeta);
      audio.removeEventListener("timeupdate", onTimeUpdate);
      audio.removeEventListener("ended", onEnded);
      if (seek) seek.removeEventListener("input", onSeek);
      if (vol) vol.removeEventListener("input", onVol);
    };
  }

  function syncIfChanged() {
    const root = element.querySelector("#foley-player-root");
    const uid = root ? (root.getAttribute("data-uid") || "") : "";
    if (uid !== lastUid) {
      lastUid = uid;
      bindCurrentDOM();
    }
  }

  if (typeof watch === "function") {
    watch("value", () => queueMicrotask(syncIfChanged));
  }

  const observer = new MutationObserver(() => syncIfChanged());
  observer.observe(element, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["data-uid", "data-audio-url"],
  });
  syncIfChanged();
})();
"""


def _on_preset_change(choice: str):
    text = EXAMPLE_PROMPTS.get(choice, "")
    return text if text else gr.update()


def _on_duration_change(preset_label: str, custom_val: float | None, custom_unit: str):
    is_custom = DURATION_PRESETS.get(preset_label) is None
    try:
        dur_s = _resolve_duration_seconds(preset_label, custom_val, custom_unit)
    except ValueError:
        dur_s = 15.0

    hw = get_audioldm_manager().hardware
    warn_html = ""
    if hw.device == "cpu" and dur_s >= 60.0:
        warn_html = (
            f'<div class="hw-note">CPU mode ({hw.cpu_count} cores): {dur_s:.0f}s '
            "uses multi-segment stitching (~1.5–3 min).</div>"
        )
    return (
        gr.update(visible=True if is_custom else "hidden"),
        gr.update(visible=True if is_custom else "hidden"),
        gr.update(value=warn_html, visible=True if warn_html else "hidden"),
    )


def handle_generate(
    prompt: str,
    duration_preset: str,
    custom_val: float | None,
    custom_unit: str,
    output_format: str,
    progress=gr.Progress(),
):
    try:
        target_duration = _resolve_duration_seconds(duration_preset, custom_val, custom_unit)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc

    if target_duration < MIN_DURATION_SECONDS or target_duration > MAX_DURATION_SECONDS:
        raise gr.Error(
            f"Duration must be between {int(MIN_DURATION_SECONDS)}s and {int(MAX_DURATION_SECONDS)}s (10 minutes)."
        )

    req = GenerationRequest(
        prompt=prompt,
        duration_s=float(target_duration),
        output_format=output_format,
        channels=2,  # Stereo default; channels selector removed from UI
    )

    pipeline = get_pipeline()
    if pipeline.is_busy():
        raise gr.Error("Another generation is already in progress. Please wait for it to finish.")

    t0 = time.time()
    print(f"[Foley] Request received: duration={target_duration}s format={output_format}", flush=True)

    def _on_progress(frac: float | None, stage: str) -> None:
        elapsed = time.time() - t0
        progress(frac, desc=f"{stage} ({elapsed:.0f}s)")

    try:
        result = pipeline.generate(req, progress_cb=_on_progress)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Audio generation failed: {exc}") from exc

    player_markup = _render_player_html(
        audio_path=result.audio_path,
        duration_s=result.duration_s,
        title=result.title,
    )
    dl_update = gr.update(
        value=result.audio_path,
        label=f"Download {result.output_format}",
        visible=True,
    )
    status_msg = f"Ready · Generated {result.duration_s:.1f}s {result.output_format} in {result.elapsed_s:.1f}s"
    return status_msg, player_markup, dl_update, result.description


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Sora"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#120D24",
    body_background_fill_dark="#120D24",
    body_text_color="#EDE9F7",
    body_text_color_dark="#EDE9F7",
    block_background_fill="#1A1336",
    block_background_fill_dark="#1A1336",
    block_border_color="#31275A",
    block_border_color_dark="#31275A",
    block_label_text_color="#9C93C9",
    block_label_text_color_dark="#9C93C9",
    block_title_text_color="#FFFFFF",
    block_title_text_color_dark="#FFFFFF",
    input_background_fill="#211844",
    input_background_fill_dark="#211844",
    input_border_color="#382C66",
    input_border_color_dark="#382C66",
    button_primary_background_fill="#6C5CE7",
    button_primary_background_fill_hover="#7C6CF7",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#1D153D",
    button_secondary_background_fill_hover="#281E52",
    button_secondary_text_color="#EDE9F7",
    border_color_accent="#00E0C6",
)

CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 0.55rem 1rem 0.65rem 1rem !important;
}
footer { display: none !important; }

#hero { text-align: center; padding: 0.15rem 0.5rem 0.45rem 0.5rem; }
#hero h1 {
    font-size: 1.75rem; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 0.2rem 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #C9BFFF 58%, #00E0C6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
#hero p { color: #9C93C9; font-size: 0.86rem; margin: 0 auto; }

.panel { border-radius: 14px !important; padding: 0.9rem 1rem !important; gap: 0.55rem !important; }
.panel-head { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.15rem; }
.panel-icon {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 28px; border-radius: 7px; flex-shrink: 0;
    background: linear-gradient(135deg, #6C5CE7, #4B3FCC);
    color: white; font-size: 0.82rem; font-weight: 700;
}
.panel-icon.teal { background: linear-gradient(135deg, #00E0C6, #00A98F); }
.panel-title { font-weight: 600; font-size: 0.95rem; color: #FFFFFF; line-height: 1.15; }
.panel-sub { color: #8B81B8; font-size: 0.77rem; line-height: 1.2; }

#generate-btn { font-weight: 600 !important; letter-spacing: 0.01em; margin-top: 0.1rem; }
.hw-note {
    font-size: 0.75rem; color: #A5F3FC; background: #1B224B; border: 1px solid #3A3068;
    border-radius: 7px; padding: 0.35rem 0.6rem;
}

/* Custom Frequency Player */
.fp-shell {
    background: radial-gradient(circle at 50% 42%, rgba(88, 66, 210, 0.22), rgba(18, 13, 36, 0.95) 72%);
    border: 1px solid #382C66;
    border-radius: 12px;
    padding: 0.75rem 0.95rem 0.7rem 0.95rem;
}
.fp-top-row {
    display: flex; align-items: center; justify-content: space-between; gap: 0.5rem;
    margin-bottom: 0.35rem; flex-wrap: wrap;
}
.fp-title { font-size: 0.82rem; font-weight: 600; color: #F1EDFF; }
.fp-freq-pill {
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; color: #93C5FD;
    background: rgba(30, 41, 82, 0.7); border: 1px solid #354680;
    border-radius: 999px; padding: 0.12rem 0.55rem;
}
.fp-stage {
    display: flex; align-items: center; justify-content: center; gap: 0.75rem;
    height: 108px; margin: 0.15rem 0 0.45rem 0;
}
.fp-bars {
    display: flex; align-items: center; gap: 3.5px; height: 92px; flex: 1;
}
.fp-bars-left { justify-content: flex-end; }
.fp-bars-right { justify-content: flex-start; }
.fbar {
    width: 4px; min-height: 12%; border-radius: 999px;
    background: linear-gradient(180deg, #8B5CF6 0%, #3B82F6 55%, #00E0C6 100%);
    transition: height 65ms linear;
    opacity: 0.88;
}
.fp-empty .fbar { opacity: 0.38; }
.fp-play-btn {
    width: 62px; height: 62px; border-radius: 50%; border: none; cursor: pointer;
    flex-shrink: 0; display: inline-flex; align-items: center; justify-content: center;
    color: #FFFFFF;
    background: linear-gradient(135deg, #8B5CF6 0%, #3B82F6 100%);
    box-shadow: 0 0 22px rgba(99, 102, 241, 0.55);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.fp-play-btn:hover:not(:disabled) { transform: scale(1.06); box-shadow: 0 0 28px rgba(124, 92, 255, 0.75); }
.fp-play-btn:disabled { opacity: 0.45; cursor: not-allowed; box-shadow: none; }

.fp-controls {
    display: flex; align-items: center; gap: 0.9rem;
}
.fp-timeline-wrap { flex: 1; display: flex; flex-direction: column; gap: 0.2rem; }
.fp-times {
    display: flex; justify-content: space-between;
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #9C93C9;
}
.fp-vol-wrap {
    display: flex; align-items: center; gap: 0.4rem; color: #C4B5FD; width: 105px;
}
.fp-seek, .fp-vol {
    -webkit-appearance: none; appearance: none; width: 100%; height: 4px;
    border-radius: 999px; background: #2D2357; outline: none; cursor: pointer;
}
.fp-seek::-webkit-slider-thumb, .fp-vol::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none; width: 12px; height: 12px;
    border-radius: 50%; background: #A78BFA; border: 2px solid #FFFFFF; cursor: pointer;
}

#dl-btn button {
    border: 1px solid #3B82F6 !important;
    background: rgba(30, 41, 82, 0.45) !important;
    font-weight: 600 !important;
}

#gen-status {
    min-height: 26px !important;
    padding: 0.15rem 0.55rem !important;
    border-radius: 8px !important;
    background: #1B1438 !important;
    border: 1px solid #31275A !important;
}
#gen-status p {
    margin: 0 !important;
    font-size: 0.78rem !important;
    color: #A5F3FC !important;
    line-height: 1.35 !important;
}

ul.options { background: #1F1740 !important; border: 1px solid #3A3068 !important; }
ul.options li.item { color: #EDE9F7 !important; }
ul.options li.item:hover { background: #2E2359 !important; }
ul.options li.item.selected { background: #6C5CE7 !important; color: #FFFFFF !important; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Audio-Language Foley Transformer") as demo:
        with gr.Column(elem_id="hero"):
            gr.HTML("<h1>Audio-Language Foley Transformer</h1>")
            gr.HTML(
                "<p>Describe any sound or scene, pick duration (3s to 10 min) &amp; format, "
                "and inspect the live low/mid/high frequency spectrum.</p>"
            )

        with gr.Row():
            with gr.Column(scale=5, elem_classes="panel"):
                gr.HTML(
                    '<div class="panel-head">'
                    '<div class="panel-icon">01</div>'
                    '<div><div class="panel-title">Scene &amp; Controls</div>'
                    '<div class="panel-sub">Describe the sound or pick a recommendation</div></div>'
                    "</div>"
                )
                preset = gr.Dropdown(
                    choices=list(EXAMPLE_PROMPTS.keys()),
                    value="Custom prompt (type below)",
                    label="Example Prompts & Recommendations",
                )
                prompt_input = gr.Textbox(
                    label="Text Prompt",
                    placeholder="e.g. A person laughing naturally, or heavy rain with distant thunder",
                    lines=2,
                    max_length=MAX_PROMPT_CHARS,
                    autofocus=True,
                )
                with gr.Row():
                    duration_preset = gr.Dropdown(
                        choices=list(DURATION_PRESETS.keys()),
                        value="15 seconds",
                        label="Duration",
                        scale=2,
                    )
                    custom_duration = gr.Number(
                        value=20,
                        minimum=1,
                        maximum=600,
                        precision=0,
                        label="Value",
                        visible="hidden",
                        scale=1,
                    )
                    custom_unit = gr.Dropdown(
                        choices=["Seconds", "Minutes"],
                        value="Seconds",
                        label="Unit",
                        visible="hidden",
                        scale=1,
                    )
                hw_warning = gr.HTML("", visible="hidden")

                output_format = gr.Radio(
                    choices=list(SUPPORTED_FORMATS),
                    value="WAV",
                    label="Output Format",
                )
                generate_btn = gr.Button("Generate Audio", elem_id="generate-btn", variant="primary")

            with gr.Column(scale=6, elem_classes="panel"):
                gr.HTML(
                    '<div class="panel-head">'
                    '<div class="panel-icon teal">02</div>'
                    '<div><div class="panel-title">Generated Audio</div>'
                    '<div class="panel-sub">Frequency-reactive spectrum player, download &amp; description</div></div>'
                    "</div>"
                )
                status_bar = gr.Markdown(
                    value="Ready to generate audio.",
                    elem_id="gen-status",
                )
                player_html = gr.HTML(
                    value=_render_player_html(None),
                    js_on_load=PLAYER_JS_ON_LOAD,
                    min_height=190,
                )
                download_btn = gr.DownloadButton(
                    label="Download WAV",
                    visible="hidden",
                    elem_id="dl-btn",
                    variant="secondary",
                )
                desc_out = gr.Textbox(
                    label="Audio Description",
                    placeholder="A 2–3 line description of the generated audio will appear here automatically.",
                    lines=2,
                    interactive=False,
                )

        preset.change(fn=_on_preset_change, inputs=preset, outputs=prompt_input)
        duration_preset.change(
            fn=_on_duration_change,
            inputs=[duration_preset, custom_duration, custom_unit],
            outputs=[custom_duration, custom_unit, hw_warning],
        )
        custom_duration.change(
            fn=_on_duration_change,
            inputs=[duration_preset, custom_duration, custom_unit],
            outputs=[custom_duration, custom_unit, hw_warning],
        )
        custom_unit.change(
            fn=_on_duration_change,
            inputs=[duration_preset, custom_duration, custom_unit],
            outputs=[custom_duration, custom_unit, hw_warning],
        )

        gen_inputs = [
            prompt_input,
            duration_preset,
            custom_duration,
            custom_unit,
            output_format,
        ]
        gen_outputs = [status_bar, player_html, download_btn, desc_out]

        generate_btn.click(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
            show_progress_on=[status_bar],
            concurrency_limit=1,
        )
        prompt_input.submit(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
            show_progress_on=[status_bar],
            concurrency_limit=1,
        )

    return demo
