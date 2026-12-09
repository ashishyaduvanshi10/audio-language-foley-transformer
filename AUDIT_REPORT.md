# Project Audit, Optimization & Verification Report

## 1. Initial Project Audit
Inspected all source files, checkpoints, dataset archives, dependencies, and host hardware (`12` CPU cores, `16.8 GB` RAM / `~2.5 GB` available, `CUDA: False`).

### Findings Before Final Upgrade
1. **Non-Functional / Limited Secondary Engines**:
   - **Custom `FoleyTransformer` (`checkpoints/model_v0.1.pt`)**: `train_scripts/train.py` trained only on EnCodec codebook 0 (`tokens[0, 0, :150]`, ~2.0s) out of 8 RVQ codebooks without a dedicated `<BOS>` token, while inference decoded `[1, 1, 290]` (~3.87s), hitting untrained `pos_embed` positions `150..289` and producing metallic/glitch audio. Dataset (`data/metadata_tokens.csv`) had 172 noisy multi-event clips.
   - **Uncached `AudioLDM 2` (`cvssp/audioldm2`)**: Required ~3.5 GB download and ~5+ GB free RAM, impractical on an ~8 GB RAM CPU machine.
   - Both were removed from the UI model selector and active `foley/` generation pipeline (while preserving the historical research files in `models/`, `train_scripts/`, `data/`, and `eval/`).
2. **`AudioLDM` (`cvssp/audioldm-s-full-v2`) Root-Cause Fixes & Bottlenecks**:
   - **Tokenizer Bug**: In `transformers 5.15.1`, `AudioLDMPipeline` loaded `RobertaTokenizerFast`, corrupting BPE merges (`"A dog barking"` -> 11 broken tokens; `cos("dog barking", "glass shattering") = 0.6998`). Switching to slow `RobertaTokenizer` restored accurate prompt understanding (`0.0728`).
   - **Slow Scheduler & Unnecessary Secondary Model RAM**: Original baseline used `DDIMScheduler` (25–30 steps) and later loaded a second `1.23 GB` `ClapModel` on every run (`~3.2+ GB` total RAM pressure).
   - **Redundant Segment Splits**: Splitting `15s` into `2 x 8.1s` (`83.11s`) was slower than `1 x 15s` native generation (`79.30s`) due to repeated VAE/HiFi-GAN decode overhead.

---

## 2. Implemented Optimizations
1. **Single Cached AudioLDM Engine (`foley/model_loader.py`)**:
   - Loads `cvssp/audioldm-s-full-v2` once from local cache (`0.67s` load time), pre-warms in a background thread at startup, and keeps it resident in memory.
   - Caches `prompt_embeds` and `negative_prompt_embeds` across segments and repeated prompts.
   - Uses `DPMSolverMultistepScheduler`, `torch.inference_mode()`, `torch.set_num_threads(cpu_count)`, and `enable_attention_slicing()`.
2. **Benchmark-Driven CPU Tuning (5.0s @ 18 steps)**:
   - `threads=12, attention_slicing=True, contiguous_format`: **18.93s**, **2.00 GB RSS** (fastest & lowest memory).
   - `threads=12, attention_slicing=False, contiguous_format`: `22.55s`, `2.06 GB RSS`.
   - `threads=6, attention_slicing=False, channels_last`: `25.09s`, `2.79 GB RSS`.
3. **Zero-Overhead Integrity Checks (`foley/evaluator.py`)**:
   - Replaced runtime `1.23 GB` CLAP loading with fast NumPy/SciPy duration, RMS/peak dBFS, clipping, and silence checks, saving `~1.23 GB` RAM.
4. **Duration, Scene & Audio Quality Pipeline (`foley/config.py`, `foley/prompt_processor.py`, `foley/segmenter.py`, `foley/mixer.py`)**:
   - Supports `3s` minimum up to `10 minutes` (`600s`) and custom durations.
   - Uses single-pass native synthesis up to `15s` and `1.2s` equal-power cosine crossfading + non-adjacent segment stitching + stochastic event spacing for `30s–600s`.
   - Preserves natural sound dynamics with DC offset removal, peak normalization (`0.90` max peak), and smooth cosine fade-in (`20 ms`) / fade-out (`50 ms`) without aggressive RMS pumping.
   - Uses context-aware negative prompting (`VOCAL_SAFE_NEGATIVE_PROMPT` vs `DEFAULT_NEGATIVE_PROMPT`) so human laughter, vocal, and crowd prompts are not suppressed by speech/vocal negative terms.
5. **Compact Purple Studio Dashboard & Persistent Spectrum Player (`foley/ui.py`, `demo/app.py`)**:
   - Single-screen, zero-scroll dark-purple dashboard (`#120D24` / `#1A1336` / `#6C5CE7` / `#00E0C6`; verified `807x807` viewport fit at `1440x900`).
   - Hides the cached `AudioLDM` engine and removes the unnecessary `Channels` selector from the UI while exposing `22` example presets, prompt input, duration selector (`3s`–`10m` + `Custom`), `WAV`/`MP3` format choice, `Download` button, and a 2–3 line automatic `Audio Description` below the player.
   - Custom **Frequency-Reactive Spectrum Player** powered by `Web Audio API` (`AudioContext` + `AnalyserNode`) showing 16 live Low/Mid/High frequency bars alongside a central Play/Pause button, timeline scrubber, and volume slider.
   - Maintains a persistent `new Audio()` and `AudioContext` instance updated via Gradio `watch("value", ...)` and attribute `MutationObserver` (`data-uid`, `data-audio-url`) so consecutive generations work cleanly in the same browser tab without page reload.
   - Isolates Gradio generation progress onto `#gen-status` (`show_progress_on=[status_bar]`) so loading indicators never duplicate over `Audio Description`.

---

## 3. Speed & Memory Comparison

| Metric / Duration | Previous Pipeline | Upgraded Studio Pipeline |
|---|---|---|
| **Model Load** | Repeated / lazy block + 1.23 GB CLAP | `0.67s` once (background pre-warmed, cached) |
| **5s Generation** | `29.6s` (15 steps DDIM) / `47.1s` | `21.45s` (18 steps DPMSolver + MP3 export + mastering) |
| **15s Generation** | `104.1s` (20 steps DDIM) / `133s` (25 steps) | `65.2s–66.5s` in live UI / `83.22s` (with full export) |
| **30s / 1m / 5m** | Unsupported / multi-minute per layer | `167.53s` (30s) / `157.85s` (1m) / `152.78s` (5m) |
| **Peak RSS Memory** | `~3.2+ GB` (with CLAP) | `2.05 – 2.21 GB` across all durations (`3s`–`300s`) |

---

## 4. Verification Results
- **Full Real AudioLDM Suite** (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`): **11 / 11 tests passed (`OK`, `599.279s`)** covering prompt validation, multilingual normalization, 4-layer rainy walk scene decomposition, vocal/laugh negative prompt selection, `3s–300s` real AudioLDM generation, `30s–600s` equal-power stitching, WAV/MP3 export, integrity checks, and duplicate-request lock.
- **Post-UI-Fix Unit & Launch Verification** (`tests/test_foley_system.py` targeted unit + Gradio UI launch suite): **11 / 11 tests passed (`OK`, `1.090s`)**.
- **Live Browser Consecutive Generation Test** (`http://127.0.0.1:7860`, headless Microsoft Edge `1440x900` via CDP without reloading):
  - **Generation 1 (`dog barking`, `15s` WAV)**: Completed (`Ready · Generated 15.0s WAV in 65.2s`), player title `"Dog barking"`, Play unlocked (`disabled=false`).
  - **Generation 2 (`rain falling`, `15s` WAV, same tab without reload)**: Completed (`Ready · Generated 15.0s WAV in 66.5s`), loaded new WAV cleanly (`title="Rain falling"`, `disabled=false`).
  - **Viewport Fit**: `scrollHeight=807`, `innerHeight=807` (zero vertical scrolling).

---

## 5. Remaining Limitations
- **CPU Inference Latency**: Without an NVIDIA CUDA GPU (`CUDA: False`), 15s generation takes ~80–85s and 30s–5m takes ~2.5–2.8 min.
- **Audio Bandwidth**: `cvssp/audioldm-s-full-v2` natively generates 16 kHz audio (`8 kHz` Nyquist limit).
- **Long-Duration Segment Diversity**: Durations above 15s generate up to 3 unique `10.8s` diffusion segments on CPU (`6` on GPU) and stitch them with randomized trims, gain variations, and equal-power crossfades so memory stays near ~2.2 GB and CPU runtime stays bounded.
