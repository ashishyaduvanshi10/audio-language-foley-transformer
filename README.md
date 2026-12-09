# Audio-Language Foley Transformer

A streamlined, production-focused **Text-to-Foley Audio Studio** powered by the cached local **AudioLDM** (`cvssp/audioldm-s-full-v2`) diffusion pipeline, scene-aware prompt decomposition, equal-power segmented long-audio synthesis (`3s` to `10 minutes`), natural peak mastering (`WAV` / `MP3`), and a compact purple dark-studio Gradio interface with a live frequency-reactive spectrum player.

---

## Architecture Overview

```text
audio-language-foley-transformer/
├── foley/
│   ├── config.py             # Duration presets (3s–10m), AudioLDM & vocal-safe negative prompt config
│   ├── model_loader.py       # Hardware detection, AudioLDM singleton cache, RobertaTokenizer fix, embedding cache
│   ├── prompt_processor.py   # Validation, multilingual normalization, scene layering & 2–3 line descriptions
│   ├── segmenter.py          # Native <=15s pass, >15s equal-power crossfading, event timeline assembly
│   ├── mixer.py              # Multi-layer mixing, DC removal, 0.90 peak normalization, fades, WAV/MP3 export
│   ├── evaluator.py          # Zero-extra-RAM signal integrity checks (duration, RMS/peak, clipping, silence)
│   ├── pipeline.py           # Thread-safe orchestration, duplicate-request lock, JSON history persistence
│   └── ui.py                 # Compact zero-scroll purple dashboard, persistent Web Audio spectrum player & status tracker
├── demo/
│   └── app.py                # Application entrypoint with background model pre-warming
├── tests/
│   └── test_foley_system.py  # Unit + real 3s–5m AudioLDM end-to-end test suite
├── models/                   # Preserved research prototype modules (CLAPTextEncoder, FoleyTransformer)
├── data/                     # Preserved AudioCaps subset scripts & archives
├── train_scripts/            # Preserved training, CLI generation, and fixed AudioLDM baseline script
├── eval/                     # Preserved FAD evaluation script & results
├── AUDIT_REPORT.md           # Complete audit, benchmarks, and optimization report
└── requirements.txt
```

---

## Key Features

- **Primary Engine — AudioLDM (`cvssp/audioldm-s-full-v2`)**: Loaded once from local cache (`0.67s`), reused silently across requests without exposing redundant model/channel selectors, pre-warmed on startup, and fixed for `transformers 5.x` (`RobertaTokenizer` + `DPMSolverMultistepScheduler` + attention slicing).
- **Fast, Low-Memory CPU Execution**: Caches prompt & negative-prompt embeddings (`prompt_embeds` / `negative_prompt_embeds`), enables attention slicing (`~2.0–2.2 GB` peak RSS), and uses `VOCAL_SAFE_NEGATIVE_PROMPT` automatically for vocal/laughter prompts.
- **Complete Duration Control (`3 seconds` to `10 minutes`)**:
  - Presets: `3s`, `5s`, `10s`, `15s`, `30s`, `1m`, `2m`, `5m`, `10m`, plus `Custom` (Seconds or Minutes).
  - Up to `15s` runs in a single seamless native pass; `30s–10m` synthesizes varied segments joined with `1.2s` equal-power cosine crossfading and stochastic event spacing.
- **Scene Decomposition & Dynamic Descriptions**: Separates multi-part prompts (e.g., heavy rain + footsteps on wet road + water splashes + distant thunder) into ambience and event layers, and generates a 2–3 line natural description of the sounds, interaction, and atmosphere.
- **Zero-Scroll Purple Studio Dashboard**: Compact two-column interface (`807x807` viewport fit) with `22` curated prompt presets, isolated `#gen-status` loading tracker, a persistent custom **Web Audio API 16-band Low/Mid/High Frequency Spectrum Player**, `WAV`/`MP3` download, and multi-generation playback without reloading the page.

---

## Benchmarks (Measured on 12-Core CPU, 16.8 GB RAM, `CUDA: False`)

| Duration | Output | Generation Time | Peak RSS Memory | Output Loudness |
|---|---|---|---|---|
| **3 seconds** | WAV Stereo | `14.29s` | `2.05 GB` | `-18.0 dBFS` |
| **5 seconds** | MP3 Stereo | `21.45s` | `2.10 GB` | `-18.0 dBFS` |
| **15 seconds** | WAV Stereo | `83.22s` | `2.17 GB` | `-18.0 dBFS` |
| **30 seconds** | WAV Stereo | `167.53s` | `2.21 GB` | `-18.0 dBFS` |
| **1 minute (60s)** | MP3 Mono | `157.85s` | `2.18 GB` | `-18.0 dBFS` |
| **5 minutes (300s)** | MP3 Stereo | `152.78s` | `2.16 GB` | `-18.0 dBFS` |

*(Model initial load time from local disk cache: `0.67s`. Current UI runtime uses natural peak normalization `max_peak=0.90`, with `15s` WAV synthesis measured at `65.2s–66.5s` in consecutive browser tests.)*

---

## Setup & Usage

```powershell
git clone https://github.com/ashishyaduvanshi10/audio-language-foley-transformer.git
cd audio-language-foley-transformer

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the Studio Dashboard
```powershell
$env:NO_PROXY="127.0.0.1,localhost"
.\.venv\Scripts\python.exe demo\app.py
```
Open **http://127.0.0.1:7860** in your browser.

### Run the Test Suite
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Hardware Requirements

- **Minimum (CPU)**: Multi-core CPU, 8+ GB system RAM (`~2.1–2.2 GB` RSS used by the studio process), ~2 GB disk cache for `cvssp/audioldm-s-full-v2`.
- **Recommended (GPU)**: NVIDIA GPU with 4–6+ GB VRAM (`CUDA` + `float16`) for ~10–20× faster synthesis.

---

## Team — Group 07

| Member | Contribution |
|---|---|
| **Ashish Kumar Yadav** (Lead) | Data pipeline, core Transformer model, AudioLDM studio pipeline & UI |
| Astitva Kushwaha | CLAP text encoder integration |
| Ayush Kumar Sikarwar | Evaluation (FAD/IS metrics) |
| Ayush Gangwar | Documentation & demo support |
