# Audio-Language Foley Transformer

An AI system that converts natural-language text descriptions into realistic Foley sound effects using a cross-modal Transformer — automating a task that traditionally requires manual sound design in a studio.

> Type a description like *"footsteps on gravel"* → get a matching, playable sound effect.

---

## Overview

Foley sound effects (footsteps, doors, rain, glass, wind, etc.) are traditionally recorded manually by trained artists in a studio — a slow, expensive, and hard-to-scale process. This project builds an end-to-end pipeline that generates these sounds directly from text, using a small cross-modal Transformer trained on a real-world audio-caption dataset.

## Pipeline


| Stage | Component | Role |
|---|---|---|
| 1 | **CLAP Text Encoder** | Pretrained, frozen — converts the text description into a semantic embedding |
| 2 | **Cross-Modal Transformer** | Trained from scratch — maps the text embedding to a sequence of audio tokens |
| 3 | **EnCodec Vocoder** | Pretrained — decodes predicted tokens into a playable waveform |

## Tech Stack

- **Text Encoder:** [CLAP](https://huggingface.co/laion/clap-htsat-unfused) (LAION, via HuggingFace Transformers)
- **Core Model:** Custom Transformer decoder (PyTorch)
- **Vocoder:** [EnCodec](https://github.com/facebookresearch/encodec) (Meta AI)
- **Dataset:** [AudioCaps](https://audiocaps.github.io/) subset, filtered to Foley-relevant categories
- **Baseline:** [AudioLDM](https://github.com/haoheliu/AudioLDM) (via HuggingFace Diffusers) for comparison
- **Evaluation:** Fréchet Audio Distance (FAD) using CLAP embeddings
- **Demo:** [Gradio](https://gradio.app/)

## Project Structure


## Setup

```bash
git clone https://github.com/ashishyaduvanshi10/audio-language-foley-transformer.git
cd audio-language-foley-transformer

python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

## Usage

**1. Download and preprocess the dataset**
```bash
python data/download_subset.py
python data/preprocess.py
```

**2. Train the model**
```bash
python train_scripts/train.py
```

**3. Generate a sample**
```bash
python train_scripts/generate.py
```

**4. Launch the interactive demo**
```bash
python demo/app.py
```

**5. Run evaluation**
```bash
python eval/evaluate.py
```

## Results

Model quality is benchmarked against a pretrained AudioLDM baseline using Fréchet Audio Distance (FAD, lower is better):

| Model | FAD vs Real Audio |
|---|---|
| Our Model (v0.1) | *see `eval/results.txt`* |
| AudioLDM Baseline | *see `eval/results.txt`* |

Human evaluation (MOS) was additionally collected from a small listener panel.

## Scope & Limitations

This is a research prototype built under significant time and compute constraints:
- Trained on a small (~170 clip) subset of AudioCaps, not the full dataset
- Not real-time — generation takes a few seconds per prompt
- Best results currently on footsteps and rain categories, where the model has seen focused training
- Quality is expected to improve with more training data, more epochs, and a larger model — a natural next step

## Team — Group 07

| Member | Contribution |
|---|---|
| **Ashish Kumar Yadav** (Lead) | Data pipeline, core Transformer model, training, demo |
| Astitva Kushwaha | CLAP text encoder integration |
| Ayush Gangwar | Evaluation (FAD/IS metrics) |
| Ayush Kumar Sikarwar | Documentation & demo support |

## Acknowledgements

Built on top of pretrained models from [LAION](https://laion.ai/) (CLAP) and [Meta AI](https://ai.meta.com/) (EnCodec), and benchmarked against [AudioLDM](https://github.com/haoheliu/AudioLDM). Training data sourced from [AudioCaps](https://audiocaps.github.io/).