import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
import numpy as np
import torch

from foley.config import DEFAULT_NEGATIVE_PROMPT
from foley.model_loader import get_audioldm_manager

manager = get_audioldm_manager()
manager.preload_async()


def postprocess_audio(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.size == 0:
        return np.zeros(0, dtype=np.int16)

    audio = audio - float(np.mean(audio))
    fade_len = min(int(0.02 * sample_rate), audio.shape[0] // 4)
    if fade_len > 1:
        audio[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        audio[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak * 0.90

    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)


def format_prompt(raw_prompt: str, duration: float) -> str:
    clean = " ".join(raw_prompt.strip().split())
    lower = clean.lower()
    if duration >= 10 and not any(
        w in lower for w in ("continuous", "repeatedly", "steady", "ongoing", "loop")
    ):
        return f"{clean}, continuous and repeated"
    return clean


def generate_sound(prompt: str, duration: float, progress=gr.Progress()):
    if not prompt or not prompt.strip():
        raise gr.Error("Please describe a sound first, e.g. 'A dog barking repeatedly and loudly'.")

    steps = 18
    final_prompt = format_prompt(prompt, float(duration))
    progress(0.02, desc="Loading AudioLDM...")
    pipe = manager.get_pipeline()
    prompt_embeds, neg_embeds = manager.encode_prompt_pair(final_prompt)

    def on_step(step: int, timestep: int, latents: torch.Tensor):
        frac = min(0.95, 0.05 + 0.90 * ((step + 1) / steps))
        progress(frac, desc=f"Generating audio ({step + 1}/{steps})...")

    with torch.inference_mode():
        result = pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            num_inference_steps=steps,
            guidance_scale=3.0,
            audio_length_in_s=float(duration),
            callback=on_step,
            callback_steps=1,
        )

    progress(0.97, desc="Finishing audio...")
    return (16000, postprocess_audio(result.audios[0], 16000))


theme = gr.themes.Base(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Sora"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#17102B",
    body_background_fill_dark="#17102B",
    body_text_color="#EDE9F7",
    body_text_color_dark="#EDE9F7",
    block_background_fill="#1F1740",
    block_background_fill_dark="#1F1740",
    block_border_color="#3A3068",
    block_border_color_dark="#3A3068",
    block_label_text_color="#9C93C9",
    block_label_text_color_dark="#9C93C9",
    block_title_text_color="#FFFFFF",
    block_title_text_color_dark="#FFFFFF",
    input_background_fill="#241B47",
    input_background_fill_dark="#241B47",
    input_border_color="#3A3068",
    input_border_color_dark="#3A3068",
    button_primary_background_fill="#6C5CE7",
    button_primary_background_fill_hover="#7C6CF7",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#241B47",
    button_secondary_background_fill_hover="#2E2359",
    button_secondary_text_color="#EDE9F7",
    border_color_accent="#00E0C6",
)

CSS = """
.gradio-container { max-width: 980px !important; margin: 0 auto !important; }

#hero { text-align: center; padding: 2.4rem 1rem 0.4rem 1rem; }
#eyebrow {
    display: inline-flex; align-items: center; gap: 0.4rem; color: #00E0C6;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; letter-spacing: 0.12em;
    text-transform: uppercase; margin-bottom: 0.7rem;
}
#eyebrow::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #00E0C6; box-shadow: 0 0 8px #00E0C6; }
#hero h1 {
    font-size: 2.3rem; font-weight: 700; letter-spacing: -0.01em; margin-bottom: 0.5rem;
    background: linear-gradient(90deg, #FFFFFF 0%, #C9BFFF 60%, #00E0C6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
#hero p { color: #9C93C9; font-size: 1.02rem; max-width: 560px; margin: 0 auto; }

.waveform-bars {
    display: flex; align-items: flex-end; justify-content: center; gap: 5px;
    height: 60px; margin: 1.4rem 0 1.6rem 0;
}
.waveform-bars span {
    display: inline-block; width: 6px; border-radius: 3px;
    background: linear-gradient(180deg, #6C5CE7 0%, #00E0C6 100%);
    animation: pulse 1.8s ease-in-out infinite;
}
@keyframes pulse { 0%, 100% { opacity: 0.55; } 50% { opacity: 1; } }

.panel { border-radius: 16px !important; padding: 1.5rem !important; }
.panel-icon {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 34px; border-radius: 9px; margin-bottom: 0.7rem;
    background: linear-gradient(135deg, #6C5CE7, #4B3FCC);
    color: white; font-size: 1rem; font-weight: 700;
}
.panel-icon.teal { background: linear-gradient(135deg, #00E0C6, #00A98F); }
.panel-title { font-weight: 600; font-size: 1.02rem; color: #FFFFFF; margin-bottom: 0.15rem; }
.panel-sub { color: #8B81B8; font-size: 0.85rem; margin-bottom: 1rem; }

#generate-btn { font-weight: 600 !important; letter-spacing: 0.01em; }
footer { display: none !important; }

.pipeline-strip {
    display: flex; justify-content: space-between; align-items: stretch;
    gap: 0.6rem; margin: 1.8rem 0 0.6rem 0; flex-wrap: wrap;
}
.pipe-step {
    flex: 1; min-width: 140px; background: #1F1740; border: 1px solid #3A3068;
    border-radius: 12px; padding: 0.9rem 0.8rem; text-align: left;
}
.pipe-step .num {
    font-family: 'JetBrains Mono', monospace; color: #00E0C6; font-size: 0.72rem;
    letter-spacing: 0.08em; margin-bottom: 0.3rem; display: block;
}
.pipe-step .label { font-weight: 600; color: #FFFFFF; font-size: 0.88rem; margin-bottom: 0.2rem; }
.pipe-step .desc { color: #8B81B8; font-size: 0.76rem; line-height: 1.3; }

.badge-row { display: flex; justify-content: center; gap: 0.5rem; flex-wrap: wrap; margin: 1.6rem 0 0.5rem 0; }
.badge {
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #B7ADE6;
    background: #241B47; border: 1px solid #3A3068; border-radius: 999px;
    padding: 0.3rem 0.75rem;
}

#footnote { text-align: center; color: #675E93; font-size: 0.78rem; margin-top: 0.5rem; }
ul.options {
    background: #1F1740 !important;
    border: 1px solid #3A3068 !important;
}
ul.options li.item {
    color: #EDE9F7 !important;
}
ul.options li.item:hover {
    background: #2E2359 !important;
}
ul.options li.item.selected {
    background: #6C5CE7 !important;
    color: #FFFFFF !important;
}
"""

BARS_HTML = (
    '<div class="waveform-bars">'
    + "".join(
        f'<span style="height:{h}px; animation-delay:{d}s;"></span>'
        for h, d in zip(
            [14, 28, 44, 24, 52, 18, 38, 58, 26, 46, 16, 34, 50, 22, 40],
            [0.0, 0.1, 0.2, 0.05, 0.3, 0.15, 0.25, 0.4, 0.1, 0.35, 0.05, 0.2, 0.3, 0.15, 0.25],
        )
    )
    + "</div>"
)

PIPELINE_HTML = """
<div class="pipeline-strip">
  <div class="pipe-step"><span class="num">STEP 1</span><div class="label">Text Prompt</div><div class="desc">You describe the sound in plain language</div></div>
  <div class="pipe-step"><span class="num">STEP 2</span><div class="label">Text Encoder</div><div class="desc">Converts the description into semantic conditioning</div></div>
  <div class="pipe-step"><span class="num">STEP 3</span><div class="label">AudioLDM</div><div class="desc">Synthesizes realistic acoustic features for the requested duration</div></div>
  <div class="pipe-step"><span class="num">STEP 4</span><div class="label">Vocoder</div><div class="desc">Decodes the output into a clean, playable waveform</div></div>
</div>
"""

BADGES_HTML = """
<div class="badge-row">
  <span class="badge">CLAP Text Encoder</span>
  <span class="badge">AudioLDM Local</span>
  <span class="badge">Cross-Modal Transformer</span>
  <span class="badge">HiFi-GAN Vocoder</span>
</div>
"""

SOUND_OPTIONS = {
    "Other (type your own)": "",
    "Dog — barking continuously": "A dog barking repeatedly and loudly",
    "Glass — shattering cleanly": "A glass window shattering and breaking into pieces",
    "Footsteps — gravel": "Steady footsteps walking on gravel",
    "Footsteps — wooden floor": "Footsteps walking on a wooden floor",
    "Rain — heavy on tin roof": "Heavy rain falling on a tin roof",
    "Rain — on window": "Steady rain tapping on a glass window",
    "Door — slamming shut": "A heavy wooden door slamming shut",
    "Door — creaking open": "An old wooden door creaking open slowly",
    "Wind — through trees": "Strong wind blowing through trees",
    "Thunder — rolling storm": "Deep rolling thunder during a storm",
    "Fire — crackling wood": "A campfire crackling and popping",
}


def fill_prompt(choice):
    text = SOUND_OPTIONS.get(choice, "")
    return text if text else gr.update()


with gr.Blocks(title="Audio-Language Foley Transformer") as demo:
    with gr.Column(elem_id="hero"):
        gr.HTML(
            '<div id="eyebrow" style="justify-content:center;display:flex;">'
            "Text \u2192 Sound \u00b7 Cross-Modal Foley Studio</div>"
        )
        gr.HTML("<h1>Audio-Language Foley Transformer</h1>")
        gr.HTML(
            "<p>Describe a Foley sound in plain language and generate it, "
            "or pick a preset category below.</p>"
        )
        gr.HTML(BARS_HTML)

    with gr.Row():
        with gr.Column(scale=1, elem_classes="panel"):
            gr.HTML('<div class="panel-icon">01</div>')
            gr.HTML(
                '<div class="panel-title">Describe the sound</div>'
                '<div class="panel-sub">Pick a preset or type your own</div>'
            )
            preset = gr.Dropdown(
                choices=list(SOUND_OPTIONS.keys()),
                value="Other (type your own)",
                label="Sound category",
            )
            prompt = gr.Textbox(
                label=None,
                show_label=False,
                placeholder="e.g. A dog barking repeatedly and loudly",
                lines=2,
                autofocus=True,
            )
            duration = gr.Slider(
                minimum=3,
                maximum=15,
                value=6,
                step=1,
                label="Duration (seconds)",
            )
            generate_btn = gr.Button("Generate Sound", elem_id="generate-btn", variant="primary")

        with gr.Column(scale=1, elem_classes="panel"):
            gr.HTML('<div class="panel-icon teal">02</div>')
            gr.HTML(
                '<div class="panel-title">Generated result</div>'
                '<div class="panel-sub">Play, download, or compare against another prompt</div>'
            )
            audio_out = gr.Audio(label=None, show_label=False, type="numpy")
            gr.HTML(
                '<div id="footnote">Runs locally — select duration up to 15s and click Generate Sound.</div>'
            )

    gr.HTML(PIPELINE_HTML)
    gr.HTML(BADGES_HTML)

    preset.change(fn=fill_prompt, inputs=preset, outputs=prompt)
    generate_btn.click(fn=generate_sound, inputs=[prompt, duration], outputs=audio_out)
    prompt.submit(fn=generate_sound, inputs=[prompt, duration], outputs=audio_out)

demo.queue(default_concurrency_limit=1)

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS)
