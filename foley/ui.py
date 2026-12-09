"""Purple-studio Gradio interface matching the requested layout with single-target audio loading."""

from __future__ import annotations

import os
import time

import gradio as gr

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


def get_pipeline() -> FoleyPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = FoleyPipeline()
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
            f'<div class="hw-note">CPU mode ({hw.cpu_count} cores): generating {dur_s:.0f}s '
            "uses multi-segment stitching and may take ~1.5–3 minutes.</div>"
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
    channels_label: str,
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

    channels = 2 if channels_label == "Stereo" else 1
    req = GenerationRequest(
        prompt=prompt,
        duration_s=float(target_duration),
        output_format=output_format,
        channels=channels,
    )

    pipeline = get_pipeline()
    if pipeline.is_busy():
        raise gr.Error("Another generation is already in progress. Please wait for it to finish.")

    t0 = time.time()
    print(f"[Foley] Request received: duration={target_duration}s format={output_format} channels={channels_label}", flush=True)

    def _on_progress(frac: float | None, stage: str) -> None:
        elapsed = time.time() - t0
        progress(frac, desc=f"{stage} ({elapsed:.0f}s)")

    try:
        result = pipeline.generate(req, progress_cb=_on_progress)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Audio generation failed: {exc}") from exc

    dl_update = gr.update(
        value=result.audio_path,
        label=f"Download {result.output_format} ({result.duration_s:.0f}s)",
        visible=True,
    )
    return result.audio_path, dl_update, result.description


THEME = gr.themes.Base(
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
.gradio-container { max-width: 1060px !important; margin: 0 auto !important; padding: 1rem 1.25rem !important; }
footer { display: none !important; }

#hero { text-align: center; padding: 0.9rem 1rem 1.1rem 1rem; }
#hero h1 {
    font-size: 2.15rem; font-weight: 700; letter-spacing: -0.01em; margin-bottom: 0.45rem;
    background: linear-gradient(90deg, #FFFFFF 0%, #C9BFFF 58%, #00E0C6 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
#hero p { color: #9C93C9; font-size: 0.96rem; max-width: 600px; margin: 0 auto; }

.panel { border-radius: 14px !important; padding: 1.2rem !important; }
.panel-icon {
    display: inline-flex; align-items: center; justify-content: center;
    width: 32px; height: 32px; border-radius: 8px; margin-bottom: 0.55rem;
    background: linear-gradient(135deg, #6C5CE7, #4B3FCC);
    color: white; font-size: 0.92rem; font-weight: 700;
}
.panel-icon.teal { background: linear-gradient(135deg, #00E0C6, #00A98F); }
.panel-title { font-weight: 600; font-size: 1rem; color: #FFFFFF; margin-bottom: 0.1rem; }
.panel-sub { color: #8B81B8; font-size: 0.83rem; margin-bottom: 0.85rem; }

#generate-btn { font-weight: 600 !important; letter-spacing: 0.01em; margin-top: 0.2rem; }
.hw-note {
    font-size: 0.78rem; color: #A5F3FC; background: #1B224B; border: 1px solid #3A3068;
    border-radius: 8px; padding: 0.45rem 0.7rem; margin-top: 0.2rem;
}

ul.options { background: #1F1740 !important; border: 1px solid #3A3068 !important; }
ul.options li.item { color: #EDE9F7 !important; }
ul.options li.item:hover { background: #2E2359 !important; }
ul.options li.item.selected { background: #6C5CE7 !important; color: #FFFFFF !important; }
"""


def build_demo() -> gr.Blocks:
    waveform_opts = gr.WaveformOptions(
        waveform_color="#5B4FA3",
        waveform_progress_color="#00E0C6",
        show_recording_waveform=False,
    )

    with gr.Blocks(title="Audio-Language Foley Transformer") as demo:
        with gr.Column(elem_id="hero"):
            gr.HTML("<h1>Audio-Language Foley Transformer</h1>")
            gr.HTML(
                "<p>Describe a sound or multi-layered real-world scene, select duration (3s to 10 min) "
                "and output format, then listen or download.</p>"
            )

        with gr.Row():
            with gr.Column(scale=1, elem_classes="panel"):
                gr.HTML('<div class="panel-icon">01</div>')
                gr.HTML(
                    '<div class="panel-title">Scene &amp; Controls</div>'
                    '<div class="panel-sub">Describe the Foley sound or pick a recommendation</div>'
                )
                preset = gr.Dropdown(
                    choices=list(EXAMPLE_PROMPTS.keys()),
                    value="Custom prompt (type below)",
                    label="Example Prompts & Recommendations",
                )
                prompt_input = gr.Textbox(
                    label="Text Prompt",
                    placeholder="e.g. A person laughing naturally, or footsteps on gravel in rain",
                    lines=3,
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

                with gr.Row():
                    output_format = gr.Radio(
                        choices=list(SUPPORTED_FORMATS),
                        value="WAV",
                        label="Output Format",
                    )
                    channels_select = gr.Radio(
                        choices=["Stereo", "Mono"],
                        value="Stereo",
                        label="Channels",
                    )

                generate_btn = gr.Button("Generate Audio", elem_id="generate-btn", variant="primary")

            with gr.Column(scale=1, elem_classes="panel"):
                gr.HTML('<div class="panel-icon teal">02</div>')
                gr.HTML(
                    '<div class="panel-title">Generated Audio</div>'
                    '<div class="panel-sub">Playback, download, and scene description</div>'
                )
                audio_out = gr.Audio(
                    label="Playback",
                    show_label=False,
                    type="filepath",
                    interactive=False,
                    editable=False,
                    waveform_options=waveform_opts,
                )
                download_btn = gr.DownloadButton(
                    label="Download Generated Audio",
                    visible="hidden",
                    variant="secondary",
                )
                desc_out = gr.Textbox(
                    label="Audio Description",
                    placeholder="A 2–3 line description of the generated soundscape will appear here automatically once audio generation completes.",
                    lines=3,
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
            channels_select,
        ]
        gen_outputs = [audio_out, download_btn, desc_out]

        # show_progress_on=[audio_out] displays loading ONLY on the audio player,
        # and fills download_btn + desc_out automatically when audio generation completes.
        generate_btn.click(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
            show_progress_on=[audio_out],
            concurrency_limit=1,
        )
        prompt_input.submit(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
            show_progress_on=[audio_out],
            concurrency_limit=1,
        )

    return demo
