"""Modern dark-studio Gradio dashboard for Audio-Language Foley Transformer."""

from __future__ import annotations

import html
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


def _resolve_duration_seconds(preset_label: str, custom_val: float | None, custom_unit: str) -> float:
    preset_s = DURATION_PRESETS.get(preset_label)
    if preset_s is not None:
        return float(preset_s)
    if custom_val is None:
        raise ValueError("Please enter a custom duration.")
    val = float(custom_val)
    return val * 60.0 if custom_unit == "Minutes" else val


def _format_duration_badge(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s" if abs(seconds - round(seconds)) < 0.05 else f"{seconds:.1f}s"
    mins = int(seconds // 60)
    rem = int(round(seconds % 60))
    return f"{mins}m" if rem == 0 else f"{mins}m {rem}s"


def _status_pill_html(state: str = "ready") -> str:
    mgr = get_audioldm_manager()
    hw = mgr.hardware.status_label()
    if state == "generating":
        dot_color = "#F59E0B"
        label = f"Generating · {hw}"
    elif mgr.is_loaded:
        dot_color = "#10B981"
        label = f"Ready · AudioLDM Cached · {hw}"
    else:
        dot_color = "#3B82F6"
        label = f"AudioLDM Standby · {hw}"
    return (
        f'<div class="status-pill"><span class="dot" style="background:{dot_color};"></span>'
        f"{html.escape(label)}</div>"
    )


def _char_count_text(prompt: str) -> str:
    n = len(prompt or "")
    return f"{n} / {MAX_PROMPT_CHARS} characters"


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
            f'<div class="hw-note">CPU mode ({hw.cpu_count} cores): {_format_duration_badge(dur_s)} '
            "audio uses multi-segment stitching and may take ~1.5–3 minutes.</div>"
        )
    return (
        gr.update(visible=is_custom),
        gr.update(visible=is_custom),
        gr.update(value=warn_html, visible=bool(warn_html)),
    )


def _recent_items_state():
    items = get_pipeline().history.load()
    latest3 = items[:3]
    rows = [
        [
            it.get("created_at", ""),
            it.get("title", ""),
            it.get("filename", ""),
            f"{it.get('duration_s', 0)}s",
            it.get("format", "WAV"),
        ]
        for it in items
    ]
    btn_updates = []
    for i in range(3):
        if i < len(latest3):
            it = latest3[i]
            label = f"▶  {it.get('filename', 'audio')}  ·  {it.get('duration_s', 0)}s"
            btn_updates.append(gr.update(value=label, visible=True))
        else:
            btn_updates.append(gr.update(value="", visible=False))

    empty_notice = gr.update(visible=(len(latest3) == 0))
    return latest3, btn_updates[0], btn_updates[1], btn_updates[2], empty_notice, rows


def _load_recent_clip(index: int, latest3: list[dict]):
    if not latest3 or index >= len(latest3):
        raise gr.Error("Audio clip is no longer available.")
    item = latest3[index]
    path = item.get("audio_path", "")
    if not path or not os.path.exists(path):
        raise gr.Error("Audio file not found on disk.")
    title_md = (
        f"### {html.escape(item.get('title', 'Generated Audio'))} "
        f'<span class="meta-badge">{item.get("duration_s", 0)}s · {item.get("format", "WAV")}</span>'
    )
    desc_md = html.escape(item.get("description", ""))
    return (
        title_md,
        path,
        gr.update(value=path, label=f"Download {item.get('format', 'WAV')}", visible=True),
        desc_md,
    )


def _select_history_row(evt: gr.SelectData):
    items = get_pipeline().history.load()
    idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if idx is None or idx >= len(items):
        return None, gr.update(visible=False), ""
    item = items[idx]
    path = item.get("audio_path", "")
    if not os.path.exists(path):
        return None, gr.update(visible=False), "File not found."
    desc = f"**{item.get('title', '')}** ({item.get('duration_s', 0)}s · {item.get('format', 'WAV')})\n\n{item.get('description', '')}"
    return path, gr.update(value=path, label=f"Download {item.get('format', 'WAV')}", visible=True), desc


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
            f"Duration must be between {int(MIN_DURATION_SECONDS)} seconds and "
            f"{int(MAX_DURATION_SECONDS // 60)} minutes ({int(MAX_DURATION_SECONDS)}s)."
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
        raise gr.Error("Another generation is currently running. Please wait for it to finish.")

    t_start = time.time()

    def _on_progress(frac: float | None, stage: str) -> None:
        elapsed = time.time() - t_start
        msg = f"{stage} ({elapsed:.0f}s elapsed)"
        # Never invent fake percentages: pass None when stage progress is indeterminate
        progress(frac, desc=msg)

    try:
        result = pipeline.generate(req, progress_cb=_on_progress)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        raise gr.Error(f"Audio generation failed: {exc}") from exc

    title_html = (
        f"### {html.escape(result.title)} "
        f'<span class="meta-badge">{_format_duration_badge(result.duration_s)} · '
        f"{result.output_format} · {result.elapsed_s:.1f}s</span>"
    )
    dl_btn = gr.update(
        value=result.audio_path,
        label=f"Download {result.output_format}",
        visible=True,
    )
    status_html = _status_pill_html("ready")
    latest3, r0, r1, r2, empty_notice, rows = _recent_items_state()

    return (
        title_html,
        result.audio_path,
        dl_btn,
        result.description,
        status_html,
        latest3,
        r0,
        r1,
        r2,
        empty_notice,
        rows,
    )


def _switch_view(target: str):
    return (
        gr.update(visible=(target == "studio")),
        gr.update(visible=(target == "history")),
        gr.update(visible=(target == "about")),
        gr.update(variant="primary" if target == "studio" else "secondary"),
        gr.update(variant="primary" if target == "history" else "secondary"),
        gr.update(variant="primary" if target == "about" else "secondary"),
    )


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
).set(
    body_background_fill="#0B0F19",
    body_background_fill_dark="#0B0F19",
    body_text_color="#E5E7EB",
    body_text_color_dark="#E5E7EB",
    block_background_fill="#121826",
    block_background_fill_dark="#121826",
    block_border_color="#1F293B",
    block_border_color_dark="#1F293B",
    block_label_text_color="#94A3B8",
    block_label_text_color_dark="#94A3B8",
    block_title_text_color="#F8FAFC",
    block_title_text_color_dark="#F8FAFC",
    input_background_fill="#0F1523",
    input_background_fill_dark="#0F1523",
    input_border_color="#263248",
    input_border_color_dark="#263248",
    button_primary_background_fill="#6D5DF6",
    button_primary_background_fill_hover="#7C6DF8",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#182032",
    button_secondary_background_fill_hover="#222D45",
    button_secondary_text_color="#E2E8F0",
    border_color_accent="#3B82F6",
)

CSS = """
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 0.75rem 1.25rem 1.25rem 1.25rem !important;
}
footer { display: none !important; }

.studio-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #121826;
    border: 1px solid #1F293B;
    border-radius: 12px;
    padding: 0.65rem 1.1rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
}
.brand-wrap { display: flex; align-items: center; gap: 0.65rem; }
.brand-mark {
    width: 28px; height: 28px; border-radius: 7px;
    background: #1D2538; border: 1px solid #2F3C58;
    display: inline-flex; align-items: center; justify-content: center;
    color: #7C5CFF; font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 0.85rem;
}
.brand-title { font-size: 1.02rem; font-weight: 600; color: #F8FAFC; letter-spacing: -0.01em; }
.brand-sub { font-size: 0.75rem; color: #64748B; margin-left: 0.35rem; }

.status-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #CBD5E1;
    background: #0F1523; border: 1px solid #232D42; border-radius: 999px;
    padding: 0.3rem 0.75rem; white-space: nowrap;
}
.status-pill .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }

.studio-card {
    background: #121826 !important;
    border: 1px solid #1F293B !important;
    border-radius: 12px !important;
    padding: 1.1rem !important;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22) !important;
}
.section-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: #94A3B8; margin-bottom: 0.55rem;
}
.char-counter {
    font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #64748B;
    text-align: right; margin-top: -0.35rem; margin-bottom: 0.35rem;
}
.hw-note {
    font-size: 0.78rem; color: #93C5FD; background: #131E36; border: 1px solid #1E3A5F;
    border-radius: 8px; padding: 0.45rem 0.7rem; margin-top: 0.25rem;
}
.meta-badge {
    display: inline-block; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;
    font-weight: 500; color: #93C5FD; background: #16223B; border: 1px solid #24365C;
    border-radius: 6px; padding: 0.15rem 0.5rem; margin-left: 0.5rem; vertical-align: middle;
}
.desc-box {
    background: #0F1523; border: 1px solid #1F293B; border-radius: 10px;
    padding: 0.75rem 0.9rem; font-size: 0.88rem; line-height: 1.5; color: #CBD5E1;
}
.recent-btn button {
    justify-content: flex-start !important; text-align: left !important;
    font-family: 'JetBrains Mono', monospace !important; font-size: 0.78rem !important;
    padding: 0.45rem 0.75rem !important;
}
.nav-row { gap: 0.4rem !important; }
ul.options { background: #121826 !important; border: 1px solid #263248 !important; }
ul.options li.item { color: #E2E8F0 !important; }
ul.options li.item:hover { background: #1D273B !important; }
ul.options li.item.selected { background: #6D5DF6 !important; color: #FFFFFF !important; }

@media (max-width: 900px) {
    .studio-header { flex-direction: column; align-items: flex-start; gap: 0.6rem; }
}
"""


def build_demo() -> gr.Blocks:
    waveform_opts = gr.WaveformOptions(
        waveform_color="#475569",
        waveform_progress_color="#7C5CFF",
        show_recording_waveform=False,
    )

    with gr.Blocks(title="Foley Transformer") as demo:
        latest_state = gr.State([])

        # HEADER
        with gr.Row(elem_classes="studio-header"):
            with gr.Column(scale=3, min_width=240):
                gr.HTML(
                    '<div class="brand-wrap">'
                    '<div class="brand-mark">FT</div>'
                    '<div><span class="brand-title">Foley Transformer</span>'
                    '<span class="brand-sub">AudioLDM Studio</span></div>'
                    "</div>"
                )
            with gr.Column(scale=3, min_width=240):
                with gr.Row(elem_classes="nav-row"):
                    nav_studio = gr.Button("Studio", variant="primary", size="sm")
                    nav_history = gr.Button("History", variant="secondary", size="sm")
                    nav_about = gr.Button("About", variant="secondary", size="sm")
            with gr.Column(scale=3, min_width=220):
                status_pill = gr.HTML(_status_pill_html("ready"))

        # STUDIO VIEW
        with gr.Column(visible=True) as view_studio:
            with gr.Row(equal_height=False):
                # LEFT PANEL – CREATE SOUND
                with gr.Column(scale=5, elem_classes="studio-card"):
                    gr.HTML('<div class="section-label">Create Sound</div>')
                    prompt_input = gr.Textbox(
                        label="Sound Prompt",
                        placeholder="Describe a sound or scene, e.g. A person walking on a wet road during heavy rain, with distant thunder and occasional water splashes.",
                        lines=3,
                        max_length=MAX_PROMPT_CHARS,
                        autofocus=True,
                    )
                    char_counter = gr.HTML(f'<div class="char-counter">{_char_count_text("")}</div>')

                    with gr.Row():
                        duration_preset = gr.Dropdown(
                            choices=list(DURATION_PRESETS.keys()),
                            value="15 seconds",
                            label="Audio Duration",
                            scale=2,
                        )
                        custom_duration = gr.Number(
                            value=20,
                            minimum=1,
                            maximum=600,
                            precision=0,
                            label="Custom Value",
                            visible=False,
                            scale=1,
                        )
                        custom_unit = gr.Dropdown(
                            choices=["Seconds", "Minutes"],
                            value="Seconds",
                            label="Unit",
                            visible=False,
                            scale=1,
                        )

                    hw_warning = gr.HTML("", visible=False)

                    with gr.Row():
                        output_format = gr.Radio(
                            choices=list(SUPPORTED_FORMATS),
                            value="WAV",
                            label="Format",
                        )
                        channels_select = gr.Radio(
                            choices=["Stereo", "Mono"],
                            value="Stereo",
                            label="Channels",
                        )

                    generate_btn = gr.Button("Generate Audio", variant="primary", size="lg")

                # RIGHT PANEL – GENERATED AUDIO + DESCRIPTION + RECENT
                with gr.Column(scale=6, elem_classes="studio-card"):
                    gr.HTML('<div class="section-label">Generated Audio</div>')
                    audio_title = gr.Markdown("### Ready to synthesize")
                    audio_player = gr.Audio(
                        label="Playback",
                        show_label=False,
                        type="filepath",
                        interactive=False,
                        editable=False,
                        waveform_options=waveform_opts,
                    )
                    with gr.Row():
                        download_btn = gr.DownloadButton(
                            label="Download Audio",
                            visible=False,
                            variant="secondary",
                            size="sm",
                        )

                    gr.HTML('<div class="section-label" style="margin-top:0.75rem;">Audio Description</div>')
                    audio_desc = gr.Markdown(
                        "Enter a prompt on the left and click **Generate Audio** to synthesize a Foley soundscape.",
                        elem_classes="desc-box",
                    )

                    with gr.Row(elem_classes="nav-row"):
                        gr.HTML('<div class="section-label" style="margin-top:0.75rem;">Recent Generations</div>')
                        full_history_link = gr.Button("Full History →", variant="secondary", size="sm")

                    empty_recent = gr.Markdown("*No recent generations yet.*", visible=True)
                    recent_btn_0 = gr.Button("", visible=False, variant="secondary", elem_classes="recent-btn")
                    recent_btn_1 = gr.Button("", visible=False, variant="secondary", elem_classes="recent-btn")
                    recent_btn_2 = gr.Button("", visible=False, variant="secondary", elem_classes="recent-btn")

        # HISTORY VIEW
        with gr.Column(visible=False, elem_classes="studio-card") as view_history:
            with gr.Row():
                gr.Markdown("### Generation History\nClick any row to play or download.")
                refresh_history_btn = gr.Button("Refresh", variant="secondary", size="sm")
            history_table = gr.Dataframe(
                headers=["Time", "Title", "File", "Duration", "Format"],
                datatype=["str", "str", "str", "str", "str"],
                interactive=False,
                wrap=True,
            )
            with gr.Row():
                history_player = gr.Audio(
                    label="Selected Recording",
                    type="filepath",
                    interactive=False,
                    editable=False,
                    waveform_options=waveform_opts,
                )
                with gr.Column():
                    history_desc = gr.Markdown("")
                    history_dl = gr.DownloadButton("Download Selected", visible=False, variant="secondary")

        # ABOUT VIEW
        with gr.Column(visible=False, elem_classes="studio-card") as view_about:
            hw = get_audioldm_manager().hardware
            gr.Markdown(
                f"""### About Foley Transformer

**Engine**: `AudioLDM` (`cvssp/audioldm-s-full-v2`, cached locally at 16 kHz) with `RobertaTokenizer` text-conditioning fix and `DPMSolverMultistepScheduler`.

**Key Capabilities**:
- **Scene Decomposition**: Multi-part prompts (e.g., rain + footsteps + water splashes + distant thunder) are parsed into continuous ambience and organically spaced event layers.
- **Flexible Duration (3s – 10 min)**: Clips up to 15s synthesize in one native pass; longer durations (30s – 10m) generate multiple varied segments joined with equal-power cosine crossfades and stochastic event timing.
- **Studio Mastering**: Automatic high-pass filtering, loudness normalization, soft-knee peak limiting, and `WAV` / `MP3` export.

**Detected Hardware**: `{hw.status_label()}` · `{hw.total_ram_gb} GB RAM ({hw.available_ram_gb} GB free)`
"""
            )

        # EVENT WIRING
        prompt_input.input(
            fn=lambda p: f'<div class="char-counter">{_char_count_text(p)}</div>',
            inputs=prompt_input,
            outputs=char_counter,
        )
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

        # Navigation
        for btn, target in [
            (nav_studio, "studio"),
            (nav_history, "history"),
            (nav_about, "about"),
            (full_history_link, "history"),
        ]:
            btn.click(
                fn=lambda t=target: _switch_view(t),
                outputs=[view_studio, view_history, view_about, nav_studio, nav_history, nav_about],
            )

        # Generation flow with duplicate-click lock & live status pill updates
        gen_outputs = [
            audio_title,
            audio_player,
            download_btn,
            audio_desc,
            status_pill,
            latest_state,
            recent_btn_0,
            recent_btn_1,
            recent_btn_2,
            empty_recent,
            history_table,
        ]
        gen_inputs = [
            prompt_input,
            duration_preset,
            custom_duration,
            custom_unit,
            output_format,
            channels_select,
        ]

        generate_btn.click(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
        )

        prompt_input.submit(
            fn=handle_generate,
            inputs=gen_inputs,
            outputs=gen_outputs,
        )

        # Quick play from Recent Generations
        for idx, btn in enumerate([recent_btn_0, recent_btn_1, recent_btn_2]):
            btn.click(
                fn=lambda st, i=idx: _load_recent_clip(i, st),
                inputs=latest_state,
                outputs=[audio_title, audio_player, download_btn, audio_desc],
            )

        # History table row selection & refresh
        history_table.select(
            fn=_select_history_row,
            outputs=[history_player, history_dl, history_desc],
        )
        refresh_history_btn.click(
            fn=lambda: _recent_items_state(),
            outputs=[latest_state, recent_btn_0, recent_btn_1, recent_btn_2, empty_recent, history_table],
        )

        # Populate recent history & status pill on page load
        demo.load(
            fn=lambda: (_status_pill_html("ready"), *_recent_items_state()),
            outputs=[status_pill, latest_state, recent_btn_0, recent_btn_1, recent_btn_2, empty_recent, history_table],
        )

    demo.queue(default_concurrency_limit=1)
    return demo
