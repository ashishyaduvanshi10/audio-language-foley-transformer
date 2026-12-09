"""Comprehensive tests for AudioLDM studio pipeline, durations (3s-10m), history, and UI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
import httpx
import numpy as np
import soundfile as sf

from foley.config import GenerationRequest, select_negative_prompt
from foley.evaluator import check_audio_integrity
from foley.mixer import export_audio, mix_layers
from foley.pipeline import FoleyPipeline
from foley.prompt_processor import PromptProcessor
from foley.segmenter import (
    assemble_continuous_segments,
    assemble_event_timeline,
    equal_power_crossfade,
    extract_isolated_events,
)
from foley.ui import (
    CSS,
    OUTPUT_DIR,
    THEME,
    _compute_frequency_profile,
    _on_duration_change,
    _render_player_html,
    build_demo,
    handle_generate,
)


class TestPromptAndDescription(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = PromptProcessor()

    def test_empty_and_invalid_prompts(self) -> None:
        for bad in ["", "   ", "...", "!!!", 123]:
            with self.assertRaises(ValueError):
                self.processor.analyze(bad)  # type: ignore[arg-type]

    def test_multilingual_prompts(self) -> None:
        hi = self.processor.analyze("tez baarish aur bijli")
        self.assertTrue(hi.translation_applied)
        self.assertIn("rain", hi.normalized_prompt.lower())
        self.assertIn("thunder", hi.normalized_prompt.lower())

        es = self.processor.analyze("lluvia con truenos")
        self.assertTrue(es.translation_applied)
        self.assertIn("rain", es.normalized_prompt.lower())

    def test_scene_decomposition_and_description(self) -> None:
        prompt = (
            "A person walking on a wet road during heavy rain, "
            "with distant thunder and occasional water splashes."
        )
        analysis = self.processor.analyze(prompt)
        self.assertEqual(len(analysis.layers), 4)
        self.assertIn("Present sounds include", analysis.description)
        self.assertIn("rain", analysis.description.lower())
        self.assertIn("atmosphere", analysis.description.lower())

    def test_single_layer_adverb_preservation(self) -> None:
        res = self.processor.analyze("A dog barking repeatedly and loudly")
        self.assertEqual(len(res.layers), 1)
        self.assertTrue(len(res.description) > 30)

    def test_vocal_laugh_negative_prompt_and_refinement(self) -> None:
        neg_laugh = select_negative_prompt("human laughing")
        self.assertNotIn("human speech", neg_laugh)
        neg_ghost = select_negative_prompt("ghost laughing")
        self.assertNotIn("human speech", neg_ghost)
        neg_glass = select_negative_prompt("glass breaking")
        self.assertIn("human speech", neg_glass)

        res_laugh = self.processor.analyze("human laugh")
        self.assertIn("laughing", res_laugh.layers[0].prompt.lower())
        self.assertEqual(res_laugh.layers[0].role, "single")
        self.assertNotIn("continuous a person", res_laugh.description.lower())
        res_ghost = self.processor.analyze("ghost laughing")
        self.assertIn("laughing", res_ghost.layers[0].prompt.lower())


class TestDurationStitchingAndExport(unittest.TestCase):
    def test_equal_power_crossfade_continuity(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, dtype=np.float32)
        seg_a = 0.4 * np.sin(2 * np.pi * 220 * t)
        seg_b = 0.4 * np.sin(2 * np.pi * 220 * t)
        joined = equal_power_crossfade(seg_a, seg_b, overlap_samples=int(0.5 * sr))
        self.assertEqual(joined.size, seg_a.size + seg_b.size - int(0.5 * sr))
        self.assertLess(float(np.max(np.abs(np.diff(joined)))), 0.15)

    def test_duration_stitching_30s_to_10min(self) -> None:
        sr = 16000
        rng = np.random.default_rng(7)
        segs = [rng.normal(0.0, 0.1, sr * 10).astype(np.float32) for _ in range(3)]
        for dur in (30.0, 60.0, 300.0, 600.0):
            out = assemble_continuous_segments(segs, sr, target_duration_s=dur, overlap_s=1.2, seed=7)
            self.assertEqual(out.size, int(round(dur * sr)))
            self.assertTrue(np.all(np.isfinite(out)))

    def test_event_timeline_spacing(self) -> None:
        sr = 16000
        clip = np.zeros(sr * 4, dtype=np.float32)
        t_hit = np.linspace(0.0, 0.4, int(0.4 * sr), dtype=np.float32)
        hit = np.exp(-6.0 * t_hit) * np.sin(2 * np.pi * 300 * t_hit)
        clip[int(0.5 * sr) : int(0.9 * sr)] = hit
        clip[int(2.0 * sr) : int(2.4 * sr)] = hit
        events = extract_isolated_events(clip, sr)
        self.assertGreaterEqual(len(events), 2)
        timeline = assemble_event_timeline(events, sr, target_duration_s=30.0, min_interval_s=0.6, max_interval_s=1.0)
        self.assertEqual(timeline.size, 30 * sr)

    def test_wav_and_mp3_export_and_integrity(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 3.0, sr * 3, dtype=np.float32)
        mono = 0.3 * np.sin(2 * np.pi * 440 * t)
        stereo = mix_layers([(mono, 0.0, 0.0)], sr, target_duration_s=3.0, channels=2)
        report = check_audio_integrity(stereo, sr, 3.0)
        self.assertTrue(report.passed)
        self.assertEqual(report.clipped_ratio, 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            wav_p = export_audio(stereo, sr, os.path.join(tmp, "clip.wav"), "WAV")
            mp3_p = export_audio(stereo, sr, os.path.join(tmp, "clip.mp3"), "MP3")
            w_arr, w_sr = sf.read(wav_p)
            m_arr, m_sr = sf.read(mp3_p)
            self.assertEqual(w_sr, sr)
            self.assertEqual(m_sr, sr)
            self.assertEqual(w_arr.shape, (sr * 3, 2))
            self.assertGreater(m_arr.shape[0], sr * 2)


class TestEndToEndRealAudioLDMAndDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp_dir = tempfile.TemporaryDirectory()
        cls.pipeline = FoleyPipeline(output_dir=cls.tmp_dir.name)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_dir.cleanup()

    def test_real_durations_3s_5s_15s_30s_60s_300s_and_history(self) -> None:
        # Real AudioLDM generation across 3s, 5s, 15s, 30s, 1 minute, and 5 minutes
        cases = [
            ("A dog barking repeatedly and loudly", 3.0, "WAV", 2),
            ("Glass window shattering cleanly", 5.0, "MP3", 2),
            ("Heavy rain falling on a tin roof", 15.0, "WAV", 2),
            ("Steady wind blowing through forest trees", 30.0, "WAV", 2),
            ("Heavy rain falling steadily outdoors", 60.0, "MP3", 1),
            ("Steady ocean waves washing onto shore", 300.0, "MP3", 2),
        ]
        for prompt, dur, fmt, ch in cases:
            res = self.pipeline.generate(
                GenerationRequest(prompt=prompt, duration_s=dur, output_format=fmt, channels=ch, seed=42)
            )
            self.assertTrue(os.path.exists(res.audio_path))
            self.assertTrue(res.integrity.passed)
            self.assertLessEqual(res.integrity.duration_error_s, 0.25)
            self.assertLessEqual(res.integrity.clipped_ratio, 0.01)
            data, sr = sf.read(res.audio_path)
            self.assertEqual(sr, 16000)
            self.assertAlmostEqual(data.shape[0] / sr, dur, delta=0.25)
            print(
                f"[BENCHMARK] dur={dur}s fmt={fmt} ch={ch} -> elapsed={res.elapsed_s}s "
                f"rss={res.metadata['rss_gb']}GB rms={res.integrity.rms_dbfs:.1f}dBFS"
            )

        hist = self.pipeline.history.load()
        self.assertEqual(len(hist), 6)
        self.assertEqual(hist[0]["duration_s"], 300.0)

    def test_duplicate_lock_and_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            self.pipeline.generate(GenerationRequest(prompt="dog barking", duration_s=2.0))
        with self.assertRaises(ValueError):
            self.pipeline.generate(GenerationRequest(prompt="dog barking", duration_s=601.0))

        # Simulate busy lock to verify duplicate request protection
        acquired = self.pipeline._gen_lock.acquire(blocking=False)
        self.assertTrue(acquired)
        try:
            with self.assertRaises(RuntimeError):
                self.pipeline.generate(GenerationRequest(prompt="dog barking", duration_s=3.0))
        finally:
            self.pipeline._gen_lock.release()

    def test_dashboard_ui_launch_and_controls(self) -> None:
        vis_custom, vis_unit, _ = _on_duration_change("Custom", 90, "Seconds")
        self.assertTrue(vis_custom["visible"])
        self.assertTrue(vis_unit["visible"])

        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "tone.wav")
            t = np.linspace(0.0, 1.0, 16000, dtype=np.float32)
            sf.write(fp, (0.4 * np.sin(2 * np.pi * 150 * t) * 32767).astype(np.int16), 16000)
            bars, pcts, char = _compute_frequency_profile(fp)
            self.assertEqual(len(bars), 16)
            self.assertGreater(pcts["low"], 70)
            self.assertIn("Low-Frequency", char)
            markup = _render_player_html(fp, 1.0, "Low tone")
            self.assertIn("data-audio-url=", markup)

        with self.assertRaises(gr.Error):
            handle_generate("   ", "15 seconds", 15, "Seconds", "WAV")
        with self.assertRaises(gr.Error):
            handle_generate("rain", "Custom", 1, "Seconds", "WAV")

        demo = build_demo()
        old_no_proxy = os.environ.get("NO_PROXY")
        os.environ["NO_PROXY"] = "127.0.0.1,localhost"
        os.environ["no_proxy"] = "127.0.0.1,localhost"
        try:
            demo.launch(
                theme=THEME,
                css=CSS,
                allowed_paths=[OUTPUT_DIR],
                prevent_thread_lock=True,
                quiet=True,
            )
            r = httpx.get("http://127.0.0.1:7860/", timeout=10.0)
            self.assertEqual(r.status_code, 200)
        finally:
            demo.close()
            if old_no_proxy is None:
                os.environ.pop("NO_PROXY", None)
            else:
                os.environ["NO_PROXY"] = old_no_proxy


if __name__ == "__main__":
    unittest.main(verbosity=2)
