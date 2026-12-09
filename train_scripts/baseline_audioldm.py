import os
import torch
from diffusers import AudioLDMPipeline, DPMSolverMultistepScheduler
from transformers import RobertaTokenizer
import soundfile as sf

OUT_DIR = "demo/generated_baseline"
os.makedirs(OUT_DIR, exist_ok=True)

pipe = AudioLDMPipeline.from_pretrained("cvssp/audioldm-s-full-v2", dtype=torch.float32)
pipe.tokenizer = RobertaTokenizer.from_pretrained("cvssp/audioldm-s-full-v2", subfolder="tokenizer")
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cpu")

prompts = {
    "test_footsteps.wav": "footsteps on gravel",
    "test_rain.wav": "rain on tin roof",
    "test_door.wav": "door slamming shut",
    "test_glass.wav": "glass breaking",
    "test_wind.wav": "wind blowing through trees",
}

for filename, prompt in prompts.items():
    audio = pipe(prompt, num_inference_steps=25, audio_length_in_s=5.0).audios[0]
    sf.write(os.path.join(OUT_DIR, filename), audio, 16000)
    print(f"Saved baseline: {filename}")