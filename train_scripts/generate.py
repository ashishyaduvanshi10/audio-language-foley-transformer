import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from encodec import EncodecModel
from models.text_encoder import CLAPTextEncoder
from models.transformer import FoleyTransformer

DEVICE = "cpu"
CHECKPOINT = "checkpoints/model_v0.1.pt"
OUT_DIR = "demo/generated"
MAX_LEN = 290

os.makedirs(OUT_DIR, exist_ok=True)

text_encoder = CLAPTextEncoder().to(DEVICE)
model = FoleyTransformer().to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

codec = EncodecModel.encodec_model_24khz()
codec.set_target_bandwidth(6.0)
codec.eval()

def generate(prompt, out_name):
    text_embed = text_encoder([prompt]).to(DEVICE)
    tokens = torch.zeros(1, 1, dtype=torch.long)  # start token

    with torch.no_grad():
        for _ in range(MAX_LEN - 1):
            logits = model(text_embed, tokens)
            probs = torch.softmax(logits[:, -1, :] / 0.9, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            tokens = torch.cat([tokens, next_token], dim=1)

        codes = tokens.unsqueeze(0)  # [1, 1, seq_len]
        wav = codec.decode([(codes, None)])

    audio = wav.squeeze().numpy()

    # Normalize volume so quiet/near-silent output becomes audible
    peak = max(abs(audio.min()), abs(audio.max()))
    if peak > 1e-6:
        audio = audio / peak * 0.9

    import soundfile as sf
    sf.write(os.path.join(OUT_DIR, out_name), audio, 24000)
    print(f"Saved: {out_name} ({len(audio)/24000:.1f}s)")

if __name__ == "__main__":
    generate("footsteps on gravel", "test_footsteps.wav")
    generate("rain on tin roof", "test_rain.wav")
    generate("door slamming shut", "test_door.wav")
    generate("glass breaking", "test_glass.wav")
    generate("wind blowing through trees", "test_wind.wav")