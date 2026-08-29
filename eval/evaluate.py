import os
import glob
import numpy as np
import torch
import soundfile as sf
import torchaudio
from scipy import linalg
from transformers import ClapModel, ClapProcessor

REAL_DIR = "data/raw"
GEN_DIR = "demo/generated"
BASELINE_DIR = "demo/generated_baseline"

model = ClapModel.from_pretrained("laion/clap-htsat-unfused")
processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
model.eval()

def load_audio(path, target_sr=48000):
    data, sr = sf.read(path)
    wav = torch.from_numpy(data).float()
    if wav.ndim > 1:
        wav = wav.mean(dim=1)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.numpy()

def get_embeddings(folder):
    files = glob.glob(os.path.join(folder, "*.wav"))[:50]
    embeds = []
    for f in files:
        try:
            audio = load_audio(f)
            inputs = processor(audio=audio, sampling_rate=48000, return_tensors="pt")
            with torch.no_grad():
                audio_outputs = model.audio_model(input_features=inputs["input_features"])
                emb = model.audio_projection(audio_outputs.pooler_output)
            embeds.append(emb.squeeze().numpy())
        except Exception as e:
            print(f"Skipped {f}: {e}")
    return np.array(embeds)

def frechet_distance(real_embeds, gen_embeds):
    mu1, sigma1 = real_embeds.mean(axis=0), np.cov(real_embeds, rowvar=False)
    mu2, sigma2 = gen_embeds.mean(axis=0), np.cov(gen_embeds, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fad = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return fad

print("Extracting embeddings for real audio...")
real_embeds = get_embeddings(REAL_DIR)

print("Extracting embeddings for our model's outputs...")
gen_embeds = get_embeddings(GEN_DIR)

print("Extracting embeddings for AudioLDM baseline...")
baseline_embeds = get_embeddings(BASELINE_DIR)

fad_ours = frechet_distance(real_embeds, gen_embeds)
fad_baseline = frechet_distance(real_embeds, baseline_embeds)

print(f"FAD (Our Model vs Real): {fad_ours:.4f}")
print(f"FAD (AudioLDM Baseline vs Real): {fad_baseline:.4f}")

os.makedirs("eval", exist_ok=True)
with open("eval/results.txt", "w") as f:
    f.write(f"FAD (Our Model vs Real): {fad_ours:.4f}\n")
    f.write(f"FAD (AudioLDM Baseline vs Real): {fad_baseline:.4f}\n")

print("Saved results to eval/results.txt")