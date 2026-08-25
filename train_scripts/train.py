import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
import os

from models.text_encoder import CLAPTextEncoder
from models.transformer import FoleyTransformer

METADATA = "data/metadata_tokens.csv"
TOKEN_DIR = "data/tokens"
EPOCHS = 5
BATCH_SIZE = 4
LR = 1e-4

class TokenDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, token_dir):
        self.df = pd.read_csv(csv_path)
        self.token_dir = token_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        caption = row["caption"]
        tokens = torch.load(os.path.join(self.token_dir, row["token_file"]))
        tokens = tokens[0, 0, :150]
        return caption, tokens

def collate(batch):
    captions = [b[0] for b in batch]
    max_len = max(t.shape[0] for _, t in batch)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, (_, t) in enumerate(batch):
        padded[i, :t.shape[0]] = t
    return captions, padded

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    dataset = TokenDataset(METADATA, TOKEN_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

    text_encoder = CLAPTextEncoder().to(device)
    model = FoleyTransformer().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        total_loss = 0
        for captions, tokens in loader:
            tokens = tokens.to(device)
            text_embed = text_encoder(list(captions)).to(device)

            inp = tokens[:, :-1]
            target = tokens[:, 1:]

            logits = model(text_embed, inp)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(loader):.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/model_v0.1.pt")
    print("Saved checkpoint to checkpoints/model_v0.1.pt")

if __name__ == "__main__":
    main()