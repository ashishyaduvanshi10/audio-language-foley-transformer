import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.text_encoder import CLAPTextEncoder

encoder = CLAPTextEncoder()
e1 = encoder(["footsteps on gravel"])
e2 = encoder(["rain on tin roof"])

import torch
diff = torch.norm(e1 - e2).item()
print("Embedding difference:", diff)