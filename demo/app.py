"""Entrypoint for the Audio-Language Foley Transformer Studio application."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foley.model_loader import get_audioldm_manager
from foley.ui import CSS, OUTPUT_DIR, THEME, build_demo

os.makedirs(OUTPUT_DIR, exist_ok=True)
get_audioldm_manager().preload_async()
demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS, allowed_paths=[OUTPUT_DIR])
