"""Entrypoint for the Audio-Language Foley Transformer Studio application."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from foley.model_loader import get_audioldm_manager
from foley.ui import CSS, THEME, build_demo

# Pre-warm cached AudioLDM in background on server start so UI opens immediately
get_audioldm_manager().preload_async()
demo = build_demo()

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
