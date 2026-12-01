"""
Re-export the unified EchoShield feature extractor and preprocessing pipeline
so training/evaluation use the exact same implementation as production inference.
"""

import os
import sys

_BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.ml.feature_extractor import (  # noqa: F401,E402
    FEATURE_NAMES,
    NUM_FEATURES,
    fast_pitch_and_prosody,
    extract_features_from_audio,
    load_audio_normalized,
)
