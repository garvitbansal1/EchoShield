"""
EchoShield Universal Audio Ingestion & Preprocessing Engine.

Delegates to the unified preprocessing module (`app.ml.preprocessing`) so
training, evaluation, and inference share the exact same decoding, resampling,
normalization, and windowing pipeline.
"""

from app.ml.preprocessing import (
    TARGET_SAMPLE_RATE,
    WINDOW_SECONDS,
    HOP_SECONDS,
    TARGET_WINDOW_SAMPLES,
    detect_format_magic,
    load_audio,
    normalize_audio,
    pad_or_trim,
    segment_audio,
    compute_mel_spectrogram,
)

__all__ = [
    "TARGET_SAMPLE_RATE",
    "WINDOW_SECONDS",
    "HOP_SECONDS",
    "TARGET_WINDOW_SAMPLES",
    "detect_format_magic",
    "load_audio",
    "normalize_audio",
    "pad_or_trim",
    "segment_audio",
    "compute_mel_spectrogram",
]
