"""
EchoShield Multilingual Scam & Urgency Detector Service.

Combines contextual intent & urgency analysis across English, Devanagari Hindi,
Romanized Hinglish, and code-switched conversations with the NLP classification layer.
"""

from __future__ import annotations

import logging
from typing import Dict, Any, List

from app.ml.multilingual_scam import (
    analyze_multilingual_scam,
    normalize_multilingual_text,
    score_to_classification,
)

try:
    from app.ml.nlp_classifier import classify_scam as _ml_classify
    _ML_AVAILABLE = True
except Exception:
    _ML_AVAILABLE = False
    _ml_classify = None  # type: ignore

logger = logging.getLogger(__name__)


def _normalize_text(text: str) -> str:
    """Clean and NFC-normalize multilingual input text while preserving Devanagari."""
    return normalize_multilingual_text(text).lower()


async def detect_scam_tactics(transcript: str) -> Dict[str, Any]:
    """
    Analyze transcript for scam tactics, urgency indicators, and conversational intent
    across English, Hindi (Devanagari), Hinglish, and code-switched calls.
    """
    if not transcript or len(transcript.strip()) < 5:
        return {
            "urgency_detected": False,
            "urgency_score": 0.0,
            "scam_classification": "Normal",
            "phrases_found": [],
            "tactics_detected": [],
            "ml_scam_probability": 0.0,
            "detected_languages": ["unknown"],
            "urgency_breakdown": {
                "threatening_language": 0.0,
                "financial_pressure": 0.0,
                "artificial_deadlines": 0.0,
                "panic_creation": 0.0,
                "confidential_info_requests": 0.0,
                "coercive_instructions": 0.0,
                "isolation_attempts": 0.0,
            },
        }

    ctx = analyze_multilingual_scam(transcript)
    pattern_score = float(ctx["contextual_score"])
    phrases_found: List[str] = list(ctx["phrases_found"])
    tactics_detected: List[str] = list(ctx["tactics_detected"])

    ml_prob = 0.0
    if _ML_AVAILABLE and _ml_classify is not None:
        try:
            ml_result = await _ml_classify(transcript)
            ml_prob = float(ml_result.get("scam_probability", 0.0))

            if pattern_score > 0 and ml_prob > 0:
                # Multilingual contextual engine must never be dragged down by English-only TF-IDF
                final_score = round(max(pattern_score, 0.5 * ml_prob + 0.5 * pattern_score), 4)
            elif pattern_score > 0:
                final_score = round(pattern_score, 4)
            else:
                final_score = round(ml_prob, 4)
        except Exception as e:
            logger.warning(f"ML classifier failed, using multilingual contextual score: {e}")
            final_score = round(pattern_score, 4)
    else:
        final_score = round(pattern_score, 4)

    urgency_detected = final_score >= 0.40
    scam_classification = score_to_classification(final_score)

    logger.info(
        f"Scam detection: langs={ctx['detected_languages']}, ctx={pattern_score:.3f}, "
        f"ml={ml_prob:.3f}, final={final_score:.3f}, class={scam_classification}, "
        f"detected={urgency_detected}, tactics={tactics_detected}"
    )

    return {
        "urgency_detected": urgency_detected,
        "urgency_score": final_score,
        "scam_classification": scam_classification,
        "phrases_found": phrases_found[:10],
        "tactics_detected": tactics_detected,
        "ml_scam_probability": round(ml_prob, 4),
        "detected_languages": ctx["detected_languages"],
        "urgency_breakdown": ctx["urgency_breakdown"],
    }
