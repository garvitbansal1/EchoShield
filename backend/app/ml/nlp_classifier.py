"""
NLP-based multilingual scam classifier.

Integrates the multilingual contextual scam/urgency engine (English, Devanagari Hindi,
and Hinglish) with the trained TF-IDF model and optional transformer pipelines.
"""

from __future__ import annotations

import os
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional, Tuple

from app.ml.trained_scam_model import predict_scam as predict_trained_scam
from app.ml.multilingual_scam import analyze_multilingual_scam, score_to_classification

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1)

# ─── Optional Transformers Configuration ───────────────────────────────────────
_pipeline = None
_MODEL_LOADED: bool = False
_IS_SCAM_SPECIFIC_MODEL: bool = False
_SCAM_MODEL_PATH = os.getenv("SCAM_MODEL_PATH", "").strip()
_SCAM_MODEL_NAME = os.getenv("SCAM_MODEL_NAME", "").strip()
_USE_TRANSFORMERS = os.getenv("USE_TRANSFORMERS_NLP", "false").lower() in ["true", "1", "yes"]


def _load_model() -> bool:
    """Lazy-load external transformer pipeline only when explicitly configured."""
    global _pipeline, _MODEL_LOADED, _IS_SCAM_SPECIFIC_MODEL
    if _MODEL_LOADED:
        return _pipeline is not None

    _MODEL_LOADED = True
    model_identifier = _SCAM_MODEL_PATH or _SCAM_MODEL_NAME
    if not model_identifier and not _USE_TRANSFORMERS:
        logger.info("[NLP] No external scam model checkpoint specified. Running calibrated contextual engine.")
        _pipeline = None
        return False

    target_model = model_identifier or "distilbert-base-uncased-finetuned-sst-2-english"
    try:
        from transformers import pipeline  # type: ignore

        _pipeline = pipeline(
            "text-classification",
            model=target_model,
            truncation=True,
            max_length=512,
        )
        model_name_lower = target_model.lower()
        _IS_SCAM_SPECIFIC_MODEL = any(
            term in model_name_lower for term in ["scam", "spam", "fraud", "phishing"]
        )
        return True
    except Exception as e:
        logger.info(f"[NLP] Transformer model '{target_model}' unavailable: {e}. Using multilingual contextual engine.")
        _pipeline = None
        return False


def _analyze_contextual_scam_signals(text: str) -> Tuple[float, List[str], Dict[str, List[str]]]:
    """Backwards-compatible wrapper around `analyze_multilingual_scam`."""
    res = analyze_multilingual_scam(text)
    return res["contextual_score"], res["phrases_found"], res["categories"]


def _classify_with_model(transcript: str) -> Dict[str, Any]:
    """Synchronous classification blending multilingual contextual analysis and TF-IDF ML."""
    model_loaded = _load_model()
    ctx = analyze_multilingual_scam(transcript)
    contextual_score = ctx["contextual_score"]
    phrases = ctx["phrases_found"]
    categories = ctx["categories"]
    detected_langs = ctx["detected_languages"]
    is_non_english = any(lang in ("hi", "hinglish") for lang in detected_langs)

    # Trained English TF-IDF scam model
    try:
        trained_result = predict_trained_scam(transcript)
        trained_probability = float(trained_result["scam_probability"])

        if contextual_score > 0:
            # High-confidence contextual rules (EN/HI/Hinglish) must never be diluted
            # by an English-only SMS TF-IDF model
            blended = round(0.60 * trained_probability + 0.40 * contextual_score, 4)
            final_prob = contextual_score if is_non_english else max(contextual_score, blended)
        else:
            # Guard against English bag-of-words false positives on protective/advisory
            # or benign banking/police mentions (e.g., "Never share your OTP...")
            if ctx["has_protective_context"] or ctx["has_benign_self_context"] or is_non_english:
                final_prob = 0.0
            else:
                # Only surface English ML-only signal when strong (>= 0.65)
                final_prob = trained_probability if trained_probability >= 0.65 else 0.0

        logger.info(
            f"[NLP] Langs={detected_langs}, Trained ML={trained_probability:.3f}, "
            f"Contextual={contextual_score:.3f}, Combined={final_prob:.3f}"
        )

        return {
            "scam_probability": final_prob,
            "ml_available": True,
            "label": "SCAM" if final_prob >= 0.50 else "SAFE",
            "scam_classification": score_to_classification(final_prob),
            "confidence": max(final_prob, round(1.0 - final_prob, 4)),
            "sentiment": None,
            "categories": list(categories.keys()),
            "matched_signals": phrases[:10],
            "detected_languages": detected_langs,
            "trained_model_probability": trained_probability,
            "contextual_probability": contextual_score,
            "urgency_breakdown": ctx["urgency_breakdown"],
        }
    except Exception as e:
        logger.warning(f"[NLP] Trained model unavailable: {e}. Using multilingual contextual engine.")

    sentiment_label: Optional[str] = None
    if model_loaded and _pipeline is not None:
        try:
            result = _pipeline(transcript[:512])[0]
            label = result["label"].upper()
            score = float(result["score"])
            sentiment_label = label

            if _IS_SCAM_SPECIFIC_MODEL:
                is_scam_label = label in ["SCAM", "SPAM", "FRAUD", "LABEL_1"]
                model_scam_prob = score if is_scam_label else 1.0 - score
                final_prob = max(contextual_score, round(0.6 * model_scam_prob + 0.4 * contextual_score, 4))
            else:
                if contextual_score > 0.35 and label == "NEGATIVE":
                    final_prob = round(min(contextual_score + 0.05 * score, 0.98), 4)
                else:
                    final_prob = contextual_score

            return {
                "scam_probability": final_prob,
                "ml_available": True,
                "label": "SCAM" if final_prob >= 0.50 else "SAFE",
                "scam_classification": score_to_classification(final_prob),
                "confidence": max(final_prob, round(1.0 - final_prob, 4)),
                "sentiment": sentiment_label,
                "categories": list(categories.keys()),
                "matched_signals": phrases[:10],
                "detected_languages": detected_langs,
                "urgency_breakdown": ctx["urgency_breakdown"],
            }
        except Exception as e:
            logger.error(f"[NLP] Model inference failed: {e}")

    final_prob = contextual_score
    return {
        "scam_probability": final_prob,
        "ml_available": False,
        "label": "SCAM" if final_prob >= 0.50 else "SAFE",
        "scam_classification": score_to_classification(final_prob),
        "confidence": max(final_prob, round(1.0 - final_prob, 4)),
        "sentiment": None,
        "categories": list(categories.keys()),
        "matched_signals": phrases[:10],
        "detected_languages": detected_langs,
        "urgency_breakdown": ctx["urgency_breakdown"],
    }


async def classify_scam(transcript: str) -> Dict[str, Any]:
    """Classify English, Hindi, Hinglish, or code-switched transcript for scam probability."""
    if not transcript or len(transcript.strip()) < 4:
        return {
            "scam_probability": 0.0,
            "ml_available": False,
            "label": "SAFE",
            "scam_classification": "Normal",
            "confidence": 1.0,
            "detected_languages": ["unknown"],
        }

    try:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(_executor, _classify_with_model, transcript),
            timeout=15.0,
        )
    except Exception as e:
        logger.error(f"[NLP] Classification fallback ({type(e).__name__}): {e}")
        ctx = analyze_multilingual_scam(transcript)
        score = ctx["contextual_score"]
        return {
            "scam_probability": score,
            "ml_available": False,
            "label": "SCAM" if score >= 0.50 else "SAFE",
            "scam_classification": score_to_classification(score),
            "confidence": max(score, round(1.0 - score, 4)),
            "detected_languages": ctx["detected_languages"],
            "urgency_breakdown": ctx["urgency_breakdown"],
        }
