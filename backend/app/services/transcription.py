"""
EchoShield Speech Transcription Service (OpenAI Whisper).

Supports automatic language detection across English, Hindi (Devanagari), and
Hindi-English code-switched audio without forcing translation to English or
stripping non-ASCII scam keywords.
"""

from __future__ import annotations

import os
import unicodedata
import logging
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=2)

try:
    import whisper
    _WHISPER_MODEL = None
    WHISPER_AVAILABLE = True
except ImportError:
    whisper = None  # type: ignore
    _WHISPER_MODEL = None
    WHISPER_AVAILABLE = False
    logger.warning("openai-whisper not installed. Speech transcription will be unavailable.")


def _get_model():
    """Lazy load Whisper model with error handling."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None and WHISPER_AVAILABLE:
        model_size = os.getenv("WHISPER_MODEL", "base")
        logger.info(f"Loading Whisper model: {model_size}")
        _WHISPER_MODEL = whisper.load_model(model_size)
    return _WHISPER_MODEL


def _resolve_whisper_language() -> Optional[str]:
    """
    Resolve Whisper language setting.
    Defaults to auto-detect (`None`) so Hindi, English, and Hinglish audio are
    transcribed in their spoken language rather than forced into `language='en'`.
    """
    lang = os.getenv("WHISPER_LANGUAGE", "auto").strip().lower()
    if not lang or lang in ("auto", "none", "detect"):
        return None
    return lang


def _extract_transcript_from_whisper_result(result: Dict[str, Any]) -> str:
    """
    Extract and NFC-normalize the original Whisper transcript, preserving Hindi
    Devanagari script and code-switched English words while filtering pure
    no-speech hallucinations.
    """
    if not isinstance(result, dict):
        return ""

    segments = result.get("segments")
    if isinstance(segments, list) and segments:
        kept_parts = []
        for seg in segments:
            seg_text = str(seg.get("text", "")).strip()
            no_speech_prob = float(seg.get("no_speech_prob", 0.0) or 0.0)
            if seg_text and no_speech_prob < 0.85:
                kept_parts.append(seg_text)
        raw_text = " ".join(kept_parts).strip()
        if not raw_text:
            raw_text = str(result.get("text", "")).strip()
    else:
        raw_text = str(result.get("text", "")).strip()

    if not raw_text:
        return ""

    return unicodedata.normalize("NFC", raw_text)


def _transcribe_with_metadata_sync(audio_path: str) -> Dict[str, Any]:
    """Synchronous transcription returning transcript and detected language metadata."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 100:
        logger.warning(f"Audio file {audio_path} is missing or too small to transcribe.")
        return {"transcript": "", "language": "unknown", "segments": []}

    if not WHISPER_AVAILABLE:
        if os.getenv("MOCK_TRANSCRIPTION", "false").lower() in ["true", "1"]:
            return {
                "transcript": _test_mock_transcription(),
                "language": "en",
                "segments": [],
            }
        return {
            "transcript": "[Transcription unavailable: Whisper not installed]",
            "language": "unknown",
            "segments": [],
        }

    try:
        model = _get_model()
        if model is None:
            return {"transcript": "", "language": "unknown", "segments": []}

        target_lang = _resolve_whisper_language()
        transcribe_kwargs: Dict[str, Any] = {
            "fp16": False,
            "task": "transcribe",
            "condition_on_previous_text": True,
        }
        if target_lang is not None:
            transcribe_kwargs["language"] = target_lang

        # Optional initial prompt to improve recognition of Indian banking/scam terms
        # without distorting normal speech. Only applied if explicitly configured or default.
        init_prompt = os.getenv(
            "WHISPER_INITIAL_PROMPT",
            "OTP, UPI, KYC, Aadhaar, PAN, CBI, AnyDesk, बैंक, खाता, ओटीपी, केवाईसी, पुलिस, डिजिटल अरेस्ट।",
        ).strip()
        if init_prompt:
            transcribe_kwargs["initial_prompt"] = init_prompt

        result = model.transcribe(audio_path, **transcribe_kwargs)
        transcript = _extract_transcript_from_whisper_result(result)
        detected_lang = str(result.get("language", target_lang or "unknown"))

        logger.info(
            f"Transcribed {len(transcript)} chars (lang={detected_lang}) from {audio_path}"
        )
        return {
            "transcript": transcript if transcript else "[No speech detected]",
            "language": detected_lang,
            "segments": result.get("segments", []),
        }
    except Exception as e:
        logger.error(f"Whisper transcription error: {e}")
        return {"transcript": "", "language": "unknown", "segments": []}


def _transcribe_sync(audio_path: str) -> str:
    """Synchronous transcription using Whisper (returns transcript string)."""
    return _transcribe_with_metadata_sync(audio_path)["transcript"]


async def transcribe_audio(audio_path: str) -> str:
    """Transcribe audio file to text using OpenAI Whisper (async-safe)."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 100:
        return ""

    try:
        loop = asyncio.get_event_loop()
        transcript = await asyncio.wait_for(
            loop.run_in_executor(_executor, _transcribe_sync, audio_path),
            timeout=60.0,
        )
        return transcript
    except asyncio.TimeoutError:
        logger.error(f"Transcription timeout on {audio_path}")
        return ""
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return ""


async def transcribe_audio_with_metadata(audio_path: str) -> Dict[str, Any]:
    """Transcribe audio file and return transcript alongside detected language metadata."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 100:
        return {"transcript": "", "language": "unknown", "segments": []}

    try:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(_executor, _transcribe_with_metadata_sync, audio_path),
            timeout=60.0,
        )
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        return {"transcript": "", "language": "unknown", "segments": []}


def _test_mock_transcription() -> str:
    """Deterministic mock transcription solely for explicit unit test mock mode."""
    return "This is a simulated incoming phone call for test verification."
