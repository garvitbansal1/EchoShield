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

try:
    from faster_whisper import WhisperModel as _FasterWhisperModel
    _FASTER_MODEL = None
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    _FasterWhisperModel = None  # type: ignore
    _FASTER_MODEL = None
    FASTER_WHISPER_AVAILABLE = False

if not WHISPER_AVAILABLE and not FASTER_WHISPER_AVAILABLE:
    logger.warning("Neither faster-whisper nor openai-whisper installed. Local speech transcription will be unavailable.")


def _get_model():
    """Lazy load openai-whisper model with error handling."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None and WHISPER_AVAILABLE:
        model_size = os.getenv("WHISPER_MODEL", "base")
        logger.info(f"Loading Whisper model: {model_size}")
        _WHISPER_MODEL = whisper.load_model(model_size)
    return _WHISPER_MODEL


def _get_faster_model():
    """Lazy load CTranslate2 INT8 faster-whisper model for low-latency CPU transcription."""
    global _FASTER_MODEL
    if _FASTER_MODEL is None and FASTER_WHISPER_AVAILABLE:
        model_size = os.getenv("WHISPER_MODEL", "base")
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        threads = int(os.getenv("WHISPER_CPU_THREADS", str(min(8, os.cpu_count() or 4))))
        logger.info(f"Loading faster-whisper model: {model_size} ({compute_type}, threads={threads})")
        _FASTER_MODEL = _FasterWhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=threads,
        )
    return _FASTER_MODEL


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


_DEFAULT_WHISPER_PROMPT = (
    "OTP, UPI, KYC, Aadhaar, PAN, CBI, AnyDesk, बैंक, खाता, ओटीपी, केवाईसी, "
    "पुलिस, इंस्पेक्टर, शिकायत, कानूनी कार्रवाई, जेल, पैसे, डिजिटल अरेस्ट।"
)


def _transcribe_via_remote_api(
    audio_path: str, target_lang: Optional[str], init_prompt: str
) -> Optional[Dict[str, Any]]:
    """
    Optional cloud Whisper STT fallback (Groq / OpenAI) for serverless environments
    such as Vercel where local `openai-whisper` + `torch` exceed bundle limits.
    """
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if groq_key:
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        model_name = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
        api_key = groq_key
    elif openai_key:
        url = "https://api.openai.com/v1/audio/transcriptions"
        model_name = os.getenv("OPENAI_WHISPER_MODEL", "whisper-1")
        api_key = openai_key
    else:
        return None

    try:
        import httpx

        data: Dict[str, Any] = {"model": model_name, "response_format": "verbose_json"}
        if target_lang is not None:
            data["language"] = target_lang
        if init_prompt:
            data["prompt"] = init_prompt

        with open(audio_path, "rb") as audio_file:
            files = {"file": (os.path.basename(audio_path), audio_file, "application/octet-stream")}
            with httpx.Client(timeout=45.0) as client:
                resp = client.post(
                    url,
                    headers={"Authorization": f"Bearer {api_key}"},
                    data=data,
                    files=files,
                )
        if resp.status_code != 200:
            logger.warning(f"Remote Whisper API returned {resp.status_code}")
            return None

        payload = resp.json()
        transcript = _extract_transcript_from_whisper_result(payload)
        return {
            "transcript": transcript if transcript else "[No speech detected]",
            "language": str(payload.get("language", target_lang or "unknown")),
            "segments": payload.get("segments", []),
        }
    except Exception as e:
        logger.warning(f"Remote Whisper transcription fallback failed: {e}")
        return None


def _transcribe_via_faster_whisper(
    audio_path: str, target_lang: Optional[str], init_prompt: str
) -> Optional[Dict[str, Any]]:
    """Fast local CPU transcription using CTranslate2 INT8 faster-whisper."""
    if not FASTER_WHISPER_AVAILABLE:
        return None
    try:
        from app.ml.preprocessing import load_audio

        model = _get_faster_model()
        if model is None:
            return None

        # Decode with EchoShield's PyAV/soundfile loader (avoids PyAV>=19 metadata_errors incompatibility
        # inside faster_whisper.audio.decode_audio and supports WAV/MP3/M4A/OGG/WebM cleanly).
        audio_input, _, info_dict = load_audio(file_path=audio_path, target_sr=16000, normalize=False)
        target_audio: Any = audio_input if (audio_input is not None and info_dict.get("is_valid")) else audio_path

        # Avoid bloated mixed-script initial_prompt on CPU base models (can trigger slow decoder loops);
        # use task="translate" by default for faster-whisper so Hindi speech yields fast, clean English
        # (and English speech stays verbatim) in ~8-20s on CPU rather than phonetic gibberish.
        fw_task = os.getenv("FASTER_WHISPER_TASK", "translate").strip().lower() or "translate"
        kwargs: Dict[str, Any] = {
            "task": fw_task,
            "beam_size": 1,
            "vad_filter": True,
            "condition_on_previous_text": False,
        }
        if target_lang is not None:
            kwargs["language"] = target_lang

        segments_iter, info = model.transcribe(target_audio, **kwargs)
        kept = []
        raw_segments = []
        for seg in segments_iter:
            txt = str(getattr(seg, "text", "") or "").strip()
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            raw_segments.append({"text": txt, "no_speech_prob": no_speech})
            if txt and no_speech < 0.85:
                kept.append(txt)
        transcript = unicodedata.normalize("NFC", " ".join(kept).strip())
        detected_lang = str(getattr(info, "language", target_lang or "unknown") or "unknown")
        logger.info(f"faster-whisper transcribed {len(transcript)} chars (lang={detected_lang}) from {audio_path}")
        return {
            "transcript": transcript if transcript else "[No speech detected]",
            "language": detected_lang,
            "segments": raw_segments,
        }
    except Exception as e:
        logger.warning(f"faster-whisper transcription error: {e}")
        return None


def _transcribe_with_metadata_sync(audio_path: str) -> Dict[str, Any]:
    """Synchronous transcription returning transcript and detected language metadata."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 100:
        logger.warning(f"Audio file {audio_path} is missing or too small to transcribe.")
        return {"transcript": "", "language": "unknown", "segments": []}

    target_lang = _resolve_whisper_language()
    init_prompt = os.getenv("WHISPER_INITIAL_PROMPT", _DEFAULT_WHISPER_PROMPT).strip()

    if not WHISPER_AVAILABLE:
        if os.getenv("MOCK_TRANSCRIPTION", "false").lower() in ["true", "1"]:
            return {
                "transcript": _test_mock_transcription(),
                "language": "en",
                "segments": [],
            }
        fw_res = _transcribe_via_faster_whisper(audio_path, target_lang, init_prompt)
        if fw_res is not None:
            return fw_res
        remote = _transcribe_via_remote_api(audio_path, target_lang, init_prompt)
        if remote is not None:
            return remote
        return {
            "transcript": "[Transcription unavailable: Whisper not installed]",
            "language": "unknown",
            "segments": [],
        }

    try:
        model = _get_model()
        if model is None:
            return {"transcript": "", "language": "unknown", "segments": []}

        transcribe_kwargs: Dict[str, Any] = {
            "fp16": False,
            "task": "transcribe",
            "condition_on_previous_text": True,
        }
        if target_lang is not None:
            transcribe_kwargs["language"] = target_lang

        # Optional initial prompt to improve recognition of Indian banking/scam terms
        # without distorting normal speech. Only applied if explicitly configured or default.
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
