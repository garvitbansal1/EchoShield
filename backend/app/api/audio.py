import os
import asyncio
import tempfile
import logging
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException

from app.core.security import get_current_user, get_current_user_optional
from app.models.call_log import ThreatResult, VoiceDetectionResult
from app.services.transcription import transcribe_audio
from app.services.deepfake_detector import detect_deepfake
from app.services.scam_detector import detect_scam_tactics
from app.services.threat_classifier import classify_threat
from app.services.negotiator import generate_negotiator_strategy
from app.ml.audio_features import extract_audio_features, load_audio_data

logger = logging.getLogger(__name__)
router = APIRouter()

_ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg", ".webm", ".m4a", ".flac", ".aac"}


def _save_temp_audio(audio_bytes: bytes, filename: Optional[str]) -> str:
    original_name = filename or "audio.wav"
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in _ALLOWED_EXTENSIONS:
        ext = ".wav"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(audio_bytes)
        return tmp.name


def _merge_voice_fields(deepfake_result: dict, audio_features: dict) -> dict:
    """
    Merge supplementary acoustic metadata (e.g., robocall/IVR markers) while strictly
    preserving `deepfake_detector`'s verified/unverified status and decision.
    """
    is_verified = bool(deepfake_result.get("model_verified", False))
    detector_status = deepfake_result.get("detector_status", "verified" if is_verified else "unverified")

    if not is_verified or detector_status != "verified":
        return {
            "ai_voice_percentage": 0.0,
            "voice_type": deepfake_result.get("voice_type", "UNVERIFIED"),
            "pre_recorded_probability": 0.0,
            "pre_recorded_percentage": 0.0,
            "human_authenticity_percentage": 0.0,
            "voice_verdict": deepfake_result.get(
                "voice_verdict",
                "Voice authenticity unverified (no trained checkpoint loaded)",
            ),
            "acoustic_markers": deepfake_result.get("acoustic_markers", []),
        }

    ai_voice_pct = float(deepfake_result.get("ai_voice_percentage", 0.0))
    pre_rec_prob = float(deepfake_result.get("pre_recorded_probability", audio_features.get("pre_recorded_probability", 0.0)))
    pre_rec_pct = float(deepfake_result.get("pre_recorded_percentage", audio_features.get("pre_recorded_percentage", 0.0)))
    if deepfake_result.get("is_deepfake"):
        voice_type = "AI_GENERATED"
    elif pre_rec_prob >= 0.50:
        voice_type = "PRE_RECORDED"
    else:
        voice_type = deepfake_result.get("voice_type", "NATURAL_HUMAN")

    human_auth_pct = round(max(0.0, 100.0 - max(ai_voice_pct, pre_rec_pct)), 1)
    markers = list(deepfake_result.get("acoustic_markers") or audio_features.get("acoustic_markers") or [])

    return {
        "ai_voice_percentage": round(ai_voice_pct, 1),
        "voice_type": voice_type,
        "pre_recorded_probability": round(pre_rec_prob, 4),
        "pre_recorded_percentage": round(pre_rec_pct, 1),
        "human_authenticity_percentage": human_auth_pct,
        "voice_verdict": deepfake_result.get("voice_verdict", "Authentic Natural Human Voice"),
        "acoustic_markers": markers,
    }


@router.post("/stream-audio", response_model=ThreatResult)
async def stream_audio_chunk(
    audio: UploadFile = File(...),
    call_id: Optional[str] = Form(None),
    chunk_index: int = Form(0),
    caller_number: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None),
    current_user=Depends(get_current_user),
):
    """Receive audio chunk, transcribe, analyze, and return threat result."""
    from app.core.database import CallLog

    audio_bytes = await audio.read()
    if not audio_bytes or len(audio_bytes) < 44:
        raise HTTPException(status_code=400, detail="Empty or invalid audio data received")

    tmp_path = _save_temp_audio(audio_bytes, audio.filename)

    try:
        if not transcript or not transcript.strip():
            transcript, deepfake_result = await asyncio.gather(
                transcribe_audio(tmp_path),
                detect_deepfake(tmp_path, audio_bytes),
            )
        else:
            deepfake_result = await detect_deepfake(tmp_path, audio_bytes)

        if not transcript:
            transcript = "[Audio chunk received]"

        # Avoid duplicating heavy full-file acoustic extraction when deepfake_detector already scored it
        audio_features = {}
        voice_fields = _merge_voice_fields(deepfake_result, audio_features)

        scam_result = await detect_scam_tactics(transcript)

        threat = classify_threat(
            deepfake_confidence=deepfake_result["confidence"],
            is_deepfake=deepfake_result["is_deepfake"],
            urgency_score=scam_result["urgency_score"],
            urgency_detected=scam_result["urgency_detected"],
            deepfake_verified=deepfake_result.get("model_verified", False),
            tactics_detected=scam_result.get("tactics_detected"),
        )

        strategy = await generate_negotiator_strategy(transcript, threat["threat_level"])

        log = await CallLog.get(call_id) if call_id else None
        if not log:
            log = CallLog(user_id=str(current_user.id), caller_number=caller_number)

        log.transcript = ((log.transcript or "") + " " + transcript).strip()
        log.deepfake_confidence = deepfake_result["confidence"]
        log.is_deepfake = deepfake_result["is_deepfake"]
        log.urgency_score = scam_result["urgency_score"]
        log.urgency_detected = scam_result["urgency_detected"]
        log.urgency_phrases_found = scam_result["phrases_found"]
        log.overall_threat_score = threat["overall_score"]
        log.threat_level = threat["threat_level"]
        log.negotiator_strategy = strategy
        log.audio_chunks_received = getattr(log, "audio_chunks_received", 0) + 1
        log.alert_sent = threat["alert_required"]
        log.ai_voice_percentage = voice_fields["ai_voice_percentage"]
        log.voice_type = voice_fields["voice_type"]
        log.pre_recorded_probability = voice_fields["pre_recorded_probability"]
        log.voice_verdict = voice_fields["voice_verdict"]
        log.acoustic_markers = voice_fields["acoustic_markers"]

        try:
            await log.save()
        except Exception as e:
            logger.warning(f"Failed to save call log: {e}")

        return ThreatResult(
            call_log_id=str(log.id),
            transcript=transcript,
            is_deepfake=deepfake_result["is_deepfake"],
            deepfake_confidence=deepfake_result["confidence"],
            detector_status=deepfake_result.get("detector_status", "unverified"),
            model_name=deepfake_result.get("model_name", "none"),
            threshold=float(deepfake_result.get("threshold", 0.5)),
            windows_analyzed=int(deepfake_result.get("windows_analyzed", 0)),
            window_predictions=deepfake_result.get("window_predictions", []),
            suspicious_windows=deepfake_result.get("suspicious_windows", []),
            urgency_detected=scam_result["urgency_detected"],
            urgency_score=scam_result["urgency_score"],
            urgency_phrases_found=scam_result["phrases_found"],
            overall_threat_score=threat["overall_score"],
            scam_language_score=threat.get("scam_language_score", scam_result["urgency_score"]),
            scam_classification=threat.get("scam_classification", scam_result.get("scam_classification", "Normal")),
            detected_languages=scam_result.get("detected_languages", []),
            urgency_breakdown=scam_result.get("urgency_breakdown", {}),
            voice_authenticity_status=threat.get("voice_authenticity_status", "unverified"),
            threat_level=threat["threat_level"],
            negotiator_strategy=strategy,
            alert_required=threat["alert_required"],
            tactics_detected=scam_result.get("tactics_detected", []),
            threat_factors=threat.get("threat_factors", []),
            deepfake_verified=deepfake_result.get("model_verified", False),
            ai_voice_percentage=voice_fields["ai_voice_percentage"],
            pre_recorded_percentage=voice_fields["pre_recorded_percentage"],
            human_authenticity_percentage=voice_fields["human_authenticity_percentage"],
            voice_type=voice_fields["voice_type"],
            pre_recorded_probability=voice_fields["pre_recorded_probability"],
            voice_verdict=voice_fields["voice_verdict"],
            acoustic_markers=voice_fields["acoustic_markers"],
        )
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/analyze-audio", response_model=ThreatResult)
async def analyze_uploaded_audio(
    audio: UploadFile = File(...),
    caller_number: Optional[str] = Form(None),
    transcript: Optional[str] = Form(None),
    current_user=Depends(get_current_user),
):
    """Analyze a complete uploaded audio recording."""
    from app.core.database import CallLog

    audio_bytes = await audio.read()
    if not audio_bytes or len(audio_bytes) < 44:
        raise HTTPException(status_code=400, detail="Empty or invalid audio data received")

    tmp_path = _save_temp_audio(audio_bytes, audio.filename)

    try:
        if not transcript or not transcript.strip():
            transcript, deepfake_result = await asyncio.gather(
                transcribe_audio(tmp_path),
                detect_deepfake(tmp_path, audio_bytes),
            )
        else:
            deepfake_result = await detect_deepfake(tmp_path, audio_bytes)

        if not transcript:
            transcript = "[Audio recording received - acoustic analysis processed]"

        # deepfake_detector already computed verified acoustic probabilities, markers, and verdict
        audio_features = {}
        voice_fields = _merge_voice_fields(deepfake_result, audio_features)

        scam_result = await detect_scam_tactics(transcript)
        threat = classify_threat(
            deepfake_confidence=deepfake_result["confidence"],
            is_deepfake=deepfake_result["is_deepfake"],
            urgency_score=scam_result["urgency_score"],
            urgency_detected=scam_result["urgency_detected"],
            deepfake_verified=deepfake_result.get("model_verified", False),
            tactics_detected=scam_result.get("tactics_detected"),
        )
        strategy = await generate_negotiator_strategy(transcript, threat["threat_level"])

        log = CallLog(
            user_id=str(current_user.id),
            caller_number=caller_number,
            transcript=transcript,
            deepfake_confidence=deepfake_result["confidence"],
            is_deepfake=deepfake_result["is_deepfake"],
            urgency_score=scam_result["urgency_score"],
            urgency_detected=scam_result["urgency_detected"],
            urgency_phrases_found=scam_result["phrases_found"],
            overall_threat_score=threat["overall_score"],
            threat_level=threat["threat_level"],
            negotiator_strategy=strategy,
            audio_chunks_received=1,
            alert_sent=threat["alert_required"],
            ai_voice_percentage=voice_fields["ai_voice_percentage"],
            pre_recorded_percentage=voice_fields["pre_recorded_percentage"],
            human_authenticity_percentage=voice_fields["human_authenticity_percentage"],
            voice_type=voice_fields["voice_type"],
            pre_recorded_probability=voice_fields["pre_recorded_probability"],
            voice_verdict=voice_fields["voice_verdict"],
            acoustic_markers=voice_fields["acoustic_markers"],
        )
        try:
            await log.insert()
        except Exception as e:
            logger.warning(f"Failed to insert call log: {e}")

        return ThreatResult(
            call_log_id=str(log.id),
            transcript=transcript,
            is_deepfake=deepfake_result["is_deepfake"],
            deepfake_confidence=deepfake_result["confidence"],
            detector_status=deepfake_result.get("detector_status", "unverified"),
            model_name=deepfake_result.get("model_name", "none"),
            threshold=float(deepfake_result.get("threshold", 0.5)),
            windows_analyzed=int(deepfake_result.get("windows_analyzed", 0)),
            window_predictions=deepfake_result.get("window_predictions", []),
            suspicious_windows=deepfake_result.get("suspicious_windows", []),
            urgency_detected=scam_result["urgency_detected"],
            urgency_score=scam_result["urgency_score"],
            urgency_phrases_found=scam_result["phrases_found"],
            overall_threat_score=threat["overall_score"],
            scam_language_score=threat.get("scam_language_score", scam_result["urgency_score"]),
            scam_classification=threat.get("scam_classification", scam_result.get("scam_classification", "Normal")),
            detected_languages=scam_result.get("detected_languages", []),
            urgency_breakdown=scam_result.get("urgency_breakdown", {}),
            voice_authenticity_status=threat.get("voice_authenticity_status", "unverified"),
            threat_level=threat["threat_level"],
            negotiator_strategy=strategy,
            alert_required=threat["alert_required"],
            tactics_detected=scam_result.get("tactics_detected", []),
            threat_factors=threat.get("threat_factors", []),
            deepfake_verified=deepfake_result.get("model_verified", False),
            ai_voice_percentage=voice_fields["ai_voice_percentage"],
            pre_recorded_percentage=voice_fields["pre_recorded_percentage"],
            human_authenticity_percentage=voice_fields["human_authenticity_percentage"],
            voice_type=voice_fields["voice_type"],
            pre_recorded_probability=voice_fields["pre_recorded_probability"],
            voice_verdict=voice_fields["voice_verdict"],
            acoustic_markers=voice_fields["acoustic_markers"],
        )
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


@router.post("/detect-voice", response_model=VoiceDetectionResult)
async def detect_voice_authenticity_endpoint(
    audio: UploadFile = File(...),
    current_user=Depends(get_current_user_optional),
):
    """
    Test whether audio is AI-generated (voice clone/TTS synthetic),
    pre-recorded (automated robocall/IVR), or authentic natural human voice.
    """
    audio_bytes = await audio.read()
    if not audio_bytes or len(audio_bytes) < 44:
        raise HTTPException(status_code=400, detail="Empty or invalid audio data received")

    tmp_path = _save_temp_audio(audio_bytes, audio.filename)

    try:
        deepfake_result = await detect_deepfake(tmp_path, audio_bytes)
        voice_fields = _merge_voice_fields(deepfake_result, {})
        duration = float(deepfake_result.get("duration_seconds", 0.0) or 0.0)
        sr = int(deepfake_result.get("sample_rate", 16000) or 16000)

        is_ai = bool(deepfake_result.get("is_deepfake", False))
        is_pr = bool(voice_fields["voice_type"] == "PRE_RECORDED" or voice_fields["pre_recorded_percentage"] >= 50.0)

        return VoiceDetectionResult(
            is_ai_generated=is_ai,
            is_pre_recorded=is_pr,
            voice_type=voice_fields["voice_type"],
            ai_voice_percentage=voice_fields["ai_voice_percentage"],
            pre_recorded_percentage=voice_fields["pre_recorded_percentage"],
            human_authenticity_percentage=voice_fields["human_authenticity_percentage"],
            voice_verdict=voice_fields["voice_verdict"],
            acoustic_markers=voice_fields["acoustic_markers"],
            deepfake_confidence=float(deepfake_result.get("confidence", 0.0)),
            deepfake_verified=bool(deepfake_result.get("model_verified", False)),
            detector_status=deepfake_result.get("detector_status", "unverified"),
            model_name=deepfake_result.get("model_name", "none"),
            threshold=float(deepfake_result.get("threshold", 0.5)),
            windows_analyzed=int(deepfake_result.get("windows_analyzed", 0)),
            window_predictions=deepfake_result.get("window_predictions", []),
            suspicious_windows=deepfake_result.get("suspicious_windows", []),
            duration_seconds=round(duration, 2),
            sample_rate=sr if sr > 0 else 16000,
            details=deepfake_result.get("metrics", {}),
        )
    finally:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
