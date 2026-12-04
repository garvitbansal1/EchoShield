from typing import Dict, Any, List, Optional
from app.models.call_log import ThreatLevel
import logging

logger = logging.getLogger(__name__)


def classify_threat(
    deepfake_confidence: float,
    is_deepfake: bool,
    urgency_score: float,
    urgency_detected: bool,
    deepfake_verified: bool = False,
    tactics_detected: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Combine verified deepfake detection and conversational scam tactics into a threat assessment.

    Principles:
    1. Scam urgency/coercion is evaluated independently (`scam_language_score`).
    2. Voice authenticity is evaluated ONLY when `deepfake_verified` is True.
       An unverified or missing deepfake model is strictly isolated so it never
       inflates or dilutes the overall threat score.
    3. When deepfake detection is verified:
       - Verified AI voice + scam tactics escalates to CRITICAL.
       - Verified AI voice without scam tactics indicates automated IVR/TTS (capped at MEDIUM).
       - Verified natural human voice preserves the full scam-language score.
    """
    factors: List[str] = []

    # 1. Evaluate Scam-Language Detection independently
    scam_score = round(max(0.0, min(float(urgency_score), 1.0)), 4)
    if tactics_detected:
        factors.append(f"Scam tactics identified ({len(tactics_detected)}): {', '.join(tactics_detected)}")
    elif urgency_detected or scam_score >= 0.40:
        factors.append(f"Elevated scam urgency detected (score: {scam_score:.2f})")
    else:
        factors.append("No predatory scam tactics or coercion identified in transcript")

    # 2. Evaluate Voice Authenticity independently (only if verified)
    if not deepfake_verified:
        # Unverified model: isolate completely from threat calculation
        voice_status = "unverified"
        voice_score: Optional[float] = None
        combined = scam_score
        factors.append("Voice authenticity: unverified (deepfake detector checkpoint not loaded)")
    else:
        voice_status = "verified"
        voice_score = round(max(0.0, min(float(deepfake_confidence), 1.0)), 4)
        if is_deepfake and urgency_detected:
            # Synthetic voice combined with scam tactics = severe multi-vector attack
            combined = min(max(scam_score, 0.75) + 0.20, 1.0)
            factors.append(
                f"Escalation: Verified synthetic/deepfake voice ({voice_score:.2f}) "
                "used in conjunction with predatory scam tactics"
            )
        elif is_deepfake and not urgency_detected:
            # Synthetic voice in benign context (automated notification, IVR, TTS)
            combined = min(voice_score * 0.40, 0.45)
            factors.append(
                f"Synthetic voice detected ({voice_score:.2f}) without scam tactics "
                "(likely automated IVR / voice assistant)"
            )
        else:
            # Verified natural human voice: does not reduce human scammer risk
            combined = scam_score
            factors.append(f"Voice authenticity verified: natural speech (synthetic prob: {voice_score:.2f})")

    # 3. Determine Overall Scam Threat Level & Alerting Thresholds
    combined = round(max(0.0, min(combined, 1.0)), 4)

    if combined >= 0.80:
        level = ThreatLevel.CRITICAL
        classification = "Critical"
        alert_required = True
        factors.append("CRITICAL THREAT: Immediate interception or caller disconnection advised")
    elif combined >= 0.55:
        level = ThreatLevel.HIGH
        classification = "High Risk"
        alert_required = True
        factors.append("HIGH RISK: Likely fraudulent call. Caution and verification advised")
    elif combined >= 0.35:
        level = ThreatLevel.MEDIUM
        classification = "Suspicious"
        alert_required = False
        factors.append("MEDIUM: Suspicious indicators present. Proceed with caution")
    else:
        level = ThreatLevel.LOW
        classification = "Normal"
        alert_required = False
        factors.append("LOW: Standard conversational dialogue without imminent risk")

    logger.info(
        f"Threat classification: combined={combined:.3f}, scam={scam_score:.3f}, "
        f"level={level}, classification={classification}, alert={alert_required}, voice_status={voice_status}"
    )

    return {
        "overall_score": combined,
        "threat_level": level,
        "scam_classification": classification,
        "alert_required": alert_required,
        "threat_factors": factors,
        "scam_language_score": scam_score,
        "voice_authenticity_score": voice_score,
        "voice_authenticity_status": voice_status,
    }
