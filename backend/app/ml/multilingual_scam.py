"""
Multilingual Contextual Scam & Urgency Detection Engine (English, Hindi Devanagari, Hinglish).

Evaluates conversational intent and tactic co-occurrence rather than raw keyword hits:
  - Supports English, Devanagari Hindi, Romanized Hindi (Hinglish), and code-switched dialogue
  - Uses Devanagari-safe Unicode boundaries (handling vowel matras/anusvara cleanly)
  - Discounts protective/advisory sentences ("never share your OTP", "अपना ओटीपी किसी को मत बताना")
    and benign everyday mentions ("waiting for my OTP", "went to the bank")
  - Computes granular urgency sub-scores and 4-tier classification:
    Normal (<0.35), Suspicious (0.35-0.54), High Risk (0.55-0.79), Critical (>=0.80)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Any, List, Tuple

# Unicode-aware word boundaries safe for both Latin and Devanagari combining marks
_L = r"(?<![A-Za-z0-9\u0900-\u097F])"
_R = r"(?![A-Za-z0-9\u0900-\u097F])"


def _u(pattern: str) -> str:
    """Wrap a pattern with Latin/Devanagari-safe boundaries when desired."""
    return f"{_L}{pattern}{_R}"


def normalize_multilingual_text(text: str) -> str:
    """Normalize Unicode NFC and collapse excessive whitespace without stripping Devanagari."""
    if not text:
        return ""
    nfc = unicodedata.normalize("NFC", text)
    cleaned = re.sub(r"\s+", " ", nfc).strip()
    return cleaned


def detect_script_languages(text: str) -> List[str]:
    """Identify presence of Devanagari Hindi, English, or Hinglish tokens."""
    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    hinglish_markers = bool(
        re.search(
            r"\b(aapka|aapko|apna|turant|abhi|jaldi|fauran|batao|bataiye|bhejo|karo|kijiye|"
            r"nahi|nahin|mat|warna|khata|paise|rupaye|giraftar|kisi ko|ghar walon|"
            r"ho jayega|ho gaya|bol raha|karna hoga|bhai|haan)\b",
            text,
            re.IGNORECASE,
        )
    )
    langs: List[str] = []
    if has_deva:
        langs.append("hi")
    if hinglish_markers:
        langs.append("hinglish")
    if has_latin and not (hinglish_markers and not re.search(r"\b(the|your|will|please|officer|account|immediately|warrant)\b", text, re.IGNORECASE)):
        langs.append("en")
    return langs or ["unknown"]


# ─── Protective / Benign Context Filters ───────────────────────────────────────

_PROTECTIVE_ADVISORY_PATTERNS = [
    re.compile(
        r"\b(never|don'?t|do\s+not|should\s+not|must\s+not)\s+(ever\s+)?"
        r"(share|give|tell|reveal|disclose|send|read\s+back)\b.*\b"
        r"(otp|one[- ]time\s+password|pin|upi\s+pin|cvv|password|passcode|card\s+details|aadhaar|pan)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(bank|rbi|police|sbi|hdfc|icici|government|officials?)\s+"
        r"(never|will\s+never|do\s+not|don'?t)\s+(ask|call|request|demand)\b.*\b"
        r"(otp|pin|password|cvv|money|transfer|anydesk)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(ओटीपी|पिन|पासवर्ड|सीवीवी|यूपीआई पिन).{0,45}"
        r"(किसी को|कभी).{0,25}(मत|नहीं|ना).{0,20}(बता|दे|शेयर)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(बैंक|पुलिस|आरबीआई|सरकार).{0,35}(कभी|नहीं).{0,25}(ओटीपी|पिन|पासवर्ड).{0,25}(मांग|पूछ)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(otp|pin|upi\s+pin|mpin|password|cvv)\b.{0,45}"
        r"\b(kisi\s+ko|kabhi|never)\b.{0,25}\b(mat|nahi|nahin|na)\b.{0,20}"
        r"\b(batana|batao|bataiye|dena|do|share|bhejna)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(bank|rbi|police|sbi)\b.{0,30}\b(kabhi|never)\b.{0,25}\b(otp|pin|password)\b.{0,20}\b(nahi|nahin)\s*(mangt|puchht)",
        re.IGNORECASE,
    ),
]

# Active unnegated demands addressed to the listener override protective-clause suppression
# when a scammer mixes an explicit credential ask with "don't tell anyone" secrecy.
_UNNEGATED_EXTRACTION_RE = re.compile(
    r"(बताओ|बताइए|बताएं|बतायें|भेजो|भेजिए|दीजिए"
    r"|\b(?:batao|bataiye|bhejo|tell\s+me|give\s+me|send\s+me|read\s+back|provide\s+your)\b)",
    re.IGNORECASE,
)
_NEGATION_PREFIX_RE = re.compile(
    r"(?:मत|नहीं|ना|\bmat|\bnahi|\bnahin|\bna|\bnever|\bdon'?t|\bdo\s+not)\s*$",
    re.IGNORECASE,
)

_BENIGN_SELF_ACTION_PATTERNS = [
    re.compile(
        r"\b(i\s+(am\s+)?(waiting|checking|logging|trying)|haven'?t\s+received|didn'?t\s+(get|receive)|"
        r"did\s+not\s+(get|receive)|not\s+received)\b.{0,40}\b(otp|verification\s+code|one[- ]time\s+password)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(i\s+(went|am\s+going|need\s+to\s+go)|visiting|called|near|outside)\s+(to\s+)?(the\s+)?(bank|branch|atm|police\s+station)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(saw|met|spoke\s+to)\s+(a\s+)?(police\s+officer|traffic\s+police|bank\s+manager)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(मेरा|मुझे).{0,25}(ओटीपी|otp).{0,25}(नहीं आया|नहीं मिला|आया नहीं|इंतजार)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(mera|mujhe)\b.{0,25}\b(otp)\b.{0,25}\b(nahi\s+aaya|nahin\s+aaya|nahi\s+mila|aa\s+raha)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(मैं|हम).{0,20}(बैंक|एटीएम|थाने).{0,20}(जा रहा|जा रही|गया था|गई थी)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(main|hum)\b.{0,20}\b(bank|atm)\b.{0,20}\b(ja\s+raha|ja\s+rahi|gaya\s+tha|karne)\b",
        re.IGNORECASE,
    ),
]


# ─── Multilingual Intent & Tactic Categories ──────────────────────────────────
# Each entry: (compiled_regex, severity_weight, human_readable_tactic_name)

_RAW_CATEGORY_PATTERNS: Dict[str, List[Tuple[str, float, str]]] = {
    "CREDENTIAL_HARVESTING": [
        # English action-directed credential extraction (does NOT fire on bare noun "OTP")
        (
            r"\b(?:provide|give(?:\s+me)?|share|tell(?:\s+me)?|read(?:\s+back)?|send|confirm|enter|verify|type)\s+"
            r"(?:me\s+)?(?:(?:your|the|that|this)\s+)?(?:full\s+)?(?:6[- ]digit\s+)?(?:one[- ]time\s+password|otp|verification\s+code|"
            r"upi\s+pin|m-?pin|atm\s+pin|pin|cvv|password|passcode|credit\s+card|debit\s+card|card\s+number|"
            r"routing\s+number|bank\s+account(?:\s+number)?|social\s+security\s+number|ssn|aadhaar|pan\s+card)\b",
            0.88,
            "Credential / OTP Harvesting",
        ),
        (
            r"\b(?:read\s+back|what\s+is)\s+(?:the\s+)?(?:6[- ]digit\s+)?(?:otp|verification\s+code|one[- ]time\s+password)\b",
            0.88,
            "MFA / OTP Harvesting",
        ),
        # Devanagari Hindi credential / OTP / Aadhaar / PAN extraction
        (
            r"(?:ओटीपी|वन\s*टाइम\s*पासवर्ड|otp)\s*(?:नंबर\s*)?(?:बता(?:ओ|इए|एं|ना|यें)|भेज(?:ो|िए|ें)|द(?:ो|ीजिए)|शेयर\s*कर(?:ो|ें|िए)|डाल(?:ो|िए|ें)|कन्फर्म\s*कर(?:ो|ें))",
            0.90,
            "MFA / OTP Harvesting (Hindi)",
        ),
        (
            r"(?:अपना|आपका)\s*(?:ओटीपी|यूपीआई\s*पिन|एटीएम\s*पिन|पिन|सीवीवी|पासवर्ड|आधार(?:\s*नंबर|\s*कार्ड)?|पैन(?:\s*नंबर|\s*कार्ड)?|खाता\s*नंबर|कार्ड\s*नंबर|बैंक\s*डिटेल्स)\s*"
            r"(?:बता(?:ओ|इए|एं|यें)|भेज(?:ो|िए|ें)|द(?:ो|ीजिए)|शेयर\s*कर(?:ो|ें)|डाल(?:ो|िए)|वेरीफाई\s*कर(?:ो|ें)|अपडेट\s*कर(?:ो|ें))",
            0.90,
            "Credential / Identity Harvesting (Hindi)",
        ),
        (
            r"(?:ओटीपी|पिन|सीवीवी|पासवर्ड|आधार\s*नंबर|पैन\s*कार्ड)\s*(?:और\s*(?:ओटीपी|पिन|सीवीवी|पासवर्ड|आधार\s*नंबर|पैन\s*कार्ड)\s*)?(?:बता(?:ओ|इए|एं|यें)|भेज(?:ो|िए)|द(?:ो|ीजिए))",
            0.88,
            "Credential / OTP Harvesting (Hindi)",
        ),
        # Hinglish (Romanized Hindi) credential / OTP / UPI PIN / Aadhaar / PAN extraction
        (
            r"\b(?:otp|one[- ]time\s+password|upi\s*pin|atm\s*pin|m-?pin|pin|cvv|password|passcode|code|"
            r"aadha?ar(?:\s*number|\s*card)?|pan(?:\s*number|\s*card)?|account\s+number|card\s+number|bank\s+details)\s+"
            r"(?:aur\s+(?:otp|upi\s*pin|pin|cvv|password|aadha?ar(?:\s*number|\s*card)?|pan(?:\s*number|\s*card)?)\s+)?"
            r"(?:bata(?:o|iye|ye|yen|na)|bhej(?:o|iye)|de\s*do|do|dijiye|share\s*kar(?:o|iye)|enter\s*kar(?:o|iye)|daal(?:o|iye)|verify\s*kar(?:o|iye)|confirm\s*kar(?:o|iye))\b",
            0.90,
            "Credential / OTP Harvesting (Hinglish)",
        ),
        (
            r"\b(?:bata(?:o|iye|ye)|bhej(?:o|iye)|share\s*kar(?:o|iye)|enter\s*kar(?:o|iye))\s+"
            r"(?:apna\s+|aapka\s+|the\s+)?(?:otp|upi\s*pin|m-?pin|pin|cvv|password|aadha?ar|pan)\b",
            0.88,
            "Credential / OTP Harvesting (Hinglish)",
        ),
    ],
    "ACCOUNT_KYC_THREAT": [
        # English account/KYC/SIM threats
        (
            r"\byour\s+(?:bank\s+|savings\s+|credit\s+)?(?:account|card|sim|upi|social\s+security\s+number)\s+"
            r"(?:will\s+be|has\s+been|is\s+being)\s+(?:blocked|suspended|closed|terminated|frozen|deactivated)\b",
            0.86,
            "Account Threat / Freeze",
        ),
        (
            r"\b(?:kyc|aadhaar|pan)\s+(?:has\s+)?(?:expired|pending|incomplete|suspended|not\s+updated|verification\s+failed)\b",
            0.72,
            "Fake KYC / ID Verification Threat",
        ),
        (
            r"\b(?:update|complete|verify)\s+(?:your\s+)?(?:kyc|pan|aadhaar)\s+(?:immediately|today|urgently|now|to\s+avoid)\b",
            0.80,
            "Fake KYC / ID Verification Threat",
        ),
        # Devanagari Hindi account / KYC / Aadhaar / PAN / SIM threats
        (
            r"(?:आपका\s*)?(?:बैंक\s*)?(?:खाता|अकाउंट|सिम|कार्ड|यूपीआई|एटीएम)\s*(?:आज\s*(?:ही|रात)\s*)?(?:बंद|ब्लॉक|फ्रीज|सस्पेंड|रद्द|निष्क्रिय)\s*हो\s*(?:जाएगा|जाएगी|रहा\s*है|गया\s*है)",
            0.88,
            "Account Threat / Freeze (Hindi)",
        ),
        (
            r"(?:केवाईसी|kyc)\s*(?:अपडेट|वेरिफिकेशन|वेरीफाई|पूरा|लिंक|पेंडिंग|रद्द|एक्सपायर)\s*(?:कर(?:ें|ो|ना|वाने)|हो\s*गया|है)",
            0.75,
            "Fake KYC Verification (Hindi)",
        ),
        (
            r"(?:आधार|पैन(?:\s*कार्ड)?)\s*(?:कार्ड\s*)?(?:लिंक|अपडेट|वेरीफाई|बंद|सस्पेंड|ब्लॉक)\s*(?:नहीं\s*है|कर(?:ें|ो|ना)|हो\s*जाएगा)",
            0.75,
            "Aadhaar / PAN Verification Threat (Hindi)",
        ),
        # Hinglish account / KYC / Aadhaar / PAN / SIM threats
        (
            r"\b(?:aapka|apka|your)\s+(?:bank\s+)?(?:account|khata|sim|card|upi|atm)\s+"
            r"(?:[\w\s]{0,20})?(?:band|block|freeze|suspend|deactivate|close)\s+(?:ho\s+(?:jayega|jaega|jayegi|raha\s+hai|gaya\s+hai)|kar\s+diya\s+jayega)\b",
            0.88,
            "Account Threat / Freeze (Hinglish)",
        ),
        (
            r"\b(?:kyc|aadha?ar|pan(?:\s*card)?)\s+(?:expire|pending|suspend|band|block|incomplete|update|verify|link)\s*"
            r"(?:ho\s+gaya\s+hai|hai|kar(?:o|iye|na\s+hoga|wana\s+hoga)|karein)?\b",
            0.72,
            "Fake KYC / ID Verification (Hinglish)",
        ),
    ],
    "AUTHORITY_DIGITAL_ARREST": [
        # English legal / authority coercion
        (r"\b(?:you\s+will\s+be\s+arrested|warrant\s+(?:has\s+been\s+issued|out\s+for\s+your\s+arrest)|digital\s+arrest)\b", 0.92, "Legal Intimidation / Digital Arrest"),
        (r"\b(?:irs|internal\s+revenue\s+service|customs|narcotics|enforcement\s+directorate|cyber\s+crime|cbi)\b.{0,60}\b(?:arrest|warrant|case|lawsuit|legal\s+action|money\s+laundering|parcel|drugs|owe|debt)\b", 0.90, "Government / Police Impersonation"),
        (r"\b(?:police|federal\s+marshals?|officers?)\s+will\s+be\s+dispatched\b", 0.90, "Legal Intimidation"),
        (r"\b(?:inspector|sub[- ]?inspector|police\s+officer|cbi\s+officer)\b.{0,55}\b(?:speaking|calling|police\s+(?:station|department)|case|complaint|file)\b", 0.85, "Government / Police Impersonation"),
        (r"\b(?:i\s+am|this\s+is)\b.{0,30}\b(?:inspector|police\s+officer)\b.{0,35}\b(?:from\s+(?:the\s+)?police\s+(?:station|department)|speaking|calling)\b", 0.88, "Government / Police Impersonation"),
        (r"\b(?:(?:have\s+to|can|will)\s+go\s+to|sent\s+to)\s+(?:the\s+)?(?:jail|prison)\b|\blegal\s+action\s+against\s+you\b", 0.88, "Legal Intimidation"),
        # Devanagari Hindi Police / CBI / ED / Customs / Digital Arrest
        (r"डिजिटल\s*अरेस्ट", 0.95, "Digital Arrest Scam (Hindi)"),
        (
            r"(?:पुलिस|सीबीआई|क्राइम\s*ब्रांच|साइबर\s*(?:क्राइम|सेल)|कस्टम|नारकोटिक्स|ईडी|इनकम\s*टैक्स|आरबीआई|अदालत|कोर्ट)\s*"
            r"(?:से\s*बोल\s*रहा|विभाग\s*से|अधिकारी|इंस्पेक्टर|का\s*(?:केस|नोटिस|वारंट)|द्वारा)",
            0.85,
            "Police / CBI / Gov Impersonation (Hindi)",
        ),
        (
            r"(?:मैं\s*)?(?:इंस्पेक्टर|सब[- ]?इंस्पेक्टर|अधिकारी|ऑफिसर|डीएसपी|एसपी|एसीपी|कमिश्रर).{0,40}"
            r"(?:बोल\s*रहा|पुलिस\s*विभाग|विभाग\s*से|से\s*बात\s*कर\s*रहा)",
            0.88,
            "Police / Officer Impersonation (Hindi)",
        ),
        (
            r"(?:गिरफ्तार(?:ी)?|वारंट\s*(?:जारी|निकला)|एफआईआर|केस\s*दर्ज|(?:गंभीर\s*)?शिकायत\s*दर्ज|"
            r"जांच\s*के\s*दायरे\s*में|मनी\s*लॉन्ड्रिंग|अवैध\s*पार्सल|ड्रग्स\s*पार्सल|"
            r"(?:पुलिस\s*स्टेशन|थाने)\s*(?:बुलाया\s*जा\s*सकता|आना\s*होगा)|"
            r"कानूनी\s*कार्रवाई\s*(?:हो\s*सकती|शुरू|की\s*जाएगी)|आपके\s*खिलाफ\s*कार्रवाई|"
            r"(?:लंबे\s*समय\s*तक\s*)?जेल\s*(?:में\s*(?:भी\s*)?जाना\s*पड़\s*सकता|जाना|भेज))",
            0.90,
            "Legal Intimidation / Warrant & Jail Threat (Hindi)",
        ),
        # Hinglish Police / CBI / ED / Customs / Digital Arrest
        (
            r"\bdigital\s+arrest\b",
            0.95,
            "Digital Arrest Scam (Hinglish)",
        ),
        (
            r"\b(?:police|cbi|crime\s+branch|cyber\s*(?:crime|cell)|customs?|narcotics|ed|enforcement\s+directorate|income\s+tax|court|judge|inspector)\b"
            r".{0,55}\b(?:bol\s+raha|police\s+vibhag|department\s+se|case|fir|warrant|notice|investigation|money\s+laundering|parcel|drugs|arrest|giraftar)\b",
            0.90,
            "Police / CBI / Gov Impersonation (Hinglish)",
        ),
        (
            r"\b(?:arrest\s+warrant|non[- ]bailable\s+warrant|giraftar(?:i)?|fir\s+darj|shikayat\s+darj|case\s+register(?:ed)?|"
            r"kanooni\s+karwai|karwai\s+ho\s+sakti|police\s+station\s+bulaya|jail\s+(?:mein\s+)?jana\s+pad\s+sakta|money\s+laundering|illegal\s+parcel)\b",
            0.90,
            "Legal Intimidation (Hinglish)",
        ),
    ],
    "FINANCIAL_COERCION": [
        # English financial extraction
        (r"\b(?:send\s+money\s+immediately|you\s+(?:will|must|have\s+to)\s+send\s+(?:us\s+|me\s+)?money|send\s+(?:us\s+)?money\s+(?:today|urgently|right\s+now)|transfer\s+funds?\s+now|wire\s+transfer|zelle\s+payment|safe\s+wallet|safe\s+account)\b", 0.90, "Urgent Financial Coercion"),
        (r"\b(?:go\s+to\s+a\s+bitcoin\s+atm|(?:bitcoin|crypto)\s+(?:atm|kiosk|deposit)|withdraw\s+cash\s+and\s+deposit)\b", 0.95, "Cryptocurrency Extraction"),
        (r"\b(?:gift\s+card|google\s+play|itunes|apple\s+gift|target\s+card|steam\s+card)\s+(?:payment|pay|code)\b", 0.90, "Gift Card Demands"),
        # Devanagari Hindi financial coercion & UPI demands
        (
            r"(?:तुरंत|अभी|फौरन|जल्द\s*से\s*जल्द|जल्दी|इसी\s*वक्त|हमारे\s*पास).{0,35}(?:पैसे|रुपये|राशि|पेमेंट|अमाउंट|रकम).{0,25}"
            r"(?:भेज(?:ो|िए|ें|ने\s*होंगे|ने\s*पड़ेंगे|दें|दो|दीजिए)|ट्रांसफर\s*कर(?:ो|ें|िए|ने\s*होंगे|दें|दीजिए)|जमा\s*कर(?:ो|ें|िए|ने\s*होंगे|दें|दीजिए)|द(?:ो|ीजिए|ेने\s*होंगे)|पे\s*कर(?:ो|ें))",
            0.92,
            "Urgent Financial Coercion (Hindi)",
        ),
        (
            r"(?:यूपीआई|पेटीएम|फोनपे|गूगल\s*पे|बैंक\s*खाते)\s*(?:पर|पे|से|आईडी\s*पर).{0,30}(?:पैसे\s*भेज|पेमेंट\s*कर|ट्रांसफर\s*कर|रिक्वेस्ट\s*(?:अप्रूव|एक्सेप्ट)\s*कर|पिन\s*डाल)",
            0.88,
            "UPI / Instant Payment Pressure (Hindi)",
        ),
        (
            r"(?:जमानत|जुर्माना|सेटलमेंट|क्लीयरेंस|सुरक्षा\s*राशि|वेरिफिकेशन\s*अमाउंट)\s*(?:के\s*लिए\s*)?(?:पैसे|रुपये|फीस|राशि)?\s*(?:भेज|जमा|ट्रांसफर|देना\s*होगा)",
            0.90,
            "Coercive Fine / Bail Demand (Hindi)",
        ),
        # Hinglish financial coercion & UPI demands
        (
            r"\b(?:turant|abhi|jald\s+se\s+jald|jaldi|fauran|immediately|isi\s+waqt|hamare\s+paas)\b.{0,35}\b(?:paise|rupaye|rupees|amount|payment|fund|money)\b.{0,25}"
            r"\b(?:bhej(?:o|iye|na|ne\s+honge|ne\s+padenge|de|den|do|dijiye)|transfer\s*kar(?:o|iye)|send\s*kar(?:o|iye)|jama\s*kar(?:o|iye)|pay\s*kar(?:o|iye)|daal(?:o|iye))\b",
            0.92,
            "Urgent Financial Coercion (Hinglish)",
        ),
        (
            r"\b(?:upi|paytm|phonepe|gpay|google\s*pay)\b.{0,35}\b(?:bhej(?:o|iye)|transfer|payment|pay\s*kar(?:o|iye)|request\s*(?:accept|approve)\s*kar(?:o|iye)|pin\s*daal(?:o|iye))\b",
            0.88,
            "UPI / Instant Payment Pressure (Hinglish)",
        ),
        (
            r"\b(?:bail|fine|jurmana|penalty|settlement|clearance|verification\s+charge)\b.{0,30}\b(?:bhar(?:o|na)|pay\s*kar(?:o|iye)|bhej(?:o|iye)|jama\s*kar(?:o|iye)|transfer)\b",
            0.90,
            "Coercive Fine / Bail Demand (Hinglish)",
        ),
    ],
    "REMOTE_ACCESS": [
        # English
        (r"\b(?:download|install|open)\s+(?:the\s+)?(?:anydesk|teamviewer|ultraviewer|quick\s*assist|quicksupport|rustdesk)\b", 0.95, "Remote Access Takeover"),
        (r"\b(?:give\s+me|grant)\s+remote\s+access\b|\bwindows\s+defender\s+(?:alert|warning)\b|\bmicrosoft\s+technical\s+support\b|\bvirus\s+detected\s+on\s+your\s+computer\b", 0.88, "Tech Support / Remote Access Exploit"),
        # Devanagari Hindi
        (r"(?:एनीडेस्क|टीमव्यूअर|क्विक\s*सपोर्ट|अल्ट्राव्यूअर|स्क्रीन\s*शेयर|रिमोट\s*एक्सेस)", 0.92, "Remote Access Takeover (Hindi)"),
        # Hinglish / mixed
        (r"\b(?:anydesk|teamviewer|ultraviewer|quicksupport|quick\s*support|rustdesk|screen\s*share)\b.{0,35}\b(?:download|install|open|chalu|code|id|karo|kijiye)?\b", 0.92, "Remote Access Takeover (Hinglish)"),
    ],
    "LOAN_PRIZE_INVESTMENT": [
        # English
        (r"\bcongratulations[!,]?\s+you\s+(?:have\s+)?(?:won|been\s+selected)\b", 0.65, "Prize / Lottery Lure"),
        (r"\b(?:lottery|sweepstakes|grand\s+prize)\s+(?:winner|won|award)\b", 0.72, "Prize / Lottery Lure"),
        (r"\b(?:pay\s+a\s+(?:small\s+)?(?:processing|registration|release)\s+fee)\b", 0.82, "Advance-Fee Demand"),
        # Devanagari Hindi
        (r"(?:लॉटरी|इनाम|पुरस्कार|कैशबैक|बोनस|ग्रैंड\s*प्राइज)\s*(?:जीता|जीत\s*गए|मिला|लगा\s*है|निकल(?:ा|ी))", 0.72, "Prize / Cashback Lure (Hindi)"),
        (r"(?:पर्सनल\s*लोन|लोन|क्रेडिट\s*लिमिट)\s*(?:अप्रूव|मंजूर|पास|सैंक्शन)\s*(?:हो\s*गया|हुआ\s*है)", 0.62, "Fake Loan Approval (Hindi)"),
        (r"(?:गारंटीड\s*रिटर्न|पैसे\s*डबल|डबल\s*पैसा|मुनाफा\s*गारंटी)", 0.75, "Fake Investment Scheme (Hindi)"),
        (r"(?:प्रोसेसिंग\s*फीस|रजिस्ट्रेशन\s*फीस|सिक्योरिटी\s*डिपॉजिट|जीएसटी|टैक्स)\s*(?:जमा\s*कर|भेज|देनी\s*होगी|पे\s*कर)", 0.82, "Advance-Fee / Fake Loan Charge (Hindi)"),
        # Hinglish
        (r"\b(?:lottery|inaam|inam|prize|cashback|reward|jackpot)\s+(?:jeeta|jeete|mila|laga\s+hai|nikla\s+hai)\b", 0.72, "Prize / Cashback Lure (Hinglish)"),
        (r"\b(?:personal\s+loan|loan|credit\s+limit)\s+(?:approve|pass|sanction)\s+(?:ho\s+gaya|hua\s+hai)\b", 0.62, "Fake Loan Approval (Hinglish)"),
        (r"\b(?:guaranteed\s+return|paise\s+double|double\s+return|daily\s+profit)\b", 0.75, "Fake Investment Scheme (Hinglish)"),
        (r"\b(?:processing\s+fee|registration\s+fee|security\s+deposit|gst\s+charge|release\s+fee)\b.{0,30}\b(?:bhej(?:o|iye)|jama\s*kar(?:o|iye)|pay\s*kar(?:o|iye)|dena\s+hoga|bharo)\b", 0.85, "Advance-Fee Demand (Hinglish)"),
    ],
    "URGENCY_DEADLINE_PANIC": [
        # English
        (r"\b(?:don'?t|do\s+not)\s+(?:hang\s+up|cut\s+the\s+phone|remove\s+the\s+phone|disconnect(?:\s+the\s+call)?)\b", 0.78, "Call Retention Pressure"),
        (r"\b(?:final\s+(?:notice|warning)|immediate\s+(?:action|payment)|last\s+chance|for\s+the\s+last\s+time|explain\s+(?:to\s+)?you\s+the\s+last\s+time|within\s+\d+\s+(?:minutes?|hours?))\b", 0.60, "Artificial Deadline / Urgency"),
        (r"\b(?:act\s+now|urgent\s+(?:action|matter))\b", 0.40, "Urgency Language"),
        # Devanagari Hindi
        (r"(?:फोन|कॉल)\s*(?:मत|नहीं|ना)\s*(?:काटना|काटें|काटिए(?:गा)?|रखना|रखिए(?:गा)?|डिसकनेक्ट\s*कर(?:ें|ना))", 0.80, "Call Retention Pressure (Hindi)"),
        (r"(?:अगले\s*\d+\s*(?:मिनट|घंटे)|आज\s*रात\s*तक|इसी\s*वक्त|आखिरी\s*(?:मौका|बार\s*(?:समझा|चेतावनी|कह))|अंतिम\s*चेतावनी|चेतावनी\s*नहीं\s*दी|बहुत\s*कम\s*(?:वक्त|समय)\s*है)", 0.68, "Artificial Deadline / Final Warning (Hindi)"),
        (r"(?:वरना\s*मामला\s*आगे\s*बढ़\s*जाएगा|रोकना\s*हमारे\s*हाथ\s*में\s*नहीं|कोई\s*सिफारिश.{0,20}काम\s*नहीं\s*आएगी)", 0.65, "Escalation / Panic Pressure (Hindi)"),
        (r"(?:तुरंत|फौरन|जल्द\s*से\s*जल्द|जल्दी\s*से|अभी\s*के\s*अभी)", 0.35, "Urgency Pressure (Hindi)"),
        # Hinglish
        (r"\b(?:phone|call)\s+(?:mat\s+katna|mat\s+katiyega|disconnect\s+mat\s+karna|cut\s+mat\s+karo|hold\s+rakho)\b", 0.80, "Call Retention Pressure (Hinglish)"),
        (r"\b(?:agle\s+\d+\s*(?:minute|min|ghante|hours?)|within\s+\d+\s*(?:minute|min|ghante|hours?)|akhri\s+(?:mauka|baar)|aakhri\s+(?:mauka|baar)|last\s+chance|final\s+warning|bahut\s+kam\s+waqt|isi\s+waqt)\b", 0.65, "Artificial Deadline / Final Warning (Hinglish)"),
        (r"\b(?:turant|fauran|jald\s+se\s+jald|abhi\s+ke\s+abhi)\b", 0.35, "Urgency Pressure (Hinglish)"),
    ],
    "SECRECY_ISOLATION": [
        # English
        (r"\b(?:do\s+not\s+tell|don'?t\s+tell)\s+(?:anyone|your\s+family|your\s+spouse|mom|dad|parents|the\s+(?:bank\s+)?teller)\b", 0.88, "Victim Isolation"),
        (r"\bkeep\s+this\s+(?:strictly\s+)?confidential\b|\bfederal\s+gag\s+order\b", 0.80, "Victim Isolation"),
        # Devanagari Hindi
        (r"(?:किसी\s*को|घर\s*वालों\s*को|परिवार\s*को|मम्मी\s*पापा\s*को)\s*(?:मत|नहीं|ना)\s*(?:बताना|बताओ|बताइए|बोलना)", 0.90, "Victim Isolation (Hindi)"),
        (r"(?:यह\s*बात\s*गुप्त\s*रखें|चुपचाप\s*(?:रहो|करो|भेजो))", 0.82, "Victim Isolation (Hindi)"),
        # Hinglish
        (r"\b(?:kisi\s+ko|ghar\s+walon\s+ko|family\s+ko|parents\s+ko)\s+(?:mat|nahi|nahin)\s+(?:batana|batao|bataiye|bolna)\b", 0.90, "Victim Isolation (Hinglish)"),
        (r"\b(?:confidential\s+rakho|secret\s+rakho|chupchap\s+(?:bhejo|karo))\b", 0.82, "Victim Isolation (Hinglish)"),
    ],
    "EMERGENCY_IMPERSONATION": [
        # English
        (r"\b(?:i\s+am\s+in\s+jail|i\s+need\s+bail\s+money|car\s+accident\s+need\s+cash)\b", 0.90, "Emergency Impersonation"),
        # Devanagari Hindi
        (r"(?:एक्सीडेंट\s*हो\s*गया|जेल\s*में\s*हूँ|थाने\s*में\s*हूँ|अस्पताल\s*में\s*भर्ती).{0,35}(?:पैसे|रुपये|जमानत|मदद)", 0.90, "Emergency Impersonation (Hindi)"),
        # Hinglish
        (r"\b(?:accident\s+ho\s+gaya|jail\s+mein\s+hoon|thane\s+mein\s+hoon|hospital\s+mein).{0,35}\b(?:paise|rupaye|bail|help|bhejo)\b", 0.90, "Emergency Impersonation (Hinglish)"),
    ],
}

_COMPILED_CATEGORIES: Dict[str, List[Tuple[re.Pattern, float, str]]] = {
    cat: [(re.compile(pat, re.IGNORECASE), w, label) for pat, w, label in entries]
    for cat, entries in _RAW_CATEGORY_PATTERNS.items()
}


def _has_unnegated_extraction_demand(clause: str) -> bool:
    """Return True if the clause asks the listener for information without an immediate negation."""
    for match in _UNNEGATED_EXTRACTION_RE.finditer(clause):
        prefix = clause[max(0, match.start() - 16):match.start()]
        if not _NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def _is_clause_protective_or_benign(clause: str) -> Tuple[bool, bool]:
    """Return (is_protective_advisory, is_benign_self_action) for a single clause."""
    has_demand = _has_unnegated_extraction_demand(clause)
    is_protective = (not has_demand) and any(p.search(clause) for p in _PROTECTIVE_ADVISORY_PATTERNS)
    is_benign_self = (not has_demand) and any(p.search(clause) for p in _BENIGN_SELF_ACTION_PATTERNS)
    return is_protective, is_benign_self


def score_to_classification(score: float) -> str:
    """Map [0, 1] threat/scam score to 4-tier human-readable classification."""
    if score >= 0.80:
        return "Critical"
    if score >= 0.55:
        return "High Risk"
    if score >= 0.35:
        return "Suspicious"
    return "Normal"


def analyze_multilingual_scam(transcript: str) -> Dict[str, Any]:
    """
    Analyze English, Devanagari Hindi, Hinglish, or code-switched text for scam
    intent, urgency indicators, and protective/benign context.
    """
    normalized = normalize_multilingual_text(transcript)
    if len(normalized) < 5:
        return {
            "contextual_score": 0.0,
            "scam_classification": "Normal",
            "urgency_detected": False,
            "phrases_found": [],
            "tactics_detected": [],
            "categories": {},
            "detected_languages": ["unknown"],
            "has_protective_context": False,
            "has_benign_self_context": False,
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

    detected_languages = detect_script_languages(normalized)
    clauses = [c.strip() for c in re.split(r"[।.!?\n;]+", normalized) if c.strip()]
    if not clauses:
        clauses = [normalized]

    triggered_categories: Dict[str, List[str]] = {}
    category_max_weights: Dict[str, float] = {}
    phrases_found: List[str] = []
    tactics_detected: List[str] = []

    protective_clauses = 0
    benign_self_clauses = 0

    for clause in clauses:
        is_prot, is_benign = _is_clause_protective_or_benign(clause)
        if is_prot:
            protective_clauses += 1
        if is_benign:
            benign_self_clauses += 1

        for cat_name, compiled_list in _COMPILED_CATEGORIES.items():
            # Protective advisory clauses (e.g. "never share your OTP") must NOT fire
            # CREDENTIAL_HARVESTING or SECRECY_ISOLATION ("किसी को मत बताना").
            if is_prot and cat_name in ("CREDENTIAL_HARVESTING", "SECRECY_ISOLATION"):
                continue
            # Self-initiated benign clauses ("I didn't receive my OTP") must NOT fire CREDENTIAL_HARVESTING
            if is_benign and cat_name == "CREDENTIAL_HARVESTING":
                continue

            for regex, weight, tactic_label in compiled_list:
                for m in regex.finditer(clause):
                    phrase = m.group(0).strip()
                    if phrase and phrase not in phrases_found:
                        phrases_found.append(phrase)
                    if tactic_label not in tactics_detected:
                        tactics_detected.append(tactic_label)
                    triggered_categories.setdefault(cat_name, [])
                    if phrase and phrase not in triggered_categories[cat_name]:
                        triggered_categories[cat_name].append(phrase)
                    category_max_weights[cat_name] = max(category_max_weights.get(cat_name, 0.0), weight)

    has_protective = protective_clauses > 0
    has_benign_self = benign_self_clauses > 0

    if not triggered_categories:
        return {
            "contextual_score": 0.0,
            "scam_classification": "Normal",
            "urgency_detected": False,
            "phrases_found": [],
            "tactics_detected": [],
            "categories": {},
            "detected_languages": detected_languages,
            "has_protective_context": has_protective,
            "has_benign_self_context": has_benign_self,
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

    has_fin = "FINANCIAL_COERCION" in triggered_categories
    has_cred = "CREDENTIAL_HARVESTING" in triggered_categories
    has_kyc = "ACCOUNT_KYC_THREAT" in triggered_categories
    has_auth = "AUTHORITY_DIGITAL_ARREST" in triggered_categories
    has_remote = "REMOTE_ACCESS" in triggered_categories
    has_loan_prize = "LOAN_PRIZE_INVESTMENT" in triggered_categories
    has_urg = "URGENCY_DEADLINE_PANIC" in triggered_categories
    has_sec = "SECRECY_ISOLATION" in triggered_categories
    has_emerg = "EMERGENCY_IMPERSONATION" in triggered_categories

    # ── Intent-Aware Contextual Scoring ───────────────────────────────────────
    # Generic urgency alone ("act now", "turant", "abhi") without any predatory
    # vector must NOT falsely classify normal urgent conversation as a scam.
    non_urgency_cats = [c for c in triggered_categories if c != "URGENCY_DEADLINE_PANIC"]
    if not non_urgency_cats:
        urg_only_w = category_max_weights.get("URGENCY_DEADLINE_PANIC", 0.0)
        # Keep benign generic urgency below 0.35 (Normal); strong call-retention alone is Suspicious
        score = min(urg_only_w, 0.45) if urg_only_w >= 0.70 else min(urg_only_w, 0.30)
    else:
        score = max(category_max_weights[c] for c in non_urgency_cats)

        # Synergistic escalations when multiple predatory dimensions combine
        if (has_fin or has_cred or has_remote) and (has_kyc or has_auth or has_urg or has_sec):
            score = max(score, 0.92)
        if has_auth and has_urg:
            score = max(score, 0.90)
        if has_loan_prize and (has_fin or has_cred or has_urg):
            score = max(score, 0.85)
        if has_emerg and (has_fin or has_sec or has_urg):
            score = max(score, 0.92)
        if has_sec and len(non_urgency_cats) >= 2:
            score = min(max(score, 0.85) + 0.08, 0.98)

        distinct_count = len(triggered_categories)
        if distinct_count >= 3:
            score = max(score, 0.90)
        elif distinct_count == 2 and has_urg:
            score = min(score + 0.06, 0.96)

    score = round(max(0.0, min(score, 0.99)), 4)

    # Granular urgency breakdown across the 7 requested dimensions
    threatening_language = max(
        category_max_weights.get("AUTHORITY_DIGITAL_ARREST", 0.0),
        category_max_weights.get("ACCOUNT_KYC_THREAT", 0.0) * 0.85,
    )
    financial_pressure = max(
        category_max_weights.get("FINANCIAL_COERCION", 0.0),
        category_max_weights.get("LOAN_PRIZE_INVESTMENT", 0.0) * 0.85,
        category_max_weights.get("EMERGENCY_IMPERSONATION", 0.0) * 0.80,
    )
    artificial_deadlines = category_max_weights.get("URGENCY_DEADLINE_PANIC", 0.0)
    panic_creation = round(
        min(
            1.0,
            max(
                category_max_weights.get("AUTHORITY_DIGITAL_ARREST", 0.0),
                category_max_weights.get("ACCOUNT_KYC_THREAT", 0.0),
                category_max_weights.get("EMERGENCY_IMPERSONATION", 0.0),
            )
            * (1.0 if not has_urg else 1.08),
        ),
        4,
    )
    confidential_info_requests = category_max_weights.get("CREDENTIAL_HARVESTING", 0.0)
    coercive_instructions = max(
        category_max_weights.get("REMOTE_ACCESS", 0.0),
        category_max_weights.get("FINANCIAL_COERCION", 0.0),
        category_max_weights.get("URGENCY_DEADLINE_PANIC", 0.0) if len(non_urgency_cats) > 0 else 0.0,
    )
    isolation_attempts = category_max_weights.get("SECRECY_ISOLATION", 0.0)

    return {
        "contextual_score": score,
        "scam_classification": score_to_classification(score),
        "urgency_detected": score >= 0.40,
        "phrases_found": phrases_found[:15],
        "tactics_detected": tactics_detected,
        "categories": triggered_categories,
        "detected_languages": detected_languages,
        "has_protective_context": has_protective,
        "has_benign_self_context": has_benign_self,
        "urgency_breakdown": {
            "threatening_language": round(threatening_language, 4),
            "financial_pressure": round(financial_pressure, 4),
            "artificial_deadlines": round(artificial_deadlines, 4),
            "panic_creation": round(panic_creation, 4),
            "confidential_info_requests": round(confidential_info_requests, 4),
            "coercive_instructions": round(coercive_instructions, 4),
            "isolation_attempts": round(isolation_attempts, 4),
        },
    }
