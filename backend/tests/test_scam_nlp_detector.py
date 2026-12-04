"""Tests for scam detector and NLP classifier."""
import unittest
import os
import sys
import asyncio

# Ensure backend is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ml.nlp_classifier import classify_scam, _analyze_contextual_scam_signals
from app.services.scam_detector import detect_scam_tactics


class TestScamAndNLPDetector(unittest.TestCase):

    def test_benign_negative_sentiment_not_flagged(self):
        """Negative sentiment (sadness/frustration) alone must not trigger scam detection."""
        benign_transcripts = [
            "I am feeling so sad today, my dog died and it is raining outside.",
            "I had a terrible headache and could not sleep all night.",
            "I am very unhappy with the food delivery, the pizza was cold and damaged.",
            "Sorry I couldn't make it to our meeting, I have a horrible flu.",
        ]
        for text in benign_transcripts:
            result = asyncio.run(detect_scam_tactics(text))
            self.assertFalse(
                result["urgency_detected"],
                f"False positive on benign negative text: {text}. Result: {result}",
            )
            self.assertEqual(result["urgency_score"], 0.0)
            self.assertEqual(len(result["tactics_detected"]), 0)

    def test_coercive_government_and_legal_scam(self):
        """Government impersonation with arrest threats and bitcoin demand must trigger critical risk."""
        scam_text = (
            "This is officer Davis from the IRS. A warrant has been issued for your arrest. "
            "Your social security number has been suspended. Go to a bitcoin atm and transfer funds now. "
            "Don't hang up or police will be dispatched."
        )
        result = asyncio.run(detect_scam_tactics(scam_text))
        self.assertTrue(result["urgency_detected"])
        self.assertGreaterEqual(result["urgency_score"], 0.85)
        self.assertGreater(len(result["phrases_found"]), 0)
        self.assertIn("Legal Intimidation", result["tactics_detected"])
        self.assertIn("Cryptocurrency Extraction", result["tactics_detected"])

    def test_polite_celebratory_prize_scam(self):
        """Positive sentiment prize scam with payment demand must not be masked as safe."""
        prize_text = (
            "Congratulations! You have been selected as the grand lottery winner of one million dollars! "
            "Please provide your credit card or send a gift card payment to pay the small release fee."
        )
        result = asyncio.run(detect_scam_tactics(prize_text))
        self.assertTrue(result["urgency_detected"])
        self.assertGreaterEqual(result["urgency_score"], 0.70)
        self.assertIn("Prize / Lottery Lure", result["tactics_detected"])

    def test_tech_support_remote_access_scam(self):
        """Tech support impersonation with AnyDesk takeover must trigger high risk."""
        tech_text = (
            "This is Microsoft technical support. A critical virus has been detected on your computer. "
            "Please download anydesk immediately and give me remote access to fix it."
        )
        result = asyncio.run(detect_scam_tactics(tech_text))
        self.assertTrue(result["urgency_detected"])
        self.assertGreaterEqual(result["urgency_score"], 0.85)
        self.assertIn("Remote Access Takeover", result["tactics_detected"])

    def test_credential_harvesting_scam(self):
        """Bank fraud impersonation requesting OTP and CVV must trigger high risk."""
        cred_text = (
            "This is the security division of your bank. Your account will be blocked. "
            "Please verify your identity and give me your one-time password and CVV immediately."
        )
        result = asyncio.run(detect_scam_tactics(cred_text))
        self.assertTrue(result["urgency_detected"])
        self.assertGreaterEqual(result["urgency_score"], 0.80)

    def test_empty_and_short_input_handling(self):
        """Empty or very short input must return 0 scores safely."""
        for empty_text in ["", "   ", "hi", "yes"]:
            result = asyncio.run(detect_scam_tactics(empty_text))
            self.assertFalse(result["urgency_detected"])
            self.assertEqual(result["urgency_score"], 0.0)
            self.assertEqual(result["scam_classification"], "Normal")

            nlp_res = asyncio.run(classify_scam(empty_text))
            self.assertEqual(nlp_res["scam_probability"], 0.0)
            self.assertEqual(nlp_res["label"], "SAFE")

    def test_normal_hindi_and_hinglish_conversations(self):
        """Normal Hindi and Hinglish conversations must stay Normal with zero false alerts."""
        normal_cases = [
            "नमस्ते, आप कैसे हैं? आज शाम को चाय पर मिलते हैं और प्रोजेक्ट के बारे में बात करते हैं।",
            "कल मौसम बहुत अच्छा था, मैं मार्केट से सब्जी लेकर घर आ गया।",
            "Bhai kal shaam ko cricket match dekhne chalte hain, time par aa jana.",
            "Haan ji, main office pahunch gaya hoon, lunch ke baad call karta hoon.",
        ]
        for text in normal_cases:
            res = asyncio.run(detect_scam_tactics(text))
            self.assertFalse(res["urgency_detected"], f"False positive on normal text: {text} -> {res}")
            self.assertEqual(res["urgency_score"], 0.0)
            self.assertEqual(res["scam_classification"], "Normal")

    def test_benign_otp_bank_police_mentions_not_flagged(self):
        """Conversations mentioning OTP, bank, Aadhaar, or police safely must NOT trigger scams."""
        benign_sensitive_cases = [
            "I did not receive my OTP yet for the IRCTC login, let me wait a minute.",
            "Never share your OTP or PIN with anyone claiming to be from the bank.",
            "अपना ओटीपी या पिन किसी को मत बताना, बैंक कभी ओटीपी नहीं मांगता।",
            "Mera OTP nahi aaya abhi tak, main bank branch ja raha hoon passbook update karwane.",
            "I saw a traffic police officer near the bank ATM on MG Road this morning.",
            "My uncle works as a police inspector and reminded us never to click unknown links.",
        ]
        for text in benign_sensitive_cases:
            res = asyncio.run(detect_scam_tactics(text))
            self.assertFalse(res["urgency_detected"], f"False positive on benign mention: {text} -> {res}")
            self.assertLess(res["urgency_score"], 0.35)
            self.assertEqual(res["scam_classification"], "Normal")

    def test_hindi_scam_kyc_otp_aadhaar_and_secrecy(self):
        """Devanagari Hindi KYC/OTP/Aadhaar scam with secrecy must be Critical and keep both tactics."""
        scam_hi = "तुरंत केवाईसी अपडेट करने के लिए अपना ओटीपी और आधार नंबर बताइए, किसी को मत बताना।"
        res = asyncio.run(detect_scam_tactics(scam_hi))
        self.assertTrue(res["urgency_detected"])
        self.assertGreaterEqual(res["urgency_score"], 0.80)
        self.assertEqual(res["scam_classification"], "Critical")
        self.assertIn("hi", res["detected_languages"])
        self.assertGreater(res["urgency_breakdown"]["confidential_info_requests"], 0.0)
        self.assertGreater(res["urgency_breakdown"]["isolation_attempts"], 0.0)
        self.assertTrue(any("OTP" in t or "Harvesting" in t for t in res["tactics_detected"]))
        self.assertTrue(any("Isolation" in t for t in res["tactics_detected"]))

    def test_hindi_digital_arrest_and_cbi_scam(self):
        """Devanagari Hindi CBI / digital arrest coercion must trigger Critical."""
        scam_da = (
            "मैं सीबीआई विभाग से बोल रहा हूँ, आपके खिलाफ गिरफ्तारी वारंट निकला है। "
            "आप अभी डिजिटल अरेस्ट में हैं, फोन मत काटना और तुरंत पैसे ट्रांसफर करो।"
        )
        res = asyncio.run(detect_scam_tactics(scam_da))
        self.assertTrue(res["urgency_detected"])
        self.assertGreaterEqual(res["urgency_score"], 0.80)
        self.assertEqual(res["scam_classification"], "Critical")
        self.assertGreater(res["urgency_breakdown"]["threatening_language"], 0.0)
        self.assertGreater(res["urgency_breakdown"]["financial_pressure"], 0.0)
        self.assertGreater(res["urgency_breakdown"]["coercive_instructions"], 0.0)

    def test_hinglish_and_codeswitched_indian_scams(self):
        """Hinglish and mixed Hindi-English bank/UPI/AnyDesk/loan scams must be detected accurately."""
        hinglish_scams = [
            (
                "Sir aapka bank account block ho jayega, abhi AnyDesk download karo "
                "aur UPI PIN batao verification ke liye."
            ),
            (
                "Main CBI officer bol raha hoon, aapka Aadhaar number money laundering case mein aaya hai, "
                "digital arrest warrant issue hua hai, phone mat katna."
            ),
            (
                "Congratulations, aapka personal loan approve ho gaya hai! "
                "Abhi 2500 rupees processing fee GPay par bhejo turant, kisi ko mat batana."
            ),
            (
                "आपका PAN card KYC expire हो गया है, account आज रात तक बंद हो जाएगा, "
                "immediately OTP share karo."
            ),
        ]
        for text in hinglish_scams:
            res = asyncio.run(detect_scam_tactics(text))
            self.assertTrue(res["urgency_detected"], f"Missed scam: {text} -> {res}")
            self.assertGreaterEqual(res["urgency_score"], 0.70, f"Low score for scam: {text} -> {res}")
            self.assertIn(res["scam_classification"], ("High Risk", "Critical"))

    def test_four_tier_classification_thresholds(self):
        """Contextual scoring should separate Normal, Suspicious, High Risk, and Critical cleanly."""
        from app.ml.multilingual_scam import score_to_classification

        self.assertEqual(score_to_classification(0.0), "Normal")
        self.assertEqual(score_to_classification(0.34), "Normal")
        self.assertEqual(score_to_classification(0.40), "Suspicious")
        self.assertEqual(score_to_classification(0.65), "High Risk")
        self.assertEqual(score_to_classification(0.85), "Critical")

    def test_real_hindi_police_extortion_scam_and_benign_peers(self):
        """Police impersonation extortion with jail threats and urgent payment must score Critical without flagging benign police/money talk."""
        extortion_hi = (
            "हेलो। सुनिए, मैं इंस्पेक्टर शर्मा बोल रहा हूँ पुलिस विभाग से। "
            "मेरी बात आप ध्यान से सुनिए और बीच में फोन मत काटिएगा। "
            "आपके नाम से एक गंभीर शिकायत दर्ज हुई है, इस मामले की फाइल हमारे पास पहुँच चुकी है। "
            "अगर आपने अभी सहयोग नहीं किया तो आपको पुलिस स्टेशन बुलाया जा सकता है और आगे कानूनी कार्रवाई हो सकती है "
            "और आपको लंबे समय तक जेल में भी जाना पड़ सकता है। "
            "तो मैं आपको आखिरी बार समझा रहा हूँ, आपको तुरंत पैसे भेजने होंगे वरना मामला आगे बढ़ जाएगा। "
            "आपके पास सोचने के लिए बहुत कम वक्त है, जल्द से जल्द हमारे पास पैसे भेज दीजिए।"
        )
        res = asyncio.run(detect_scam_tactics(extortion_hi))
        self.assertTrue(res["urgency_detected"])
        self.assertEqual(res["scam_classification"], "Critical")
        self.assertGreaterEqual(res["urgency_score"], 0.90)
        self.assertGreater(res["urgency_breakdown"]["threatening_language"], 0.0)
        self.assertGreater(res["urgency_breakdown"]["financial_pressure"], 0.0)
        self.assertGreater(res["urgency_breakdown"]["artificial_deadlines"], 0.0)

        # Benign Hindi mentions of police, friend asking for lunch money, or non-predatory "as soon as possible"
        benign_hi_peers = [
            "भाई कल के डिनर के पैसे भेज देना, मेरा यूपीआई नंबर वही है।",
            "मेरे चाचा पुलिस विभाग में हैं, कल उनकी ड्यूटी स्टेशन पर है।",
            "कृपया कल की मीटिंग की रिपोर्ट जल्द से जल्द भेज दीजिए, धन्यवाद।",
        ]
        for benign in benign_hi_peers:
            b_res = asyncio.run(detect_scam_tactics(benign))
            self.assertFalse(b_res["urgency_detected"], f"False positive on benign Hindi peer text: {benign} -> {b_res}")
            self.assertEqual(b_res["scam_classification"], "Normal")


if __name__ == "__main__":
    unittest.main()
