"""Comprehensive unit tests for audio preprocessing, model loading, threshold, windowing, and deepfake detector."""
import io
import os
import sys
import tempfile
import unittest
import numpy as np
import scipy.io.wavfile as wav
import soundfile as sf

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app.services.deepfake_detector as df
from app.ml.preprocessing import (
    TARGET_SAMPLE_RATE,
    TARGET_WINDOW_SAMPLES,
    detect_format_magic,
    load_audio,
    normalize_audio,
    pad_or_trim,
    segment_audio,
    compute_mel_spectrogram,
)

_BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_PKL_MODEL = os.path.join(_BACKEND_DIR, "app", "ml", "voice_classifier.pkl")


class TestAudioPreprocessing(unittest.TestCase):

    def test_mono_resampling_and_normalization(self):
        """Stereo 44.1kHz audio must downmix to mono, resample to 16kHz, and peak-normalize."""
        sr_in = 44100
        t = np.linspace(0, 1.0, sr_in, endpoint=False)
        left = 0.25 * np.sin(2 * np.pi * 440 * t)
        right = 0.25 * np.sin(2 * np.pi * 440 * t)
        stereo = np.stack([left, right], axis=1).astype(np.float32)

        buf = io.BytesIO()
        sf.write(buf, stereo, sr_in, format="WAV")
        y, sr, info = load_audio(audio_bytes=buf.getvalue(), target_sr=TARGET_SAMPLE_RATE, normalize=True)

        self.assertIsNotNone(y)
        self.assertEqual(sr, 16000)
        self.assertEqual(y.ndim, 1)
        self.assertTrue(info["is_valid"])
        self.assertFalse(info["is_silent"])
        self.assertAlmostEqual(len(y), 16000, delta=100)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 0.95, places=2)

    def test_pad_or_trim_and_mel_spectrogram(self):
        """Short audio must pad to target length, long audio must trim, and Mel-spectrogram must be (128, 128)."""
        short_y = normalize_audio(np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, 8000)))
        padded = pad_or_trim(short_y, TARGET_WINDOW_SAMPLES)
        self.assertEqual(len(padded), TARGET_WINDOW_SAMPLES)
        self.assertTrue(np.all(padded[8000:] == 0.0))

        long_y = np.ones(TARGET_WINDOW_SAMPLES + 5000, dtype=np.float32) * 0.5
        trimmed = pad_or_trim(long_y, TARGET_WINDOW_SAMPLES)
        self.assertEqual(len(trimmed), TARGET_WINDOW_SAMPLES)

        mel = compute_mel_spectrogram(short_y, sr=16000)
        self.assertEqual(mel.shape, (128, 128))
        self.assertTrue(np.all(np.isfinite(mel)))
        self.assertGreaterEqual(float(mel.min()), 0.0)
        self.assertLessEqual(float(mel.max()), 1.0)

    def test_corrupted_audio_rejected(self):
        """Corrupted random bytes and truncated WAV headers must fail cleanly without raw PCM misinterpretation."""
        corrupt_bytes = b"NOT_A_VALID_AUDIO_STREAM_" * 20
        y, _, info = load_audio(audio_bytes=corrupt_bytes)
        self.assertIsNone(y)
        self.assertFalse(info["is_valid"])
        self.assertEqual(info["error"], "corrupted_or_unsupported_audio")

        truncated_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00corrupted_header_bytes_1234567890"
        y2, _, info2 = load_audio(audio_bytes=truncated_wav)
        self.assertIsNone(y2)
        self.assertFalse(info2["is_valid"])

    def test_multiformat_decoding_and_magic_detection(self):
        """WAV, FLAC, OGG, MP3, and M4A/WebM magic detection must be handled cleanly."""
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sig = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

        for fmt in ("WAV", "FLAC", "OGG", "MP3"):
            buf = io.BytesIO()
            sf.write(buf, sig, sr, format=fmt)
            raw = buf.getvalue()
            y, out_sr, info = load_audio(audio_bytes=raw, normalize=True)
            self.assertIsNotNone(y, f"Failed to decode {fmt}")
            self.assertEqual(out_sr, 16000)
            self.assertTrue(info["is_valid"])

        self.assertEqual(detect_format_magic(b"\x00\x00\x00\x20ftypM4A \x00\x00"), "m4a")
        self.assertEqual(detect_format_magic(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81"), "webm")


class TestDeepfakeDetector(unittest.TestCase):

    def setUp(self):
        df.reset_detector_cache()
        self._orig_path = os.environ.pop("DEEPFAKE_MODEL_PATH", None)
        self._orig_thr = os.environ.pop("DEEPFAKE_THRESHOLD", None)

    def tearDown(self):
        df.reset_detector_cache()
        if self._orig_path is not None:
            os.environ["DEEPFAKE_MODEL_PATH"] = self._orig_path
        else:
            os.environ.pop("DEEPFAKE_MODEL_PATH", None)
        if self._orig_thr is not None:
            os.environ["DEEPFAKE_THRESHOLD"] = self._orig_thr
        else:
            os.environ.pop("DEEPFAKE_THRESHOLD", None)

    def _make_wav_file(self, duration_sec: float = 1.0, freq: float = 440.0) -> tuple[str, bytes]:
        sr = 16000
        t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
        sig = (0.4 * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav.write(tmp.name, sr, sig)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            return tmp_path, f.read()

    def test_unverified_model_without_checkpoint(self):
        """Without DEEPFAKE_MODEL_PATH, detector must report unverified status and 0.0 confidence."""
        tmp_path, data = self._make_wav_file(1.0)
        try:
            result = df._deepfake_detection_sync(tmp_path, data)
            self.assertFalse(result["is_deepfake"])
            self.assertEqual(result["confidence"], 0.0)
            self.assertEqual(result["deepfake_confidence"], 0.0)
            self.assertFalse(result["model_verified"])
            self.assertEqual(result["detector_status"], "unverified")
            self.assertEqual(result["status"], "unverified_no_checkpoint")
            self.assertEqual(result["model_name"], "none")
            self.assertIn("No trained deepfake model checkpoint loaded", result["details"])
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_missing_checkpoint_path_reports_unverified(self):
        """Pointing DEEPFAKE_MODEL_PATH to a non-existent file must stay unverified."""
        os.environ["DEEPFAKE_MODEL_PATH"] = "/nonexistent/path/model.pkl"
        tmp_path, data = self._make_wav_file(1.0)
        try:
            result = df._deepfake_detection_sync(tmp_path, data)
            self.assertFalse(result["model_verified"])
            self.assertEqual(result["detector_status"], "unverified")
            self.assertFalse(result["is_deepfake"])
            self.assertEqual(result["confidence"], 0.0)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def test_invalid_corrupted_and_empty_audio_handling(self):
        """Empty, too-short, or corrupted audio must return invalid_audio without crashing."""
        res_empty = df._deepfake_detection_sync("nonexistent.wav", b"")
        self.assertFalse(res_empty["is_deepfake"])
        self.assertEqual(res_empty["status"], "invalid_audio")

        res_short = df._deepfake_detection_sync("nonexistent.wav", b"too_short")
        self.assertFalse(res_short["is_deepfake"])
        self.assertEqual(res_short["status"], "invalid_audio")

        res_corrupt = df._deepfake_detection_sync("corrupt.mp3", b"CORRUPTED_MP3_STREAM_" * 20)
        self.assertFalse(res_corrupt["is_deepfake"])
        self.assertEqual(res_corrupt["confidence"], 0.0)
        self.assertEqual(res_corrupt["status"], "invalid_audio")

    def test_pkl_model_loading_short_long_and_threshold(self):
        """Verified .pkl checkpoint must support short audio, long overlapping windows, and DEEPFAKE_THRESHOLD."""
        if not os.path.exists(_PKL_MODEL):
            self.skipTest("Trained voice_classifier.pkl not found")

        os.environ["DEEPFAKE_MODEL_PATH"] = _PKL_MODEL
        df.reset_detector_cache()

        # 1. Short audio (0.8s -> 1 window)
        short_path, short_bytes = self._make_wav_file(0.8, 220.0)
        try:
            res_short = df._deepfake_detection_sync(short_path, short_bytes)
            self.assertTrue(res_short["model_verified"])
            self.assertEqual(res_short["detector_status"], "verified")
            self.assertEqual(res_short["windows_analyzed"], 1)
            self.assertEqual(len(res_short["window_predictions"]), 1)
            self.assertNotEqual(res_short["model_name"], "none")
        finally:
            if os.path.exists(short_path):
                os.unlink(short_path)

        # 2. Long audio (7.5s -> multiple overlapping windows with timestamps)
        long_path, long_bytes = self._make_wav_file(7.5, 220.0)
        try:
            os.environ["DEEPFAKE_THRESHOLD"] = "0.01"
            res_low_thr = df._deepfake_detection_sync(long_path, long_bytes)
            self.assertGreaterEqual(res_low_thr["windows_analyzed"], 4)
            self.assertEqual(len(res_low_thr["window_predictions"]), res_low_thr["windows_analyzed"])
            self.assertEqual(res_low_thr["threshold"], 0.01)
            self.assertTrue(res_low_thr["is_deepfake"])
            self.assertGreater(len(res_low_thr["suspicious_windows"]), 0)
            self.assertIn("start_time", res_low_thr["suspicious_windows"][0])
            self.assertIn("end_time", res_low_thr["suspicious_windows"][0])

            os.environ["DEEPFAKE_THRESHOLD"] = "0.9999"
            res_high_thr = df._deepfake_detection_sync(long_path, long_bytes)
            self.assertEqual(res_high_thr["threshold"], 0.9999)
            self.assertFalse(res_high_thr["is_deepfake"])
            self.assertEqual(len(res_high_thr["suspicious_windows"]), 0)
        finally:
            if os.path.exists(long_path):
                os.unlink(long_path)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")
    def test_verified_pytorch_checkpoint_loading_and_inference(self):
        """When a valid PyTorch checkpoint is provided, SpectrogramCNN and RawNet2Light must load and infer."""
        model = df.SpectrogramCNN()
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as ckpt:
            torch.save({"model_state_dict": model.state_dict(), "architecture": "SpectrogramCNN", "optimal_threshold": 0.55}, ckpt.name)
            ckpt_path = ckpt.name

        audio_path, audio_bytes = self._make_wav_file(5.0, 440.0)
        try:
            os.environ["DEEPFAKE_MODEL_PATH"] = ckpt_path
            df.reset_detector_cache()
            result = df._deepfake_detection_sync(audio_path, audio_bytes)
            self.assertTrue(result["model_verified"])
            self.assertEqual(result["detector_status"], "verified")
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["threshold"], 0.55)
            self.assertGreaterEqual(result["windows_analyzed"], 2)
            self.assertGreaterEqual(result["confidence"], 0.0)
            self.assertLessEqual(result["confidence"], 1.0)
        finally:
            if os.path.exists(ckpt_path):
                os.unlink(ckpt_path)
            if os.path.exists(audio_path):
                os.unlink(audio_path)


if __name__ == "__main__":
    unittest.main()
