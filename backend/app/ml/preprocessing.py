"""
EchoShield Unified Audio Preprocessing Pipeline.

Single source of truth shared across training, evaluation, and live/batch inference.
Provides:
  - Magic-byte & container format detection (WAV, MP3, M4A, OGG, WebM, FLAC, AAC)
  - Robust decoding with corruption/truncation rejection
  - Automatic mono downmixing and resampling to 16,000 Hz
  - DC-offset removal, silence validation, and deterministic peak normalization
  - Fixed-length padding/trimming and overlapping sliding-window segmentation
  - Consistent 128-band log Mel-spectrogram generation for neural models
"""

from __future__ import annotations

import io
import os
import wave
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import scipy.signal
import scipy.fftpack
import scipy.ndimage

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.5
TARGET_WINDOW_SAMPLES = int(TARGET_SAMPLE_RATE * WINDOW_SECONDS)  # 48,000 samples
MIN_AUDIO_SECONDS = 0.25

MEL_N_MELS = 128
MEL_N_FFT = 512
MEL_HOP_LENGTH = 160
MEL_WIN_LENGTH = 400
MEL_FMIN = 20.0
MEL_FMAX = 8000.0
MEL_TARGET_FRAMES = 128

try:
    import librosa
    LIBROSA_AVAILABLE = True
except (ImportError, OSError):
    LIBROSA_AVAILABLE = False

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except (ImportError, OSError):
    SOUNDFILE_AVAILABLE = False


def detect_format_magic(raw_bytes: bytes) -> str:
    """Detect common audio file format from magic bytes."""
    if not raw_bytes or len(raw_bytes) < 12:
        return "unknown"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        return "wav"
    if raw_bytes[:3] == b"ID3" or raw_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xe3"):
        return "mp3"
    if raw_bytes[:4] == b"OggS":
        return "ogg"
    if raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if len(raw_bytes) >= 8 and raw_bytes[4:8] in (b"ftyp", b"moov", b"mdat"):
        return "m4a"
    if raw_bytes[:4] == b"fLaC":
        return "flac"
    if raw_bytes[:2] in (b"\xff\xf1", b"\xff\xf9"):
        return "aac"
    return "unknown"


def _resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample mono float32 waveform from orig_sr to target_sr."""
    if orig_sr == target_sr or orig_sr <= 0:
        return y.astype(np.float32)
    if LIBROSA_AVAILABLE:
        return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    gcd = int(np.gcd(int(orig_sr), int(target_sr)))
    up = int(target_sr) // gcd
    down = int(orig_sr) // gcd
    return scipy.signal.resample_poly(y, up, down).astype(np.float32)


def normalize_audio(y: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Remove DC offset and peak-normalize waveform consistently."""
    if y is None or len(y) == 0:
        return np.zeros(0, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y * (target_peak / peak)
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def pad_or_trim(y: np.ndarray, target_samples: int = TARGET_WINDOW_SAMPLES) -> np.ndarray:
    """Pad short waveforms with zeros or trim long waveforms to exact target_samples."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) == target_samples:
        return y
    if len(y) > target_samples:
        return y[:target_samples]
    pad_len = target_samples - len(y)
    return np.pad(y, (0, pad_len), mode="constant", constant_values=0.0).astype(np.float32)


def _decode_with_pyav(raw_data: bytes, target_sr: int) -> Optional[np.ndarray]:
    """Decode compressed/container audio (M4A, WebM, AAC, MP3, OGG) via PyAV."""
    try:
        import av
        container = av.open(io.BytesIO(raw_data))
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            return None
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        frames = []
        for frame in container.decode(audio=0):
            resampled = resampler.resample(frame)
            if isinstance(resampled, list):
                for rf in resampled:
                    frames.append(rf.to_ndarray()[0])
            elif resampled is not None:
                frames.append(resampled.to_ndarray()[0])
        if frames:
            return np.concatenate(frames).astype(np.float32)
    except Exception as e:
        logger.debug(f"PyAV decode failed: {e}")
    return None


def _decode_with_soundfile(raw_data: bytes, target_sr: int) -> Optional[np.ndarray]:
    """Decode WAV, FLAC, OGG, MP3 via libsndfile."""
    if not SOUNDFILE_AVAILABLE:
        return None
    try:
        data, sr = sf.read(io.BytesIO(raw_data), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        return _resample_audio(data, sr, target_sr)
    except Exception as e:
        logger.debug(f"soundfile decode failed: {e}")
    return None


def _decode_with_wave_strict(raw_data: bytes, target_sr: int) -> Optional[np.ndarray]:
    """Decode valid RIFF/WAVE PCM strictly using Python wave module."""
    if not (len(raw_data) >= 44 and raw_data[:4] == b"RIFF" and raw_data[8:12] == b"WAVE"):
        return None
    try:
        with wave.open(io.BytesIO(raw_data), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if not frames or sr <= 0 or n_channels <= 0:
            return None
        if sampwidth == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            return None
        if n_channels > 1:
            usable = (len(arr) // n_channels) * n_channels
            arr = arr[:usable].reshape(-1, n_channels).mean(axis=1)
        return _resample_audio(arr, sr, target_sr)
    except Exception as e:
        logger.debug(f"Strict wave decode failed: {e}")
    return None


def load_audio(
    file_path: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    target_sr: int = TARGET_SAMPLE_RATE,
    allow_raw_pcm: bool = False,
    normalize: bool = False,
) -> Tuple[Optional[np.ndarray], int, Dict[str, Any]]:
    """
    Safely load audio from file path or bytes into a mono float32 numpy array at target_sr.

    Supports WAV, MP3, M4A, OGG, WebM, FLAC, AAC, and optionally headerless raw PCM
    (when allow_raw_pcm=True). Corrupted or non-audio files return (None, target_sr, info)
    with info['is_valid'] == False.
    """
    raw_data = audio_bytes
    if not raw_data and file_path and os.path.exists(file_path):
        try:
            with open(file_path, "rb") as f:
                raw_data = f.read()
        except Exception as e:
            logger.warning(f"Failed to read audio file {file_path}: {e}")

    info: Dict[str, Any] = {
        "format": "unknown",
        "duration_seconds": 0.0,
        "sample_rate": target_sr,
        "is_valid": False,
        "is_silent": True,
        "peak_amplitude": 0.0,
        "rms_energy": 0.0,
        "error": None,
    }

    if not raw_data or len(raw_data) < 44:
        info["error"] = "empty_or_too_short"
        return None, target_sr, info

    detected_format = detect_format_magic(raw_data)
    ext = os.path.splitext(file_path)[1].lower().lstrip(".") if file_path else ""
    info["format"] = detected_format if detected_format != "unknown" else (ext or "unknown")

    y: Optional[np.ndarray] = None

    # 1. Compressed containers / M4A / WebM / AAC via PyAV first
    if detected_format in ("webm", "m4a", "aac") or ext in ("m4a", "webm", "aac", "mp4"):
        y = _decode_with_pyav(raw_data, target_sr)

    # 2. Standard formats (WAV, FLAC, OGG, MP3) via soundfile
    if y is None:
        y = _decode_with_soundfile(raw_data, target_sr)

    # 3. Strict RIFF/WAVE fallback if soundfile unavailable or header quirky
    if y is None and detected_format == "wav":
        y = _decode_with_wave_strict(raw_data, target_sr)

    # 4. PyAV general fallback for MP3/OGG/other formats if soundfile failed
    if y is None and detected_format in ("mp3", "ogg", "flac", "unknown"):
        y = _decode_with_pyav(raw_data, target_sr)

    # 5. Librosa file-path fallback (handles audioread/ffmpeg backends)
    if y is None and LIBROSA_AVAILABLE and file_path and os.path.exists(file_path):
        try:
            data, _ = librosa.load(file_path, sr=target_sr, mono=True)
            y = data.astype(np.float32)
        except Exception as e:
            logger.debug(f"librosa decode failed: {e}")

    # 6. Explicit headerless raw PCM fallback ONLY when requested (e.g. WebSocket PCM)
    if y is None and allow_raw_pcm and detected_format == "unknown":
        try:
            pcm = raw_data
            if len(pcm) % 2 != 0:
                pcm = pcm[:-1]
            if len(pcm) >= 160:
                y = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception as e:
            logger.warning(f"Raw PCM buffer fallback failed: {e}")

    if y is None or len(y) == 0:
        info["error"] = "corrupted_or_unsupported_audio"
        return None, target_sr, info

    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if len(y) < int(target_sr * MIN_AUDIO_SECONDS):
        info["duration_seconds"] = round(float(len(y) / target_sr), 3)
        info["error"] = "audio_too_short"
        return None, target_sr, info

    # Remove DC offset before checking amplitude & energy
    y = (y - float(np.mean(y))).astype(np.float32)

    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    duration = float(len(y) / target_sr)

    info["duration_seconds"] = round(duration, 2)
    info["peak_amplitude"] = round(peak, 4)
    info["rms_energy"] = round(rms, 6)
    info["is_valid"] = True
    info["is_silent"] = bool(peak < 0.005 or rms < 0.001)

    if normalize and not info["is_silent"]:
        y = normalize_audio(y)

    return y, target_sr, info


def segment_audio(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    segment_duration: float = WINDOW_SECONDS,
    hop_duration: float = HOP_SECONDS,
    pad_short: bool = False,
) -> List[Tuple[np.ndarray, float, float]]:
    """
    Split audio into overlapping fixed-duration windows for consistent analysis.
    Returns list of (segment_array, start_time_sec, end_time_sec).
    """
    if y is None or len(y) == 0:
        return []

    total_duration = len(y) / float(sr)
    seg_samples = int(sr * segment_duration)
    hop_samples = max(1, int(sr * hop_duration))
    min_tail_samples = int(sr * 0.5)

    if len(y) <= seg_samples:
        out_y = pad_or_trim(y, seg_samples) if pad_short else y
        return [(out_y, 0.0, round(total_duration, 2))]

    segments: List[Tuple[np.ndarray, float, float]] = []
    start_idx = 0
    while start_idx + min_tail_samples <= len(y):
        end_idx = min(start_idx + seg_samples, len(y))
        seg_y = y[start_idx:end_idx]
        t_start = round(start_idx / float(sr), 2)
        t_end = round(end_idx / float(sr), 2)
        if pad_short and len(seg_y) < seg_samples:
            seg_y = pad_or_trim(seg_y, seg_samples)
        segments.append((seg_y, t_start, t_end))
        if end_idx == len(y):
            break
        start_idx += hop_samples

    return segments


def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> np.ndarray:
    """Compute a Slaney/HTK triangular Mel filterbank matrix of shape (n_mels, 1 + n_fft // 2)."""
    n_freqs = 1 + n_fft // 2
    low_mel = 2595.0 * np.log10(1.0 + fmin / 700.0)
    high_mel = 2595.0 * np.log10(1.0 + fmax / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
    freqs = np.linspace(0.0, sr / 2.0, n_freqs)

    fbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = hz_pts[m - 1], hz_pts[m], hz_pts[m + 1]
        if f_center > f_left:
            left_slope = (freqs - f_left) / (f_center - f_left)
            fbank[m - 1] += np.maximum(0.0, np.minimum(left_slope, 1.0)) * (freqs <= f_center)
        if f_right > f_center:
            right_slope = (f_right - freqs) / (f_right - f_center)
            fbank[m - 1] += np.maximum(0.0, np.minimum(right_slope, 1.0)) * (freqs > f_center)
    return fbank


def compute_mel_spectrogram(
    y: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    n_mels: int = MEL_N_MELS,
    target_frames: int = MEL_TARGET_FRAMES,
    target_samples: Optional[int] = TARGET_WINDOW_SAMPLES,
) -> np.ndarray:
    """
    Compute a consistent normalized log Mel-spectrogram of shape (n_mels, target_frames).
    Used identically by training, evaluation, and SpectrogramCNN inference.
    """
    sig = normalize_audio(y)
    if target_samples is not None:
        sig = pad_or_trim(sig, target_samples)

    if LIBROSA_AVAILABLE:
        mel = librosa.feature.melspectrogram(
            y=sig,
            sr=sr,
            n_fft=MEL_N_FFT,
            hop_length=MEL_HOP_LENGTH,
            win_length=MEL_WIN_LENGTH,
            n_mels=n_mels,
            fmin=MEL_FMIN,
            fmax=MEL_FMAX,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)
    else:
        _, _, Zxx = scipy.signal.stft(
            sig,
            fs=sr,
            window="hann",
            nperseg=MEL_WIN_LENGTH,
            noverlap=MEL_WIN_LENGTH - MEL_HOP_LENGTH,
            nfft=MEL_N_FFT,
            boundary="zeros",
        )
        power = np.abs(Zxx) ** 2
        fbank = _mel_filterbank(sr, MEL_N_FFT, n_mels, MEL_FMIN, MEL_FMAX)
        mel = np.dot(fbank, power)
        ref = max(float(np.max(mel)), 1e-10)
        mel_db = 10.0 * np.log10(np.maximum(mel, ref * 1e-8) / ref)

    min_val = float(np.min(mel_db))
    max_val = float(np.max(mel_db))
    if max_val - min_val > 1e-5:
        norm_mel = (mel_db - min_val) / (max_val - min_val)
    else:
        norm_mel = np.zeros_like(mel_db, dtype=np.float32)

    if target_frames is not None and norm_mel.shape != (n_mels, target_frames):
        zoom_h = n_mels / float(norm_mel.shape[0])
        zoom_w = target_frames / float(norm_mel.shape[1])
        norm_mel = scipy.ndimage.zoom(norm_mel, (zoom_h, zoom_w), order=1)

    return np.clip(norm_mel, 0.0, 1.0).astype(np.float32)
