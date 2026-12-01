# 🛡️ EchoShield — Real-Time AI Scammer Interceptor

> Protect yourself from phone scams with live deepfake voice detection, scam tactic recognition, and an AI negotiator that wastes scammers' time.

**EchoShield** is a comprehensive multi-platform solution combining:
- 🎙️ **Real-time voice analysis** via WebSocket
- 🤖 **Deepfake detection** using PyTorch deep learning models
- 🎯 **Scam pattern recognition** with NLP-based threat classification
- 🧠 **AI negotiator** that generates strategic responses to waste scammers' time
- 📊 **Dashboard** for monitoring threats and call history
- 🔐 **End-to-end authentication** with JWT tokens

---

## 📁 Project Structure

```
├── api/                        # Vercel Serverless Function entrypoint
│   ├── index.py                # FastAPI serverless handler
│   └── requirements.txt        # Serverless-optimized Python dependencies
├── backend/                    # Python FastAPI backend
│   ├── app/
│   │   ├── main.py             # FastAPI application entry point
│   │   ├── api/
│   │   │   ├── auth.py         # Signup, login, JWT endpoints
│   │   │   ├── audio.py        # /stream-audio, /analyze-audio
│   │   │   └── analysis.py     # /analyze, /call-logs, /stats
│   │   ├── core/
│   │   │   ├── database.py     # MongoDB Atlas connection (with mock fallback)
│   │   │   └── security.py     # JWT creation/validation, bcrypt hashing
│   │   ├── models/
│   │   │   ├── user.py         # User document model + Pydantic schemas
│   │   │   └── call_log.py     # CallLog document model + ThreatResult
│   │   └── services/
│   │       ├── transcription.py     # OpenAI Whisper speech-to-text
│   │       ├── deepfake_detector.py # PyTorch SpectrogramCNN analysis
│   │       ├── scam_detector.py     # NLP urgency pattern detection
│   │       ├── threat_classifier.py # Multi-signal threat scoring
│   │       └── negotiator.py        # AI time-wasting strategy generator
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── run.py
│   └── .env.example
├── flutter-app/                # Flutter mobile app (Android + iOS)
├── public/                     # Static assets for Vercel deployment
│   └── index.html              # High-performance web dashboard
├── web-dashboard/              # Single-file web app
│   └── index.html              # Landing page + full dashboard SPA
├── vercel.json                 # Vercel deployment & routing configuration
└── docker-compose.yml          # One-command deployment
```

---

## ⚡ Deploy to Vercel (Instant Fullstack)

EchoShield is pre-configured for seamless fullstack deployment on **Vercel** with zero complex setup.

### Option A: Via GitHub (Recommended)
1. Push this repository to **GitHub**.
2. Go to [vercel.com](https://vercel.com) and click **"Add New Project"**.
3. Import your **echoshield** repository.
4. Leave the **Build Command** and **Output Directory** empty (Vercel uses `vercel.json` automatically).
5. (Optional) In **Environment Variables**, add:
   - `MONGO_URI`: Your MongoDB Atlas connection string (e.g. `mongodb+srv://...`). If omitted, EchoShield automatically runs in high-speed in-memory mock mode.
   - `JWT_SECRET_KEY`: A 32+ character random secret.
   - `ANTHROPIC_API_KEY`: (Optional) For AI negotiator generation.
6. Click **Deploy**. Your app is live at `https://<your-project>.vercel.app`!

### Option B: Via Vercel CLI
```bash
# 1. Install Vercel CLI
npm install -g vercel

# 2. Deploy from the project root
vercel --prod
```

---

## 🚀 Quick Start (Local Development)

### Prerequisites

- Python 3.11+
- Flutter 3.3+ (for mobile app)
- MongoDB Atlas account (or local MongoDB)
- Node.js (optional, for serving web dashboard)
- `ffmpeg` (required for audio processing)

---

## 🔧 Backend Setup

### 1. Install dependencies

```bash
cd echoshield/backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install AI dependencies (optional but recommended)

```bash
# Whisper for real transcription
pip install openai-whisper

# PyTorch for deepfake detection
pip install torch torchaudio librosa Pillow torchvision

# Install ffmpeg (required by Whisper)
# macOS:
brew install ffmpeg
# Ubuntu:
sudo apt install ffmpeg
# Windows: download from https://ffmpeg.org/download.html
```

### 3. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```env
# MongoDB Atlas (get from https://cloud.mongodb.com)
MONGO_URI=mongodb+srv://username:password@cluster.mongodb.net/echoshield

# JWT secret (change this!)
JWT_SECRET_KEY=your-super-secret-key-at-least-32-chars

# Whisper model size (tiny/base/small/medium/large)
WHISPER_MODEL=base

# Optional: Anthropic API for dynamic negotiator strategies
ANTHROPIC_API_KEY=sk-ant-...
```

> 💡 **Local MongoDB**: Use `MONGO_URI=mongodb://localhost:27017/echoshield` for a local instance.

> 💡 **Mock Mode**: If no MongoDB connection is available, the backend automatically falls back to a simulated `mock_db` mode, allowing you to test the AI and UI without setting up a database.

### 4. Run the backend

```bash
python run.py
```

Backend runs at: **http://localhost:8000**
API docs at: **http://localhost:8000/docs**

---

## 📱 Flutter Mobile App Setup

### 1. Install Flutter

Follow the official guide: https://docs.flutter.dev/get-started/install

### 2. Install dependencies

```bash
cd echoshield/flutter-app
flutter pub get
```

### 3. Configure API URL

The app defaults to `http://10.0.2.2:8000` (Android emulator → localhost).

For a real device or different server, set via `--dart-define`:

```bash
flutter run --dart-define=API_BASE_URL=http://YOUR_SERVER_IP:8000
```

### 4. Run the app

```bash
# Android (emulator or physical device)
flutter run

# Build release APK
flutter build apk --release --dart-define=API_BASE_URL=http://YOUR_SERVER:8000

# Build release AAB for Google Play Store
flutter build appbundle --release --dart-define=API_BASE_URL=http://YOUR_SERVER:8000
```

### 5. iOS Setup (macOS only)

```bash
cd ios && pod install && cd ..
flutter run -d ios
```

> ⚠️ **Microphone Permission**: The app requires microphone and phone state permissions. Accept these when prompted.

### 6. Running on Physical Device

**Android:**
```bash
# Enable USB debugging on your phone
# Connect via USB
flutter run -d all  # Shows all available devices
```

**iOS:**
```bash
# Sign the app with your Apple developer account
flutter run -d <device-id>
```

---

## 🌐 Web Dashboard Setup

### Option 1: Open directly

```bash
open echoshield/web-dashboard/index.html
```

### Option 2: Serve with Python

```bash
cd echoshield/web-dashboard
python -m http.server 3000
# Open http://localhost:3000
```

### Option 3: Serve with nginx (production)

```nginx
server {
    listen 80;
    root /path/to/echoshield/web-dashboard;
    index index.html;
    location / { try_files $uri $uri/ /index.html; }
}
```

> 💡 **CORS Note**: Make sure the backend is running and CORS is enabled for your web domain. By default, `allow_origins=["*"]` allows all origins.

---

## 🎤 Presentation & Live Demo Guide

If you are showcasing EchoShield at a presentation, follow these crucial steps to ensure the mobile app connects to your laptop's backend over the presentation network:

1. **Both devices must be on the SAME Wi-Fi network.**
2. **Find your laptop's IPv4 address:** Run `ipconfig` (Windows) or `ifconfig` (Mac/Linux). Look for an IP like `192.168.x.x` or `10.x.x.x`.
3. **Run the Flutter app pointing to that IP:**
   ```bash
   flutter run --dart-define=API_BASE_URL=http://<YOUR_LAPTOP_IP>:8000
   ```
4. **Fallback Plan:** If the school/office firewall blocks local ports, simply open the Web Dashboard (`http://localhost:8000`) and use the built-in **Analyzer** tab to manually paste scam transcripts and demonstrate the AI without the mobile app.

---

## � Running Everything Together

### Development Mode (All Components)

**Terminal 1 - Backend:**
```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python run.py
# Backend runs at: http://localhost:8000
```

**Terminal 2 - Flutter App:**
```bash
cd flutter-app
flutter pub get
flutter run
# Select your target device when prompted
```

**Terminal 3 - Web Dashboard:**
```bash
cd web-dashboard
python -m http.server 3000
# Open: http://localhost:3000
```

### Using Docker Compose (Production-like)

```bash
cd echoshield
# Copy and configure env file
cp backend/.env.example backend/.env
# Edit backend/.env with your MongoDB URI

# Start everything (MongoDB, Backend, Web Dashboard)
docker-compose up -d

# View logs
docker-compose logs -f

# Stop everything
docker-compose down

# Services available at:
# Backend API:   http://localhost:8000
# Web Dashboard: http://localhost:3000
# API Docs:      http://localhost:8000/docs
# MongoDB:       localhost:27017
```

---

## ☁️ Cloud Deployment

### Backend on Railway / Render

1. Push the `backend/` folder to GitHub
2. Connect to [Railway](https://railway.app) or [Render](https://render.com)
3. Set environment variables from `.env.example`
4. Deploy — get a public URL like `https://echoshield-api.railway.app`

### Backend on AWS/GCP/Azure

```bash
# Build Docker image
docker build -t echoshield-backend ./backend

# Tag and push to ECR/GCR/ACR
docker tag echoshield-backend YOUR_REGISTRY/echoshield-backend:latest
docker push YOUR_REGISTRY/echoshield-backend:latest
```

### Web Dashboard on Vercel/Netlify

```bash
# Vercel
npx vercel ./web-dashboard

# Netlify drag-and-drop:
# Upload the web-dashboard/ folder at app.netlify.com
```

---

## 🔌 API Reference

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/health` | GET | No | Health check |
| `/auth/signup` | POST | No | Create new user account |
| `/auth/login` | POST | No | Authenticate and get JWT |
| `/auth/me` | GET | Yes | Get current user info |
| `/auth/call-history` | GET | Yes | Get user's call history |
| `/stream-audio` | POST | Yes | Upload audio chunk for live analysis |
| `/analyze-audio` | POST | Yes | Analyze a complete audio recording |
| `/analyze` | POST | Yes | Analyze transcript text directly |
| `/call-logs` | GET | Yes | Get all call logs |
| `/stats` | GET | Yes | Get user statistics |

### Example: Analyze transcript

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"transcript": "Your account will be blocked. Send money immediately."}'
```

Response:
```json
{
  "call_log_id": "...",
  "transcript": "Your account will be blocked. Send money immediately.",
  "is_deepfake": false,
  "deepfake_confidence": 0.12,
  "urgency_detected": true,
  "urgency_score": 0.95,
  "urgency_phrases_found": ["send money immediately", "account will be blocked"],
  "overall_threat_score": 0.87,
  "threat_level": "CRITICAL",
  "negotiator_strategy": "Act confused and say you need to find your reading glasses...",
  "alert_required": true
}
```

---

## 🧠 AI Architecture & Deepfake Evaluation

### Threat Classification Logic (`threat_classifier.py`)

EchoShield keeps **scam-language detection** (`scam_language_score`), **voice authenticity** (`voice_authenticity_status`: `"verified"` or `"unverified"`), and **overall threat score** strictly separated:

- **When deepfake detection is unverified** (`detector_status: "unverified"`): voice authenticity is isolated completely from the threat score so a missing/untrained checkpoint never inflates or dilutes `overall_threat_score`.
- **When deepfake detection is verified** (`detector_status: "verified"`):
  - Verified AI voice + scam tactics escalates to `CRITICAL` (`min(max(scam_score, 0.75) + 0.20, 1.0)`).
  - Verified AI voice without scam tactics (e.g., benign IVR/assistant) is capped at `MEDIUM` (`<= 0.45`).
  - Verified natural human voice preserves the full `scam_score` (human scammers are never downgraded).

```
LOW      = score < 0.35
MEDIUM   = 0.35 ≤ score < 0.55
HIGH     = 0.55 ≤ score < 0.80
CRITICAL = score ≥ 0.80
```

### Deepfake / Voice Authenticity Detection Pipeline

1. **Unified Preprocessing (`backend/app/ml/preprocessing.py`)** — Shared identically across training, evaluation, and inference:
   - Multi-format decoding for **WAV, MP3, M4A, OGG, WebM, FLAC, AAC** (via PyAV, `soundfile`, strict `wave`, and `librosa`), rejecting corrupted/truncated streams instead of misinterpreting them as raw PCM.
   - Automatic mono downmixing, resampling to **16,000 Hz**, DC-offset removal, silence checks (`peak >= 0.005`, `rms >= 0.001`), and deterministic peak normalization (`0.95`).
   - Overlapping windowing for recordings longer than 3.0s (**3.0s windows, 1.5s hop**, 50% overlap), returning per-window scores, window count, and timestamps of suspicious windows, aggregated via speech-energy-weighted probability averaging.
   - Consistent padding/trimming (`48,000` samples) and 128-band log Mel-spectrogram generation (`128 × 128`) for neural models.
2. **Active Model Backends (`backend/app/services/deepfake_detector.py`)**:
   - **Default Production Model (`.pkl`)**: 5-fold Platt-calibrated `HistGradientBoostingClassifier` over 91 acoustic features (`RobustScaler` fit strictly on training windows), loaded from `backend/app/ml/voice_classifier.pkl`.
   - **Optional PyTorch / HuggingFace Models**: Supports trained `.pt`/`.pth` checkpoints for `SpectrogramCNN` and `RawNet2Light` (when `torch` is installed), or an explicit HuggingFace `audio-classification` model via `DEEPFAKE_HF_MODEL`.
   - **Explicit Unverified Behavior**: No pre-trained PyTorch weights are bundled for `SpectrogramCNN` or `RawNet2Light`. If `DEEPFAKE_MODEL_PATH` is unset, missing, or invalid, the detector does **not** run random weights and explicitly returns `detector_status: "unverified"`, `is_deepfake: false`, and `deepfake_confidence: 0.0`.

### Dataset & Leakage-Free Splits (`backend/ml_training/dataset_splits.py`)

Audio samples across 3 categories (`AI_GENERATED`: 472, `ROBOCALL_IVR`: 300, `NATURAL_HUMAN`: 631) are partitioned with **strict speaker and corpus separation** (zero file or speaker overlap across splits):

| Split | Human Speakers / Bonafide Sources | AI / Spoof Sources | IVR / Robocall | Total Files (3s Windows) |
|---|---|---|---|---|
| **Train** | `cmu_bdl`, `cmu_jmk`, `cmu_clb`, `asv15_auth` (312) | `asv15_spoof` (140), `gtts_neural` 0–69 (70) | FreeSWITCH Callie 0–179 (180) | 702 (1,274 windows) |
| **Val (Dev)** | `cmu_rms` (80, unseen speaker) | `asv15_spoof` (49), `gtts_neural` 70–84 (15) | FreeSWITCH Callie 180–239 (60) | 204 (343 windows) |
| **Test (Held-Out)** | `cmu_slt`, `cmu_awb`, `asv17_auth` (239, unseen speakers) | `asv17_spoof` (183, unseen corpus), `gtts_neural` 85–99 (15) | FreeSWITCH Callie 240–299 (60) | 497 (852 windows) |

### Threshold Selection

Instead of assuming an arbitrary `0.60` cutoff, `train_voice_classifier.py` calibrates probabilities on Training data (5-fold CV) and selects the decision threshold by minimizing **Equal Error Rate (EER)** on the unseen Validation split:
- Validation EER: **1.85%** at threshold **`0.4896`** (saved as `optimal_threshold` in `backend/app/ml/voice_model_metadata.json`).
- Overridable at runtime via `DEEPFAKE_THRESHOLD`.

### Evaluation Methodology & Actual Measured Metrics (`backend/evaluate_deepfake.py`)

Run reproducible evaluation on the held-out Test split via:

```bash
python backend/evaluate_deepfake.py --split test --output backend/evaluation_results.json
```

Measured results on the **strict speaker- and corpus-disjoint Held-Out Test split** (`backend/evaluation_results.json`, Bonafide Human vs. AI/Spoof, **437 files**: 198 spoof / 239 bonafide, threshold `0.4896`):

| Metric | Measured Value |
|---|---|
| **Accuracy** | **60.64%** |
| **Precision** | **55.42%** |
| **Recall** | **67.17%** |
| **F1-Score** | **60.73%** |
| **ROC-AUC** | **0.6574** |
| **Equal Error Rate (EER)** | **37.77%** (at threshold `0.5244`) |
| **False Positive Rate (FPR)** | **44.77%** |
| **False Negative Rate (FNR)** | **32.83%** |
| **Confusion Matrix** | `TN=132, FP=107, FN=65, TP=133` |

When automated IVR (`freeswitch_ivr`, 60 files) is included as non-AI negative (`--include-ivr`, 497 test files, recorded in `voice_model_metadata.json`), binary AI detection measures **65.39% accuracy**, **0.7243 ROC-AUC**, **33.81% EER**, and **100.0%** accuracy on `freeswitch_ivr` and `gtts_test`.

**Per-Source / Per-Speaker Test Breakdown:**
- `gtts_test` (unseen neural TTS scripts, n=15): **100.0%** accuracy (mean score `0.9734`)
- `freeswitch_ivr` (automated telephony IVR, n=60): **100.0%** accuracy (mean score `0.0092`)
- `cmu_slt` (unseen US female speaker, n=142): **77.5%** accuracy (mean score `0.3153`)
- `asv17_spoof` (unseen ASVspoof 2017 corpus, n=183): **64.5%** accuracy (mean score `0.5438`)
- `asv17_auth` (unseen ASVspoof 2017 bonafide, n=17): **58.8%** accuracy (mean score `0.4089`)
- `cmu_awb` (unseen Scottish male speaker, n=80): **15.0%** accuracy (mean score `0.6428`)

### Limitations

1. **Accent & Channel Sensitivity**: Under strict speaker-disjoint evaluation, unseen accents not represented in training human speech (e.g., Scottish speaker `cmu_awb`, 15.0% accuracy) trigger elevated false positives because acoustic MFCC statistics correlate with speaker/accent shifts.
2. **Cross-Task Generalization (TTS vs. Replay)**: Training spoofs consist of synthetic TTS/VC (`ASVspoof 2015` + `gTTS`), whereas the `ASVspoof 2017` test partition consists of physical-access replay attacks (64.5% accuracy).
3. **PyTorch Neural Weights**: `SpectrogramCNN` and `RawNet2Light` architectures are implemented in `deepfake_detector.py`, but no pre-trained `.pt`/`.pth` weights are bundled in the repository; unless a verified checkpoint is supplied via `DEEPFAKE_MODEL_PATH` or `DEEPFAKE_HF_MODEL`, PyTorch-only mode reports `detector_status: "unverified"`.

### Scam Detection Patterns

25+ weighted regex patterns + TF-IDF ML classifier (`scam_detector.py`) covering:
- Urgency demands: "send money immediately", "transfer funds now"
- Account threats: "account will be blocked/suspended"
- Fear tactics: "you will be arrested", "warrant issued"
- Isolation: "don't hang up", "don't tell anyone"
- Payment manipulation: "gift card payment", "bitcoin transfer"
- Authority impersonation: IRS, Social Security, bank fraud

---

## 📋 Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017/echoshield` | MongoDB connection string |
| `JWT_SECRET_KEY` | (required) | JWT signing secret — change in production! |
| `JWT_EXPIRE_MINUTES` | `1440` | Token expiry (24 hours) |
| `WHISPER_MODEL` | `base` | Whisper model: tiny/base/small/medium/large |
| `DEEPFAKE_MODEL_PATH` | `` | Path to trained deepfake checkpoint (`.pkl`, `.pt`, `.pth`) |
| `DEEPFAKE_HF_MODEL` | `` | Optional HuggingFace audio-classification model ID |
| `DEEPFAKE_THRESHOLD` | `0.4896` | Optional override for model's calibrated EER threshold |
| `ANTHROPIC_API_KEY` | `` | For dynamic AI negotiator strategies |
| `TELEGRAM_BOT_TOKEN` | `` | Optional Telegram alert bot |
| `TELEGRAM_CHAT_ID` | `` | Optional Telegram alert recipient |

---

## 🔒 Security Notes

- Passwords are hashed with **bcrypt** (cost factor 12)
- JWTs expire after 24 hours by default
- All audio is processed server-side and not stored permanently
- Change `JWT_SECRET_KEY` before production deployment
- Use HTTPS in production (use a reverse proxy like nginx/Caddy)
- MongoDB Atlas has built-in encryption at rest

---

## 📦 Feature Checklist

- [x] User signup/login with JWT authentication
- [x] bcrypt password hashing
- [x] MongoDB Atlas storage (users, transcripts, threat scores)
- [x] OpenAI Whisper transcription (with mock fallback)
- [x] PyTorch SpectrogramCNN deepfake detection
- [x] 25+ urgency phrase pattern detection
- [x] Multi-signal threat classification (LOW/MEDIUM/HIGH/CRITICAL)
- [x] AI Negotiator strategy generator
- [x] Flutter mobile app with neon dark UI
- [x] Animated threat gauge widget
- [x] Call log history
- [x] Real-time threat alert overlay
- [x] Vibration alerts for HIGH/CRITICAL threats
- [x] Push notifications
- [x] Web dashboard with landing page
- [x] Interactive threat meter chart
- [x] AI Negotiator chatbot in web UI
- [x] Simulate scam call button for testing
- [x] Docker Compose deployment
- [x] Cloud deployment instructions

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit changes: `git commit -m 'Add my feature'`
4. Push: `git push origin feature/my-feature`
5. Open a Pull Request

---

*Built with ❤️ to protect people from phone scammers.*
