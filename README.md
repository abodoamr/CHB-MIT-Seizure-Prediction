# AuraAlert Backend AI

Seizure prediction API backend using ensemble deep learning models.

## Overview

This Django API provides real-time seizure prediction from EEG data using an ensemble of 7 LOOCV-trained CNN-Transformer models.

**Performance (validated on CHB-MIT dataset, patient chb01):**
- **Recall:** 96.8%
- **False Alarm Rate:** 0.38/hour
- **Prediction Window:** Up to 60 minutes before seizure

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Models Directory
```bash
# Set path to trained model files
export MODELS_DIR=/path/to/experiments/chb01/checkpoints
```

### 3. Run Server
```bash
cd backend
python manage.py runserver 8000
```

Or use the provided scripts:
```bash
# Linux/Mac
./run_server.sh

# Windows
run_server.bat
```

## API Endpoints

### POST `/api/predict/`
Single segment seizure prediction.

**Request:**
```json
{
  "sample_rate": 256,
  "data": [[...], [...], ...],
  "data_format": "json"
}
```

**Response:**
```json
{
  "seizure_alert": false,
  "analysis_time": "11:45 AM, Dec 08",
  "result": "Stable",
  "confidence": 98.5,
  "ai_detected": "Normal brainwave patterns",
  "probability": 0.0075,
  "alert_level": "low"
}
```

### POST `/api/predict/batch/`
Batch prediction for multiple segments.

### GET `/api/health/`
Health check endpoint.

### GET `/api/status/`
Get predictor status (models loaded, configuration).

### POST `/api/reset/`
Reset prediction history (for new session).

## Data Format

**Input:** 5 seconds of 23-channel EEG at 256 Hz
- Shape: (1280, 23) or (23, 1280)
- Format: JSON array or base64-encoded float32

**Channels:** Standard 10-20 montage (FP1-F7, F7-T7, T7-P7, ...)

## Response Fields

| Field | Type | Description |
|-------|------|-------------|
| `seizure_alert` | bool | `true` = seizure warning, `false` = safe |
| `result` | string | "Stable" or "At Risk" |
| `confidence` | float | Confidence percentage (0-100) |
| `ai_detected` | string | Human-readable detection message |
| `analysis_time` | string | Timestamp of analysis |
| `probability` | float | Raw prediction probability (0-1) |
| `alert_level` | string | "low", "medium", "high", "critical" |

## Model Architecture

- **Input:** (batch, 1280, 23, 1) EEG segments
- **Encoder:** 3 Conv2D blocks (32→64→128 filters)
- **Transformer:** 2 blocks with 8-head attention
- **Output:** Binary sigmoid (preictal probability)

## Requirements

- Python 3.9+
- TensorFlow 2.15+
- Django 5.x
- NumPy, SciPy

## License

MIT
