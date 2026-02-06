"""
API views for seizure prediction.

Endpoints:
- POST /api/predict/ - Single segment prediction
- POST /api/predict/batch/ - Multiple segments prediction
- POST /api/predict/stream/ - Streaming prediction with buffer
- GET /api/health/ - Health check
- GET /api/status/ - Predictor status
"""

import json
import base64
import logging
from typing import Dict, Any

import numpy as np
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from prediction.predictor import get_predictor
from prediction.preprocessing import preprocess_single_segment, preprocess_eeg

logger = logging.getLogger(__name__)


@csrf_exempt
@require_http_methods(["POST"])
def predict(request) -> JsonResponse:
    """
    Single segment seizure prediction.
    
    Request body (JSON):
    {
        "sample_rate": 256,
        "channels": ["FP1-F7", "F7-T7", ...],  // Optional, 23 channels expected
        "data": "BASE64_ENCODED_FLOAT32_ARRAY",  // Shape: (1280, 23) flattened
        "data_format": "base64" | "json",  // Default: "base64"
        "apply_smoothing": true  // Optional, default true
    }
    
    Alternative JSON format for data:
    {
        "sample_rate": 256,
        "data": [[ch1_samples...], [ch2_samples...], ...],  // (23, 1280) or (1280, 23)
        "data_format": "json"
    }
    
    Response:
    {
        "seizure_alert": true,  // PRIMARY: true = seizure warning, false = safe
        "probability": 0.87,
        "prediction": "preictal",  // "preictal" = seizure coming, "interictal" = normal
        "alert_level": "high",  // "low", "medium", "high", "critical"
        "individual_predictions": [0.85, 0.89, ...],
        "smoothed": true,
        "n_models": 7
    }
    """
    try:
        body = json.loads(request.body)
    except json.JSONDecodeError as e:
        return JsonResponse({"error": f"Invalid JSON: {e}"}, status=400)
    
    # Extract parameters
    sample_rate = body.get("sample_rate", 256)
    data_format = body.get("data_format", "base64")
    apply_smoothing = body.get("apply_smoothing", True)
    
    # Parse EEG data
    try:
        if data_format == "base64":
            # Decode base64 to numpy array
            encoded_data = body.get("data", "")
            decoded = base64.b64decode(encoded_data)
            raw_data = np.frombuffer(decoded, dtype=np.float32)
            
            # Reshape to (1280, 23) - 5 seconds, 23 channels
            expected_samples = 1280 * 23
            if len(raw_data) != expected_samples:
                return JsonResponse({
                    "error": f"Expected {expected_samples} samples, got {len(raw_data)}. "
                             f"Data should be 5 seconds × 23 channels = 1280 × 23 samples."
                }, status=400)
            
            raw_data = raw_data.reshape(1280, 23)
            
        elif data_format == "json":
            # Parse JSON array
            data_array = body.get("data", [])
            raw_data = np.array(data_array, dtype=np.float32)
            
            # Handle (23, 1280) or (1280, 23)
            if raw_data.shape == (23, 1280):
                raw_data = raw_data.T
            elif raw_data.shape != (1280, 23):
                return JsonResponse({
                    "error": f"Invalid data shape {raw_data.shape}. "
                             f"Expected (1280, 23) or (23, 1280)."
                }, status=400)
        else:
            return JsonResponse({
                "error": f"Unknown data_format: {data_format}. Use 'base64' or 'json'."
            }, status=400)
            
    except Exception as e:
        logger.error(f"Error parsing EEG data: {e}")
        return JsonResponse({"error": f"Error parsing data: {e}"}, status=400)
    
    # Preprocess the segment
    try:
        segment = preprocess_single_segment(
            raw_data, 
            sample_rate=sample_rate,
            scale_to_uv=False  # Assume data is already in appropriate units
        )
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        return JsonResponse({"error": f"Preprocessing error: {e}"}, status=500)
    
    # Get prediction
    try:
        predictor = get_predictor()
        result = predictor.predict_single(segment, apply_smoothing=apply_smoothing)
        return JsonResponse(result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return JsonResponse({"error": f"Prediction error: {e}"}, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def predict_batch(request) -> JsonResponse:
    """
    Batch prediction on multiple segments or continuous EEG.
    
    Request body:
    {
        "sample_rate": 256,
        "data": "BASE64_ENCODED_FLOAT32_ARRAY",  // Multiple 5-second segments
        "data_format": "base64" | "json",
        "segment_seconds": 5,  // Optional, for automatic segmentation
    }
    
    Response:
    {
        "predictions": [
            {"segment": 0, "probability": 0.23, "prediction": "interictal"},
            {"segment": 1, "probability": 0.87, "prediction": "preictal"},
            ...
        ],
        "summary": {
            "n_segments": 10,
            "mean_probability": 0.45,
            "max_probability": 0.87,
            "alert_segments": 3
        }
    }
    """
    try:
        body = json.loads(request.body)
    except json.JSONDecodeError as e:
        return JsonResponse({"error": f"Invalid JSON: {e}"}, status=400)
    
    sample_rate = body.get("sample_rate", 256)
    data_format = body.get("data_format", "base64")
    
    try:
        if data_format == "base64":
            encoded_data = body.get("data", "")
            decoded = base64.b64decode(encoded_data)
            raw_data = np.frombuffer(decoded, dtype=np.float32)
            
            # Determine shape - must be divisible by 23 (channels)
            n_samples = len(raw_data) // 23
            if len(raw_data) % 23 != 0:
                return JsonResponse({
                    "error": "Data length must be divisible by 23 (number of channels)"
                }, status=400)
            
            raw_data = raw_data.reshape(n_samples, 23)
            
        elif data_format == "json":
            data_array = body.get("data", [])
            raw_data = np.array(data_array, dtype=np.float32)
            if raw_data.shape[0] == 23:
                raw_data = raw_data.T
        else:
            return JsonResponse({"error": "Unknown data_format"}, status=400)
            
    except Exception as e:
        return JsonResponse({"error": f"Error parsing data: {e}"}, status=400)
    
    # Preprocess (includes segmentation)
    try:
        segments = preprocess_eeg(raw_data, sample_rate=sample_rate, scale_to_uv=False)
        
        if len(segments) == 0:
            return JsonResponse({
                "error": "Not enough data for segmentation. Need at least 5 seconds (1280 samples)."
            }, status=400)
            
    except Exception as e:
        return JsonResponse({"error": f"Preprocessing error: {e}"}, status=500)
    
    # Get predictions
    try:
        predictor = get_predictor()
        result = predictor.predict(segments, apply_smoothing=False)
        
        # Build per-segment results
        individual = result.get("individual_predictions", [])
        # For batch, we want all segment predictions, not just the last one
        
        # Re-run to get all segment predictions
        all_preds = []
        for model in predictor.models:
            preds = model.predict(segments, verbose=0).reshape(-1)
            all_preds.append(preds)
        
        all_preds = np.array(all_preds)
        ensemble_preds = np.mean(all_preds, axis=0)
        
        predictions = []
        for i, prob in enumerate(ensemble_preds):
            predictions.append({
                "segment": i,
                "probability": round(float(prob), 4),
                "prediction": "preictal" if prob >= 0.5 else "interictal",
            })
        
        summary = {
            "n_segments": len(ensemble_preds),
            "mean_probability": round(float(np.mean(ensemble_preds)), 4),
            "max_probability": round(float(np.max(ensemble_preds)), 4),
            "alert_segments": int(np.sum(ensemble_preds >= 0.5)),
        }
        
        return JsonResponse({
            "predictions": predictions,
            "summary": summary,
            "n_models": len(predictor.models),
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return JsonResponse({"error": f"Prediction error: {e}"}, status=500)


@require_http_methods(["GET"])
def health(request) -> JsonResponse:
    """Health check endpoint."""
    return JsonResponse({
        "status": "healthy",
        "service": "seizure-prediction-api",
    })


@require_http_methods(["GET"])
def status(request) -> JsonResponse:
    """Get predictor status."""
    try:
        predictor = get_predictor()
        return JsonResponse(predictor.get_status())
    except Exception as e:
        return JsonResponse({
            "error": str(e),
            "models_loaded": False,
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def reset_session(request) -> JsonResponse:
    """Reset prediction history for new session."""
    try:
        predictor = get_predictor()
        predictor.reset_history()
        return JsonResponse({"status": "reset", "message": "Prediction history cleared"})
    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
