"""
Ensemble seizure predictor using LOOCV-trained models.

This module provides:
- Loading and caching of 7 LOOCV models
- Ensemble prediction (mean, median, max, vote)
- Smoothing and threshold-based alerting
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from threading import Lock
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


class EnsemblePredictor:
    """
    Ensemble predictor using 7 LOOCV-trained models.
    
    Uses mean averaging by default, with optional smoothing.
    Thread-safe singleton pattern for Django.
    """
    
    _instance = None
    _lock = Lock()
    
    # Production settings from experiments
    DEFAULT_THRESHOLD = 0.5
    SMOOTHING_WINDOW = 3
    ENSEMBLE_METHOD = "mean"
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(
        self,
        models_dir: Optional[str] = None,
        n_models: int = 7,
    ):
        """
        Initialize the ensemble predictor.
        
        Args:
            models_dir: Directory containing the .keras model files
            n_models: Number of LOOCV models (default 7)
        """
        if self._initialized:
            return
        
        self.models: List[Any] = []
        self.n_models = n_models
        self.models_loaded = False
        self._prediction_history: List[float] = []
        
        # Determine models directory
        if models_dir:
            self.models_dir = Path(models_dir)
        else:
            # Try to find models in common locations
            possible_paths = [
                Path(__file__).parent.parent.parent.parent / "experiments" / "chb01" / "checkpoints",
                Path(__file__).parent.parent / "models" / "checkpoints",
                Path(os.environ.get("MODELS_DIR", "")) / "checkpoints",
            ]
            self.models_dir = None
            for path in possible_paths:
                if path.exists():
                    self.models_dir = path
                    break
            
            if self.models_dir is None:
                logger.warning("Models directory not found. Set MODELS_DIR environment variable.")
                self.models_dir = Path("models/checkpoints")
        
        self._initialized = True
    
    def load_models(self) -> bool:
        """
        Load all LOOCV models into memory.
        
        Returns:
            True if models loaded successfully, False otherwise
        """
        if self.models_loaded:
            return True
        
        try:
            import tensorflow as tf
            
            self.models = []
            
            for i in range(self.n_models):
                model_path = self.models_dir / f"best_model_patientchb01_seizure{i}_preictal60_run42.keras"
                
                if not model_path.exists():
                    logger.error(f"Model not found: {model_path}")
                    continue
                
                logger.info(f"Loading model {i+1}/{self.n_models}: {model_path.name}")
                model = tf.keras.models.load_model(str(model_path))
                self.models.append(model)
            
            if len(self.models) == 0:
                logger.error("No models loaded!")
                return False
            
            self.models_loaded = True
            logger.info(f"Successfully loaded {len(self.models)} models")
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False
    
    def predict(
        self,
        segments: np.ndarray,
        method: str = "mean",
        apply_smoothing: bool = True,
    ) -> Dict[str, Any]:
        """
        Run ensemble prediction on preprocessed segments.
        
        Args:
            segments: Preprocessed EEG segments of shape (n, 1280, 23, 1)
            method: Ensemble method - "mean", "median", "max", or "vote"
            apply_smoothing: Whether to apply temporal smoothing
        
        Returns:
            Dictionary with prediction results:
            {
                "probability": float,
                "prediction": "interictal" | "preictal",
                "alert_level": "low" | "medium" | "high" | "critical",
                "individual_predictions": List[float],
                "smoothed": bool
            }
        """
        if not self.models_loaded:
            if not self.load_models():
                return {
                    "error": "Models not loaded",
                    "probability": 0.0,
                    "prediction": "unknown",
                    "alert_level": "unknown",
                }
        
        if len(segments) == 0:
            return {
                "error": "No segments provided",
                "probability": 0.0,
                "prediction": "unknown",
                "alert_level": "unknown",
            }
        
        # Get predictions from all models
        all_predictions = []
        for model in self.models:
            preds = model.predict(segments, verbose=0).reshape(-1)
            all_predictions.append(preds)
        
        all_predictions = np.array(all_predictions)  # (n_models, n_segments)
        
        # Combine predictions using ensemble method
        if method == "mean":
            ensemble_pred = np.mean(all_predictions, axis=0)
        elif method == "median":
            ensemble_pred = np.median(all_predictions, axis=0)
        elif method == "max":
            ensemble_pred = np.max(all_predictions, axis=0)
        elif method == "vote":
            votes = (all_predictions >= 0.5).astype(float)
            ensemble_pred = np.mean(votes, axis=0)
        else:
            ensemble_pred = np.mean(all_predictions, axis=0)
        
        # Get the latest prediction (last segment)
        current_prob = float(ensemble_pred[-1]) if len(ensemble_pred) > 0 else 0.0
        
        # Apply temporal smoothing
        if apply_smoothing:
            self._prediction_history.append(current_prob)
            # Keep only last N predictions for smoothing
            if len(self._prediction_history) > self.SMOOTHING_WINDOW:
                self._prediction_history = self._prediction_history[-self.SMOOTHING_WINDOW:]
            
            smoothed_prob = np.mean(self._prediction_history)
        else:
            smoothed_prob = current_prob
        
        # Determine prediction and alert level
        # seizure_alert = True means "SEIZURE WARNING - take action!"
        seizure_alert = bool(smoothed_prob >= self.DEFAULT_THRESHOLD)
        prediction = "preictal" if seizure_alert else "interictal"
        alert_level = self._get_alert_level(smoothed_prob)
        
        # Get human-readable result and AI detection message
        if seizure_alert:
            result_text = "At Risk"
            ai_detected = "Abnormal brainwave patterns detected"
        else:
            result_text = "Stable"
            ai_detected = "Normal brainwave patterns"
        
        # Confidence: how certain we are (distance from 0.5 threshold)
        # If prob=0.9, confidence=80%. If prob=0.1, confidence=80%. If prob=0.5, confidence=0%
        confidence = abs(smoothed_prob - 0.5) * 2  # Scale to 0-1
        confidence_percent = round(confidence * 100, 1)
        
        # Timestamp for "Time of last analysis"
        now = datetime.now()
        analysis_time = now.strftime("%I:%M %p, %b %d")  # e.g., "11:45 AM, Dec 08"
        analysis_timestamp = now.isoformat()  # ISO format for programmatic use
        
        return {
            # Primary response for mobile app - simple yes/no
            "seizure_alert": seizure_alert,  # True = seizure likely coming, False = safe
            
            # For "Last Analysis Summary" UI display
            "analysis_time": analysis_time,  # "11:45 AM, Dec 08" - human readable
            "analysis_timestamp": analysis_timestamp,  # ISO format: "2025-12-08T11:45:00"
            "result": result_text,  # "Stable" or "At Risk"
            "confidence": confidence_percent,  # e.g., 98.5 (as percentage)
            "ai_detected": ai_detected,  # "Normal brainwave patterns" or "Abnormal..."
            
            # Detailed information
            "probability": round(smoothed_prob, 4),
            "raw_probability": round(current_prob, 4),
            "prediction": prediction,  # "preictal" (seizure coming) or "interictal" (normal)
            "alert_level": alert_level,  # "low", "medium", "high", "critical"
            
            # Model details (for debugging/display)
            "individual_predictions": [round(float(p[-1]), 4) for p in all_predictions],
            "smoothed": apply_smoothing,
            "n_models": len(self.models),
        }
    
    def predict_single(
        self,
        segment: np.ndarray,
        apply_smoothing: bool = True,
    ) -> Dict[str, Any]:
        """
        Predict on a single preprocessed segment.
        
        Args:
            segment: Single segment of shape (1, 1280, 23, 1) or (1280, 23, 1)
        
        Returns:
            Prediction results dictionary
        """
        if segment.ndim == 3:
            segment = segment[np.newaxis, ...]
        
        return self.predict(segment, apply_smoothing=apply_smoothing)
    
    def _get_alert_level(self, probability: float) -> str:
        """Convert probability to alert level."""
        if probability >= 0.9:
            return "critical"
        elif probability >= 0.7:
            return "high"
        elif probability >= 0.5:
            return "medium"
        else:
            return "low"
    
    def reset_history(self):
        """Reset prediction history (for new session)."""
        self._prediction_history = []
    
    def get_status(self) -> Dict[str, Any]:
        """Get predictor status."""
        return {
            "models_loaded": self.models_loaded,
            "n_models": len(self.models),
            "models_dir": str(self.models_dir),
            "threshold": self.DEFAULT_THRESHOLD,
            "smoothing_window": self.SMOOTHING_WINDOW,
            "history_length": len(self._prediction_history),
        }


# Singleton accessor
_predictor_instance: Optional[EnsemblePredictor] = None


def get_predictor(models_dir: Optional[str] = None) -> EnsemblePredictor:
    """
    Get or create the singleton EnsemblePredictor instance.
    
    Args:
        models_dir: Optional path to models directory
    
    Returns:
        EnsemblePredictor instance
    """
    global _predictor_instance
    
    if _predictor_instance is None:
        _predictor_instance = EnsemblePredictor(models_dir=models_dir)
    
    return _predictor_instance
