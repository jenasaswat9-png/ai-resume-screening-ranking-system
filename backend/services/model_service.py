"""
Model Service

Handles loading and inference with the trained resume category classifier.
The classifier is trained offline in the notebooks and saved as a joblib artifact.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)

# Paths to model artifacts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "baseline_model.pkl")
VECTORIZER_PATH = os.path.join(ARTIFACTS_DIR, "vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(ARTIFACTS_DIR, "label_encoder.pkl")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "model_metrics.json")


class ModelService:
    """
    Service for loading and using the trained resume category classifier.

    The model pipeline includes both vectorization and classification,
    trained on the Kaggle resume dataset for resume category prediction.
    """

    def __init__(self):
        """Initialize the ModelService and load artifacts if available."""
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        self.metrics = {}
        self.is_loaded = False
        self.category_names: List[str] = []
        self.num_categories: int = 0

        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load model artifacts from disk."""
        try:
            # Load model pipeline
            if os.path.exists(MODEL_PATH):
                self.model = joblib.load(MODEL_PATH)
                logger.info(f"Loaded model from {MODEL_PATH}")
            else:
                logger.warning(f"Model file not found at {MODEL_PATH}")

            # Load vectorizer (may be part of the pipeline, but load separately too)
            if os.path.exists(VECTORIZER_PATH):
                self.vectorizer = joblib.load(VECTORIZER_PATH)
                logger.info(f"Loaded vectorizer from {VECTORIZER_PATH}")
            else:
                logger.warning(f"Vectorizer file not found at {VECTORIZER_PATH}")

            # Load label encoder
            if os.path.exists(LABEL_ENCODER_PATH):
                self.label_encoder = joblib.load(LABEL_ENCODER_PATH)
                self.category_names = list(self.label_encoder.classes_)
                self.num_categories = len(self.category_names)
                logger.info(f"Loaded label encoder with {self.num_categories} categories")
            else:
                logger.warning(f"Label encoder not found at {LABEL_ENCODER_PATH}")

            # Load metrics
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH, "r") as f:
                    self.metrics = json.load(f)
                logger.info(f"Loaded model metrics from {METRICS_PATH}")

            self.is_loaded = self.model is not None

            if self.is_loaded:
                logger.info("ModelService initialized successfully - classifier ready")
            else:
                logger.warning("ModelService initialized without model - predictions unavailable")

        except Exception as e:
            logger.error(f"Error loading model artifacts: {e}")
            self.is_loaded = False

    def predict_category(self, text: str) -> Dict:
        """
        Predict the category of a resume or job description.

        Args:
            text: Preprocessed text to classify

        Returns:
            Dictionary with predicted_category, confidence, and all_category_probs
        """
        if not self.is_loaded or not text:
            return {
                "predicted_category": "unknown",
                "confidence": 0.0,
                "all_category_probs": {},
                "model_loaded": self.is_loaded,
            }

        try:
            # Get prediction and probabilities
            prediction = self.model.predict([text])[0]
            probabilities = self.model.predict_proba([text])[0]

            # Decode label
            if self.label_encoder:
                predicted_category = self.label_encoder.inverse_transform([prediction])[0]
            else:
                predicted_category = str(prediction)

            # Build probability dictionary
            all_probs = {}
            if self.label_encoder:
                for idx, cat in enumerate(self.label_encoder.classes_):
                    all_probs[cat] = round(float(probabilities[idx]), 4)
            else:
                for idx, prob in enumerate(probabilities):
                    all_probs[str(idx)] = round(float(prob), 4)

            confidence = float(np.max(probabilities))

            return {
                "predicted_category": predicted_category,
                "confidence": round(confidence, 4),
                "all_category_probs": all_probs,
                "model_loaded": True,
            }

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return {
                "predicted_category": "error",
                "confidence": 0.0,
                "all_category_probs": {},
                "model_loaded": self.is_loaded,
                "error": str(e),
            }

    def compute_category_alignment(
        self,
        resume_category: str,
        jd_category: str,
        resume_confidence: float,
        jd_confidence: float,
    ) -> float:
        """
        Compute category alignment score between resume and job description.

        Returns:
            Alignment score between 0 and 1
        """
        if not self.is_loaded:
            return 0.5  # Neutral if model not loaded

        # Exact match
        if resume_category == jd_category:
            return 1.0

        # If categories differ, compute partial similarity based on confidence
        # Lower confidence in either prediction means less penalty for mismatch
        avg_confidence = (resume_confidence + jd_confidence) / 2.0

        # With low confidence, alignment is less certain
        return round(0.3 * (1 - avg_confidence), 4)

    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            "loaded": self.is_loaded,
            "num_categories": self.num_categories,
            "categories": self.category_names,
            "metrics": self.metrics,
            "model_path": MODEL_PATH if os.path.exists(MODEL_PATH) else None,
            "vectorizer_path": VECTORIZER_PATH if os.path.exists(VECTORIZER_PATH) else None,
            "label_encoder_path": LABEL_ENCODER_PATH if os.path.exists(LABEL_ENCODER_PATH) else None,
        }

    def get_artifacts_info(self) -> Dict:
        """Get information about available artifacts."""
        artifacts = {}
        for fname in ["baseline_model.pkl", "vectorizer.pkl", "label_encoder.pkl", "model_metrics.json", "ranking_metrics.json"]:
            fpath = os.path.join(ARTIFACTS_DIR, fname)
            artifacts[fname] = {
                "exists": os.path.exists(fpath),
                "size_bytes": os.path.getsize(fpath) if os.path.exists(fpath) else 0,
            }
        return artifacts


# Singleton instance
_model_service = None


def get_model_service() -> ModelService:
    """Get or create the singleton ModelService instance."""
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service
