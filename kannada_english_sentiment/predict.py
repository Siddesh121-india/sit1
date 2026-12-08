"""
predict.py
========

Prediction module for the Kannada-English code-mixed sentiment analysis system.

Loads the saved best model pipeline (joblib) and provides:

  - predict_single(text) -> (sentiment, confidence, probabilities)
  - predict_batch(texts) -> list of predictions
  - preprocess_text(text) -> preprocessed string

Confidence and probability estimates are only returned when the underlying
model supports predict_proba (Logistic Regression and Multinomial NB do;
LinearSVC does not by default).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import logging

import numpy as np
import joblib

from preprocessing import preprocess_text

# CombinedTfidf must be importable for joblib to unpickle the saved pipeline.
# train.py is safe to import (its main() is guarded by __name__ == "__main__").
from train import CombinedTfidf  # noqa: F401  (registers class in this module's namespace)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "best_model.joblib"
METRICS_FILE = BASE_DIR / "results" / "metrics.json"


class SentimentPredictor:
    """Wrapper around the trained joblib model pipeline."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = model_path or MODEL_FILE
        self.pipeline = None
        self.labels: List[str] = ["Positive", "Negative", "Neutral"]
        self.supports_proba = False
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}\n"
                f"Run 'python train.py' first to train and save the model."
            )
        self.pipeline = joblib.load(self.model_path)
        # Determine if the classifier supports predict_proba
        clf = getattr(self.pipeline, "named_steps", {}).get("clf", None)
        self.supports_proba = hasattr(clf, "predict_proba")
        logger.info("Model loaded from %s (supports_proba=%s)", self.model_path, self.supports_proba)

        # Try to load label order from metrics
        metrics_file = METRICS_FILE
        if metrics_file.exists():
            import json
            with open(metrics_file, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            if "labels" in metrics:
                self.labels = metrics["labels"]

    def preprocess(self, text: str) -> str:
        """Preprocess a single text string."""
        return preprocess_text(text)

    def predict_single(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a single text.

        Returns a dict with:
          - text: original input
          - preprocessed_text: cleaned text
          - sentiment: predicted label
          - confidence: float or None (None if model lacks predict_proba)
          - probabilities: dict label->prob or None
          - supports_proba: bool
        """
        if not text or not str(text).strip():
            return {
                "text": text,
                "preprocessed_text": "",
                "sentiment": None,
                "confidence": None,
                "probabilities": None,
                "supports_proba": self.supports_proba,
                "error": "Empty input",
            }

        preprocessed = self.preprocess(text)
        if not preprocessed.strip():
            return {
                "text": text,
                "preprocessed_text": preprocessed,
                "sentiment": None,
                "confidence": None,
                "probabilities": None,
                "supports_proba": self.supports_proba,
                "error": "Empty after preprocessing",
            }

        pred = self.pipeline.predict([preprocessed])[0]

        result: Dict[str, Any] = {
            "text": text,
            "preprocessed_text": preprocessed,
            "sentiment": str(pred),
            "confidence": None,
            "probabilities": None,
            "supports_proba": self.supports_proba,
            "error": None,
        }

        if self.supports_proba:
            try:
                proba = self.pipeline.predict_proba([preprocessed])[0]
                classes = list(self.pipeline.classes_)
                prob_dict = {str(c): float(p) for c, p in zip(classes, proba)}
                # Order by the canonical labels
                ordered = {lab: prob_dict.get(lab, 0.0) for lab in self.labels}
                result["probabilities"] = ordered
                result["confidence"] = float(max(proba))
            except Exception as exc:  # noqa: BLE001
                logger.warning("predict_proba failed: %s", exc)
                result["confidence"] = None
                result["probabilities"] = None

        return result

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Predict sentiment for a list of texts."""
        return [self.predict_single(t) for t in texts]

    def predict_batch_from_series(self, series) -> List[Dict[str, Any]]:
        """Predict from a pandas Series of texts."""
        return self.predict_batch([str(t) for t in series])


def quick_test() -> None:
    """Quick self-test with example sentences."""
    if not MODEL_FILE.exists():
        print(f"[WARN] Model not found at {MODEL_FILE}. Run train.py first.")
        return

    predictor = SentimentPredictor()
    examples = [
        "Movie tumba chennagide!",
        "Ee product tumba worst ide.",
        "Naanu tomorrow college ge hogtini.",
        "ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.",
        "Service chennagilla, waste of money.",
        "Super guru, excellent acting.",
        "Nanage ee phone ishta illa.",
        "Today college ide.",
        "ಈ food ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.",
        "The movie was not good.",
    ]
    print("\n" + "=" * 60)
    print("PREDICTION SELF-TEST")
    print("=" * 60)
    for ex in examples:
        r = predictor.predict_single(ex)
        conf = f"{r['confidence']:.3f}" if r["confidence"] is not None else "N/A"
        probs = r["probabilities"]
        prob_str = ", ".join(f"{k}={v:.2f}" for k, v in (probs or {}).items()) if probs else "N/A"
        print(f"Input : {ex}")
        print(f"Preprocessed: {r['preprocessed_text']}")
        print(f"Sentiment : {r['sentiment']}  (confidence: {conf})")
        print(f"Probabilities: {prob_str}")
        print("-" * 60)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    quick_test()