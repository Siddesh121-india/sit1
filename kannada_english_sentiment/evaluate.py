"""
evaluate.py
===========

Evaluates the trained sentiment analysis model on a manually curated,
held-out test set (data/manual_test.csv).  No external dataset download is
required — accuracy, precision, recall, and F1-score are calculated from
the model's REAL predictions on these labeled sentences.

This demonstrates the NLP methodology (preprocessing, TF-IDF, ML models)
without depending on a large external dataset.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "best_model.joblib"
MANUAL_TEST_FILE = BASE_DIR / "data" / "manual_test.csv"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
METRICS_FILE = RESULTS_DIR / "eval_metrics.json"

for d in [RESULTS_DIR, GRAPHS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LABELS = ["Positive", "Negative", "Neutral"]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_test_set(path: Path) -> pd.DataFrame:
    """Load the manual test set."""
    df = pd.read_csv(path, encoding="utf-8")
    df = df.dropna(subset=["text", "sentiment"])
    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()
    df = df[df["text"] != ""]
    df = df[df["sentiment"].isin(LABELS)]
    return df


def save_confusion_matrix(y_true, y_pred, labels: List[str]) -> None:
    """Confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="viridis",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "Count"})
    plt.title("Confusion Matrix - Manual Test Set", fontsize=14,
              fontweight="bold", color="#f8fafc")
    plt.xlabel("Predicted", color="#f8fafc")
    plt.ylabel("Actual", color="#f8fafc")
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "eval_confusion_matrix.png", dpi=150,
                facecolor="#0f172a")
    plt.close()


def save_metric_bar_chart(metrics: Dict[str, float]) -> None:
    """Accuracy / F1 bar chart for the manual test evaluation."""
    names = ["Accuracy", "Precision (Macro)", "Recall (Macro)",
             "F1 (Macro)", "F1 (Weighted)"]
    values = [metrics["accuracy"], metrics["precision_macro"],
              metrics["recall_macro"], metrics["f1_macro"],
              metrics["f1_weighted"]]
    colors = ["#6366f1", "#a855f7", "#ec4899", "#22c55e", "#84cc16"]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(names, values, color=colors, edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.01,
                 f"{height:.3f}", ha="center", va="bottom", fontweight="bold")
    plt.title("Evaluation Metrics - Manual Test Set", fontsize=14,
              fontweight="bold", color="#f8fafc")
    plt.ylabel("Score", color="#f8fafc")
    plt.ylim(0, 1.05)
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "eval_metrics.png", dpi=150, facecolor="#0f172a")
    plt.close()


def main() -> int:
    # 1. Load trained model
    if not MODEL_FILE.exists():
        logger.error("Model not found: %s", MODEL_FILE)
        logger.error("Run: python train.py first.")
        return 1

    try:
        pipeline = joblib.load(MODEL_FILE)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load model: %s", exc)
        return 1

    # 2. Load manual test set
    if not MANUAL_TEST_FILE.exists():
        logger.error("Manual test set not found: %s", MANUAL_TEST_FILE)
        return 1

    test_df = load_test_set(MANUAL_TEST_FILE)
    logger.info("Loaded manual test set: %d records", len(test_df))
    logger.info("Class distribution:\n%s",
                test_df["sentiment"].value_counts().to_string())

    X_test = test_df["text"].astype(str)
    y_test = test_df["sentiment"].astype(str)

    # 3. Predict (real predictions, not hardcoded)
    y_pred = pipeline.predict(X_test)

    try:
        y_prob = pipeline.predict_proba(X_test)
        supports_proba = True
    except Exception:
        y_prob = None
        supports_proba = False

    # 4. Calculate REAL metrics from predictions vs known labels
    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred,
                                              average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred,
                                        average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted",
                                   zero_division=0))

    report = classification_report(y_test, y_pred, labels=LABELS,
                                   zero_division=0, output_dict=True)

    per_class: Dict[str, Dict[str, float]] = {}
    for label in LABELS:
        if label in report:
            per_class[label] = {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }

    metrics = {
        "evaluation_set": "manual_test.csv",
        "test_records": int(len(test_df)),
        "supports_proba": supports_proba,
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "per_class": per_class,
        "classification_report": classification_report(y_test, y_pred,
                                                       labels=LABELS,
                                                       zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred,
                                             labels=LABELS).tolist(),
        "labels": LABELS,
        "predictions": [
            {"text": t, "actual": a, "predicted": p}
            for t, a, p in zip(X_test.tolist(), y_test.tolist(),
                               y_pred.tolist())
        ],
    }

    # 5. Save charts
    save_confusion_matrix(y_test, y_pred, LABELS)
    save_metric_bar_chart(metrics)

    # 6. Save metrics
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # 7. Print summary
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE (Manual Test Set)")
    print("=" * 60)
    print(f"Test records: {len(test_df)}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Precision:    {precision_macro:.4f}")
    print(f"Recall:       {recall_macro:.4f}")
    print(f"F1 (Macro):   {f1_macro:.4f}")
    print(f"F1 (Weighted): {f1_weighted:.4f}")
    print(f"Supports confidence: {supports_proba}")
    print(f"Metrics saved: {METRICS_FILE}")
    print(f"Graphs saved:  {GRAPHS_DIR}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())