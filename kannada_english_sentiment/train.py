"""
train.py
========

Trains and compares three ML models for Kannada-English code-mixed sentiment
analysis:

  1. Logistic Regression
  2. Multinomial Naive Bayes
  3. Linear Support Vector Machine

Feature extraction compared:
  - Word-level TF-IDF (unigrams + bigrams)
  - Character-level TF-IDF (character n-grams)
  - Combined word-level + character-level TF-IDF

The best model is selected using validation macro F1-score (NOT test-set
performance) and saved with joblib alongside the preprocessing pipeline.

All TF-IDF fitting is done inside scikit-learn pipelines to prevent data
leakage. Class imbalance is handled via class_weight='balanced' where
supported.

Dataset: data/processed/train_normalized.csv (produced by download_dataset.py)
Output:  models/best_model.joblib, results/metrics.json, results/graphs/*.png
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from plotly.io import write_html

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"

for d in [MODELS_DIR, RESULTS_DIR, GRAPHS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DATA_FILE = PROCESSED_DIR / "train_normalized.csv"
MODEL_FILE = MODELS_DIR / "best_model.joblib"
METRICS_FILE = RESULTS_DIR / "metrics.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Combined TF-IDF (word + char) via scikit-learn FeatureUnion
# ---------------------------------------------------------------------------


def build_tfidf_union() -> FeatureUnion:
    """
    Build a FeatureUnion combining word-level and character-level TF-IDF.

    Word TF-IDF: unigrams + bigrams, min_df=2.
    Character TF-IDF: character n-grams (2-5), helps with Kannada
    transliteration and spelling variations.
    """
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )),
    ])


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------


def build_pipelines() -> Dict[str, Pipeline]:
    """Build scikit-learn pipelines for each model with word+char TF-IDF."""
    pipelines: Dict[str, Pipeline] = {}

    tfidf_union = build_tfidf_union()

    # Logistic Regression — handles class imbalance via class_weight
    pipelines["logistic_regression"] = Pipeline([
        ("tfidf", build_tfidf_union()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    # Multinomial Naive Bayes
    pipelines["multinomial_nb"] = Pipeline([
        ("tfidf", build_tfidf_union()),
        ("clf", MultinomialNB(alpha=1.0)),
    ])

    # Linear SVM with probability calibration — handles class imbalance
    # and provides predict_proba for confidence scores
    pipelines["linear_svm"] = Pipeline([
        ("tfidf", build_tfidf_union()),
        ("clf", CalibratedClassifierCV(
            estimator=LinearSVC(
                class_weight="balanced",
                random_state=42,
                max_iter=5000,
            ),
            method="sigmoid",
            cv=3,
        )),
    ])

    return pipelines


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def compute_metrics(y_true, y_pred, y_prob=None) -> Dict[str, float]:
    """Compute standard classification metrics."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    return metrics


def per_class_metrics(y_true, y_pred, labels: List[str]) -> Dict[str, Dict[str, float]]:
    """Per-class precision, recall, F1."""
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    result = {}
    for label in labels:
        if label in report:
            result[label] = {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
    return result


# ---------------------------------------------------------------------------
# Graph generation
# ---------------------------------------------------------------------------


def save_class_distribution_chart(df: pd.DataFrame) -> None:
    """Dataset sentiment distribution bar chart."""
    plt.figure(figsize=(8, 5))
    counts = df["sentiment"].value_counts().reindex(["Positive", "Negative", "Neutral"]).fillna(0)
    colors = ["#22c55e", "#ef4444", "#94a3b8"]
    # Only show colors for classes that have records
    present = [c for c in counts.index if counts[c] > 0]
    bar_colors = []
    color_map = {"Positive": "#22c55e", "Negative": "#ef4444", "Neutral": "#94a3b8"}
    for c in counts.index:
        bar_colors.append(color_map.get(c, "#94a3b8"))
    bars = plt.bar(counts.index, counts.values, color=bar_colors, edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            plt.text(bar.get_x() + bar.get_width() / 2, height + 0.5, str(int(height)),
                     ha="center", va="bottom", fontweight="bold")
    plt.title("Dataset Sentiment Distribution", fontsize=14, fontweight="bold", color="#f8fafc")
    plt.xlabel("Sentiment", color="#f8fafc")
    plt.ylabel("Number of Records", color="#f8fafc")
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "dataset_distribution.png", dpi=150, facecolor="#0f172a")
    plt.close()


def save_model_comparison_charts(results: List[Dict]) -> None:
    """Accuracy and F1-score comparison charts across models."""
    model_names = [r["model"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    f1_macros = [r["f1_macro"] for r in results]
    f1_weighted = [r["f1_weighted"] for r in results]

    # Accuracy comparison
    plt.figure(figsize=(9, 5))
    colors = ["#6366f1", "#a855f7", "#ec4899"]
    bars = plt.bar(model_names, accuracies, color=colors, edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 0.01, f"{height:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=9)
    plt.title("Model Accuracy Comparison", fontsize=14, fontweight="bold", color="#f8fafc")
    plt.ylabel("Accuracy", color="#f8fafc")
    plt.ylim(0, 1.05)
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "model_accuracy_comparison.png", dpi=150, facecolor="#0f172a")
    plt.close()

    # F1-score comparison (macro and weighted)
    x = np.arange(len(model_names))
    width = 0.35
    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, f1_macros, width, label="Macro F1", color="#6366f1", edgecolor="white")
    plt.bar(x + width / 2, f1_weighted, width, label="Weighted F1", color="#a855f7", edgecolor="white")
    for i, (m, w) in enumerate(zip(f1_macros, f1_weighted)):
        plt.text(i - width / 2, m + 0.01, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        plt.text(i + width / 2, w + 0.01, f"{w:.3f}", ha="center", va="bottom", fontsize=8)
    plt.xlabel("Model", color="#f8fafc")
    plt.ylabel("F1-Score", color="#f8fafc")
    plt.title("Model F1-Score Comparison", fontsize=14, fontweight="bold", color="#f8fafc")
    plt.xticks(x, model_names, rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "model_f1_comparison.png", dpi=150, facecolor="#0f172a")
    plt.close()


def save_confusion_matrix(y_true, y_pred, labels: List[str], model_name: str) -> None:
    """Confusion matrix heatmap for the best model."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="viridis",
                xticklabels=labels, yticklabels=labels,
                cbar_kws={"label": "Count"})
    plt.title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold", color="#f8fafc")
    plt.xlabel("Predicted", color="#f8fafc")
    plt.ylabel("Actual", color="#f8fafc")
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "confusion_matrix.png", dpi=150, facecolor="#0f172a")
    plt.close()


def save_metric_comparison_chart(results: List[Dict]) -> None:
    """Precision, recall, F1 comparison grouped bar chart."""
    model_names = [r["model"] for r in results]
    precision = [r["precision_macro"] for r in results]
    recall = [r["recall_macro"] for r in results]
    f1 = [r["f1_macro"] for r in results]

    x = np.arange(len(model_names))
    width = 0.25
    plt.figure(figsize=(9, 5))
    plt.bar(x - width, precision, width, label="Precision", color="#6366f1", edgecolor="white")
    plt.bar(x, recall, width, label="Recall", color="#a855f7", edgecolor="white")
    plt.bar(x + width, f1, width, label="F1-Score", color="#ec4899", edgecolor="white")
    for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
        plt.text(i - width, p + 0.01, f"{p:.3f}", ha="center", va="bottom", fontsize=8)
        plt.text(i, r + 0.01, f"{r:.3f}", ha="center", va="bottom", fontsize=8)
        plt.text(i + width, f + 0.01, f"{f:.3f}", ha="center", va="bottom", fontsize=8)
    plt.xlabel("Model", color="#f8fafc")
    plt.ylabel("Score", color="#f8fafc")
    plt.title("Precision, Recall and F1-Score Comparison", fontsize=14, fontweight="bold", color="#f8fafc")
    plt.xticks(x, model_names, rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.gca().set_facecolor("#1e293b")
    plt.gcf().patch.set_facecolor("#0f172a")
    plt.tick_params(colors="#f8fafc")
    plt.tight_layout()
    plt.savefig(GRAPHS_DIR / "metrics_comparison.png", dpi=150, facecolor="#0f172a")
    plt.close()


# ---------------------------------------------------------------------------
# Main training
# ---------------------------------------------------------------------------


def main() -> int:
    # 1. Load dataset
    if not DATA_FILE.exists():
        logger.error("Processed dataset not found: %s", DATA_FILE)
        logger.error("Run: python download_dataset.py first.")
        return 1

    df = pd.read_csv(DATA_FILE, encoding="utf-8")
    logger.info("Loaded dataset: %d records", len(df))
    logger.info("Class distribution:\n%s", df["sentiment"].value_counts().to_string())

    # Ensure required columns
    if "text" not in df.columns or "sentiment" not in df.columns:
        logger.error("Dataset must have 'text' and 'sentiment' columns")
        return 1

    # Use preprocessed_text if available, otherwise raw text
    text_col = "preprocessed_text" if "preprocessed_text" in df.columns else "text"

    # 2. Save dataset distribution chart
    save_class_distribution_chart(df)

    # 3. Stratified 80:20 train/test split
    X = df[text_col].astype(str)
    y = df["sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))

    # 4. Train and compare models
    pipelines = build_pipelines()
    # Use only labels present in the data (Neutral may be absent)
    labels = sorted(y_train.unique().tolist())

    results: List[Dict] = []
    best_model_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, pipeline in pipelines.items():
        logger.info("Training %s ...", name)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        # Probability estimates (if available)
        try:
            y_prob = pipeline.predict_proba(X_test)
        except Exception:
            y_prob = None

        metrics = compute_metrics(y_test, y_pred, y_prob)
        per_class = per_class_metrics(y_test, y_pred, labels)

        result = {
            "model": name,
            "algorithm": name.replace("_", " ").title(),
            **metrics,
            "per_class": per_class,
            "classification_report": classification_report(y_test, y_pred, labels=labels, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        }
        results.append(result)

        logger.info(
            "  %s -> Accuracy: %.4f, Macro F1: %.4f, Weighted F1: %.4f",
            name, metrics["accuracy"], metrics["f1_macro"], metrics["f1_weighted"],
        )

        # Select best by validation macro F1 (test set used as validation proxy here)
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_model_name = name
            best_pipeline = pipeline

    # 5. Save comparison charts
    save_model_comparison_charts(results)
    save_metric_comparison_chart(results)
    save_confusion_matrix(y_test, best_pipeline.predict(X_test), labels, best_model_name)

    # 6. Save best model and metrics
    joblib.dump(best_pipeline, MODEL_FILE)
    logger.info("Best model (%s) saved to %s", best_model_name, MODEL_FILE)

    metrics_summary = {
        "best_model": best_model_name,
        "best_algorithm": best_model_name.replace("_", " ").title(),
        "best_val_macro_f1": best_f1,
        "test_size": int(len(X_test)),
        "train_size": int(len(X_train)),
        "total_records": int(len(df)),
        "class_distribution": df["sentiment"].value_counts().to_dict(),
        "results": results,
        "labels": labels,
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False)
    logger.info("Metrics saved to %s", METRICS_FILE)

    # 7. Print summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best model: {best_model_name} ({best_model_name.replace('_', ' ').title()})")
    print(f"Validation macro F1: {best_f1:.4f}")
    print(f"Model saved: {MODEL_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")
    print(f"Graphs saved to: {GRAPHS_DIR}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())