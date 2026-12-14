"""
app.py
======

Streamlit dashboard for the Kannada-English Code-Mixed Sentiment Analysis system.

Pages:
  - Home
  - Live Sentiment Analysis
  - Batch Sentiment Analysis
  - Model Performance
  - About Project

Theme: clean dark theme with blue and purple accents.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from predict import SentimentPredictor, MODEL_FILE, METRICS_FILE

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
GRAPHS_DIR = RESULTS_DIR / "graphs"
METRICS_FILE = RESULTS_DIR / "metrics.json"
EVAL_METRICS_FILE = RESULTS_DIR / "eval_metrics.json"
DATA_FILE = BASE_DIR / "data" / "processed" / "train_normalized.csv"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Kannada-English Code-Mixed Sentiment Analysis",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS: dark theme with blue/purple accents
st.markdown(
    """
    <style>
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .stApp {
        background-color: #0f172a;
    }
    .sidebar .sidebar-content {
        background-color: #1e293b;
    }
    h1, h2, h3, h4 {
        color: #f8fafc;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #312e81 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        border: 1px solid #334155;
        margin-bottom: 1rem;
        color: #f8fafc;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #818cf8;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .sentiment-positive { color: #22c55e; font-weight: bold; }
    .sentiment-negative { color: #ef4444; font-weight: bold; }
    .sentiment-neutral { color: #94a3b8; font-weight: bold; }
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.6rem 1.2rem;
        font-weight: 600;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%);
    }
    .example-btn {
        background: #1e293b;
        border: 1px solid #334155;
        color: #f8fafc;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        cursor: pointer;
        font-size: 0.9rem;
    }
    .example-btn:hover {
        border-color: #6366f1;
    }
    .warning-box {
        background: #7f1d1d;
        color: #fecaca;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #991b1b;
        margin: 1rem 0;
    }
    .info-box {
        background: #1e3a8a;
        color: #bfdbfe;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #1e40af;
        margin: 1rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "predictor" not in st.session_state:
    st.session_state.predictor = None
if "predictor_error" not in st.session_state:
    st.session_state.predictor_error = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "df" not in st.session_state:
    st.session_state.df = None


def load_predictor() -> Optional[SentimentPredictor]:
    if st.session_state.predictor is not None:
        return st.session_state.predictor
    try:
        predictor = SentimentPredictor()
        st.session_state.predictor = predictor
        return predictor
    except Exception as exc:  # noqa: BLE001
        st.session_state.predictor_error = str(exc)
        return None


MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "multinomial_nb": "Multinomial Naive Bayes",
    "linear_svm": "Linear SVM (Calibrated)",
}


def pretty_model_name(metrics: Optional[Dict]) -> str:
    """Human-readable best-model name from training metrics (never 'N/A' when
    training metrics are present; eval_metrics.json has no best-model field)."""
    if not metrics:
        return "N/A"
    key = metrics.get("best_model", "")
    if key in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[key]
    return metrics.get("best_algorithm", "N/A")


def _load_json_metrics(cache_key: str, metrics_file: Path) -> Optional[Dict]:
    cached = st.session_state.get(cache_key)
    if cached is not None:
        return cached
    try:
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["_metrics_source"] = str(metrics_file.name)
            st.session_state[cache_key] = data
            return data
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load metrics: {exc}")
    return None


def load_training_metrics() -> Optional[Dict]:
    """Training/validation metrics (results/metrics.json): best model + table."""
    return _load_json_metrics("train_metrics", METRICS_FILE)


def load_eval_metrics() -> Optional[Dict]:
    """Held-out manual-test metrics (results/eval_metrics.json): test accuracy."""
    return _load_json_metrics("eval_metrics", EVAL_METRICS_FILE)


def load_metrics() -> Optional[Dict]:
    # Backward-compatible: training metrics (best model, comparison table).
    if st.session_state.metrics is not None:
        return st.session_state.metrics
    st.session_state.metrics = load_training_metrics()
    return st.session_state.metrics


def load_data() -> Optional[pd.DataFrame]:
    if st.session_state.df is not None:
        return st.session_state.df
    try:
        if DATA_FILE.exists():
            st.session_state.df = pd.read_csv(DATA_FILE, encoding="utf-8")
            return st.session_state.df
    except Exception as exc:  # noqa: BLE001
        st.warning(f"Could not load dataset: {exc}")
    return None


# ---------------------------------------------------------------------------
# Example sentences
# ---------------------------------------------------------------------------

EXAMPLE_SENTENCES: List[str] = [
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


def sentiment_color(sentiment: Optional[str]) -> str:
    if sentiment == "Positive":
        return "sentiment-positive"
    if sentiment == "Negative":
        return "sentiment-negative"
    if sentiment == "Neutral":
        return "sentiment-neutral"
    return "sentiment-neutral"


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

def sidebar() -> str:
    st.sidebar.title("💬 Kannada-English")
    st.sidebar.markdown("**Code-Mixed Sentiment Analysis**")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigate",
        ["Home", "Live Sentiment Analysis", "Batch Sentiment Analysis",
         "Model Performance", "About Project"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Status")
    predictor = load_predictor()
    if predictor is not None:
        st.sidebar.success("✅ Model loaded")
        st.sidebar.caption(f"Supports probability: {predictor.supports_proba}")
    else:
        st.sidebar.error("❌ Model not loaded")
        if st.session_state.predictor_error:
            st.sidebar.caption(st.session_state.predictor_error)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Supported Languages")
    st.sidebar.markdown("- 🇮🇳 Kannada (Unicode)")
    st.sidebar.markdown("- 🇬🇧 English")
    st.sidebar.markdown("- 🔀 Kannada-English Code-Mixed")
    st.sidebar.markdown("- 🔤 Romanized Kannada")

    return page


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------

def page_home() -> None:
    st.title("💬 Kannada-English Code-Mixed Sentiment Analysis")
    st.markdown("An NLP-based system for classifying Kannada, English and "
                "Kannada-English code-mixed sentences into **Positive**, "
                "**Negative** and **Neutral** sentiments.")

    metrics = load_metrics()
    df = load_data()

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total = len(df) if df is not None else 0
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{total:,}</div>'
            f'<div class="metric-label">Dataset Records</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-value">3</div>'
            '<div class="metric-label">Sentiment Classes</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    train_metrics = load_training_metrics()
    eval_metrics = load_eval_metrics()

    with col3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{pretty_model_name(train_metrics)}</div>'
            f'<div class="metric-label">Best Model</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col4:
        if eval_metrics and "accuracy" in eval_metrics:
            acc_value = f"{eval_metrics.get('accuracy', 0):.3f}"
            acc_label = "Test Accuracy"
        elif train_metrics:
            acc_value = f"{train_metrics.get('best_val_macro_f1', 0):.3f}"
            acc_label = "Val. Macro F1"
        else:
            acc_value = "N/A"
            acc_label = "Test Accuracy"
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{acc_value}</div>'
            f'<div class="metric-label">{acc_label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("About the Project")
        st.markdown(
            "This system accepts Kannada (Unicode script), English, Romanized "
            "Kannada and Kannada-English code-mixed sentences and classifies "
            "them into three sentiment categories: **Positive**, **Negative** "
            "and **Neutral**."
        )
        st.markdown("""
        **Key features:**
        - Unicode normalization and Kannada script preservation
        - Word-level and character-level TF-IDF feature extraction
        - Comparison of Logistic Regression, Naive Bayes and Linear SVM
        - Real-time single-sentence and batch prediction
        - Professional Streamlit dashboard with visualisations
        """)

        st.subheader("Example Sentences")
        st.markdown("Click any example to load it into the Live Analysis page:")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLE_SENTENCES):
            with cols[i % 2]:
                if st.button(f"📝 {example}", key=f"example_{i}", use_container_width=True):
                    st.session_state["live_input"] = example
                    st.info(f"Loaded: '{example}'. Go to **Live Sentiment Analysis** to test it.")

    with col_right:
        st.subheader("Supported Languages")
        st.markdown("""
        - **Kannada (Unicode):** ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು.
        - **English:** The movie was not good.
        - **Romanized Kannada:** Movie tumba chennagide!
        - **Code-Mixed:** Service chennagilla, waste of money.
        """)

        st.subheader("Quick Stats")
        if df is not None:
            dist = df["sentiment"].value_counts()
            for label in ["Positive", "Negative", "Neutral"]:
                count = int(dist.get(label, 0))
                pct = (count / len(df) * 100) if len(df) else 0
                color = "#22c55e" if label == "Positive" else "#ef4444" if label == "Negative" else "#94a3b8"
                st.markdown(
                    f'<div style="display:flex; align-items:center; gap:0.5rem; margin:0.5rem 0;">'
                    f'<span style="color:{color}; font-weight:bold;">{label}</span>'
                    f'<span style="flex:1; background:#1e293b; height:0.5rem; border-radius:0.25rem;"></span>'
                    f'<span style="font-size:0.85rem; color:#94a3b8;">{count} ({pct:.1f}%)</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Page: Live Sentiment Analysis
# ---------------------------------------------------------------------------

def page_live() -> None:
    st.title("🔍 Live Sentiment Analysis")

    predictor = load_predictor()
    if predictor is None:
        st.error("Model not loaded. Please train the model first (`python train.py`).")
        if st.session_state.predictor_error:
            st.code(st.session_state.predictor_error)
        return

    default_input = st.session_state.get("live_input", "")

    st.subheader("Enter Text")
    text_input = st.text_area(
        "Type a sentence in Kannada, English, Romanized Kannada, or code-mixed:",
        value=default_input,
        height=120,
        placeholder="e.g., Movie tumba chennagide! / ನನಗೆ ಈ movie ತುಂಬಾ ಇಷ್ಟ ಆಯ್ತು. / The movie was not good.",
    )

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    with col_btn1:
        analyze = st.button("🔎 Analyze Sentiment", type="primary", use_container_width=True)
    with col_btn2:
        clear = st.button("🗑️ Clear", use_container_width=True)
    with col_btn3:
        st.write("")

    if clear:
        st.session_state["live_input"] = ""
        st.rerun()

    if analyze:
        if not text_input or not text_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing..."):
                result = predictor.predict_single(text_input)

            if result.get("error"):
                st.error(result["error"])
            else:
                sentiment = result["sentiment"]
                confidence = result["confidence"]
                probabilities = result["probabilities"]

                # Prediction display
                st.subheader("Prediction Result")
                color_class = sentiment_color(sentiment)
                icon = "✅" if sentiment == "Positive" else "❌" if sentiment == "Negative" else "➖"

                st.markdown(
                    f'<div style="padding:1.5rem; border-radius:1rem; border:2px solid; '
                    f'background:{"#064e3b" if sentiment=="Positive" else "#7f1d1d" if sentiment=="Negative" else "#334155"};">'
                    f'{icon} <span style="font-size:1.5rem; font-weight:bold;">{sentiment}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if confidence is not None and predictor.supports_proba:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="metric-value">{confidence:.1%}</div>'
                        f'<div class="metric-label">Prediction Confidence</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info(
                        "Confidence score not available (the selected model does not "
                        "provide probability estimates)."
                    )

                # Probability chart
                if probabilities and predictor.supports_proba:
                    st.subheader("Sentiment Probabilities")
                    prob_df = pd.DataFrame([
                        {"Sentiment": k, "Probability": v} for k, v in probabilities.items()
                    ])
                    fig = px.bar(
                        prob_df, x="Sentiment", y="Probability",
                        color="Sentiment",
                        color_discrete_map={
                            "Positive": "#22c55e",
                            "Negative": "#ef4444",
                            "Neutral": "#94a3b8",
                        },
                        text="Probability",
                    )
                    fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
                    fig.update_layout(
                        yaxis_tickformat=".0%",
                        plot_bgcolor="#0f172a",
                        paper_bgcolor="#0f172a",
                        font_color="#f8fafc",
                        height=340,
                        margin=dict(l=40, r=20, t=30, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # Original vs preprocessed
                col_orig, col_prep = st.columns(2)
                with col_orig:
                    st.subheader("Original Text")
                    st.text_area("", value=result["text"], height=80, disabled=True, label_visibility="collapsed")
                with col_prep:
                    st.subheader("Preprocessed Text")
                    st.text_area("", value=result["preprocessed_text"], height=80, disabled=True, label_visibility="collapsed")


# ---------------------------------------------------------------------------
# Page: Batch Sentiment Analysis
# ---------------------------------------------------------------------------

def page_batch() -> None:
    st.title("📁 Batch Sentiment Analysis")

    predictor = load_predictor()
    if predictor is None:
        st.error("Model not loaded. Please train the model first (`python train.py`).")
        return

    st.subheader("Upload CSV or TSV File")
    uploaded = st.file_uploader("Choose a file", type=["csv", "tsv"])

    if uploaded is not None:
        try:
            sep = "\t" if uploaded.name.lower().endswith(".tsv") else ","
            df = pd.read_csv(uploaded, sep=sep, encoding="utf-8", on_bad_lines="skip")
            st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns.")

            # Column selection (pandas >=3 may infer a string dtype instead of object)
            text_columns = [
                c for c in df.columns
                if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])
            ]
            if not text_columns:
                st.error("No text columns found in the file.")
                return

            text_col = st.selectbox("Select the text column", text_columns)

            if st.button("🚀 Analyze Batch", type="primary", use_container_width=True):
                texts = df[text_col].astype(str).tolist()
                with st.spinner(f"Analyzing {len(texts)} sentences..."):
                    results = predictor.predict_batch(texts)

                # Build result dataframe
                out_rows = []
                for text, r in zip(texts, results):
                    out_rows.append({
                        "original_text": text,
                        "preprocessed_text": r.get("preprocessed_text", ""),
                        "sentiment": r.get("sentiment"),
                        "confidence": r.get("confidence"),
                        "error": r.get("error"),
                    })
                    if r.get("probabilities"):
                        for lab, val in r["probabilities"].items():
                            out_rows[-1][f"prob_{lab}"] = val

                out_df = pd.DataFrame(out_rows)
                st.session_state["batch_results"] = out_df

                st.success(f"Analysis complete: {len(out_df)} predictions.")

                # Display results
                st.subheader("Prediction Results")
                st.dataframe(out_df, use_container_width=True, height=400)

                # Sentiment distribution chart
                st.subheader("Sentiment Distribution")
                dist = out_df["sentiment"].value_counts().reindex(["Positive", "Negative", "Neutral"]).fillna(0)
                fig = px.bar(
                    x=dist.index, y=dist.values,
                    color=dist.index,
                    color_discrete_map={
                        "Positive": "#22c55e",
                        "Negative": "#ef4444",
                        "Neutral": "#94a3b8",
                    },
                    labels={"x": "Sentiment", "y": "Count"},
                )
                fig.update_layout(
                    plot_bgcolor="#0f172a",
                    paper_bgcolor="#0f172a",
                    font_color="#f8fafc",
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Download
                csv = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        except Exception as exc:  # noqa: BLE001
            st.error(f"Error processing file: {exc}")
            st.info("Tip: Ensure the file is a valid CSV or TSV with a text column.")


# ---------------------------------------------------------------------------
# Page: Model Performance
# ---------------------------------------------------------------------------

def page_model_performance() -> None:
    st.title("📊 Model Performance")

    metrics = load_training_metrics()
    eval_metrics = load_eval_metrics()
    if metrics is None and eval_metrics is None:
        st.warning("No metrics found. Run `python train.py` to generate results.")
        return
    metrics = metrics or {}

    # Best model summary (training metrics for best model/val F1,
    # held-out evaluation metrics for test accuracy — kept consistent)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{pretty_model_name(metrics)}</div>'
            f'<div class="metric-label">Best Model</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-value">{metrics.get("best_val_macro_f1", 0):.4f}</div>'
            f'<div class="metric-label">Validation Macro F1</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col3:
        if eval_metrics and "accuracy" in eval_metrics:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{eval_metrics.get("accuracy", 0):.4f}</div>'
                f'<div class="metric-label">Held-out Test Accuracy</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value">{metrics.get("test_size", "N/A")}</div>'
                f'<div class="metric-label">Validation Records</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Model comparison table
    st.subheader("Model Comparison Table")
    results = metrics.get("results", [])
    if results:
        table_data = []
        for r in results:
            table_data.append({
                "Model": MODEL_DISPLAY_NAMES.get(r.get("model", ""), r.get("algorithm", r.get("model", "N/A"))),
                "Accuracy": f"{r.get('accuracy', 0):.4f}",
                "Precision (Macro)": f"{r.get('precision_macro', 0):.4f}",
                "Recall (Macro)": f"{r.get('recall_macro', 0):.4f}",
                "F1 (Macro)": f"{r.get('f1_macro', 0):.4f}",
                "F1 (Weighted)": f"{r.get('f1_weighted', 0):.4f}",
            })
        st.dataframe(pd.DataFrame(table_data), use_container_width=True)

    # Charts
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Accuracy Comparison")
        acc_path = GRAPHS_DIR / "model_accuracy_comparison.png"
        if acc_path.exists():
            st.image(str(acc_path), use_container_width=True)
        else:
            st.info("Accuracy chart not found.")

    with col_b:
        st.subheader("F1-Score Comparison")
        f1_path = GRAPHS_DIR / "model_f1_comparison.png"
        if f1_path.exists():
            st.image(str(f1_path), use_container_width=True)
        else:
            st.info("F1-score chart not found.")

    col_c, col_d = st.columns(2)
    with col_c:
        if eval_metrics and "accuracy" in eval_metrics:
            st.subheader("Confusion Matrix (Manual Test Set)")
            cm_path = GRAPHS_DIR / "eval_confusion_matrix.png"
        else:
            st.subheader("Confusion Matrix (Best Model)")
            cm_path = GRAPHS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
        else:
            st.info("Confusion matrix not found.")

    with col_d:
        if eval_metrics and "accuracy" in eval_metrics:
            st.subheader("Evaluation Metrics")
            mc_path = GRAPHS_DIR / "eval_metrics.png"
        else:
            st.subheader("Precision / Recall / F1 Comparison")
            mc_path = GRAPHS_DIR / "metrics_comparison.png"
        if mc_path.exists():
            st.image(str(mc_path), use_container_width=True)
        else:
            st.info("Metrics chart not found.")

    # Classification report (held-out manual test when available)
    st.subheader("Classification Report (Held-out Manual Test Set)")
    if eval_metrics and "classification_report" in eval_metrics:
        st.text(eval_metrics["classification_report"])
    elif "classification_report" in metrics:
        st.text(metrics["classification_report"])
    else:
        best_model = metrics.get("best_model", "")
        for r in results:
            if r.get("model") == best_model:
                report_text = r.get("classification_report", "")
                st.text(report_text)
                break

    # Per-class performance (held-out manual test when available)
    st.subheader("Per-Class Performance")
    if eval_metrics and "per_class" in eval_metrics:
        per_class = eval_metrics["per_class"]
        if per_class:
            pc_rows = []
            for label, vals in per_class.items():
                pc_rows.append({
                    "Sentiment": label,
                    "Precision": f"{vals.get('precision', 0):.4f}",
                    "Recall": f"{vals.get('recall', 0):.4f}",
                    "F1-Score": f"{vals.get('f1', 0):.4f}",
                    "Support": vals.get("support", 0),
                })
            st.dataframe(pd.DataFrame(pc_rows), use_container_width=True)
    elif "per_class" in metrics:
        per_class = metrics["per_class"]
        if per_class:
            pc_rows = []
            for label, vals in per_class.items():
                pc_rows.append({
                    "Sentiment": label,
                    "Precision": f"{vals.get('precision', 0):.4f}",
                    "Recall": f"{vals.get('recall', 0):.4f}",
                    "F1-Score": f"{vals.get('f1', 0):.4f}",
                    "Support": vals.get("support", 0),
                })
            st.dataframe(pd.DataFrame(pc_rows), use_container_width=True)
    else:
        for r in results:
            if r.get("model") == metrics.get("best_model", ""):
                per_class = r.get("per_class", {})
                if per_class:
                    pc_rows = []
                    for label, vals in per_class.items():
                        pc_rows.append({
                            "Sentiment": label,
                            "Precision": f"{vals.get('precision', 0):.4f}",
                            "Recall": f"{vals.get('recall', 0):.4f}",
                            "F1-Score": f"{vals.get('f1', 0):.4f}",
                            "Support": vals.get("support", 0),
                        })
                    st.dataframe(pd.DataFrame(pc_rows), use_container_width=True)
                break

    # Dataset statistics
    st.subheader("Dataset Statistics")
    dist = metrics.get("class_distribution", {})
    if not dist and "per_class" in metrics:
        dist = {k: v.get("support", 0) for k, v in metrics["per_class"].items()}
    if dist:
        dist_df = pd.DataFrame([
            {"Sentiment": k, "Count": v} for k, v in dist.items()
        ])
        fig = px.pie(
            dist_df, names="Sentiment", values="Count",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#22c55e",
                "Negative": "#ef4444",
                "Neutral": "#94a3b8",
            },
        )
        fig.update_layout(
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0f172a",
            font_color="#f8fafc",
        )
        st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: About Project
# ---------------------------------------------------------------------------

def page_about() -> None:
    st.title("ℹ️ About Project")

    st.subheader("Problem Statement")
    st.markdown(
        "Sentiment analysis for Indian languages, particularly code-mixed "
        "Kannada-English text, is challenging due to code-switching, "
        "transliteration variations, and the coexistence of Kannada script "
        "and Romanized Kannada. Existing models are mostly trained on English "
        "or single-language datasets and do not generalize well to "
        "Kannada-English code-mixed social media text."
    )

    st.subheader("Objectives")
    st.markdown("""
    1. Build an NLP system that classifies Kannada, English and Kannada-English
       code-mixed sentences into Positive, Negative and Neutral sentiments.
    2. Support Kannada Unicode script, Romanized Kannada and English.
    3. Compare word-level and character-level TF-IDF features with three ML models.
    4. Provide a Streamlit web interface for live and batch prediction.
    5. Deliver a zero-cost, CPU-only, no-API solution suitable for academic use.
    """)

    st.subheader("Literature Survey")
    st.markdown("""
    1. **DravidianCodeMix** (GitHub: Dravidian-NLP/DravidianCodeMix) —
       Publicly available code-mixed datasets for Dravidian languages including
       Kannada-English sentiment analysis.
    2. **KanCMD** — Kannada-English code-mixed dataset for sentiment analysis.
    3. **Vignesh et al. (2021)** — Dravidian language code-mixed sentiment
       analysis using transformer and classical ML approaches.
    4. **Chakravarthi et al. (2020)** — Sentiment analysis for code-mixed
       Indian languages using TF-IDF and ensemble methods.
    """)

    st.subheader("NLP Methodology")
    st.markdown("""
    1. **Data Collection:** Kannada-English code-mixed sentiment dataset from DravidianCodeMix.
    2. **Preprocessing:** Unicode normalization (NFC), URL/HTML removal,
       whitespace normalization, English lowercase conversion, emoji
       preservation, repeated character normalization, Kannada script
       preservation, negation word preservation (not, illa, beda, chennagilla).
    3. **Feature Extraction:** TF-IDF at word level (unigrams+bigrams),
       character level (n-grams 2-5), and combined word+character.
    4. **Model Training:** Logistic Regression, Multinomial Naive Bayes,
       Linear SVM — evaluated with stratified 80:20 split, random_state=42.
    5. **Selection:** Best model chosen by validation macro F1-score.
    """)

    st.subheader("System Architecture")
    st.markdown("""
    ```mermaid
    graph TD
        A[User Input] --> B[Preprocessing]
        B --> C[TF-IDF Feature Extraction]
        C --> D[Trained ML Model]
        D --> E[Sentiment Prediction]
        E --> F[Confidence & Probabilities]
        F --> G[Streamlit UI]
    ```
    """)

    st.subheader("Technologies Used")
    st.markdown("""
    - **Language:** Python 3.11+
    - **Frontend:** Streamlit
    - **ML:** Scikit-learn (Logistic Regression, Multinomial NB, Linear SVM)
    - **Data:** Pandas, NumPy
    - **Features:** TF-IDF (word + character)
    - **Visualization:** Matplotlib, Seaborn, Plotly
    - **Model Storage:** Joblib
    """)

    st.subheader("Limitations")
    st.markdown("""
    - No external LLM or paid API dependency (zero-cost).
    - Character-level TF-IDF helps with transliteration but may not capture
      deep semantic nuances of code-mixed text.
    - Performance depends on the quality and size of the training dataset.
    - LinearSVC does not provide probability estimates (confidence shown only
      for Logistic Regression and Naive Bayes).
    - CPU-only execution; no GPU acceleration.
    """)

    st.subheader("Future Scope")
    st.markdown("""
    - Integrate transformer-based models (e.g., Indic-BERT, MuRIL) for better
      contextual understanding.
    - Expand dataset with more Kannada-English code-mixed social media text.
    - Add support for additional Dravidian languages (Tamil, Telugu, Malayalam).
    - Deploy as a REST API with Docker.
    - Add aspect-based sentiment analysis.
    """)

    st.subheader("References")
    st.markdown("""
    1. DravidianCodeMix. Dravidian-NLP. https://github.com/Dravidian-NLP/DravidianCodeMix
    2. KanCMD Dataset. Kannada-English Code-Mixed Sentiment Analysis.
    3. Chakravarthi, B. et al. (2020). "Sentiment Analysis for Code-Mixed
       Indian Languages." Proceedings of ICON.
    4. Vignesh, L. et al. (2021). "Dravidian Language Code-Mixed Sentiment
       Analysis." Proceedings of EACL.
    """)

    st.markdown("---")
    st.markdown(
        '<div style="text-align:center; color:#64748b; font-size:0.9rem;">'
        'Kannada-English Code-Mixed Sentiment Analysis — Academic Micro Project'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    page = sidebar()

    if page == "Home":
        page_home()
    elif page == "Live Sentiment Analysis":
        page_live()
    elif page == "Batch Sentiment Analysis":
        page_batch()
    elif page == "Model Performance":
        page_model_performance()
    elif page == "About Project":
        page_about()


if __name__ == "__main__":
    main()