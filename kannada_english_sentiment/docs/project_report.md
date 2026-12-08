# Project Report

## 1. Abstract

See `docs/abstract.md`.

## 2. Introduction

Sentiment analysis is the process of computationally identifying and categorizing opinions expressed in text to determine whether the writer's attitude is positive, negative, or neutral. It is widely used for social media monitoring, customer feedback analysis, and brand reputation tracking.

In India, code-mixed text—where two or more languages are mixed within a single sentence—is extremely common, especially on social media. Kannada-English code-mixing is prevalent in Karnataka, where speakers often blend Kannada (in Kannada script or Romanized form) with English. Existing sentiment analysis models are predominantly trained on monolingual English datasets and perform poorly on such code-mixed input.

This project addresses this gap by building an NLP-based system that accepts Kannada, English, and Kannada-English code-mixed sentences and classifies them into Positive, Negative, and Neutral sentiment categories.

## 3. Problem Statement

Most sentiment analysis tools are designed for English or single-language Indian text. They fail to handle:
- Code-switching between Kannada and English within one sentence
- Kannada text in Unicode script
- Romanized Kannada (Kannada written in English letters)
- Spelling variations and transliteration inconsistencies
- Negation words such as "not", "illa", "beda", and "chennagilla"

There is a need for a zero-cost, CPU-based system that handles these challenges without depending on paid APIs or external LLMs.

## 4. Objectives

1. Develop an NLP system for Kannada-English code-mixed sentiment classification.
2. Support three input modes: Kannada Unicode, Romanized Kannada, English.
3. Classify sentences into Positive, Negative, and Neutral.
4. Compare word-level and character-level TF-IDF features.
5. Compare Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
6. Build a Streamlit dashboard for live and batch prediction.
7. Deliver a fully local, zero-cost solution with no API keys.

## 5. Literature Survey

See `docs/literature_survey.md`.

## 6. Existing System

Existing sentiment analysis systems are primarily monolingual English models (e.g., VADER, TextBlob, BERT fine-tuned on English datasets). Some multilingual models (e.g., mBERT, Indic-BERT) exist but require GPU resources, paid API access, or significant fine-tuning data. None are specifically optimized for Kannada-English code-mixed text with classical ML pipelines.

## 7. Limitations of Existing System

- Monolingual focus; poor generalization to code-mixed text.
- High computational requirements (transformer models need GPU).
- Paid API dependencies (cloud sentiment APIs require API keys and subscriptions).
- Lack of support for Kannada script and Romanized Kannada.
- Negation words often removed as stopwords, reversing sentiment polarity.

## 8. Proposed System

A classical ML-based sentiment analysis system using TF-IDF features and scikit-learn models. The system:
- Accepts Kannada Unicode, Romanized Kannada, English, and code-mixed input.
- Uses word-level (unigrams+bigrams) and character-level (n-grams 2-5) TF-IDF.
- Trains and compares Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
- Selects the best model by validation macro F1-score.
- Provides a Streamlit dashboard with live and batch analysis.

## 9. Detailed System Design

### 9.1 Data Flow
1. Dataset download (DravidianCodeMix / KanCMD).
2. Preprocessing (Unicode, URL/HTML removal, emoji preservation, negation preservation).
3. TF-IDF feature extraction (word + character).
4. Model training and comparison.
5. Best model saved with Joblib.
6. Streamlit app loads model and serves predictions.

### 9.2 Modules
- `download_dataset.py` — downloads and normalizes the dataset.
- `preprocessing.py` — NLP text preprocessing.
- `train.py` — trains and compares models, saves best model and metrics.
- `predict.py` — loads model and predicts sentiment.
- `app.py` — Streamlit dashboard.

## 10. System Architecture

See `docs/architecture.md` for Mermaid diagrams covering system architecture, preprocessing pipeline, training workflow, prediction workflow, and use cases.

## 11. Methodology

### Dataset
The Kannada-English code-mixed sentiment dataset is obtained from DravidianCodeMix (GitHub). It is downloaded automatically if possible; otherwise, manual download instructions are provided. The dataset supports CSV and TSV formats.

### Preprocessing
- Unicode normalization (NFC) to preserve Kannada script.
- URL and HTML tag removal.
- Whitespace normalization.
- English lowercase conversion (Kannada is case-less).
- Emoji handling: emojis are kept as tokens.
- Repeated character normalization (3+ → 2).
- Negation words preserved: not, illa, beda, chennagilla.

### Feature Extraction
- Word-level TF-IDF: unigrams + bigrams.
- Character-level TF-IDF: character n-grams (2–5) for transliteration handling.
- Combined word + character TF-IDF via FeatureUnion.

### Model Training
Three models are trained in scikit-learn pipelines (preventing data leakage):
1. Logistic Regression (class_weight='balanced')
2. Multinomial Naive Bayes
3. Linear SVM (class_weight='balanced')

Stratified 80:20 train/test split with random_state=42. Best model selected by validation macro F1-score.

## 12. Hardware and Software Requirements

### Hardware
- CPU: Apple Silicon MacBook Air (M1/M2/M3) or any x86_64 CPU
- RAM: 4 GB minimum, 8 GB recommended
- Storage: 2 GB free space
- No GPU required

### Software
- Python 3.11+
- Operating System: macOS, Linux, or Windows
- No GPU drivers needed
- No paid software or API subscriptions

## 13. Implementation

The project is implemented in Python 3.11+ using:
- scikit-learn for ML models and TF-IDF
- pandas and numpy for data processing
- Streamlit for the web frontend
- matplotlib, seaborn, plotly for visualization
- joblib for model serialization

See the `kannada_english_sentiment/` folder for all source files.

## 14. Results and Discussion

Actual training results are saved in `results/metrics.json` and `results/graphs/`. The system does not hardcode or fabricate accuracy values. Model performance is computed from real predictions on the test set.

Graphs generated:
- Dataset sentiment distribution
- Model accuracy comparison
- Model F1-score comparison
- Confusion matrix heatmap
- Precision, recall, F1-score comparison

## 15. Limitations

- No external LLM or paid API dependency (zero-cost constraint).
- Character-level TF-IDF helps with transliteration but may not capture deep semantic nuances.
- Performance depends on training data quality and size.
- LinearSVC does not provide probability estimates (confidence unavailable for SVM).
- CPU-only execution; no GPU acceleration.

## 16. Future Scope

- Integrate transformer-based models (Indic-BERT, MuRIL) for better contextual understanding.
- Expand the dataset with more Kannada-English code-mixed social media text.
- Add support for other Dravidian languages (Tamil, Telugu, Malayalam).
- Deploy as a REST API with Docker.
- Add aspect-based sentiment analysis.

## 17. Conclusion

The project successfully builds a Kannada-English code-mixed sentiment analysis system using classical NLP techniques. It supports Kannada Unicode, Romanized Kannada, and English; compares multiple TF-IDF feature configurations and ML models; and provides a Streamlit dashboard for live and batch analysis—all with zero cost and no external API dependency.

## 18. References

1. DravidianCodeMix. Dravidian-NLP. https://github.com/Dravidian-NLP/DravidianCodeMix
2. KanCMD Dataset. Kannada-English Code-Mixed Sentiment Analysis.
3. Chakravarthi, B. et al. (2020). "Sentiment Analysis for Code-Mixed Indian Languages." Proceedings of ICON.
4. Vignesh, L. et al. (2021). "Dravidian Language Code-Mixed Sentiment Analysis." Proceedings of EACL.
5. Kumar et al. (2022). "Code-Mixed Sentiment Analysis with TF-IDF and SVM."